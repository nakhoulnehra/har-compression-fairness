"""Trade-off study, step 1: diagnosis of the explanation-vs-older-adult-accuracy trade-off (no training, no SHAP).

v5's held-out test showed that, at 80 % sparsity, the KL-chosen layer allocation (AKL) has the highest LCI but costs
older adults 2.7-3.6 pt accuracy against OBC5X / FMKD. This script scores every saved 80 % / 90 % checkpoint of
gap studies v3-v5 (inference only) on:

  test   per-subject accuracy and per-class correct / total, general (fold's HARTH test subjects) and older (HAR70+);
         KL(original || model) on the older test windows (diagnostic only: target-side, label-free)
  val    (HARTH only, what a method may use) inner-val accuracy / macro-F1 and worst inner-val subject accuracy;
         KL on the ~980 calibration windows (v5's cal_kl) and on inner-val; per-training-subject KL on all training
         windows (mean, max, mean of worst 3: group-agnostic, subject = group as in round 4);
         KL and accuracy on inner-val windows under shifts: round 3's older-like transform (time stretch
         U(0.8, 0.9) + movement scale U(0.7, 0.9) + per-sensor rotation U(-15, 15) deg), stretch + scale only,
         rotation only (fixed seed 7, label-preserving)

and joins each model's validation LCI from the gap-study CSVs. Output: results/tradeoff-study/diagnosis/.

    $env:PYTHONPATH = "bit-reduction-test"
    python -m tradeoff_study.diagnose --folds 0 1 2 3 4 --device cuda
    python -m tradeoff_study.diagnose --analyze
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "bit-reduction-test"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bitred.context import select_windows  # noqa: E402
from har.augment import (draw_older_like_r3_params, older_like, older_like_r3, rotate_sensors)  # noqa: E402
from har.data import load_test_windows  # noqa: E402
from har.paths import MODEL_SELECTION_DIR  # noqa: E402
from har.run_sanity_walking_aid import load_fold_model  # noqa: E402

CK = ROOT / "data" / "processed" / "har" / "checkpoints"
OUT = ROOT / "results" / "tradeoff-study" / "diagnosis"
P = "tradeoff-diagnosis-tinyhar"
SHIFT_SEED = 7
N_CLASSES = 7


def model_specs(k: int) -> list[tuple[str, Path]]:
    """(label, checkpoint) for every saved 80 % / 90 % model of fold k that a later comparison may need."""
    v5 = CK / "gap-study-v5"
    specs = []
    for f in sorted(v5.glob(f"fold{k}-Ansel-*.pt")):
        name = f.stem.split("-Ansel-", 1)[1]
        if name.startswith(("swap", "jfm")) or "70pct" in name:
            continue
        specs.append((name, f))
    extra = {   # v3 / v4 checkpoints used in v5's test (labels as there)
        "FMKD_v4_fmkd_from_l1_fullrecon-80pct-e40": CK / "gap-study-v4" / f"fold{k}-Ansel-fmkd_from_l1_fullrecon-80pct-seed0-lr0.0003-e40.pt",
        "MIXCAL_l1_fullrecon_mixcal-80pct-seed0": CK / "gap-study-v4" / f"fold{k}-Ansel-l1_fullrecon_mixcal-80pct-seed0.pt",
        "L1FR_l1_fullrecon-80pct-seed0": CK / "gap-study" / "phase2" / f"fold{k}-Ansel-l1_fullrecon-80pct-seed0-damp0.01.pt",
        "LAMPKD90_lamp_recon_kd-90pct-seed0-lr0.0003-e20": CK / "gap-study-v3" / f"fold{k}-Ansel-lamp_recon_kd-90pct-seed0-lr0.0003-e20.pt",
    }
    for lab, f in extra.items():
        if not f.exists():
            hits = glob.glob(str(CK / "**" / f.name), recursive=True)
            f = Path(hits[0]) if hits else f
        if f.exists():
            specs.append((lab, f))
        else:
            print(f"fold {k}: missing {f.name}", flush=True)
    return specs


def load_net(net0, path: Path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    net = copy.deepcopy(net0).cpu()
    net.load_state_dict(c["state_dict"])
    net.prune_masks = {n: m.bool() for n, m in c.get("prune_masks", {}).items()}
    return net.eval()


@torch.no_grad()
def logp(net, X: np.ndarray, dev: str, bs: int = 4096) -> np.ndarray:
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.log_softmax(net(torch.from_numpy(X[i:i + bs]).to(dev)), 1).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def kl_rows(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    return (np.exp(p0) * (p0 - p1)).sum(1)


def macro_f1(y, pr) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y, pr, average="macro"))


def run_fold(k: int, a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    csv_m = OUT / f"{P}-fold{k}-models.csv"
    csv_s = OUT / f"{P}-fold{k}-per-subject-test.csv"
    csv_c = OUT / f"{P}-fold{k}-per-class-test.csv"
    done = set(pd.read_csv(csv_m).label) if (a.resume and csv_m.exists()) else set()
    if csv_m.exists() and not a.resume:
        raise SystemExit(f"{csv_m} exists; pass --resume")
    frozen = json.loads((MODEL_SELECTION_DIR / "har-frozen-model-config.json").read_text(encoding="utf-8"))
    w = select_windows(k, a.smoke)
    tr, va, fold = w["tr"], w["va"].select(w["f1_idx"]), w["fold"]
    cal = tr.select(w["cal_idx"])
    test = load_test_windows()
    ev = {"general": test["harth_test"].for_subjects(fold.test_general),
          "older": test["har70plus_test"].for_subjects(fold.test_older)}
    # fixed label-preserving shifts of the inner-val windows (HARTH only)
    pr = draw_older_like_r3_params(len(va), SHIFT_SEED)
    shifts = {"olderlike": older_like_r3(va.X, pr["s"], pr["a"], pr["axes"], pr["angles"]),
              "stretchscale": older_like(va.X, pr["s"], pr["a"]),
              "rotation": rotate_sensors(va.X, pr["axes"], pr["angles"])}
    if a.smoke:
        tr = tr.select(np.arange(0, len(tr), 50))
    net0, _ = load_fold_model(k, frozen["architecture"])
    net0 = net0.to(a.device).eval()
    ref = {"cal": logp(net0, cal.X, a.device), "va": logp(net0, va.X, a.device), "tr": logp(net0, tr.X, a.device),
           **{f"sh_{s}": logp(net0, X, a.device) for s, X in shifts.items()},
           **{f"ev_{g}": logp(net0, e.X, a.device) for g, e in ev.items()}}
    specs = [("original", None)] + model_specs(k)
    if a.smoke:
        specs = specs[:4]
    for label, path in specs:
        if label in done:
            continue
        t0 = time.perf_counter()
        net = net0 if path is None else load_net(net0, path).to(a.device)
        lp = {"cal": logp(net, cal.X, a.device), "va": logp(net, va.X, a.device), "tr": logp(net, tr.X, a.device),
              **{f"sh_{s}": logp(net, X, a.device) for s, X in shifts.items()},
              **{f"ev_{g}": logp(net, e.X, a.device) for g, e in ev.items()}}
        m = re.search(r"(\d+)pct", label)
        rec = {"fold": k, "label": label, "checkpoint": "" if path is None else path.name,
               "level": 0.0 if path is None else (int(m.group(1)) / 100 if m else np.nan)}
        rec["cal_kl"] = kl_rows(ref["cal"], lp["cal"]).mean()
        rec["val_kl"] = kl_rows(ref["va"], lp["va"]).mean()
        trk = pd.Series(kl_rows(ref["tr"], lp["tr"])).groupby(tr.subject).mean().sort_values(ascending=False)
        rec["train_kl_mean"], rec["train_kl_max_subject"] = float(trk.mean()), float(trk.iloc[0])
        rec["train_kl_worst3_subjects"] = float(trk.iloc[:3].mean())
        prv = lp["va"].argmax(1)
        rec["val_acc"], rec["val_f1"] = float((prv == va.y).mean()), macro_f1(va.y, prv)
        rec["val_acc_worst_subject"] = float(pd.Series(prv == va.y).groupby(va.subject).mean().min())
        for s in shifts:
            ps = lp[f"sh_{s}"].argmax(1)
            rec[f"shift_{s}_kl"] = kl_rows(ref[f"sh_{s}"], lp[f"sh_{s}"]).mean()
            rec[f"shift_{s}_acc"] = float((ps == va.y).mean())
            rec[f"shift_{s}_agree"] = float((ps == ref[f"sh_{s}"].argmax(1)).mean())
        srows, crows = [], []
        for g, e in ev.items():
            pe = lp[f"ev_{g}"].argmax(1)
            rec[f"test_{g}_kl"] = kl_rows(ref[f"ev_{g}"], lp[f"ev_{g}"]).mean()
            rec[f"test_{g}_agree"] = float((pe == ref[f"ev_{g}"].argmax(1)).mean())
            ok = pe == e.y
            for s in sorted(set(e.subject.tolist())):
                ms = e.subject == s
                srows.append({"fold": k, "label": label, "group": g, "subject": s, "n": int(ms.sum()),
                              "accuracy": float(ok[ms].mean()),
                              "agree_original": float((pe[ms] == ref[f"ev_{g}"][ms].argmax(1)).mean()),
                              "kl": float(kl_rows(ref[f"ev_{g}"][ms], lp[f"ev_{g}"][ms]).mean())})
            for c in range(N_CLASSES):
                mc = e.y == c
                crows.append({"fold": k, "label": label, "group": g, "cls": c, "n": int(mc.sum()),
                              "correct": int(ok[mc].sum()),
                              **{f"pred_{j}": int((pe[mc] == j).sum()) for j in range(N_CLASSES)}})
        rec["seconds"] = time.perf_counter() - t0
        for f, rows in ((csv_s, srows), (csv_c, crows), (csv_m, [rec])):
            pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False, lineterminator="\n")
        print(f"fold {k} {label}: val acc {rec['val_acc']:.3f} cal_kl {rec['cal_kl']:.4f} "
              f"older-like acc {rec['shift_olderlike_acc']:.3f} [{rec['seconds']:.1f}s]", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.smoke:
        global OUT
        OUT = ROOT / "results" / "tradeoff-study-smoke" / "diagnosis"
    torch.backends.cudnn.benchmark = False
    for k in a.folds:
        run_fold(k, a)


if __name__ == "__main__":
    main()
