"""OPEX held-out test (22 HARTH + 18 HAR70+ subjects), run once, on the checkpoints that opex.run_validation saved.

    python -m opex.run_heldout --folds 0 --sets A extra B --threads 4 --resume
    python -m opex.run_heldout --folds 0 --sets A --check-only          (lists missing checkpoints, no scoring)

Test populations (never used for any choice): each fold's HARTH test subjects ("general", 22 subjects over the 5
folds) and all 18 HAR70+ subjects ("older", in every fold, averaged over folds). Explain windows, background,
targets and the original's SHAP (seeds 0 and 1) are the noise floor's (har.run_noise_floor.explain_sets; their SHAP
cache is reused). Every checkpoint is fold-specific and was built on the fold's training subjects only.

Per model and subject: LCI with independent SHAP noise (model SHAP seed 1 vs original seed 0; lci_indep, the
reported LCI), same-seed LCI (model seed 0), occlusion LCI, agreement with the original's prediction, accuracy on
all of the subject's test windows, and the uncompressed ceiling (original seed 1 vs seed 0 on the same windows).

Sets:
  A      Setting A: P, Wanda, magnitude (80 / 90 %: seeds 0-2; 50 / 70 %: seed 0) and P's upper / lower bound
         (the budgets picked by inner-val LCI on validation)
  extra  OBC, SparseGPT (80 / 90 %) and the ablations, seed 0 (P-plainobc at 80 / 90 % was scored in an earlier
         run of the same code path: results/paper-final/plain-obc-ablation/test/, so only 70 % here)
  B      Setting B: P_fmkd (seeds 0-2), the bounds + fmkd, LAMP + KD, magnitude + KD, Park (80 % new, 90 % = the
         compression grid's)
One CSV per set and fold: results/paper-final/test/paper-final-test-tinyhar-<set>-fold<k>-per-subject.csv; each
model is a row label = its run id; --resume skips labels already in the CSV.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from har import runlog as R
from har.attributions import shap_cached
from har.data import load_harth_windows, load_test_windows
from har.folds import load_folds
from har.paths import MODEL_SELECTION_DIR, RESULTS_DIR, SHAP_CACHE_DIR
from har.run_baseline_gap import load_fold_model
from har.run_noise_floor import SMOKE as NF_SMOKE, explain_sets, fold_background
from har.train import predict_proba
from lci.metric import aggregate_time_segments
from opex.run_validation import CKPT, pct
from opex.scoring import append_rows, lci_mean, occlusion

OUT = RESULTS_DIR / "paper-final" / "test"
P = "paper-final-test-tinyhar"
GROUPS = ("general", "older")
NSAMPLES = 200
TEST_TAG = "gs4-test"              # SHAP cache prefix of the published held-out runs; keep it to reuse the cache
S3, S0 = (0, 1, 2), (0,)


def _ids(methods, level_seeds) -> list[str]:
    return [f"{m}-{pct(lev)}pct-seed{s}" for lev, seeds in level_seeds for s in seeds for m in methods]


SETS = {
    "A": _ids(["P", "wanda_fullrecon", "l1_fullrecon"], [(0.8, S0), (0.9, S0)])
         + _ids(["P-ub", "P-lb"], [(0.8, S0), (0.9, S0)])
         + _ids(["P", "wanda_fullrecon", "l1_fullrecon", "P-ub", "P-lb"], [(0.8, (1, 2)), (0.9, (1, 2))])
         + _ids(["P", "wanda_fullrecon", "l1_fullrecon", "P-ub", "P-lb"], [(0.7, S0), (0.5, S0)]),
    "extra": _ids(["obc_fullrecon", "sparsegpt_fullrecon", "P-noblend", "P-uniform", "P-norefit", "P-l1mask"],
                  [(0.8, S0), (0.9, S0)])
             + _ids(["P-n64", "P-n256"], [(0.8, S0)]) + _ids(["P-plainobc"], [(0.7, S0)]),
    "B": _ids(["P_fmkd"], [(0.8, S3), (0.9, S3)])
         + _ids(["P-ub_fmkd", "P-lb_fmkd", "lamp_kd", "l1_kd"], [(0.8, S0), (0.9, S0)])
         + _ids(["park_kd"], [(0.8, S0)]) + _ids(["park_kd_9a"], [(0.9, S0)]),
}


def ckpt_path(ck_dir: Path, k: int, machine: str, rid: str) -> Path:
    return ck_dir / f"fold{k}-{machine}-{rid}.pt"


def labels_for(sets: list[str], only: str | None) -> dict[str, list[str]]:
    out = {}
    for s in sets:
        ids = SETS[s]
        if only:
            ids = [i for i in ids if re.search(only, i)]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate labels in set {s}")
        out[s] = ids
    return out


def load_net(net0, path: Path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    net = copy.deepcopy(net0).cpu()
    net.load_state_dict(c["state_dict"])
    net.prune_masks = {n: m.bool() for n, m in c.get("prune_masks", {}).items()}
    return net.eval()


def run_fold(k: int, csv: Path, models: list[str], resume: bool, smoke: bool, harth, test, folds) -> None:
    """Score the original and every `label=checkpoint` of `models` on fold k's held-out subjects into `csv`."""
    csv.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(csv).label) if (csv.exists() and resume) else set()
    if csv.exists() and not resume:
        raise SystemExit(f"{csv} exists; pass --resume")
    frozen = json.loads((MODEL_SELECTION_DIR / "har-frozen-model-config.json").read_text(encoding="utf-8"))
    fold = folds[k]
    net0, _ = load_fold_model(k, frozen["architecture"])
    net0 = net0.eval()
    bg = fold_background(harth, k)
    bg_mean = bg.mean(0)
    sets = explain_sets(fold, harth, test, smoke)
    nsamples = NF_SMOKE["nsamples"] if smoke else NSAMPLES
    cache = SHAP_CACHE_DIR / ("smoke" if smoke else "")
    evalw = {"general": test["harth_test"].for_subjects(fold.test_general),
             "older": test["har70plus_test"].for_subjects(fold.test_older)}
    ref = {}
    for g in GROUPS:
        X, ids, subj = sets[g]
        Xt = torch.from_numpy(X)
        tgt = predict_proba(net0, X, "cpu").argmax(1)
        A0 = shap_cached(net0, bg, Xt, tgt, ids, 0, nsamples, cache, f"har-noise-floor-fold{k}-{g}", log=lambda x: None)
        A1 = shap_cached(net0, bg, Xt, tgt, ids, 1, nsamples, cache, f"har-noise-floor-fold{k}-{g}", log=lambda x: None)
        ref[g] = {"X": Xt, "ids": ids, "subj": np.asarray(subj), "tgt": tgt, "S0": aggregate_time_segments(A0),
                  "S1": aggregate_time_segments(A1), "O0": occlusion(net0, Xt, tgt, bg_mean)}
    specs = [("original", None)] + [tuple(m.split("=", 1)) for m in models]
    for label, pat in specs:
        if label in done:
            continue
        t0 = time.perf_counter()
        if pat is None:
            net = net0
        else:
            path = Path(pat.format(k=k))
            if not path.exists():
                raise FileNotFoundError(path)
            net = load_net(net0, path)
        rows = []
        for g in GROUPS:
            r = ref[g]
            if pat is None:
                S0, S1, O = r["S0"], r["S1"], r["O0"]
            else:
                tag = f"{TEST_TAG}-fold{k}-{g}-{label}"
                S0 = aggregate_time_segments(shap_cached(net, bg, r["X"], r["tgt"], r["ids"], 0, nsamples, cache, tag,
                                                         log=lambda x: None))
                S1 = aggregate_time_segments(shap_cached(net, bg, r["X"], r["tgt"], r["ids"], 1, nsamples, cache, tag,
                                                         log=lambda x: None))
                O = occlusion(net, r["X"], r["tgt"], bg_mean)
            pred_ex = predict_proba(net, r["X"].numpy(), "cpu").argmax(1)
            w = evalw[g]
            pred = predict_proba(net, w.X, "cpu").argmax(1)
            for s in sorted(set(r["subj"].tolist())):
                m = r["subj"] == s
                ms = w.subject == s
                rows.append({"fold": k, "label": label, "checkpoint": "" if pat is None else Path(pat.format(k=k)).name,
                             "group": g, "subject": s, "n_explain": int(m.sum()),
                             "lci_same": lci_mean(r["S0"][m], S0[m], r["subj"][m]),
                             "lci_indep": lci_mean(r["S0"][m], S1[m], r["subj"][m]),
                             "ceiling": lci_mean(r["S0"][m], r["S1"][m], r["subj"][m]),
                             "occ_lci": lci_mean(r["O0"][m], O[m], r["subj"][m]),
                             "agree": float((pred_ex[m] == r["tgt"][m]).mean()),
                             "accuracy": float((pred[ms] == w.y[ms]).mean()), "n_eval": int(ms.sum()),
                             "y": "", "pred": ""})
            # pooled F1 per group needs the windows: store compact label / prediction strings per subject
            for row in rows:
                if row["group"] == g and row["y"] == "":
                    ms = w.subject == row["subject"]
                    row["y"] = "".join(map(str, w.y[ms].tolist()))
                    row["pred"] = "".join(map(str, pred[ms].tolist()))
        append_rows(csv, rows)
        d = pd.DataFrame(rows)
        print(f"fold {k} {label}: " + "; ".join(
            f"{g} LCI indep {d[d.group == g].lci_indep.mean():.3f} ceiling {d[d.group == g].ceiling.mean():.3f} "
            f"acc {d[d.group == g].accuracy.mean():.3f}" for g in GROUPS) + f" [{time.perf_counter() - t0:.0f}s]",
              flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", choices=list(SETS), default=["A", "extra", "B"])
    ap.add_argument("--only", default=None, help="regex: test only the matching labels (smoke / re-runs)")
    ap.add_argument("--machine-name", default=R.machine_name(), help="the machine that built the checkpoints")
    ap.add_argument("--ckpt-dir", default=None, help="default data/processed/har/checkpoints/paper-final")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--allow-missing", action="store_true", help="skip missing checkpoints instead of stopping")
    a = ap.parse_args()
    ck_dir = Path(a.ckpt_dir) if a.ckpt_dir else CKPT
    todo = labels_for(a.sets, a.only)
    missing = [(k, s, rid) for k in a.folds for s, ids in todo.items() for rid in ids
               if not ckpt_path(ck_dir, k, a.machine_name, rid).exists()]
    n = sum(len(v) for v in todo.values()) * len(a.folds)
    print(f"{n} (fold, model) pairs in sets {a.sets}; {len(missing)} checkpoints missing", flush=True)
    for k, s, rid in missing:
        print(f"  missing: fold {k} set {s} {ckpt_path(ck_dir, k, a.machine_name, rid).name}")
    if a.check_only:
        return
    if missing and not a.allow_missing:
        raise SystemExit("missing checkpoints (finish the validation runs, or pass --allow-missing)")
    if a.threads:
        torch.set_num_threads(a.threads)
    harth, test = load_harth_windows(), load_test_windows()
    counts = pd.Series(harth["harth_test"].subject).value_counts().to_dict()
    folds = load_folds(harth_test_counts={s: int(c) for s, c in counts.items()})
    out = Path(a.out) if a.out else OUT
    gone = {(k, rid) for k, _, rid in missing}
    for k in a.folds:
        for s, ids in todo.items():
            t0 = time.perf_counter()
            models = [f"{rid}={ckpt_path(ck_dir, k, a.machine_name, rid)}" for rid in ids if (k, rid) not in gone]
            run_fold(k, out / f"{P}-{s}-fold{k}-per-subject.csv", models, a.resume, a.smoke, harth, test, folds)
            print(f"fold {k} set {s}: {len(models)} models done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
