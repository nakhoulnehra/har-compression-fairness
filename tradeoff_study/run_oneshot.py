"""Trade-off study, step 2 (validation, HARTH inner val only): one-shot 80 % variants at the KL-chosen allocation.

Pre-registered in tradeoff_study/README.md, section 2. Backprop-free throughout (OBC + full refit, v5's functions).

    $env:PYTHONPATH = "bit-reduction-test"
    python -m tradeoff_study.run_oneshot --folds 0 --variants akl_cal5x akl_mixcal akl_aug4 akl_aug4ns refit \
        --device cpu --threads 2 --worker w0 --resume
    python -m tradeoff_study.run_oneshot --folds 0 --smoke ...      (pipeline check, scratch output)

Per variant and fold: the 7 allocations are built with the variant's calibration set and scored without SHAP
(inner-val accuracy / F1, KL on the clean calibration windows and on the variant's own set, shift accuracy / KL); the
allocation with the lowest own-set KL is then SHAP-scored (v3 `score`: LCI, LCI_indep, occlusion). `refit` = the four
refit-only controls on AKL's v5 masks, all SHAP-scored. Output: results/tradeoff-study/validation/.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import json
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

import bitred.context as BC  # noqa: E402
import gap_study_v3.baselines as GB  # noqa: E402
import gap_study_v3.confirm as C3  # noqa: E402
import gap_study_v4.run_v4 as V4  # noqa: E402
import gap_study_v5.baselines_v5 as B5  # noqa: E402
from har.augment import (draw_older_like_r3_params, older_like, older_like_r3, rotate_sensors,  # noqa: E402
                         scale_movement, time_stretch, rotation_matrices)  # noqa: F401
from har.compression import head_unpruned  # noqa: E402

OUT = ROOT / "results" / "tradeoff-study" / "validation"
P = "tradeoff-validation-tinyhar"
CKPT = C3.CHECKPOINT_DIR / "tradeoff-study"
V5CK = C3.CHECKPOINT_DIR / "gap-study-v5"
ATTR = C3.PROCESSED_DIR / "tradeoff-study" / "attributions"
LEVEL = 0.8
ALLOCS = ("a0", "a1", "a2", "a3", "a4", "a5", "a6")
AKL_V5 = {0: "a5", 1: "a5", 2: "a3", 3: "a5", 4: "a3"}     # v5's KL choice per fold (calibration seed 0)
AUG = {"copies": 4, "stretch": (0.8, 1.0), "scale": (0.8, 1.2), "rotation_deg": (-15.0, 15.0), "seed": 11}
SHIFT_SEED = 7     # = tradeoff_study.diagnose


def augment(X: np.ndarray, copies: int, stretch: bool, seed: int) -> np.ndarray:
    """X plus `copies` label-free augmented copies (Um et al. 2017 style: time stretch (slow-down only, fixed-length
    windows), movement scale around the per-channel mean, independent random rotation of each sensor)."""
    ss = np.random.SeedSequence(seed).spawn(4 * copies)
    out = [X]
    n = len(X)
    for c in range(copies):
        g = [np.random.default_rng(s) for s in ss[4 * c: 4 * c + 4]]
        Y = X
        if stretch:
            Y = time_stretch(Y, g[0].uniform(*AUG["stretch"], size=n))
        Y = scale_movement(Y, g[1].uniform(*AUG["scale"], size=n))
        v = g[2].normal(size=(n, 2, 3))
        axes = v / np.linalg.norm(v, axis=2, keepdims=True)
        Y = rotate_sensors(Y, axes, g[3].uniform(*AUG["rotation_deg"], size=(n, 2)))
        out.append(Y.astype(np.float32))
    return np.concatenate(out)


def cal_set(ctx, variant: str, smoke: bool) -> torch.Tensor:
    if variant.endswith("cal5x"):
        return C3.calibration(ctx, 0, C3.CAL["per_cell_5x"], smoke)
    if variant.endswith("mixcal"):
        return V4.blend(ctx.X_cal, 0)
    if variant.endswith("aug4"):
        return torch.from_numpy(augment(ctx.X_cal.cpu().numpy(), AUG["copies"], True, AUG["seed"])).to(ctx.dev)
    if variant.endswith("aug4ns"):
        return torch.from_numpy(augment(ctx.X_cal.cpu().numpy(), AUG["copies"], False, AUG["seed"])).to(ctx.dev)
    raise ValueError(variant)


@torch.no_grad()
def logp(net, X, dev: str, bs: int = 2048) -> np.ndarray:
    X = X if isinstance(X, torch.Tensor) else torch.from_numpy(X)
    out = [torch.log_softmax(net.eval()(X[i:i + bs].to(dev)), 1).cpu() for i in range(0, len(X), bs)]
    return torch.cat(out).double().numpy()


def kl(p0, p1) -> float:
    return float((np.exp(p0) * (p0 - p1)).sum(1).mean())


class Probe:
    """Cheap (no SHAP) metrics of a model: inner-val accuracy / F1, KL on calibration sets, shift accuracy / KL."""

    def __init__(self, ctx):
        from sklearn.metrics import f1_score
        self.f1 = lambda y, p: float(f1_score(y, p, average="macro"))
        self.ctx = ctx
        va = ctx.va
        pr = draw_older_like_r3_params(len(va), SHIFT_SEED)
        self.X = {"val": va.X, "olderlike": older_like_r3(va.X, pr["s"], pr["a"], pr["axes"], pr["angles"]),
                  "stretchscale": older_like(va.X, pr["s"], pr["a"]),
                  "rotation": rotate_sensors(va.X, pr["axes"], pr["angles"])}
        self.y = va.y
        self.ref = {k: logp(ctx.net0, X, ctx.dev) for k, X in self.X.items()}
        self.ref_cal = logp(ctx.net0, ctx.X_cal, ctx.dev)
        self.acc0 = {k: float((v.argmax(1) == self.y).mean()) for k, v in self.ref.items()}

    def __call__(self, net, Xown: torch.Tensor | None, ref_own: np.ndarray | None) -> dict:
        o = {}
        for k, X in self.X.items():
            lp = logp(net, X, self.ctx.dev)
            pr = lp.argmax(1)
            o[f"{k}_acc"] = float((pr == self.y).mean())
            o[f"d_{k}_acc"] = o[f"{k}_acc"] - self.acc0[k]
            o[f"{k}_kl"] = kl(self.ref[k], lp)
            if k == "val":
                o["val_f1"] = self.f1(self.y, pr)
        o["cal_kl"] = kl(self.ref_cal, logp(net, self.ctx.X_cal, self.ctx.dev))
        o["own_kl"] = kl(ref_own, logp(net, Xown, self.ctx.dev)) if Xown is not None else o["cal_kl"]
        return o


def save_ckpt(net, path: Path, rid: str, k: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"run_id": rid, "fold": k, "state_dict": {n: t.cpu() for n, t in net.state_dict().items()},
                "prune_masks": {n: m.cpu() for n, m in net.prune_masks.items()}}, path)


def load_v5(ctx, name: str):
    c = torch.load(V5CK / f"fold{ctx.k}-Ansel-{name}.pt", map_location="cpu", weights_only=False)
    net = copy.deepcopy(ctx.net0).cpu()
    net.load_state_dict(c["state_dict"])
    net.prune_masks = {n: m.bool() for n, m in c["prune_masks"].items()}
    return net.to(ctx.dev).eval()


def check(net, rid: str, keep: dict | None = None) -> None:
    if not head_unpruned(net):
        raise RuntimeError(f"{rid}: head pruned")
    params = dict(net.named_parameters())
    for t, m in net.prune_masks.items():
        if keep is not None and int(m.sum()) != keep[t]:
            raise RuntimeError(f"{rid} {t}: kept {int(m.sum())}, expected {keep[t]}")
        if torch.any(params[t].detach()[~m.to(params[t].device)] != 0):
            raise RuntimeError(f"{rid}: pruned weight non-zero in {t}")


def run_fold(k: int, a) -> None:
    out = Path(a.out) if a.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{P}-fold{k}-{a.machine_name}-{a.worker}"
    cand_csv, models_csv, subj_csv = (Path(f"{stem}-candidates.csv"), Path(f"{stem}-models.csv"),
                                      Path(f"{stem}-per-subject-lci.csv"))
    done_c = set(pd.read_csv(cand_csv).run_id) if (a.resume and cand_csv.exists()) else set()
    done_m = set(pd.read_csv(models_csv).run_id) if (a.resume and models_csv.exists()) else set()
    if not a.resume and (cand_csv.exists() or models_csv.exists()):
        raise SystemExit(f"{stem}-* exists; pass --resume")
    BC.DESIGN["explain_per_subject"] = C3.EXPLAIN_PER_SUBJECT
    if a.smoke:
        BC.SMOKE["explain_per_subject"] = 3
    t0 = time.perf_counter()
    ctx = BC.FoldContext(k, a.device, a.smoke, None)
    refs = C3.Refs(ctx, ctx.nsamples)
    probe = Probe(ctx)
    ck_dir = (Path(a.out) / "ckpt") if a.out else CKPT
    attr_dir = (Path(a.out) / "attributions") if a.out else ATTR
    cfgp = Path(f"{stem}-config.json")
    if not cfgp.exists():
        cfgp.write_text(json.dumps({"command": " ".join(sys.argv), "fold": k, "device": a.device,
                                    "machine": a.machine_name, "torch": torch.__version__, "level": LEVEL,
                                    "aug": AUG, "shift_seed": SHIFT_SEED, "akl_v5": AKL_V5, "allocs": B5.ALLOCS,
                                    "damp": GB.DAMP, "obc_damp": B5.OBC_DAMP, "calibration": C3.CAL,
                                    "window_hashes": ctx.hashes, "ceiling50": refs.ceiling50,
                                    "variants": a.variants}, indent=2, default=str), encoding="utf-8")
    base = {"fold": k, "machine_name": a.machine_name, "ceiling50": refs.ceiling50}

    def score_and_log(net, rid: str, variant: str, alloc: str, extra: dict, t_build: float):
        ts = time.perf_counter()
        o, rows = C3.score(ctx, refs, net, f"ts-{rid}", True, ctx.nsamples, attr_dir / f"fold{k}-{rid}.npz")
        o.update(extra)
        C3._append(models_csv, [{**base, "run_id": rid, "variant": variant, "alloc": alloc, **o,
                                 "build_seconds": t_build, "score_seconds": time.perf_counter() - ts}])
        if rows:
            C3._append(subj_csv, [{**base, "run_id": rid, "variant": variant, **x} for x in rows])
        print(f"fold {k} {rid}: acc {o['accuracy']:.3f} LCI indep {o['lci_indep']:.3f} occ {o['occ_lci']:.3f} "
              f"d_stretchscale {100 * extra['d_stretchscale_acc']:+.2f} pt [{time.perf_counter() - t0:.0f}s]",
              flush=True)

    for variant in a.variants:
        if variant == "refit":
            akl = load_v5(ctx, f"alloc_{AKL_V5[k]}-80pct-seed0")
            for rid, Xc, damp in (("aklm_damp0.1", ctx.X_cal, 0.1), ("aklm_damp1", ctx.X_cal, 1.0),
                                  ("aklm_refit_cal5x", cal_set(ctx, "cal5x", a.smoke), GB.DAMP),
                                  ("aklm_refit_aug4", cal_set(ctx, "aug4", a.smoke), GB.DAMP)):
                if rid in done_m:
                    continue
                ts = time.perf_counter()
                net = copy.deepcopy(akl)
                GB.full_reconstruct(net, ctx.net0, Xc, damp=damp)
                check(net, rid)
                tb = time.perf_counter() - ts
                save_ckpt(net, ck_dir / f"fold{k}-{a.machine_name}-{rid}.pt", rid, k)
                extra = probe(net, Xc, logp(ctx.net0, Xc, ctx.dev))
                score_and_log(net, rid, "refit", AKL_V5[k], extra, tb)
            continue
        Xc = cal_set(ctx, variant, a.smoke)
        ref_own = logp(ctx.net0, Xc, ctx.dev)
        for al in ALLOCS:
            rid = f"{variant}-{al}"
            if rid in done_c:
                continue
            ts = time.perf_counter()
            keep = B5.alloc_keep_counts(ctx.net0, LEVEL, al)
            net = B5.obc_prune(ctx.net0, LEVEL, Xc, keep_counts=keep)
            GB.full_reconstruct(net, ctx.net0, Xc, damp=GB.DAMP)
            check(net, rid, keep)
            tb = time.perf_counter() - ts
            save_ckpt(net, ck_dir / f"fold{k}-{a.machine_name}-{rid}.pt", rid, k)
            C3._append(cand_csv, [{**base, "run_id": rid, "variant": variant, "alloc": al, "n_cal": len(Xc),
                                   **probe(net, Xc, ref_own), "build_seconds": tb}])
            print(f"fold {k} {rid} built [{tb:.0f}s]", flush=True)
        cands = pd.read_csv(cand_csv)
        cands = cands[cands.variant == variant]
        if set(cands.alloc) != set(ALLOCS):
            raise RuntimeError(f"fold {k} {variant}: allocations missing")
        best = cands.sort_values("own_kl").iloc[0]
        rid = f"{variant}-kl-{best.alloc}"
        if rid in done_m:
            continue
        c = torch.load(ck_dir / f"fold{k}-{a.machine_name}-{variant}-{best.alloc}.pt", map_location="cpu",
                       weights_only=False)
        net = copy.deepcopy(ctx.net0).cpu()
        net.load_state_dict(c["state_dict"])
        net.prune_masks = {n: m.bool() for n, m in c["prune_masks"].items()}
        net = net.to(ctx.dev).eval()
        extra = {x: best[x] for x in best.index if x not in ("fold", "machine_name", "ceiling50", "run_id",
                                                               "variant", "alloc", "build_seconds")}
        score_and_log(net, rid, variant, best.alloc, extra, float(best.build_seconds))
    print(f"fold {k} done in {time.perf_counter() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--variants", nargs="+", default=["akl_cal5x", "akl_mixcal", "akl_aug4", "akl_aug4ns", "refit"])
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--machine-name", default="Ansel")
    ap.add_argument("--worker", default="all")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    for k in a.folds:
        run_fold(k, a)


if __name__ == "__main__":
    main()
