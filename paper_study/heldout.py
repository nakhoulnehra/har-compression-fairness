"""Paper runs, plan v3: the held-out test (22 HARTH + 18 HAR70+ subjects), once, on the checkpoints that
paper_study.run_paper saved. Scoring = gap_study_v4.test_confirm, unchanged (explain windows, background and the
original's SHAP are 9A's / the noise floor's; LCI with independent SHAP noise, occlusion LCI, accuracy, per subject).

    $env:PYTHONPATH = "bit-reduction-test"
    python -m paper_study.heldout --folds 0 --sets A extra B --threads 3 --resume
    python -m paper_study.heldout --folds 0 --sets A --check-only          (lists missing checkpoints, no scoring)

Sets (plan v3 section 5, "Held-out test"):
  A      Setting A: P, Wanda, magnitude (80 / 90 %: seeds 0-2; 50 / 70 %: seed 0) and P's upper / lower bound
         (the budgets picked by inner-val LCI on validation)
  extra  OBC alone, SparseGPT (80 / 90 %) and the ablations, seed 0 (P-plainobc at 80 / 90 % is the enhancement
         study's test of its P, results/enhance-study/test/, so only 70 % here)
  B      Setting B: P_fmkd (seeds 0-2), the bounds + fmkd, LAMP + KD, magnitude + KD, Park (80 % new, 90 % = 9A's)
One CSV per set and fold: results/paper-final/test/paper-final-test-tinyhar-<set>-fold<k>-per-subject.csv; each
model is a row label = its run id; --resume skips labels already in the CSV.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "bit-reduction-test"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gap_study_v4.test_confirm as TC  # noqa: E402
from har import runlog as R  # noqa: E402
from paper_study.run_paper import CKPT, pct  # noqa: E402

OUT = ROOT / "results" / "paper-final" / "test"
P = "paper-final-test-tinyhar"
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
    harth, test = TC.load_harth_windows(), TC.load_test_windows()
    counts = pd.Series(harth["harth_test"].subject).value_counts().to_dict()
    folds = TC.load_folds(harth_test_counts={s: int(c) for s, c in counts.items()})
    out = Path(a.out) if a.out else OUT
    gone = {(k, rid) for k, _, rid in missing}
    for k in a.folds:
        for s, ids in todo.items():
            t0 = time.perf_counter()
            TC.P = f"{P}-{s}"                                            # one CSV per set and fold
            models = [f"{rid}={ckpt_path(ck_dir, k, a.machine_name, rid)}" for rid in ids if (k, rid) not in gone]
            TC.run_fold(k, SimpleNamespace(out=str(out), resume=a.resume, smoke=a.smoke, models=models),
                        harth, test, folds)
            print(f"fold {k} set {s}: {len(models)} models done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
