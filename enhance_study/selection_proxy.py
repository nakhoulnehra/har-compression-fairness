"""Re-analysis of v5's 105 allocation models (80 %, 5 folds x calibration seeds 0-2 x 7 group budgets, all already
SHAP-scored): does a label-free explanation-path criterion choose the layer budget better than output KL?

Criteria per model (training windows only, no labels, no inner-val windows):
  cal_kl     v5's criterion: KL(original || model) on the ~980 calibration windows (from v5's csv)
  tan_err    relative error of the logit directional derivatives along the explanation-path tangents
             (run_enhance.tangent_points / tangent_fidelity, all ~980 points)
  tan_kl     KL on the explanation-path points z themselves
Selection per (fold, seed) = the lowest criterion among the 7; reported: mean lci_indep of the chosen models.

    $env:PYTHONPATH = "bit-reduction-test"
    python -m enhance_study.selection_proxy --threads 1
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "bit-reduction-test"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bitred.context as BC  # noqa: E402
import gap_study_v3.confirm as C3  # noqa: E402
from enhance_study.run_enhance import tangent_fidelity, tangent_points  # noqa: E402
from tradeoff_study.run_oneshot import kl, logp  # noqa: E402

V5CK = C3.CHECKPOINT_DIR / "gap-study-v5"
OUT = ROOT / "results" / "enhance-study" / "selection"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    fs = glob.glob(str(ROOT / "results/gap-study-v5/validation/*-alloc-models.csv")) + \
        glob.glob(str(ROOT / "results/gap-study-v5/validation/*-allocs-models.csv"))
    v5 = pd.concat([pd.read_csv(f) for f in fs])
    v5 = v5[v5.level == 0.8][["fold", "seed", "method", "lci_indep", "accuracy", "cal_kl", "occ_lci"]]
    BC.DESIGN["explain_per_subject"] = C3.EXPLAIN_PER_SUBJECT
    rows = []
    for k in a.folds:
        ctx = BC.FoldContext(k, "cpu", False, None)
        for s in (0, 1, 2):
            Xr = C3.calibration(ctx, s, C3.CAL["per_cell"], False)
            tang = tangent_points(ctx, Xr, s)
            z = tang[0].float()
            ref_z = logp(ctx.net0, z, "cpu")
            for al in range(7):
                p = V5CK / f"fold{k}-Ansel-alloc_a{al}-80pct-seed{s}.pt"
                net = C3.load_ckpt(ctx, p)
                rows.append({"fold": k, "seed": s, "method": f"alloc_a{al}",
                             "tan_err": tangent_fidelity(net, ctx.net0, tang, n=len(z)),
                             "tan_kl": kl(ref_z, logp(net, z, "cpu"))})
            print(f"fold {k} seed {s} done", flush=True)
    d = pd.DataFrame(rows).merge(v5, on=["fold", "seed", "method"])
    d.to_csv(OUT / "enhance-selection-proxy-v5-allocation-models.csv", index=False, lineterminator="\n")
    summ = []
    for crit in ("cal_kl", "tan_err", "tan_kl", "oracle_lci"):
        ch = []
        for (k, s), g in d.groupby(["fold", "seed"]):
            ch.append(g.loc[g.lci_indep.idxmax()] if crit == "oracle_lci" else g.sort_values(crit).iloc[0])
        ch = pd.DataFrame(ch)
        sp = np.nan if crit == "oracle_lci" else float(np.mean(
            [g[[crit, "lci_indep"]].corr("spearman").iloc[0, 1] for _, g in d.groupby("fold")]))
        summ.append({"criterion": crit, "mean_lci_indep_chosen": ch.lci_indep.mean(),
                     "mean_accuracy_chosen": ch.accuracy.mean(), "mean_within_fold_spearman_with_lci": sp,
                     "chosen": " ".join(ch.method.str.replace("alloc_", ""))})
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "enhance-selection-proxy-summary.csv", index=False, lineterminator="\n")
    print(summ.to_string())


if __name__ == "__main__":
    main()
