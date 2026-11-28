"""Gap study v7, candidate T: decision per size group from the time-resolved LCI table (rules in RUNS.md, 18:10).

    python -m gap_study_v7.analyze_timeres
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results" / "gap-study-v7" / "time-resolved"
SRC = DIR / "gap-study-v7-time-resolved-lci-all-models-per-fold.csv"
ORACLE = re.compile(r"^(capfit|slice_capfit|jfm|jfm2|unitonly_.*|swap.*|retrain.*)$")
EXCLUDE_STAGES = {"abl", "swap", "refs2", "scarce", "rescore9a"}   # ablations, references, fold-0-only scarce check
PRIMARY = 4


def group_of(r) -> str | None:
    if r.stage in EXCLUDE_STAGES or r.version == "ref":
        return None
    if r.version == "v6":
        if r.stage in ("quant", "qat"):
            return f"{int(r.bits)}-bit weights"
        if r.stage == "stu":
            return f"width-{int(r.width)} student"
        return None
    if pd.notna(r.level) and r.level in (0.7, 0.8, 0.9):
        return f"{int(round(r.level * 100))} % sparse"
    return None


def main() -> None:
    df = pd.read_csv(SRC)
    df["group"] = df.apply(group_of, axis=1)
    df["model"] = df.version + ":" + df.run_id.str.replace(r"-seed\d+", "", regex=True)
    df["oracle"] = df.method.astype(str).str.match(ORACLE)
    # original accuracy per fold (v5 ref rows)
    acc0 = {}
    for f in (ROOT / "results" / "gap-study-v5" / "validation").glob("*models.csv"):
        m = pd.read_csv(f)
        if "stage" not in m:
            continue
        for _, r in m[m.stage.astype(str) == "ref"].iterrows():
            acc0[int(r.fold)] = float(r.accuracy)
    df["acc_drop_pt"] = (df.fold.map(acc0) - df.accuracy) * 100
    d = df[df.group.notna()]
    # seed mean per (group, model, fold, seg)
    per = (d.groupby(["group", "model", "oracle", "fold", "seg"], as_index=False)
             .agg(lci=("lci_indep", "mean"), ceiling=("ceiling", "first"), acc_drop=("acc_drop_pt", "mean"),
                  n_seeds=("lci_indep", "size")))
    summ = (per.groupby(["group", "model", "oracle", "seg"], as_index=False)
               .agg(lci=("lci", "mean"), n_folds=("fold", "nunique"), acc_drop=("acc_drop", "mean"),
                    ceiling=("ceiling", "mean")))
    summ.to_csv(DIR / "gap-study-v7-time-resolved-lci-per-model-fold-mean.csv", index=False, lineterminator="\n")
    rows = []
    for g in sorted(per.group.unique()):
        for seg in sorted(per.seg.unique(), reverse=True):
            s = summ[(summ.group == g) & (summ.seg == seg) & (summ.n_folds >= 3)]
            if s.empty:
                continue
            ym = s[~s.oracle].sort_values("lci", ascending=False).iloc[0]
            xm = s.sort_values("lci", ascending=False).iloc[0]
            py = per[(per.group == g) & (per.seg == seg) & (per.model == ym.model)].set_index("fold").lci
            px = per[(per.group == g) & (per.seg == seg) & (per.model == xm.model)].set_index("fold").lci
            common = py.index.intersection(px.index)
            diff = (px[common] - py[common]).values
            if len(diff) > 1 and diff.std(ddof=1) > 0:
                lo, hi = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
            else:
                lo = hi = float(diff.mean()) if len(diff) else np.nan
            # best non-oracle at 48 features, and its s-value
            s16 = summ[(summ.group == g) & (summ.seg == 16) & (summ.n_folds >= 3) & ~summ.oracle]
            b48 = s16.sort_values("lci", ascending=False).iloc[0].model if len(s16) else None
            b48_here = s[s.model == b48].lci.iloc[0] if b48 in set(s.model) else np.nan
            rows.append({"group": g, "seg": seg, "n_features": 768 // seg, "ceiling": float(s.ceiling.mean()),
                         "y_best_method": ym.model, "y_lci": ym.lci, "y_acc_drop_pt": ym.acc_drop,
                         "x_best_any": xm.model, "x_lci": xm.lci, "x_acc_drop_pt": xm.acc_drop,
                         "x_minus_y": float(diff.mean()) if len(diff) else 0.0, "ci_lo": lo, "ci_hi": hi,
                         "folds_positive": int((diff > 0).sum()), "n_common_folds": len(diff),
                         "best_at_48": b48, "best_at_48_lci_here": b48_here,
                         "flip_margin": ym.lci - b48_here if b48 != ym.model else 0.0,
                         "residual_u_minus_y": float(s.ceiling.mean()) - ym.lci})
    out = pd.DataFrame(rows)
    out["gap_rule1"] = ((out.x_minus_y >= 0.05) & (out.ci_lo > 0) & (out.folds_positive == out.n_common_folds)
                        & (out.n_common_folds >= 3) & (out.x_acc_drop_pt <= 2))
    out.to_csv(DIR / "gap-study-v7-time-resolved-decision-per-size-group.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    show = out[out.seg.isin([16, PRIMARY, 1])][["group", "n_features", "ceiling", "y_best_method", "y_lci",
                                                 "x_best_any", "x_lci", "x_minus_y", "ci_lo", "folds_positive",
                                                 "n_common_folds", "flip_margin", "residual_u_minus_y", "gap_rule1"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    sys.exit(main())
