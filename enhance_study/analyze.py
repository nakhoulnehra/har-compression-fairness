"""Summarise the enhancement study (validation): per variant mean LCI_indep / occlusion LCI / accuracy / F1, and
paired differences against P over (fold, seed) pairs and over inner-val subjects.

    python -m enhance_study.analyze
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "results" / "enhance-study" / "validation"
P = "enhance-study-validation-tinyhar"


def load(kind: str) -> pd.DataFrame:
    fs = sorted(glob.glob(str(VAL / f"{P}-fold*-{kind}.csv")))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def main() -> None:
    m = load("models")
    m = m.drop_duplicates(["fold", "run_id"], keep="last")
    cols = ["lci_indep", "occ_lci", "accuracy", "f1", "cal_kl", "tan_err"]
    summ = m.groupby(["level", "variant"])[cols].mean()
    summ["n"] = m.groupby(["level", "variant"]).size()
    rows = []
    for lev, v in m[["level", "variant"]].drop_duplicates().itertuples(index=False):
        if v == "P":
            continue
        a = m[(m.variant == v) & (m.level == lev)].set_index(["fold", "seed"])
        b = m[(m.variant == "P") & (m.level == lev)].set_index(["fold", "seed"])
        j = a.join(b.add_suffix("_P"), how="inner")
        if not len(j):
            continue
        d = j.lci_indep - j.lci_indep_P
        rows.append({"level": lev, "variant": v, "pairs": len(j), "d_lci_indep": d.mean(), "pairs_higher": int((d > 0).sum()),
                     "pairs_lower": int((d < 0).sum()),
                     "p_wilcoxon_pairs": float(wilcoxon(d).pvalue) if len(d) >= 5 and d.abs().sum() > 0 else np.nan,
                     "d_occ_lci": (j.occ_lci - j.occ_lci_P).mean(), "d_accuracy": (j.accuracy - j.accuracy_P).mean(),
                     "d_f1": (j.f1 - j.f1_P).mean(),
                     "same_alloc": int((j.alloc == j.alloc_P).sum())})
    pairs = pd.DataFrame(rows)
    s = load("per-subject-lci")
    if len(s):
        s["level"] = s.run_id.str.extract(r"-(\d+)pct-")[0].astype(float) / 100
        key = [c for c in ("fold", "seed", "subject") if c in s.columns]
        lc = "lci_indep" if "lci_indep" in s.columns else "lci"
        s = s.drop_duplicates(key + ["variant", "level"], keep="last")    # per-subject "lci" = same-seed LCI
        for i, r in pairs.iterrows():
            a = s[(s.variant == r.variant) & (s.level == r.level)].set_index(key)[lc]
            b = s[(s.variant == "P") & (s.level == r.level)].set_index(key)[lc]
            j = pd.concat([a, b], axis=1, keys=["v", "P"]).dropna()
            d = j.v - j.P
            pairs.loc[i, "subject_pairs"] = len(d)
            pairs.loc[i, "subject_pairs_higher"] = int((d > 0).sum())
            pairs.loc[i, "p_wilcoxon_subjects"] = float(wilcoxon(d).pvalue) if d.abs().sum() > 0 else np.nan
    per_fold = m.pivot_table(index=["level", "fold", "seed"], columns="variant", values="lci_indep")
    out = ROOT / "results" / "enhance-study"
    summ.to_csv(out / "enhance-validation-summary-per-variant.csv", lineterminator="\n")
    pairs.to_csv(out / "enhance-validation-paired-vs-pipeline.csv", index=False, lineterminator="\n")
    per_fold.to_csv(out / "enhance-validation-lci-per-fold-seed.csv", lineterminator="\n")
    pd.set_option("display.width", 200)
    print(summ.round(4).to_string())
    print(pairs.round(4).to_string())
    print(per_fold.round(3).to_string())
    print(m.pivot_table(index=["level", "fold", "seed"], columns="variant", values="alloc", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
