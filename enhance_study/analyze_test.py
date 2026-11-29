"""Held-out test summary of the enhancement study (gap_study_v4.test_confirm per-subject files in
results/enhance-study/test/): subject level as v4 / v5 (HARTH test subjects = "general", one fold each; HAR70+
subjects = "older", averaged over the 5 folds). Paired one-sided Wilcoxon over the 40 subjects, X > P.

    python -m enhance_study.analyze_test --pairs ENH_PA80:ENH_P80 ENH_PA90:ENH_P90
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "results" / "enhance-study" / "test"
P = "enhance-test-tinyhar"   # per-subject files renamed from test_confirm's gap-study-v4-test-tinyhar-* after the runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=["ENH_PA80:ENH_P80"])
    a = ap.parse_args()
    fs = sorted(glob.glob(str(TEST / f"{P}-fold*-per-subject.csv")))
    fs += sorted(glob.glob(str(TEST / "gap-study-v4-test-tinyhar-fold*-per-subject.csv")))   # runs not yet merged
    d = pd.concat([pd.read_csv(f) for f in fs])
    d = d.drop_duplicates(["fold", "label", "group", "subject"], keep="last")
    # calibration-seed average: label X (seed 0) + X_s1 + X_s2 -> X_avg3 (per fold, group, subject; all 3 required)
    cols = ["lci_indep", "ceiling", "occ_lci", "accuracy", "agree"]
    d["base"] = d.label.str.replace(r"_s\d$", "", regex=True)
    d["n_seed"] = d.groupby(["fold", "base", "group", "subject"]).label.transform("nunique")
    avg = d[(d.base != "original") & (d.n_seed == 3)].groupby(["fold", "base", "group", "subject"])[cols].mean()
    avg = avg.reset_index().rename(columns={"base": "label"})
    avg["label"] = avg.label + "_avg3"
    d = pd.concat([d, avg], ignore_index=True)
    s = d.groupby(["label", "group", "subject"])[["lci_indep", "ceiling", "occ_lci", "accuracy", "agree"]].mean()
    s = s.reset_index()
    summ = s.groupby(["label", "group"])[["lci_indep", "ceiling", "occ_lci", "accuracy"]].mean().reset_index()
    allg = s.groupby("label")[["lci_indep", "ceiling", "occ_lci", "accuracy"]].mean().reset_index().assign(group="all")
    summ = pd.concat([summ, allg])
    fa = summ[summ.group != "all"].groupby("label").lci_indep.min().rename("fa_lci")
    summ = summ.merge(fa, on="label", how="left")
    rows = []
    for pr in a.pairs:
        x, y = pr.split(":")
        for g in ("general", "older", "all"):
            sx = s[(s.label == x) & ((s.group == g) | (g == "all"))].set_index(["group", "subject"])
            sy = s[(s.label == y) & ((s.group == g) | (g == "all"))].set_index(["group", "subject"])
            j = sx.join(sy.add_suffix("_y"), how="inner")
            if not len(j):
                continue
            dl = j.lci_indep - j.lci_indep_y
            da = j.accuracy - j.accuracy_y
            rows.append({"pair": pr, "group": g, "subjects": len(j), "lci_x": j.lci_indep.mean(),
                         "lci_y": j.lci_indep_y.mean(), "d_lci": dl.mean(), "subjects_higher": int((dl > 0).sum()),
                         "p_lci_one_sided": float(wilcoxon(dl, alternative="greater").pvalue),
                         "acc_x": j.accuracy.mean(), "acc_y": j.accuracy_y.mean(), "d_acc": da.mean(),
                         "p_acc_two_sided": float(wilcoxon(da).pvalue) if da.abs().sum() > 0 else float("nan"),
                         "d_occ_lci": (j.occ_lci - j.occ_lci_y).mean()})
    pairs = pd.DataFrame(rows)
    summ.round(4).to_csv(TEST / "enhance-test-summary-per-group-and-model.csv", index=False, lineterminator="\n")
    pairs.round(5).to_csv(TEST / "enhance-test-paired-differences.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 220)
    print(summ.round(4).to_string())
    print(pairs.round(4).to_string())


if __name__ == "__main__":
    main()
