"""Trade-off study, step 2: validation decision (pre-registered rule, tradeoff_study/README.md section 2).

    python -m tradeoff_study.analyze_validation

Reference rows come from existing files: AKL and OBC5X validation LCI / accuracy from v5's validation CSVs, their
shift metrics from step 1's diagnosis (same windows, same shift seed). Writes
results/tradeoff-study/validation/tradeoff-validation-tinyhar-{summary-per-variant, per-fold, all-candidates,
decision}.csv / .json.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V = ROOT / "results" / "tradeoff-study" / "validation"
DG = ROOT / "results" / "tradeoff-study" / "diagnosis"
P = "tradeoff-validation-tinyhar"
AKL_V5 = {0: "a5", 1: "a5", 2: "a3", 3: "a5", 4: "a3"}
EXISTING = ("akl_cal5x", "akl_mixcal", "aklm_damp0.1", "aklm_damp1", "aklm_refit_cal5x")
COLS = ["lci_indep", "lci", "occ_lci", "accuracy", "f1", "d_val_acc", "d_stretchscale_acc", "d_olderlike_acc",
        "d_rotation_acc", "cal_kl"]


def refs() -> pd.DataFrame:
    v5 = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "results/gap-study-v5/validation/*-models.csv"))])
    dg = pd.read_csv(DG / "tradeoff-diagnosis-tinyhar-models-all-folds-joined.csv")
    rows = []
    for k in range(5):
        for lab, rid in (("AKL", f"alloc_{AKL_V5[k]}-80pct-seed0"), ("OBC5X", "obc_fullrecon_cal5x-80pct-seed0"),
                         ("OBC", "obc_fullrecon-80pct-seed0"),
                         ("FMKD_AKL", f"fmkd_from_alloc_{AKL_V5[k]}-80pct-seed0-80pct-seed0-lr0.0003-e20")):
            a = v5[(v5.fold == k) & (v5.run_id == rid)].iloc[0]
            d = dg[(dg.fold == k) & (dg.label == rid)].iloc[0]
            rows.append({"fold": k, "variant": lab, "alloc": rid, "lci_indep": a.lci_indep, "lci": a.lci,
                         "occ_lci": a.occ_lci, "accuracy": a.accuracy, "f1": a.f1, "d_val_acc": d.d_val_acc,
                         "d_stretchscale_acc": d.d_shift_stretchscale_acc, "d_olderlike_acc": d.d_shift_olderlike_acc,
                         "d_rotation_acc": d.d_shift_rotation_acc, "cal_kl": d.cal_kl})
    return pd.DataFrame(rows)


def main() -> None:
    m = pd.concat([pd.read_csv(f) for f in sorted(V.glob(f"{P}-fold*-models.csv"))])
    m["d_val_acc"] = m["d_val_acc"] if "d_val_acc" in m else np.nan
    m["variant_row"] = np.where(m.variant == "refit", m.run_id, m.variant)
    new = m.rename(columns={"variant": "family"}).assign(variant=m.variant_row)[["fold", "variant", "alloc"] + COLS]
    allm = pd.concat([refs(), new])
    allm.round(5).to_csv(V / f"{P}-per-fold.csv", index=False, lineterminator="\n")
    s = allm.groupby("variant")[COLS].mean()
    s["n_folds"] = allm.groupby("variant").size()
    s["allocs"] = allm.groupby("variant").alloc.apply(lambda x: " ".join(map(str, x)))
    akl, obc5 = s.loc["AKL"], s.loc["OBC5X"]
    s["pass_lci"] = s.lci_indep >= akl.lci_indep - 0.01
    s["pass_shift"] = s.d_stretchscale_acc >= obc5.d_stretchscale_acc - 0.003
    s["pass_acc"] = s.accuracy >= akl.accuracy - 0.003
    s["passes"] = s.pass_lci & s.pass_shift & s.pass_acc & (s.n_folds == 5)
    s["existing"] = s.index.isin(EXISTING + ("AKL", "OBC5X", "OBC"))
    s.round(5).to_csv(V / f"{P}-summary-per-variant.csv", lineterminator="\n")
    cand = pd.concat([pd.read_csv(f) for f in sorted(V.glob(f"{P}-fold*-candidates.csv"))])
    cand.round(5).to_csv(V / f"{P}-all-candidates.csv", index=False, lineterminator="\n")
    eligible = s[s.passes & ~s.index.isin(["AKL", "OBC5X", "OBC", "FMKD_AKL"])].copy()
    sel = None
    if len(eligible):
        top = eligible.lci_indep.max()
        tied = eligible[eligible.lci_indep >= top - 0.005].copy()
        tied = tied.sort_values(["d_stretchscale_acc", "existing"], ascending=[False, False])
        ex = tied[tied.existing]
        sel = (ex.index[0] if len(ex) and ex.d_stretchscale_acc.iloc[0] >= tied.d_stretchscale_acc.iloc[0] - 1e-12
               else tied.index[0])
    dec = {"selected": sel, "selected_is_existing": bool(sel in EXISTING) if sel else None,
           "thresholds": {"lci_indep_min": akl.lci_indep - 0.01,
                          "d_stretchscale_acc_min": obc5.d_stretchscale_acc - 0.003,
                          "accuracy_min": akl.accuracy - 0.003},
           "passing": list(s.index[s.passes])}
    (V / f"{P}-decision.json").write_text(json.dumps(dec, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(s[["n_folds", "lci_indep", "occ_lci", "accuracy", "d_stretchscale_acc", "d_olderlike_acc",
             "d_rotation_acc", "cal_kl", "passes", "allocs"]].round(4).to_string())
    print(json.dumps(dec, indent=2))


if __name__ == "__main__":
    main()
