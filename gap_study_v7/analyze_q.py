"""Gap study v7, candidate Q: screen / decision per setting (rules in RUNS.md, 18:10).

    python -m gap_study_v7.analyze_q
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results" / "gap-study-v7" / "activation-quant"


def main() -> None:
    df = pd.concat([pd.read_csv(f) for f in sorted(DIR.glob("*-models.csv"))], ignore_index=True)
    ref = df[df.stage == "ref"].drop_duplicates("fold").set_index("fold")
    m = df[df.stage != "ref"].copy()
    if m.empty or "wbits" not in m:
        print("no quantized model finished yet")
        return
    m["acc_drop_pt"] = (m.fold.map(ref.accuracy) - m.accuracy) * 100
    m["setting"] = "W" + m.wbits.astype(int).astype(str) + "A" + m.abits.astype(int).astype(str)
    rows = []
    for (setting, fold), g in m.groupby(["setting", "fold"]):
        one = g[g.stage == "aq"]
        qat = g[g.stage == "aqat"]
        if one.empty:
            continue
        y = one.sort_values("lci_indep", ascending=False).iloc[0]
        r = {"setting": setting, "fold": fold, "ceiling": ref.loc[fold, "lci_indep"],
             "original_acc": ref.loc[fold, "accuracy"], "y_method": y.method, "y_lci": y.lci_indep,
             "y_occ": y.occ_lci, "y_acc_drop_pt": y.acc_drop_pt, "y_cal_kl": y.cal_kl}
        for _, o in one.iterrows():
            r[f"{o.method}_lci"] = o.lci_indep
        if len(qat):
            x = qat.iloc[0]
            r.update({"x_lci": x.lci_indep, "x_occ": x.occ_lci, "x_acc_drop_pt": x.acc_drop_pt,
                      "x_start": x.start_method, "x_minus_y": x.lci_indep - y.lci_indep,
                      "occ_x_minus_y": x.occ_lci - y.occ_lci})
        rows.append(r)
    out = pd.DataFrame(rows)
    if "x_minus_y" in out:
        out["screen"] = pd.cut(out.x_minus_y, [-9, 0.03, 0.05, 9], labels=["stop (<0.03)", "more folds", "candidate"],
                               right=False)
    out.to_csv(DIR / "gap-study-v7-actquant-screen-per-setting-fold.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
