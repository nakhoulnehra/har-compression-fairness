"""Paper runs, plan v3: final tables, paired tests, FA-LCI and figures (CPU, seconds; no SHAP).

    python -m paper_study.analyze_paper                     (reads results/paper-final/{validation,test})
    python -m paper_study.analyze_paper --root <smoke out> --out <dir>

Validation (HARTH inner val, fold x seed pairs): per (method, level) mean lci_indep / occlusion LCI / F1 / accuracy /
output KL / non-zeros / build + fine-tune seconds; P's upper / lower bound from the scored candidates (oracle on
validation); paired differences vs P on the same (fold, seed) with the share of pairs higher and a one-sided
Wilcoxon. P-plainobc at 80 / 90 % comes from the enhancement study (its P, same code path); the enhancement study's
PA is used as a reproduction check of P (same folds and seeds must give the same numbers).
Test (40 subjects: 22 HARTH general, 18 HAR70+ older; HAR70+ subjects averaged over folds as in 9A): per subject,
3-seed models are averaged over seeds; per (method, level) and group: LCI, FA-LCI = min(LCI older, LCI general),
occlusion LCI, accuracy, pooled macro-F1, and per-subject paired tests vs P (one-sided Wilcoxon, P better).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "paper-final"
ENH = ROOT / "results" / "enhance-study"
NUM = ["lci_indep", "occ_lci", "f1", "accuracy", "cal_kl", "n_nonzero", "build_seconds", "ft_seconds"]
TNUM = ["lci_indep", "lci_same", "ceiling", "occ_lci", "agree", "accuracy"]
RID = re.compile(r"^(?P<method>.+)-(?P<pct>\d+)pct-seed(?P<seed>\d)$")


def wilcox_greater(x) -> float:
    from scipy import stats
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 6 or np.allclose(x, 0):
        return float("nan")
    return float(stats.wilcoxon(x, alternative="greater").pvalue)


def parse_rid(s: pd.Series) -> pd.DataFrame:
    m = s.str.extract(RID)
    return pd.DataFrame({"method": m["method"], "level": m["pct"].astype(float) / 100, "seed": m["seed"].astype(float)})


# ------------------------------------------------------------------------------ validation

def load_validation(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    vd = root / "validation"
    m = pd.concat([pd.read_csv(f) for f in sorted(vd.glob("*-models.csv"))], ignore_index=True)
    m = m.drop_duplicates(["fold", "run_id"], keep="first")
    c = [pd.read_csv(f) for f in sorted(vd.glob("*-candidate-lci.csv"))]
    c = pd.concat(c, ignore_index=True).drop_duplicates(["fold", "cand_id"]) if c else pd.DataFrame()
    return m, c


def bounds_rows(c: pd.DataFrame) -> pd.DataFrame:
    if c.empty:
        return c
    rows = []
    for (k, rid), g in c.groupby(["fold", "run_id"]):
        g = g.assign(_i=g.alloc.str[1:].astype(int))
        for tag, asc in (("P-ub", False), ("P-lb", True)):
            b = g.sort_values(["lci_indep", "_i"], ascending=[asc, True]).iloc[0]
            rows.append({**b.to_dict(), "method": tag, "run_id": rid.replace("P-", f"{tag}-", 1), "stage": "bound"})
    return pd.DataFrame(rows)


def enhance_validation() -> pd.DataFrame:
    fs = sorted((ENH / "validation").glob("*-models.csv"))
    if not fs:
        return pd.DataFrame()
    e = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates(["fold", "run_id"])
    return e[e.variant.isin(["P", "PA"])]


def validation_tables(root: Path, out: Path) -> pd.DataFrame | None:
    if not list((root / "validation").glob("*-models.csv")):
        print("no validation results")
        return None
    m, c = load_validation(root)
    m = m[m.stage != "ref"].copy()
    b = bounds_rows(c)
    if len(b):
        m = pd.concat([m, b[[x for x in b.columns if x in m.columns or x in ("method", "run_id", "stage")]]],
                      ignore_index=True)
    e = enhance_validation()
    if len(e):                                  # plain OBC at 80 / 90 % = the enhancement study's P (not re-run)
        pe = e[(e.variant == "P") & e.level.isin([0.8, 0.9])].assign(method="P-plainobc", stage="pipe",
                                                                     source="enhance-study")
        have = set(zip(m.method, m.level, m.seed, m.fold))
        pe = pe[[(r.method, r.level, r.seed, r.fold) not in have for r in pe.itertuples()]]
        m = pd.concat([m, pe], ignore_index=True)
    m["source"] = m.get("source", pd.Series(index=m.index, dtype=object)).fillna("paper-final")
    summ = (m.groupby(["method", "level"])[[x for x in NUM if x in m.columns]].mean()
            .join(m.groupby(["method", "level"]).size().rename("n_pairs")).reset_index())
    p = m[m.method == "P"].set_index(["fold", "seed", "level"])
    rows = []
    for (meth, lev), g in m.groupby(["method", "level"]):
        if meth == "P":
            continue
        g = g.set_index(["fold", "seed", "level"])
        j = g.join(p, rsuffix="_P", how="inner")
        if not len(j):
            continue
        d = j.lci_indep_P - j.lci_indep
        rows.append({"method": meth, "level": lev, "n_pairs": len(j), "P_minus_this_lci_indep": d.mean(),
                     "pairs_P_higher": int((d > 0).sum()), "wilcoxon_p_P_greater": wilcox_greater(d),
                     "P_minus_this_occ_lci": (j.occ_lci_P - j.occ_lci).mean(),
                     "P_minus_this_accuracy_pt": 100 * (j.accuracy_P - j.accuracy).mean()})
    paired = pd.DataFrame(rows)
    summ.round(4).to_csv(out / "paper-validation-summary-per-method-and-level.csv", index=False, lineterminator="\n")
    paired.round(4).to_csv(out / "paper-validation-paired-vs-pipeline.csv", index=False, lineterminator="\n")
    m.to_csv(out / "paper-validation-all-models-per-fold-seed.csv", index=False, lineterminator="\n")
    if len(e):                                  # reproduction: P here = the enhancement study's PA
        pa = e[e.variant == "PA"].set_index(["fold", "seed", "level"])
        j = m[(m.method == "P") & (m.source == "paper-final")].set_index(["fold", "seed", "level"]).join(
            pa[["lci_indep"]], rsuffix="_enhPA", how="inner")
        if len(j):
            print(f"reproduction check (P vs enhance PA, {len(j)} pairs): max |diff lci_indep| "
                  f"{(j.lci_indep - j.lci_indep_enhPA).abs().max():.2e}")
    print(summ[["method", "level", "n_pairs", "lci_indep", "occ_lci", "accuracy", "cal_kl"]].round(3).to_string())
    return m


# ------------------------------------------------------------------------------ test

def load_test(root: Path) -> pd.DataFrame:
    fs = sorted((root / "test").glob("paper-final-test-tinyhar-*-fold*-per-subject.csv"))
    d = pd.concat([pd.read_csv(f, dtype={"subject": str, "y": str, "pred": str}) for f in fs], ignore_index=True)
    d = d.drop_duplicates(["fold", "label", "group", "subject"])
    ef = sorted((ENH / "test").glob("enhance-test-tinyhar-fold*-per-subject.csv"))
    if ef:                                      # plain OBC 80 / 90 % (3 seeds) from the enhancement study's test
        e = pd.concat([pd.read_csv(f, dtype={"subject": str, "y": str, "pred": str}) for f in ef], ignore_index=True)
        mm = e.label.str.extract(r"^ENH_P(?P<pct>\d\d)(?:_s(?P<seed>\d))?$").dropna(subset=["pct"])
        e = e.loc[mm.index].copy()
        e["label"] = "P-plainobc-" + mm["pct"] + "pct-seed" + mm["seed"].fillna("0")
        e = e[~e.label.isin(set(d.label))]
        d = pd.concat([d, e], ignore_index=True)
    # rows written before the C3._append dtype fix lost leading zeros of y / pred (parsed as integers): restore
    for c in ("y", "pred"):
        d[c] = [s.zfill(int(n)) for s, n in zip(d[c].astype(str), d.n_eval)]
        if (d[c].str.len() != d.n_eval).any():
            raise ValueError(f"{c} strings do not match n_eval")
    return d


def test_tables(root: Path, out: Path) -> pd.DataFrame | None:
    from sklearn.metrics import f1_score
    if not list((root / "test").glob("paper-final-test-tinyhar-*-per-subject.csv")):
        print("no test results")
        return None
    d = load_test(root)
    d = d.join(parse_rid(d.label.where(d.label != "original", "original-0pct-seed0")))
    subj = d.groupby(["method", "level", "seed", "group", "subject"])[TNUM].mean().reset_index()
    # 3-seed models: per subject mean over the seeds present (a level's headline); seed 0 kept as its own row too
    avg = (subj.groupby(["method", "level", "group", "subject"])[TNUM].mean()
           .join(subj.groupby(["method", "level", "group", "subject"]).seed.nunique().rename("n_seeds")).reset_index())
    rows = []
    for (meth, lev), g in avg.groupby(["method", "level"]):
        dd = d[(d.method == meth) & (d.level == lev)]
        rec = {"method": meth, "level": lev, "n_seeds": int(g.n_seeds.max())}
        for grp in ("general", "older", "all"):
            x = g if grp == "all" else g[g.group == grp]
            dg = dd if grp == "all" else dd[dd.group == grp]
            y = np.array([int(ch) for s in dg.y for ch in s])
            pr = np.array([int(ch) for s in dg.pred for ch in s])
            rec.update({f"lci_{grp}": x.lci_indep.mean(), f"occ_lci_{grp}": x.occ_lci.mean(),
                        f"accuracy_{grp}": x.accuracy.mean(), f"ceiling_{grp}": x.ceiling.mean(),
                        f"macro_f1_{grp}": float(f1_score(y, pr, average="macro")) if len(y) else np.nan,
                        f"n_subjects_{grp}": len(x)})
        rec["fa_lci"] = min(rec["lci_general"], rec["lci_older"])
        rows.append(rec)
    summ = pd.DataFrame(rows)
    pv = avg[avg.method == "P"].set_index(["level", "group", "subject"])
    prow = []
    for (meth, lev), g in avg.groupby(["method", "level"]):
        if meth in ("P", "original"):
            continue
        j = g.set_index(["level", "group", "subject"]).join(pv, rsuffix="_P", how="inner")
        for grp in ("general", "older", "all"):
            x = j if grp == "all" else j[j.index.get_level_values("group") == grp]
            if not len(x):
                continue
            dl, da = x.lci_indep_P - x.lci_indep, x.accuracy_P - x.accuracy
            prow.append({"method": meth, "level": lev, "group": grp, "n_subjects": len(x),
                         "P_minus_this_lci_indep": dl.mean(), "subjects_P_higher": int((dl > 0).sum()),
                         "wilcoxon_p_P_greater": wilcox_greater(dl),
                         "P_minus_this_accuracy_pt": 100 * da.mean(), "wilcoxon_p_acc_two_sided":
                             _w2(da)})
    paired = pd.DataFrame(prow)
    summ.round(4).to_csv(out / "paper-test-summary-per-method-level-and-group.csv", index=False, lineterminator="\n")
    paired.round(4).to_csv(out / "paper-test-paired-vs-pipeline-per-subject.csv", index=False, lineterminator="\n")
    avg.round(4).to_csv(out / "paper-test-per-subject-seed-mean.csv", index=False, lineterminator="\n")
    print(summ[["method", "level", "n_seeds", "lci_all", "lci_older", "lci_general", "fa_lci", "accuracy_all",
                "macro_f1_all", "occ_lci_all"]].round(3).to_string())
    return summ


def _w2(x) -> float:
    from scipy import stats
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(stats.wilcoxon(x).pvalue) if len(x) >= 6 and not np.allclose(x, 0) else float("nan")


def figure(val: pd.DataFrame | None, test: pd.DataFrame | None, out: Path) -> None:
    try:
        import matplotlib
    except ImportError:
        print("matplotlib not installed: figure skipped (pip install matplotlib==3.9.2)")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = ["P", "P-ub", "P-lb", "wanda_fullrecon", "l1_fullrecon"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (name, df, col) in zip(axes, (("validation (inner val)", val, "lci_indep"),
                                          ("held-out test (40 subjects)", test, "lci_all"))):
        if df is None or not len(df):
            ax.set_title(f"{name}: no results")
            continue
        g = df if col == "lci_all" else df.groupby(["method", "level"])[col].mean().reset_index()
        for meth in show:
            x = g[g.method == meth].sort_values("level")
            if len(x):
                ax.plot(100 * x.level, x[col], marker="o", label=meth, linestyle="--" if meth in ("P-ub", "P-lb")
                        else "-")
        ax.set_title(name)
        ax.set_xlabel("pruned weights (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("LCI (independent SHAP noise)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "paper-lci-vs-sparsity-setting-a.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(RES), help="folder with validation/ and test/")
    ap.add_argument("--out", default=None, help="default <root>/analysis")
    a = ap.parse_args()
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    val = validation_tables(root, out)
    test = test_tables(root, out)
    figure(val, test, out)


if __name__ == "__main__":
    main()
