"""Trade-off study, step 1 analysis: tables from tradeoff_study.diagnose (no models are run).

    python -m tradeoff_study.analyze_diagnosis

Writes to results/tradeoff-study/diagnosis/:
  tradeoff-diagnosis-tinyhar-summary-per-model.csv      per model (fold mean): validation LCI (gap-study CSVs),
        validation signals, test accuracy per group (subject level; HAR70+ subjects averaged over folds) and its
        change vs the original, older per-class recall
  tradeoff-diagnosis-tinyhar-signal-correlations.csv    Spearman of each validation signal with the older-adult
        test accuracy change (fold-level rows, 80 % one-shot models; and all 80 % models)
  tradeoff-diagnosis-tinyhar-older-per-class-recall.csv per model and class, older / general recall (pooled) and
        the share of older windows moved to each predicted class
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
D = ROOT / "results" / "tradeoff-study" / "diagnosis"
P = "tradeoff-diagnosis-tinyhar"

EXTRA_RUN_ID = {"FMKD_v4_fmkd_from_l1_fullrecon-80pct-e40": "fmkd_from_l1_fullrecon-80pct-seed0-lr0.0003-e40",
                "MIXCAL_l1_fullrecon_mixcal-80pct-seed0": "l1_fullrecon_mixcal-80pct-seed0",
                "L1FR_l1_fullrecon-80pct-seed0": "l1_fullrecon-80pct-seed0",
                "LAMPKD90_lamp_recon_kd-90pct-seed0-lr0.0003-e20": "lamp_recon_kd-90pct-seed0-lr0.0003"}


def class_names() -> list[str]:
    try:
        from har.data import CLASS_NAMES as C
        return list(C)
    except Exception:
        return [str(i) for i in range(7)]


def val_lci() -> pd.DataFrame:
    fs = (glob.glob(str(ROOT / "results/gap-study-v5/validation/*-models.csv"))
          + glob.glob(str(ROOT / "results/gap-study-v4/validation/*-models.csv"))
          + glob.glob(str(ROOT / "results/gap-study-v3/phase2/*-models.csv")))
    rows = []
    for f in fs:
        d = pd.read_csv(f)
        if not {"run_id", "lci_indep", "fold"} <= set(d.columns):
            continue
        rows.append(d[["fold", "run_id", "lci_indep", "f1"]].assign(src=Path(f).name))
    v = pd.concat(rows)
    return v.groupby(["fold", "run_id"]).agg(val_lci=("lci_indep", "mean"), val_f1_saved=("f1", "mean")).reset_index()


def main() -> None:
    cn = class_names()
    m = pd.concat([pd.read_csv(f) for f in sorted(D.glob(f"{P}-fold*-models.csv"))])
    s = pd.concat([pd.read_csv(f, dtype={"subject": str}) for f in sorted(D.glob(f"{P}-fold*-per-subject-test.csv"))])
    c = pd.concat([pd.read_csv(f) for f in sorted(D.glob(f"{P}-fold*-per-class-test.csv"))])
    v = val_lci()
    m["run_id"] = m.label.map(lambda l: EXTRA_RUN_ID.get(l, l))
    m = m.merge(v, on=["fold", "run_id"], how="left")
    m.loc[m.label == "original", "val_lci"] = np.nan
    # fold-level older / general accuracy (subject mean within the fold) and change vs the fold's original
    fa = s.groupby(["fold", "label", "group"]).accuracy.mean().unstack("group").add_prefix("test_acc_").reset_index()
    m = m.merge(fa, on=["fold", "label"])
    o = m[m.label == "original"].set_index("fold")
    for col in ("test_acc_older", "test_acc_general", "val_acc", "val_f1", "val_acc_worst_subject",
                "shift_olderlike_acc", "shift_stretchscale_acc", "shift_rotation_acc"):
        m[f"d_{col}"] = m[col] - m.fold.map(o[col])
    m.to_csv(D / f"{P}-models-all-folds-joined.csv", index=False, lineterminator="\n")

    # subject-level test accuracy (HAR70+ subjects averaged over folds), as v5's test analysis
    subj = s.groupby(["label", "group", "subject"]).accuracy.mean().reset_index()
    so = subj[subj.label == "original"].set_index(["group", "subject"]).accuracy
    subj["d_acc"] = subj.accuracy - subj.set_index(["group", "subject"]).index.map(so).values
    rows = []
    num = [x for x in m.columns if x not in ("fold", "label", "checkpoint", "run_id") and m[x].dtype != object]
    for lab, g in m.groupby("label"):
        rec = {"label": lab, "n_folds": len(g), **g[num].mean().to_dict()}
        for grp in ("older", "general"):
            sg = subj[(subj.label == lab) & (subj.group == grp)]
            rec[f"subj_acc_{grp}"] = sg.accuracy.mean()
            rec[f"subj_d_acc_{grp}_pt"] = 100 * sg.d_acc.mean()
            nz = sg.d_acc[sg.d_acc != 0]
            rec[f"subj_d_acc_{grp}_wilcoxon_p"] = float(stats.wilcoxon(nz).pvalue) if len(nz) > 5 else np.nan
            rec[f"subj_d_acc_{grp}_n_worse"] = int((sg.d_acc < 0).sum())
        rows.append(rec)
    t = pd.DataFrame(rows)
    first = ["label", "level", "n_folds", "val_lci", "val_acc", "d_val_acc", "cal_kl", "subj_acc_older",
             "subj_d_acc_older_pt", "subj_d_acc_older_n_worse", "subj_d_acc_older_wilcoxon_p", "subj_acc_general",
             "subj_d_acc_general_pt"]
    t = t[first + [x for x in t.columns if x not in first]].sort_values(["level", "label"])
    t.round(5).to_csv(D / f"{P}-summary-per-model.csv", index=False, lineterminator="\n")

    # correlations of validation signals with the older accuracy change (fold-level)
    sig = ["val_lci", "cal_kl", "val_kl", "train_kl_mean", "train_kl_max_subject", "train_kl_worst3_subjects",
           "d_val_acc", "d_val_f1", "d_val_acc_worst_subject", "shift_olderlike_kl", "shift_stretchscale_kl",
           "shift_rotation_kl", "d_shift_olderlike_acc", "d_shift_stretchscale_acc", "d_shift_rotation_acc",
           "shift_olderlike_agree", "test_older_kl", "test_older_agree", "test_general_kl"]
    sets = {"80pct_oneshot": m[(m.level == 0.8) & ~m.label.str.contains("fmkd|capfit|FMKD|unitonly")],
            "80pct_oneshot_alloc_only": m[(m.level == 0.8) & m.label.str.startswith("alloc_")],
            "80pct_all_incl_finetuned": m[(m.level == 0.8) & ~m.label.str.contains("unitonly")],
            "90pct_all": m[m.level == 0.9]}
    cr = []
    for nm, d in sets.items():
        for x in sig:
            for y in ("d_test_acc_older", "d_test_acc_general", "val_lci"):
                dd = d[[x, y]].dropna()
                if len(dd) < 6 or x == y:
                    continue
                r, p = stats.spearmanr(dd[x], dd[y])
                # within-fold (fold-demeaned) correlation, so fold-level offsets do not drive it
                dm = d[[x, y, "fold"]].dropna()
                dm = dm[[x, y]] - dm.groupby("fold")[[x, y]].transform("mean")
                rw, pw = stats.spearmanr(dm[x], dm[y])
                cr.append({"set": nm, "signal": x, "target": y, "n": len(dd), "spearman": r, "p": p,
                           "spearman_within_fold": rw, "p_within_fold": pw})
    pd.DataFrame(cr).round(4).to_csv(D / f"{P}-signal-correlations.csv", index=False, lineterminator="\n")

    # per-class recall per group, pooled over folds
    pc = c.groupby(["label", "group", "cls"]).sum(numeric_only=True).reset_index()
    pc["recall"] = pc.correct / pc.n.clip(lower=1)
    for j in range(7):
        pc[f"share_pred_{j}"] = pc[f"pred_{j}"] / pc.n.clip(lower=1)
    pc["class_name"] = pc.cls.map(lambda i: cn[i] if i < len(cn) else str(i))
    po = pc[pc.label == "original"].set_index(["group", "cls"]).recall
    pc["d_recall"] = pc.recall - pc.set_index(["group", "cls"]).index.map(po).values
    pc.drop(columns=[f"pred_{j}" for j in range(7)] + ["fold"], errors="ignore").round(4).to_csv(
        D / f"{P}-older-per-class-recall.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    print(t[first].round(3).to_string())


if __name__ == "__main__":
    main()
