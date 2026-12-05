"""Paper figures from the finished OPEX runs (no new runs, no model loading).

Reads only:
  results/paper-final/analysis/*.csv         (every result figure)
  results/har-setup/*.csv                    (dataset figure: windows and subjects)
  data/processed/har/har-recording-stats.csv (dataset summary: recorded hours, raw sampling period; written by
                                              python -m har.build_windows)
Writes results/paper-final/figures/fig*.png (dpi 200) and dataset-summary.csv.

Main metric: held-out test LCI_indep. FA-LCI = the worse of the two groups' mean LCI (general adults, HARTH test
subjects; older adults, HAR70+), as in `opex.analyze`. Setting A = one-shot compression, no gradient training;
Setting B = compression + KD fine-tuning.

    python -m opex.make_figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "results" / "paper-final" / "analysis"
SETUP = ROOT / "results" / "har-setup"
REC = ROOT / "data" / "processed" / "har" / "har-recording-stats.csv"
OUT = ROOT / "results" / "paper-final" / "figures"
DPI = 200

# ----------------------------------------------------------------------------------------------- style
OURS = "#1757ac"        # P (ours)
OURS_2 = "#519ced"      # P + KD (ours, Setting B)
OURS_LIGHT = "#b6d5f8"  # bounds band / general-group tint of ours
BEST = "#e2621f"        # strongest competing baseline
BEST_LIGHT = "#f7c3a5"
STD = "#6f6f6f"         # standard baseline (magnitude pruning)
GRAY_1, GRAY_2, GRAY_3 = "#4d4d4d", "#8c8c8c", "#b8b8b8"
GRAY_LIGHT = "#d9d9d9"
CEIL = "#191919"        # uncompressed model
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
GEN, OLD = "#9fb3c8", "#34495e"  # dataset figure: general (HARTH) / older (HAR70+)

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "legend.fontsize": 11, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK, "xtick.color": INK_2,
    "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.facecolor": "white", "figure.facecolor": "white",
})

LABEL = {
    "original": "Uncompressed model (ceiling)",
    "P": "P (ours)", "P_fmkd": "P + KD (ours)",
    "P-ub": "P, best budget (oracle upper bound)", "P-lb": "P, worst budget (lower bound)",
    "P-ub_fmkd": "P + KD, best budget (upper bound)", "P-lb_fmkd": "P + KD, worst budget (lower bound)",
    "l1_fullrecon": "Magnitude + refit", "wanda_fullrecon": "Wanda + refit", "obc_fullrecon": "OBC + refit",
    "sparsegpt_fullrecon": "SparseGPT + refit",
    "lamp_kd": "LAMP + KD", "l1_kd": "Magnitude + KD", "park_kd": "Park + KD", "park_kd_9a": "Park + KD",
    "P-l1mask": "magnitude masks", "P-uniform": "equal layer cuts", "P-norefit": "no ridge refit",
    "P-noblend": "no blended calibration", "P-plainobc": "plain OBC (no asym. interleaving)",
}
SHORT = {"l1_fullrecon": "Magnitude", "wanda_fullrecon": "Wanda", "obc_fullrecon": "OBC",
         "sparsegpt_fullrecon": "SparseGPT", "lamp_kd": "LAMP+KD", "l1_kd": "Magnitude+KD", "park_kd": "Park+KD",
         "park_kd_9a": "Park+KD"}
BASE_A = ["l1_fullrecon", "wanda_fullrecon", "obc_fullrecon", "sparsegpt_fullrecon"]
BASE_B = ["lamp_kd", "l1_kd", "park_kd", "park_kd_9a"]
ACTS = ["walking", "shuffling", "stairs_up", "stairs_down", "standing", "sitting", "lying"]
ACT_LABEL = {a: a.replace("_", " ") for a in ACTS}


def pct(lv) -> str:
    return f"{int(round(lv * 100))} %"


def titles(fig, title: str, subtitle: str, top: float = 0.985) -> None:
    """Takeaway as the title, what is plotted as the subtitle (left aligned, slide friendly)."""
    if len(subtitle) > fig.get_figwidth() * 13.3:
        print(f"  warning: subtitle may be cut ({len(subtitle)} chars): {subtitle[:40]}...")
    fig.text(0.012, top, title, ha="left", va="top", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.012, top - 0.068 * (4.8 / fig.get_figheight()), subtitle, ha="left", va="top", fontsize=11.5,
             color=INK_2)


def save(fig, name: str, top: float = 0.83, bottom: float | None = None) -> None:
    fig.tight_layout(rect=[0, bottom or 0, 1, top])
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)
    print("wrote", OUT / name)


def stars(p: float) -> str:
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."


# ----------------------------------------------------------------------------------------------- data
def load():
    t = pd.read_csv(ANA / "paper-test-summary-per-method-level-and-group.csv")
    pair = pd.read_csv(ANA / "paper-test-paired-vs-pipeline-per-subject.csv")
    act = pd.read_csv(ANA / "paper-test-per-activity-lci-and-accuracy.csv")
    val = pd.read_csv(ANA / "paper-validation-all-models-per-fold-seed.csv")
    kl = pd.read_csv(ANA / "paper-validation-lci-vs-output-kl.csv")
    return t, pair, act, val, kl


def get(t, method, level, col="fa_lci"):
    r = t[(t.method == method) & np.isclose(t.level, level)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def best_of(t, methods, level, col="fa_lci"):
    vals = {m: get(t, m, level, col) for m in methods}
    vals = {m: v for m, v in vals.items() if not np.isnan(v)}
    m = max(vals, key=vals.get)
    return m, vals[m]


# ----------------------------------------------------------------------------------------------- fig 1 dataset
def fig_dataset() -> None:
    g = pd.read_csv(SETUP / "har-window-counts-per-group-and-class.csv")
    harth = g[(g.split == "harth_test") & (g.group == "general")].iloc[0]
    h70 = g[(g.split == "har70plus_test") & (g.group == "older")].iloc[0]
    aid = g[g.group == "older_inferred_walking_aid"].iloc[0]
    noaid = g[g.group == "older_inferred_no_walking_aid"].iloc[0]
    tr = g[g.split == "harth_train"].iloc[0]

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.65, 1]})
    y = np.arange(len(ACTS))[::-1]
    h = 0.38
    for row, off, col, name in [(harth, h / 2, GEN, f"HARTH, general adults ({int(harth.n_windows):,} windows)"),
                                (h70, -h / 2, OLD, f"HAR70+, older adults ({int(h70.n_windows):,} windows)")]:
        n = np.array([row[f"n_{c}"] for c in ACTS], float)
        share = 100 * n / row.n_windows
        a.barh(y + off, share, height=h, color=col, label=name, edgecolor="white", linewidth=1)
        for yi, s, c in zip(y + off, share, n):
            a.text(s + 0.6, yi, f"{s:.1f} %  ({int(c):,})", va="center", fontsize=9.5, color=INK_2)
    a.set_yticks(y, [ACT_LABEL[c] for c in ACTS])
    a.set_xlabel("Share of test windows (%)  [window count]")
    a.set_xlim(0, 66)
    a.grid(axis="x", color=GRID)
    a.grid(axis="y", visible=False)
    a.legend(loc="lower right")
    a.set_title("Windows per activity (non-overlapping, 2.56 s)", loc="left", color=INK)

    labels = ["HARTH\n(general adults)", "HAR70+\n(older adults)"]
    b.bar(0, harth.n_subjects, width=0.55, color=GEN)
    b.bar(1, noaid.n_subjects, width=0.55, color=OLD, label=f"no walking aid ({int(noaid.n_subjects)})")
    b.bar(1, aid.n_subjects, bottom=noaid.n_subjects, width=0.55, color="#7d8fa3", hatch="//", edgecolor="white",
          label=f"walking aid, inferred ({int(aid.n_subjects)})")
    b.text(0, harth.n_subjects + 0.5, f"{int(harth.n_subjects)} subjects", ha="center", fontsize=11, color=INK)
    b.text(1, h70.n_subjects + 0.5, f"{int(h70.n_subjects)} subjects", ha="center", fontsize=11, color=INK)
    b.text(0, harth.n_subjects / 2, "train / val / test\n(5 subject-wise folds)", ha="center", va="center",
           fontsize=10, color=INK)
    b.text(1, noaid.n_subjects / 2, "test only\n(every fold)", ha="center", va="center", fontsize=10, color="white")
    b.set_xticks([0, 1], labels)
    b.set_ylabel("Subjects")
    b.set_ylim(0, 26.5)
    b.set_xlim(-0.6, 1.6)
    b.legend(loc="upper right", fontsize=10)
    b.set_title("Subjects per group", loc="left", color=INK)
    titles(fig, "Older adults move differently: more walking, far fewer stairs, and no older subject is seen in training",
           f"HARTH: {int(tr.n_windows):,} training windows (50 % overlap) and {int(harth.n_windows):,} test windows; "
           f"HAR70+: {int(h70.n_windows):,} test windows. Back + thigh accelerometers, 6 axes, 50 Hz, 7 shared "
           "activities.", top=0.975)
    save(fig, "fig01-dataset-windows-per-activity-and-subjects-per-group.png", top=0.86)


def dataset_summary() -> None:
    g = pd.read_csv(SETUP / "har-window-counts-per-group-and-class.csv")
    rec = pd.read_csv(REC)
    rows = []
    for ds, test_split, grp, pop, role in [
            ("HARTH", "harth_test", "general", "general adults", "training, inner validation and test (5 subject-wise folds)"),
            ("HAR70+", "har70plus_test", "older", "older adults (70+)", "test only, every fold (never trained on)")]:
        te = g[(g.split == test_split) & (g.group == grp)].iloc[0]
        tr = g[g.split == "harth_train"].iloc[0] if ds == "HARTH" else None
        r = rec[rec.dataset == ("harth" if ds == "HARTH" else "har70plus")]
        raw_hz = sorted({int(round(1000 / p)) for p in r.raw_period_ms})
        aid = g[g.group == "older_inferred_walking_aid"].iloc[0].n_subjects if ds == "HAR70+" else 0
        rows.append({
            "dataset": ds, "population": pop, "subjects": int(te.n_subjects),
            "subjects_walking_aid_inferred": int(aid), "role_in_study": role,
            "recorded_hours_at_50hz": round(float(r.hours_50hz.sum()), 2),
            "sensors": 2, "sensor_placement": "lower back + thigh (3-axis accelerometers)", "channels": 6,
            "raw_sampling_hz": "/".join(map(str, raw_hz)), "used_sampling_hz": 50,
            "window_samples": 128, "window_seconds": 2.56,
            "training_windows_50pct_overlap": int(tr.n_windows) if tr is not None else 0,
            "test_windows_no_overlap": int(te.n_windows),
            "classes_used": len(ACTS), "class_names": " / ".join(ACTS),
            **{f"test_windows_{c}": int(te[f"n_{c}"]) for c in ACTS},
        })
    pd.DataFrame(rows).to_csv(OUT / "dataset-summary.csv", index=False, lineterminator="\n")
    print("wrote", OUT / "dataset-summary.csv")


# ----------------------------------------------------------------------------------------------- fig 2 headline
def _five_lines(ax, t, levels, ours, ub, lb, baselines, standard, ylim):
    x = np.array(levels) * 100
    ceil = get(t, "original", 0.0)
    ax.axhline(ceil, color=CEIL, ls="--", lw=1.6, zorder=2)
    ax.text(x[0] - (2.2 if len(x) > 2 else 0.6), ceil + 0.006, f"uncompressed ceiling {ceil:.3f}", fontsize=10,
            color=CEIL, va="bottom")
    yu = [get(t, ub, l) for l in levels]
    yl = [get(t, lb, l) for l in levels]
    ax.fill_between(x, yl, yu, color=OURS_LIGHT, alpha=0.35, lw=0, zorder=1)
    ax.plot(x, yu, color=OURS_2, ls=(0, (5, 2)), lw=1.8, marker="^", ms=7, zorder=3)
    ax.plot(x, yl, color=OURS_2, ls=":", lw=2, marker="v", ms=7, zorder=3)
    ys = [get(t, standard, l) for l in levels]
    ax.plot(x, ys, color=STD, lw=2, marker="D", ms=6.5, zorder=3)
    best = [best_of(t, baselines, l) for l in levels]
    ax.plot(x, [b[1] for b in best], color=BEST, lw=2.2, marker="s", ms=7.5, zorder=4)
    yo = [get(t, ours, l) for l in levels]
    ax.plot(x, yo, color=OURS, lw=3, marker="o", ms=9, zorder=5, markeredgecolor="white", markeredgewidth=1.2)
    for xi, v, (_, bv) in zip(x, yo, best):
        if xi >= 80:
            ax.annotate(f"{v:.3f}\n(+{v - bv:.3f})", (xi, v), xytext=(10, 4), textcoords="offset points",
                        fontsize=10, color=OURS, fontweight="bold", va="bottom")
    ax.set_xticks(x, [f"{int(v)} %" for v in x])
    ax.set_xlim(x[0] - (4 if len(x) > 2 else 3), x[-1] + (7 if len(x) > 2 else 4))
    ax.set_ylim(*ylim)
    ax.set_xlabel("Sparsity (share of weights removed)")
    return best


def _best_names(levels, best):
    """'Wanda 50 %, Magnitude 70 %, OBC 80–90 %' from the per-level best baselines."""
    out = []
    for lv, (m, _) in zip(levels, best):
        if out and out[-1][0] == SHORT[m]:
            out[-1][2] = lv
        else:
            out.append([SHORT[m], lv, lv])
    return ", ".join(f"{n} {int(round(a * 100))}" + (f"–{int(round(b * 100))}" if b != a else "") + " %"
                     for n, a, b in out)


def fig_headline(t) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.6, 1]}, sharey=True)
    ba = _five_lines(a, t, [0.5, 0.7, 0.8, 0.9], "P", "P-ub", "P-lb", BASE_A, "l1_fullrecon", (0.6, 0.95))
    a.set_title("Setting A: one-shot, no retraining", loc="left")
    a.set_ylabel("Test LCI, worse group (FA-LCI)")
    bb = _five_lines(b, t, [0.8, 0.9], "P_fmkd", "P-ub_fmkd", "P-lb_fmkd", BASE_B, "l1_kd", (0.6, 0.95))
    b.set_title("Setting B: with KD fine-tuning", loc="left")
    handles = [Line2D([], [], color=CEIL, ls="--", lw=1.6, label="Uncompressed model (ceiling)"),
               Line2D([], [], color=OURS, lw=3, marker="o", ms=8, label="Ours: P (A) / P + KD (B), KL-chosen budget"),
               Line2D([], [], color=OURS_2, ls=(0, (5, 2)), marker="^",
                      label="Ours, best of 7 budgets on validation (oracle upper bound)"),
               Line2D([], [], color=OURS_2, ls=":", lw=2, marker="v", label="Ours, worst of 7 budgets (lower bound)"),
               Line2D([], [], color=BEST, lw=2.2, marker="s",
                      label=f"Best baseline (A: {_best_names([0.5, 0.7, 0.8, 0.9], ba)}; B: "
                            f"{_best_names([0.8, 0.9], bb)})"),
               Line2D([], [], color=STD, lw=2, marker="D", label="Standard: magnitude pruning (+ refit / + KD)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    titles(fig, "P stays closest to the uncompressed model's explanations at 80–90 % sparsity, in both settings",
           "Held-out test, 40 subjects (22 HARTH + 18 HAR70+), 5 folds, seed mean. Bold labels: P's value and its "
           "gain over the best baseline. Shaded: range of P over its 7 layer budgets.")
    save(fig, "fig02-headline-lci-vs-sparsity-ceiling-ours-bounds-best-and-standard-baseline.png", top=0.85,
         bottom=0.18)


def fig_bounds(t) -> None:
    levels = [0.5, 0.7, 0.8, 0.9]
    x = np.array(levels) * 100
    fig, ax = plt.subplots(figsize=(12, 6))
    ceil = get(t, "original", 0.0)
    ub, p, lb = ([get(t, m, l) for l in levels] for m in ("P-ub", "P", "P-lb"))
    best = [best_of(t, BASE_A, l) for l in levels]
    ax.fill_between(x, lb, ub, color=OURS_LIGHT, alpha=0.45, lw=0)
    ax.axhline(ceil, color=CEIL, ls="--", lw=1.6)
    ax.plot(x, ub, color=OURS_2, ls=(0, (5, 2)), lw=2, marker="^", ms=8)
    ax.plot(x, [b[1] for b in best], color=BEST, lw=2.2, marker="s", ms=8)
    ax.plot(x, lb, color=OURS_2, ls=":", lw=2.2, marker="v", ms=8)
    ax.plot(x, p, color=OURS, lw=3, marker="o", ms=9.5, markeredgecolor="white", markeredgewidth=1.2)
    # direct labels at the right end
    ax.text(47, ceil + 0.004, f"uncompressed model (ceiling) {ceil:.3f}", fontsize=10.5, color=CEIL, va="bottom")
    ends = [(ub[-1], f"P-ub, oracle budget {ub[-1]:.3f}", OURS_2),
            (p[-1], f"P (ours) {p[-1]:.3f}", OURS), (lb[-1], f"P-lb, worst budget {lb[-1]:.3f}", OURS_2),
            (best[-1][1], f"Best baseline ({SHORT[best[-1][0]]}) {best[-1][1]:.3f}", BEST)]
    ys = _spread([e[0] for e in ends], 0.022)
    for (yv, txt, col), yt in zip(ends, ys):
        ax.annotate(txt, (x[-1], yv), xytext=(x[-1] + 2.5, yt), fontsize=10.5, color=col, va="center",
                    fontweight="bold" if col == OURS else "normal",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6) if abs(yt - yv) > 0.004 else None)
    ax.set_xticks(x, [pct(l) for l in levels])
    ax.set_xlim(46, 113)
    ax.set_ylim(0.62, 0.94)
    ax.set_xlabel("Sparsity")
    ax.set_ylabel("Test LCI, worse group (FA-LCI)")
    titles(fig, "P sits on its own oracle bound and above the best baseline from 70 % on",
           "Setting A, held-out test. P-ub / P-lb = best / worst of P's 7 layer budgets. "
           f"Best baseline: {_best_names(levels, best)}.", top=0.975)
    save(fig, "fig03-bounds-50-90-ceiling-p-ub-p-best-baseline-p-lb.png", top=0.86)


def _spread(vals, gap):
    """Shift label y positions apart (keeps order) so that end labels do not overlap."""
    order = np.argsort(vals)[::-1]
    out = np.array(vals, float)
    for i in range(1, len(order)):
        a, b = order[i - 1], order[i]
        if out[a] - out[b] < gap:
            out[b] = out[a] - gap
    return out


# ----------------------------------------------------------------------------------------------- fig 4 all A methods
def fig_all_methods(t) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ceil = get(t, "original", 0.0)
    ax.axhline(ceil, color=CEIL, ls="--", lw=1.6)
    ax.text(47, ceil + 0.005, f"uncompressed model (ceiling) {ceil:.3f}", fontsize=10.5, color=CEIL, va="bottom")
    spec = [("sparsegpt_fullrecon", GRAY_3, "v"), ("wanda_fullrecon", GRAY_2, "s"), ("l1_fullrecon", STD, "D"),
            ("obc_fullrecon", BEST, "s"), ("P", OURS, "o")]
    ends = []
    for m, col, mk in spec:
        r = t[t.method == m].sort_values("level")
        lw = 3 if m == "P" else 2
        ax.plot(r.level * 100, r.fa_lci, color=col, lw=lw, marker=mk, ms=9 if m == "P" else 7,
                markeredgecolor="white", markeredgewidth=1 if m == "P" else 0, zorder=5 if m == "P" else 3)
        ends.append((float(r.fa_lci.iloc[-1]), f"{LABEL[m]} {r.fa_lci.iloc[-1]:.3f}", col))
    ys = _spread([e[0] for e in ends], 0.024)
    for (yv, txt, col), yt in zip(ends, ys):
        ax.annotate(txt, (90, yv), xytext=(92.5, yt), fontsize=10.5, color=col, va="center",
                    fontweight="bold" if col == OURS else "normal",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6) if abs(yt - yv) > 0.004 else None)
    ax.set_xticks([50, 70, 80, 90], ["50 %", "70 %", "80 %", "90 %"])
    ax.set_xlim(46, 118)
    ax.set_ylim(0.5, 0.95)
    ax.set_xlabel("Sparsity")
    ax.set_ylabel("Test LCI, worse group (FA-LCI)")
    titles(fig, "Every one-shot baseline loses explanation fidelity fast past 70 %; P loses the least",
           "Setting A (no retraining), held-out test, 40 subjects, 5 folds. OBC and SparseGPT: 80 / 90 % only. "
           "At 50 % all methods tie.", top=0.975)
    save(fig, "fig04-lci-vs-sparsity-all-setting-a-methods.png", top=0.86)


# ----------------------------------------------------------------------------------------------- fig 5 paired stats
def fig_paired(pair) -> None:
    rows = [("wanda_fullrecon", "A"), ("l1_fullrecon", "A"), ("obc_fullrecon", "A"), ("sparsegpt_fullrecon", "A"),
            ("lamp_kd", "B"), ("l1_kd", "B"), ("park", "B")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for ax, lv in zip(axes, [0.8, 0.9]):
        ys, labels = [], []
        for i, (m, s) in enumerate(rows):
            mm = ("park_kd" if lv == 0.8 else "park_kd_9a") if m == "park" else m
            r = pair[(pair.method == mm) & np.isclose(pair.level, lv) & (pair.group == "all")].iloc[0]
            y = len(rows) - 1 - i - (0.5 if s == "B" else 0)
            ys.append(y)
            labels.append(LABEL[mm])
            col = OURS if s == "A" else OURS_2
            ax.barh(y, r.P_minus_this_lci_indep, height=0.62, color=col)
            ax.text(r.P_minus_this_lci_indep + 0.004, y,
                    f"+{r.P_minus_this_lci_indep:.3f}   {int(r.subjects_P_higher)}/{int(r.n_subjects)} subjects "
                    f"{stars(r.wilcoxon_p_P_greater)}", va="center", fontsize=10, color=INK)
        ax.set_yticks(ys, labels)
        ax.axhline(2.25, color=GRAY_LIGHT, lw=1)
        ax.set_xlim(0, 0.42)
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Mean per-subject LCI gain of P over the method")
        ax.set_title(f"{pct(lv)} sparsity", loc="left")
    for ax in axes:
        ax.text(0.415, 6.4, "Setting A baselines (one-shot)", ha="right", fontsize=10, color=INK_2, va="bottom")
        ax.text(0.415, 1.9, "Setting B baselines (fine-tuned with KD)", ha="right", fontsize=10, color=INK_2,
                va="bottom")
        ax.set_ylim(-1.0, 6.95)
    titles(fig, "P beats every baseline subject by subject, even baselines that were fine-tuned",
           "Held-out test, 40 subjects (seed mean). Bar = mean of P − method; text = subjects where P is higher; "
           "one-sided paired Wilcoxon: *** p < 0.001. P itself uses no gradient training.")
    save(fig, "fig05-paired-per-subject-lci-gain-of-p-over-each-baseline-80-90.png", top=0.85)


# ----------------------------------------------------------------------------------------------- fig 6 trade-off
TRADE = [("original", CEIL, "*", 15), ("P", OURS, "o", 11), ("P_fmkd", OURS_2, "o", 11),
         ("obc_fullrecon", BEST, "s", 9), ("lamp_kd", BEST_LIGHT, "s", 9), ("l1_kd", GRAY_2, "D", 8),
         ("l1_fullrecon", STD, "D", 8), ("wanda_fullrecon", GRAY_2, "s", 8),
         ("sparsegpt_fullrecon", GRAY_3, "v", 8), ("park", GRAY_3, "P", 9)]
OFFS = {  # label offsets (points) per level, chosen so labels do not collide
    0.8: {"original": (-8, 8), "P": (-10, 8), "P_fmkd": (8, -16), "obc_fullrecon": (-50, -4),
          "lamp_kd": (8, -2), "l1_kd": (-10, -10), "l1_fullrecon": (8, -4), "wanda_fullrecon": (8, -4),
          "sparsegpt_fullrecon": (8, -4), "park": (8, -4)},
    0.9: {"original": (-8, 8), "P": (-12, 8), "P_fmkd": (8, 4), "obc_fullrecon": (8, -4), "lamp_kd": (8, -10),
          "l1_kd": (8, -4), "l1_fullrecon": (-8, 2), "wanda_fullrecon": (8, -6), "sparsegpt_fullrecon": (8, -4),
          "park": (8, -4)},
}


def fig_tradeoff(t) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.9))
    for ax, lv in zip(axes, [0.8, 0.9]):
        for m, col, mk, ms in TRADE:
            mm = ("park_kd" if lv == 0.8 else "park_kd_9a") if m == "park" else m
            lev = 0.0 if m == "original" else lv
            xa, yv = 100 * get(t, mm, lev, "accuracy_all"), get(t, mm, lev)
            ax.plot(xa, yv, mk, color=col, ms=ms, markeredgecolor="white" if m != "original" else col,
                    markeredgewidth=1, zorder=5 if m in ("P", "P_fmkd", "original") else 3)
            name = "Uncompressed" if m == "original" else LABEL[mm]
            dx, dy = OFFS[lv][m]
            ax.annotate(name, (xa, yv), xytext=(dx, dy), textcoords="offset points", fontsize=10,
                        ha="right" if dx < 0 else "left", color=INK if m not in ("P", "P_fmkd") else OURS,
                        fontweight="bold" if m in ("P", "P_fmkd") else "normal")
        ax.set_title(f"{pct(lv)} sparsity", loc="left")
        ax.set_xlabel("Test accuracy, all 40 subjects (%)")
        ax.grid(axis="x", color=GRID)
        ax.annotate("better", xy=(0.97, 0.26), xytext=(0.84, 0.10), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color=INK_2, lw=1.2), color=INK_2, fontsize=10.5)
    axes[0].set_ylabel("Test LCI, worse group (FA-LCI)")
    axes[0].set_xlim(77.5, 85.3)
    axes[0].set_ylim(0.70, 0.93)
    axes[1].set_xlim(67, 86.5)
    axes[1].set_ylim(0.5, 0.93)
    titles(fig, "No trade-off against accuracy: P keeps accuracy while keeping the explanations",
           "Held-out test, seed mean. Blue = ours (P one-shot, P + KD fine-tuned); orange = strongest baselines "
           "(OBC + refit one-shot, LAMP + KD fine-tuned); grays = other baselines.")
    save(fig, "fig06-accuracy-vs-lci-tradeoff-80-90.png", top=0.85)


# ----------------------------------------------------------------------------------------------- fig 7 groups
GROUP_METHODS = ["P", "P_fmkd", "obc_fullrecon", "lamp_kd", "l1_fullrecon", "wanda_fullrecon"]


def _method_color(m):
    return {"P": OURS, "P_fmkd": OURS_2, "obc_fullrecon": BEST, "lamp_kd": BEST}.get(m, STD)


def _tint(hexcol, f=0.55):
    c = np.array(matplotlib.colors.to_rgb(hexcol))
    return tuple(c + (1 - c) * f)


def fig_groups(t) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    x = np.arange(len(GROUP_METHODS))
    w = 0.38
    for ax, lv in zip(axes, [0.8, 0.9]):
        for i, m in enumerate(GROUP_METHODS):
            col = _method_color(m)
            g, o = get(t, m, lv, "lci_general"), get(t, m, lv, "lci_older")
            ax.bar(i - w / 2, g, w, color=_tint(col), edgecolor="white", linewidth=1)
            ax.bar(i + w / 2, o, w, color=col, edgecolor="white", linewidth=1)
            if m in ("P", "P_fmkd"):
                ax.text(i - w / 2, g + 0.006, f"{g:.3f}", ha="center", fontsize=9, color=INK)
                ax.text(i + w / 2, o + 0.006, f"{o:.3f}", ha="center", fontsize=9, color=INK, fontweight="bold")
        ax.axhline(get(t, "original", 0.0, "lci_general"), color=CEIL, ls="--", lw=1.4)
        ax.set_xticks(x, [LABEL[m].replace(" (ours)", "\n(ours)").replace(" + refit", "\n+ refit") for m in
                          GROUP_METHODS], fontsize=10.5)
        ax.set_ylim(0.55, 0.96)
        ax.set_title(f"{pct(lv)} sparsity", loc="left")
    axes[0].set_ylabel("Test LCI per group")
    axes[1].text(5.45, 0.925, "uncompressed ceiling", ha="right", fontsize=10, color=CEIL)
    handles = [Patch(color=_tint(GRAY_1), label="general adults (HARTH, 22 subjects)"),
               Patch(color=GRAY_1, label="older adults (HAR70+, 18 subjects)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    titles(fig, "Older adults keep their explanations too: P has the highest older-adult LCI of all one-shot methods",
           "Held-out test, seed mean. Light bar = general adults, dark bar = older adults (never seen in training). "
           "Blue = ours, orange = strongest baselines, gray = standard baselines.")
    save(fig, "fig07-older-vs-general-lci-per-method-80-90.png", top=0.85, bottom=0.07)


# ----------------------------------------------------------------------------------------------- fig 8 ablations
ABL = ["P", "P-l1mask", "P-uniform", "P-norefit", "P-noblend", "P-plainobc"]


def fig_ablations(t, pair) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    for ax, lv in zip(axes, [0.8, 0.9]):
        p = get(t, "P", lv, "lci_all")
        for i, m in enumerate(ABL):
            v = get(t, m, lv, "lci_all")
            ax.bar(i, v, 0.62, color=OURS if m == "P" else GRAY_2 if m != "P-l1mask" else GRAY_1)
            if m == "P":
                ax.text(i, v + 0.006, f"{v:.3f}", ha="center", fontsize=10.5, color=OURS, fontweight="bold")
                continue
            r = pair[(pair.method == m) & np.isclose(pair.level, lv) & (pair.group == "all")].iloc[0]
            ax.text(i, v - 0.008, f"−{r.P_minus_this_lci_indep:.3f}\n{stars(r.wilcoxon_p_P_greater)}",
                    ha="center", va="top", fontsize=10.5, color="white", fontweight="bold")
        ax.axhline(p, color=OURS, lw=1, ls=(0, (2, 2)))
        ax.set_xticks(range(len(ABL)), ["full P"] + ["– " + LABEL[m].replace(" (no asym. interleaving)",
                                                                              "\n(no asym. interl.)")
                                                       .replace(" calibration", "\ncalibration")
                                                       .replace(" layer cuts", "\nlayer cuts")
                                                       .replace(" ridge refit", "\nridge refit") for m in ABL[1:]],
                      fontsize=10)
        ax.set_ylim(0.6, 0.92)
        ax.set_title(f"{pct(lv)} sparsity", loc="left")
    axes[0].set_ylabel("Test LCI, all 40 subjects")
    titles(fig, "Every part of P earns its place at 90 %; the OBC masks matter most",
           "Each gray bar removes one part of P. Labels: LCI drop vs full P, one-sided paired Wilcoxon over 40 test "
           "subjects (*** p < 0.001, ** < 0.01, * < 0.05).")
    save(fig, "fig08-ablations-remove-one-part-of-p-80-90.png", top=0.85)


# ----------------------------------------------------------------------------------------------- fig 9 Setting B
def fig_setting_b(t) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.6))
    methods = [("P_fmkd", OURS), ("lamp_kd", BEST), ("l1_kd", STD), ("park", GRAY_3)]
    w = 0.19
    for j, lv in enumerate([0.8, 0.9]):
        for i, (m, col) in enumerate(methods):
            mm = ("park_kd" if lv == 0.8 else "park_kd_9a") if m == "park" else m
            v = get(t, mm, lv)
            xx = j + (i - 1.5) * (w + 0.02)
            ax.bar(xx, v, w, color=col, label=LABEL[mm] if j == 0 else None)
            ax.text(xx, v + 0.006, f"{v:.3f}", ha="center", fontsize=10, color=OURS if m == "P_fmkd" else INK,
                    fontweight="bold" if m == "P_fmkd" else "normal")
    ceil = get(t, "original", 0.0)
    ax.axhline(ceil, color=CEIL, ls="--", lw=1.5)
    ax.text(1.5, ceil + 0.006, f"uncompressed ceiling {ceil:.3f}", ha="right", fontsize=10, color=CEIL)
    ax.set_xticks([0, 1], ["80 % sparsity", "90 % sparsity"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0.6, 0.95)
    ax.set_ylabel("Test LCI, worse group (FA-LCI)")
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    titles(fig, "With fine-tuning, P + KD keeps the lead: +0.07 over LAMP + KD at 90 %",
           "Setting B: every method is fine-tuned with knowledge distillation from the uncompressed model. "
           "Held-out test, 40 subjects, seed mean.", top=0.975)
    save(fig, "fig09-setting-b-kd-fine-tuned-lci-80-90.png", top=0.86, bottom=0.05)


# ----------------------------------------------------------------------------------------------- fig 10 KL
def fig_kl(val, kl) -> None:
    m = val[(val.source == "paper-final") & (val.stage != "bound")]
    m = m[~m.method.str.contains("kd|fmkd", regex=True) & (m.method != "original")]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), sharey="row")
    for r, lv in enumerate([0.8, 0.9]):
        g = m[np.isclose(m.level, lv)]
        for c, (x, xl) in enumerate([("cal_kl", "Output KL to the uncompressed model, calibration windows (log)"),
                                     ("accuracy", "Validation accuracy (%)")]):
            ax = axes[r, c]
            for kind, sel, col, mk, sz in [
                    ("baselines", g.method.isin(BASE_A), GRAY_2, "s", 26),
                    ("ablations of P", g.method.str.startswith("P-"), OURS_LIGHT, "o", 26),
                    ("P (ours)", g.method == "P", OURS, "o", 34)]:
                gg = g[sel]
                xs = gg[x] * (100 if x == "accuracy" else 1)
                ax.scatter(xs, gg.lci_indep, s=sz, color=col, marker=mk, edgecolor="white", linewidth=0.6,
                           label=kind if (r, c) == (0, 0) else None, zorder=4 if kind == "P (ours)" else 3)
            rho = kl[(kl.scope == "across Setting A models") & np.isclose(kl.level, lv) & (kl.x == x)]
            rho = float(rho.spearman_mean_of_folds.iloc[0])
            ax.set_title(f"{pct(lv)} sparsity:  Spearman ρ = {rho:+.2f}", loc="left",
                         color=OURS if x == "cal_kl" else INK, fontweight="bold" if x == "cal_kl" else "normal")
            if x == "cal_kl":
                ax.set_xscale("log")
                pos = g[x][g[x] > 0]
                tk = [v for v in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
                      if pos.min() * 0.8 <= v <= pos.max() * 1.2]
                ax.set_xticks(tk, [f"{v:g}" for v in tk])
                ax.minorticks_off()
            ax.grid(axis="x", color=GRID)
            if r == 1:
                ax.set_xlabel(xl)
        axes[r, 0].set_ylabel("Validation LCI")
    axes[0, 0].legend(loc="lower left", fontsize=10)
    titles(fig, "Output KL on unlabelled calibration windows predicts explanation fidelity, better than accuracy",
           "Validation, every Setting A model (P, its ablations, 4 baselines), 5 folds × 3 seeds. ρ = mean of the "
           "per-fold Spearman correlations. P picks its layer budget by this KL.", top=0.985)
    save(fig, "fig10-validation-lci-vs-calibration-kl-and-vs-accuracy-80-90.png", top=0.9)


# ----------------------------------------------------------------------------------------------- fig 11 heatmap
def fig_activity(act) -> None:
    bases = BASE_A + BASE_B
    a = act[act.class_name.isin(ACTS)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.4))
    cmap = LinearSegmentedColormap.from_list("div", ["#dc3c3d", "#efefef", OURS])
    lim = 0.1
    im = None
    for ax, lv in zip(axes, [0.8, 0.9]):
        mat = np.full((len(ACTS), 2), np.nan)
        for j, grp in enumerate(["general", "older"]):
            for i, c in enumerate(ACTS):
                cell = a[np.isclose(a.level, lv) & (a.group == grp) & (a.class_name == c)]
                p = cell[cell.method == "P"].lci_indep
                b = cell[cell.method.isin(bases)].lci_indep
                if len(p) and len(b):
                    mat[i, j] = float(p.iloc[0]) - float(b.max())
        im = ax.imshow(mat, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(len(ACTS)):
            for j in range(2):
                v = mat[i, j]
                ax.text(j, i, f"{v:+.3f}".replace("-", "−"), ha="center", va="center", fontsize=11.5,
                        color="white" if v > 0.06 else INK, fontweight="bold" if v > 0 else "normal")
        ax.set_xticks([0, 1], ["general\nadults", "older\nadults"])
        ax.set_yticks(range(len(ACTS)), [ACT_LABEL[c] for c in ACTS])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        n_pos = int((mat >= 0).sum())
        ax.set_title(f"{pct(lv)} sparsity: P ≥ best in {n_pos} / {mat.size}", loc="left")
    cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.03)
    cb.set_label("P − best baseline LCI (blue = P better)")
    cb.outline.set_visible(False)
    titles(fig, "P's gain holds per activity and per group, largest on walking and stairs",
           "Held-out test LCI per (activity, group), 5 folds. Best baseline = the highest of 7 per cell "
           "(4 one-shot, 3 fine-tuned with KD).", top=0.975)
    fig.subplots_adjust(left=0.13, right=0.86, top=0.82, bottom=0.08, wspace=0.45)
    fig.savefig(OUT / "fig11-per-activity-lci-gain-of-p-over-best-baseline-heatmap.png", dpi=DPI)
    plt.close(fig)
    print("wrote", OUT / "fig11-per-activity-lci-gain-of-p-over-best-baseline-heatmap.png")


# ----------------------------------------------------------------------------------------------- fig 12 older accuracy
def fig_older_acc(t) -> None:
    methods = ["P", "P_fmkd", "obc_fullrecon", "lamp_kd", "l1_fullrecon", "wanda_fullrecon", "sparsegpt_fullrecon"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    ref = 100 * get(t, "original", 0.0, "accuracy_older")
    for ax, lv in zip(axes, [0.8, 0.9]):
        for i, m in enumerate(methods):
            v = 100 * get(t, m, lv, "accuracy_older")
            col = _method_color(m) if m != "sparsegpt_fullrecon" else GRAY_3
            col = GRAY_2 if m == "wanda_fullrecon" else col
            ax.bar(i, v, 0.62, color=col)
            ax.text(i, v - 0.5, f"{v:.1f}\n({v - ref:+.1f})".replace("-", "−"), ha="center", va="top",
                    fontsize=10, color="white" if m != "sparsegpt_fullrecon" else INK, fontweight="bold")
        ax.axhline(ref, color=CEIL, ls="--", lw=1.4)
        ax.set_xticks(range(len(methods)), [LABEL[m].replace(" (ours)", "\n(ours)").replace(" + refit", "\n+ refit")
                                            for m in methods], fontsize=10)
        ax.set_ylim(55, 81)
        ax.set_title(f"{pct(lv)} sparsity", loc="left")
    axes[0].set_ylabel("Older-adult test accuracy (%)")
    axes[1].text(6.4, ref + 0.4, f"uncompressed {ref:.1f} %", ha="right", fontsize=10, color=CEIL)
    titles(fig, "P costs older adults at most 2.2 pt of accuracy; one-shot baselines lose up to 15 pt at 90 %",
           "HAR70+ (18 older adults, never in training), held-out test, seed mean. Labels: accuracy and change vs "
           "the uncompressed model (pt). KD fine-tuning removes most of P's cost.")
    save(fig, "fig12-older-adult-accuracy-per-method-80-90.png", top=0.85)


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t, pair, act, val, kl = load()
    fig_dataset()
    dataset_summary()
    fig_headline(t)
    fig_bounds(t)
    fig_all_methods(t)
    fig_paired(pair)
    fig_tradeoff(t)
    fig_groups(t)
    fig_ablations(t, pair)
    fig_setting_b(t)
    fig_kl(val, kl)
    fig_activity(act)
    fig_older_acc(t)


if __name__ == "__main__":
    main()
