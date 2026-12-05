"""Article versions of the paper figures: python -m opex.make_journal_figures

Same data and the same plotting code as opex.make_figures, with two presentation changes for the article: the
slide-style takeaway titles are removed (the captions carry them) and the method is labelled OPEX instead of P in
every text element. Two figures are added from committed tables: low-bit quantization (fig13) and the accuracy of
the uncompressed model per subject (fig14).

Reads results/paper-final/analysis/, results/har-setup/, results/har-diagnostic-low-bit/, results/har-baseline-gap/
and the recording statistics of har.build_windows. Writes results/paper-final/figures-journal/fig*.png (dpi 300).
"""

from __future__ import annotations

import argparse
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import FixedFormatter, FuncFormatter

from opex import make_figures as mf

OUT = mf.ROOT / "results" / "paper-final" / "figures-journal"
LOWBIT = mf.ROOT / "results" / "har-diagnostic-low-bit"
GAP = mf.ROOT / "results" / "har-baseline-gap"
DPI = 300
P_LABEL = re.compile(r"(?<![A-Za-z])P(?![A-Za-z])")
_savefig = Figure.savefig


def rename(s: str) -> str:
    return P_LABEL.sub("OPEX", s)


def relabel(fig: Figure) -> None:
    """P -> OPEX in every text element, including tick labels set through a formatter."""
    for t in fig.findobj(Text):
        s = t.get_text()
        if s and P_LABEL.search(s):
            t.set_text(rename(s))
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if isinstance(fmt, FixedFormatter):
                fmt.seq = [rename(str(s)) for s in fmt.seq]
            elif isinstance(fmt, FuncFormatter) and not getattr(fmt, "relabelled", False):
                new = FuncFormatter(lambda x, pos, f=fmt.func: rename(str(f(x, pos))))
                new.relabelled = True
                axis.set_major_formatter(new)


def no_titles(fig, title: str, subtitle: str, top: float = 0.985) -> None:
    return None


def save(fig, name: str, top: float = 0.83, bottom: float | None = None) -> None:
    relabel(fig)
    fig.tight_layout(rect=[0, bottom or 0, 1, 0.99])
    _savefig(fig, OUT / name, dpi=DPI)
    plt.close(fig)
    print("wrote", OUT / name)


def savefig_direct(self, fname, *args, **kwargs):
    """For the figures that make_figures saves directly (fig11, after its own subplots_adjust)."""
    relabel(self)
    if "fig11" in str(fname):
        self.subplots_adjust(top=0.93)
    kwargs["dpi"] = DPI
    return _savefig(self, fname, *args, **kwargs)


def fig_quantization() -> None:
    """Low-bit quantization and LAMP pruning without retraining (same-seed LCI, ceiling 1.0)."""
    h = pd.read_csv(LOWBIT / "har-diag-lowbit-a-headline-per-setting.csv")
    s = pd.read_csv(LOWBIT / "har-diag-lowbit-a-layer-sensitivity-2bit.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    rows = [  # method, level, label, colour, marker, label offset (points)
        ("original", "none", "uncompressed (fp32)", mf.CEIL, "*", (-10, 8)),
        ("ptq_pc4", "4-bit", "PTQ 4-bit", mf.OURS, "o", (8, 4)),
        ("ptq_pc3", "3-bit", "PTQ 3-bit", mf.OURS, "o", (8, -14)),
        ("ptq_pc2", "2-bit", "PTQ 2-bit", mf.OURS, "o", (8, 6)),
        ("lamp_recon", "90%", "LAMP 90 % + refit", mf.BEST, "s", (8, 6)),
        ("lamp_recon", "95%", "LAMP 95 % + refit", mf.BEST, "s", (8, -4)),
        ("lamp_recon_ptq_pc4", "90%+4-bit", "LAMP 90 % + 4-bit", mf.STD, "D", (8, -12)),
    ]
    for m, lv, name, col, mk, (dx, dy) in rows:
        r = h[(h.method == m) & (h.level == lv)].iloc[0]
        a.errorbar(r.size_kb, r.fa_lci, yerr=[[r.fa_lci - r.fa_lci_ci_low], [r.fa_lci_ci_high - r.fa_lci]],
                   fmt=mk, color=col, ms=12 if mk == "*" else 8, capsize=3, zorder=4)
        a.annotate(f"{name}\n{r.fa_lci:.3f}, {r.size_kb:.1f} KB", (r.size_kb, r.fa_lci), xytext=(dx, dy),
                   textcoords="offset points", fontsize=9.5, ha="right" if dx < 0 else "left", color=mf.INK)
    a.set_xscale("log")
    a.set_xticks([10, 20, 30, 50, 100, 200], ["10", "20", "30", "50", "100", "200"])
    a.set_xlim(7, 400)
    a.set_ylim(0.2, 1.06)
    a.set_xlabel("Model size (KB, log scale)")
    a.set_ylabel("Test FA-LCI, same SHAP seed (ceiling 1.0)")
    a.set_title("(a) Faithfulness vs size, no retraining", loc="left")
    s = s.sort_values("lci_val_drop", ascending=True)
    names = [t.replace("backbone.", "").replace(".weight", "").replace("channel_attn.", "attn.")
             .replace("self_attn.", "") for t in s.tensor]
    b.barh(range(len(s)), s.lci_val_drop, height=0.65,
           color=[mf.BEST if v > 0.1 else mf.GRAY_2 for v in s.lci_val_drop])
    for i, (v, n) in enumerate(zip(s.lci_val_drop, s.numel)):
        b.text(v + 0.003, i, f"{v:.3f}  ({int(n):,} w)", va="center", fontsize=9, color=mf.INK)
    b.set_yticks(range(len(s)), names, fontsize=9.5)
    b.set_xlim(0, 0.26)
    b.grid(axis="x", color=mf.GRID)
    b.grid(axis="y", visible=False)
    b.set_xlabel("Inner-validation LCI drop when only this tensor is 2-bit")
    b.set_title("(b) Which layer breaks the explanations", loc="left")
    fig.tight_layout()
    name = "fig13-low-bit-quantization-fa-lci-vs-size-and-layer-sensitivity.png"
    _savefig(fig, OUT / name, dpi=DPI)
    plt.close(fig)
    print("wrote", OUT / name)


def fig_baseline_gap() -> None:
    """Accuracy of the uncompressed TinyHAR per held-out subject and group (5 fold models averaged)."""
    d = pd.read_csv(GAP / "har-baseline-gap-tinyhar-per-subject.csv")
    d = d[d.class_set == "all"]
    groups = [  # label, subgroups, colour; the 5 inferred walking-aid users are 503 + the 4 inferred walker users
        ("General adults\n(HARTH, 22)", ["general"], mf.GEN),
        ("Older, no aid\n(HAR70+, 13)", ["other_older"], mf.OLD),
        ("Older, walking aid\n(HAR70+, 5, inferred)", ["walking_aid_inferred", "walker_inferred"], mf.BEST),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    rng = np.random.default_rng(42)
    for i, (_, subgroups, col) in enumerate(groups):
        v = 100 * d[d.subgroup.isin(subgroups)].drop_duplicates("subject").accuracy.to_numpy()
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=46, color=col, edgecolor="white", lw=0.8, zorder=3)
        ax.hlines(v.mean(), i - 0.28, i + 0.28, color=mf.INK, lw=2, zorder=4)
        ax.text(i + 0.31, v.mean(), f"mean {v.mean():.1f} %", va="center", fontsize=10, color=mf.INK)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_xlim(-0.5, 2.9)
    ax.set_ylim(35, 102)
    ax.set_ylabel("Accuracy of the uncompressed model (%)")
    fig.tight_layout()
    name = "fig14-baseline-accuracy-per-subject-and-group.png"
    _savefig(fig, OUT / name, dpi=DPI)
    plt.close(fig)
    print("wrote", OUT / name)


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    mf.OUT, mf.DPI = OUT, DPI
    mf.titles, mf.save = no_titles, save
    Figure.savefig = savefig_direct
    OUT.mkdir(parents=True, exist_ok=True)
    t, pair, act, val, kl = mf.load()
    mf.fig_dataset()
    mf.fig_headline(t)
    mf.fig_bounds(t)
    mf.fig_all_methods(t)
    mf.fig_paired(pair)
    mf.fig_tradeoff(t)
    mf.fig_groups(t)
    mf.fig_ablations(t, pair)
    mf.fig_setting_b(t)
    mf.fig_kl(val, kl)
    mf.fig_activity(act)
    mf.fig_older_acc(t)
    fig_quantization()
    fig_baseline_gap()


if __name__ == "__main__":
    main()
