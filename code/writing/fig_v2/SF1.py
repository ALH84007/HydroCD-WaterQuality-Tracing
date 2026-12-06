"""Supplementary Fig. 1 | Temporal ordering against null references.

The two panels use archived replicate-level null outputs.  No distribution is
simulated or reconstructed from a mean and interval:

    a  upstream-only autocorrelation-preserving surrogate sequences
       (AAFT, AR(1), AR(p)); statistic = L - U.
    b  month-stratified timing permutations and a width-matched backward-time
       reference; statistic = depth-2 chain frequency p2.

Observed values are read from the corresponding summary tables and shown as
vertical reference lines. The backward-time frequency is read from the
window-placebo comparison for the same C1 eligible onsets.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from sf_common import *


AR_NULL = ROOT / "draft" / "SI" / "data" / "expAB" / "ar_null"
CHAINS = ROOT / "draft" / "SI" / "data" / "expAB" / "chains"


def _violin_horizontal(ax, values, y, face, edge, width=0.28, alpha=0.32,
                       show_points=True):
    """Draw an editable horizontal violin and its replicate observations."""
    vals = np.asarray(values, dtype=float)
    vp = ax.violinplot(vals, positions=[y], vert=False, widths=width,
                       showmeans=False, showmedians=False, showextrema=False,
                       points=80)
    for body in vp["bodies"]:
        body.set_facecolor(face)
        body.set_edgecolor(edge)
        body.set_linewidth(0.7)
        body.set_alpha(alpha)
        body.set_zorder(2)
    # A median and the actual replicate values make n=20 transparent rather
    # than letting the kernel shape imply more precision than the data carry.
    med = float(np.median(vals))
    ax.plot([med, med], [y - width * 0.36, y + width * 0.36],
            color=edge, lw=1.0, zorder=4)
    if show_points:
        rng = np.random.default_rng(2107 + int(round(y * 10)))
        jitter = rng.uniform(-width * 0.17, width * 0.17, size=len(vals))
        ax.scatter(vals, y + jitter, s=9, facecolor=face, edgecolor="white",
                   linewidth=0.35, alpha=0.85, zorder=5)


def _panel_title(fig, ax, letter, title):
    add_heading(fig, ax, letter, title)


def main():
    # ------------------------------------------------------------------ data
    arm_b = read(AR_NULL / "table_armB_replicates.csv")
    observed_ar = read(AR_NULL / "table_observed_reference.csv")
    chain_rep = read(CHAINS / "table_null_replicates.csv")
    chain_sum = read(CHAINS / "table_null_summary.csv")
    windows = read(CHAINS / "table_window_placebo_ci.csv")

    # Primary surrogate arm: only upstream sections are replaced, keeping the
    # downstream event set fixed.  This is the sharp comparison specified in
    # the SI plan, and the generator labels are retained exactly.
    generators = ["AAFT", "AR1", "ARp"]
    ar_values = {
        g: arm_b.loc[arm_b["generator"].eq(g), "L_minus_U"].to_numpy(float)
        for g in generators
    }
    if any(len(v) == 0 for v in ar_values.values()):
        raise RuntimeError("Missing replicate-level surrogate values for one or more generators")
    obs_ar = float(observed_ar.loc[observed_ar["arm"].eq("observed"),
                                   "L_minus_U"].iloc[0])

    # Primary timing null: monthly stratification, C1 dominant-upstream arm,
    # and p2 = n(depth >= 2) / n_eligible.  This is the frequency used for the
    # 5.33% observed versus 3.89% timing-permutation comparison.
    criterion = "C1_dominant_upstream"
    q = chain_rep.loc[
        chain_rep["generator"].eq("N1_month_stratified")
        & chain_rep["criterion"].eq(criterion), "p2"
    ].to_numpy(float)
    s = chain_sum.loc[
        chain_sum["generator"].eq("N1_month_stratified")
        & chain_sum["criterion"].eq(criterion)
        & chain_sum["statistic"].eq("p2")
    ].iloc[0]
    obs_p2 = float(s["observed"])
    if len(q) == 0:
        raise RuntimeError("Missing replicate-level timing-permutation values")
    backward_p2 = windows.loc[
        windows["criterion"].eq(criterion)
        & windows["depth_level"].eq(2)
        & windows["placebo"].eq("future"), "p_placebo"
    ].item()

    # --------------------------------------------------------------- geometry
    fig = new_fig(64)
    gs = fig.add_gridspec(1, 2, left=0.105, right=0.975, bottom=0.21,
                          top=0.82, wspace=0.68, width_ratios=[1, 1])
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1])

    # ---------------------------------------------------------- panel a
    colors = [BLUE, ORANGE, PURPLE]
    ys = np.array([2, 1, 0], dtype=float)
    for y, g, c in zip(ys, generators, colors):
        _violin_horizontal(a, 100 * ar_values[g], y, c, c)
    a.axvline(100 * obs_ar, color=INK, lw=1.15, zorder=1)
    a.annotate(f"Observed {100 * obs_ar:.2f} pp", xy=(100 * obs_ar, 1.65),
               xytext=(4, 0), textcoords="offset points", ha="left", va="center",
               fontsize=S.FS_ANNOT, color=INK)
    a.set_yticks(ys)
    a.set_yticklabels(["AAFT", "AR(1)", "AR(p)"])
    a.set_xlabel("Local lead, L − U (percentage points)", fontsize=S.FS_AXIS)
    a.set_xlim(14.8, 31.1)
    a.set_ylim(-0.55, 2.58)
    a.set_xticks([15, 20, 25, 30])
    clean_axes(a, keep=("left", "bottom"))

    # ---------------------------------------------------------- panel b
    # Percent units are used only in this panel; the axis title carries the
    # unit explicitly so p2 is not confused with the percentage-point excess.
    _violin_horizontal(b, 100 * q, 1, PALE_BLUE, BLUE, width=0.38, alpha=0.42,
                       show_points=False)
    b.vlines(100 * backward_p2, -0.19, 0.19, color=INK, linestyles="--", lw=1.15)
    b.annotate(f"{backward_p2:.2%}", xy=(100 * backward_p2, 0),
               xytext=(5, 0), textcoords="offset points", ha="left", va="center",
               fontsize=S.FS_ANNOT, color=INK)
    b.axvline(100 * obs_p2, color=ORANGE, lw=1.25, zorder=1)
    b.annotate(f"Observed {obs_p2:.2%}", xy=(100 * obs_p2, 1.41),
               xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
               fontsize=S.FS_ANNOT, color=ORANGE)
    b.set_yticks([1, 0])
    b.set_yticklabels(["Timing permutation", "Backward-time\nreference"])
    b.set_xlabel("Depth-2 chain frequency (%)", fontsize=S.FS_AXIS)
    b.set_xlim(3.0, 5.75)
    b.set_ylim(-0.55, 1.62)
    b.set_xticks([3.0, 3.5, 4.0, 4.5, 5.0, 5.5])
    clean_axes(b, keep=("left", "bottom"))

    _panel_title(fig, a, "a", "Surrogate reference")
    _panel_title(fig, b, "b", "Chain timing references")
    finish(fig, "SF1")


if __name__ == "__main__":
    main()
