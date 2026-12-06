"""Supplementary Fig. 3 | Excess lag inside the admissible window.

The plotted records are the event-level assignments in
``draft/SI/data/expAB/mining_q1_event_lag_ratio.csv``.  The horizontal
coordinate is the observed assigned lag minus its physical lower bound,
``k - k_min``; no values are simulated or reconstructed from summaries.

Panel a shows the discrete frequency distribution and panel b shows the
corresponding right-continuous empirical cumulative distribution.  River and
Lake-Reservoir records use the same integer x-axis so their distributions can
be compared directly.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from sf_common import *


DATA = ROOT / "draft" / "SI" / "data" / "expAB" / "mining_q1_event_lag_ratio.csv"
GROUPS = ("River", "Lake-Reservoir")
GROUP_LABELS = {"River": "River", "Lake-Reservoir": "Lake–reservoir"}
GROUP_COLORS = {"River": BLUE, "Lake-Reservoir": ORANGE}


def load_records():
    """Read and validate the event-level lag records used in both panels."""
    d = read(DATA)
    required = {"waterbody", "excess_steps", "lag_step", "k_min"}
    missing = required.difference(d.columns)
    if missing:
        raise ValueError(f"Missing required columns in {DATA}: {sorted(missing)}")

    d = d[d["waterbody"].isin(GROUPS)].copy()
    d["excess_steps"] = d["excess_steps"].astype(float)
    d["lag_step"] = d["lag_step"].astype(float)
    d["k_min"] = d["k_min"].astype(float)
    if not np.allclose(d["excess_steps"], d["lag_step"] - d["k_min"]):
        raise ValueError("excess_steps is not equal to lag_step - k_min in source data")
    if not np.all(np.isfinite(d["excess_steps"])):
        raise ValueError("Non-finite excess lag values in source data")
    if not np.allclose(d["excess_steps"], np.round(d["excess_steps"])):
        raise ValueError("excess_steps contains non-integer lag bins")
    return d


def distributions(d):
    """Return common integer support, frequency fractions, and ECDF values."""
    x = np.arange(int(d["excess_steps"].max()) + 1, dtype=int)
    freq = {}
    ecdf = {}
    n = {}
    for group in GROUPS:
        vals = d.loc[d["waterbody"] == group, "excess_steps"].astype(int).to_numpy()
        counts = np.bincount(vals, minlength=len(x))
        freq[group] = counts / counts.sum()
        ecdf[group] = np.cumsum(counts) / counts.sum()
        n[group] = int(counts.sum())
    return x, freq, ecdf, n


def panel_frequency(ax, x, freq, n):
    width = 0.38
    offsets = (-width / 2, width / 2)
    for group, offset in zip(GROUPS, offsets):
        ax.bar(x + offset, 100 * freq[group], width=width,
               color=GROUP_COLORS[group], edgecolor="white", linewidth=0.25,
               label=f"{GROUP_LABELS[group]} (n = {n[group]:,})", zorder=3)

    ax.set_xlim(-0.8, x[-1] + 0.8)
    ax.set_ylim(0, max(20, float(100 * max(freq[g].max() for g in GROUPS)) * 1.18))
    ax.set_xticks(np.arange(0, x[-1] + 1, 4))
    ax.set_xlabel(r"Excess lag, $k-k_{\mathrm{min}}$ (4 h steps)",
                  fontsize=S.FS_AXIS)
    ax.set_ylabel("Records (%)", fontsize=S.FS_AXIS)
    ax.legend(loc="upper right", frameon=False, fontsize=S.FS_ANNOT,
              handlelength=1.0, borderpad=0.1, labelspacing=0.25)
    clean_axes(ax)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)


def panel_ecdf(ax, x, ecdf, n):
    for group in GROUPS:
        ax.step(x, 100 * ecdf[group], where="post", color=GROUP_COLORS[group],
                linewidth=1.7, label=GROUP_LABELS[group], zorder=3)
        ax.plot(x, 100 * ecdf[group], "o", ms=2.8, color=GROUP_COLORS[group],
                mec="white", mew=0.35, zorder=4)

    ax.set_xlim(-0.8, x[-1] + 0.8)
    ax.set_ylim(0, 103)
    ax.set_xticks(np.arange(0, x[-1] + 1, 4))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel(r"Excess lag, $k-k_{\mathrm{min}}$ (4 h steps)",
                  fontsize=S.FS_AXIS)
    ax.set_ylabel("Cumulative records (%)", fontsize=S.FS_AXIS)
    ax.legend(loc="lower right", frameon=False, fontsize=S.FS_ANNOT,
              handlelength=1.4, borderpad=0.1, labelspacing=0.25)
    clean_axes(ax)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)


def main():
    d = load_records()
    x, freq, ecdf, n = distributions(d)

    fig = new_fig(64)
    gs = fig.add_gridspec(1, 2, left=0.105, right=0.975, bottom=0.20,
                          top=0.82, wspace=0.26, width_ratios=[1.0, 1.0])
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1])
    panel_frequency(a, x, freq, n)
    panel_ecdf(b, x, ecdf, n)

    add_heading(fig, a, "a", "Excess lag")
    add_heading(fig, b, "b", "Cumulative excess lag")

    finish(fig, "SF3")
    print(f"SF3 source: {DATA}")
    print(f"SF3 records: {sum(n.values()):,}  River={n['River']:,}  "
          f"Lake-Reservoir={n['Lake-Reservoir']:,}  max_excess={x[-1]} steps")


if __name__ == "__main__":
    main()
