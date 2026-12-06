"""Supplementary Fig. 6 | Monitoring-site thinning and observability loss.

Data are deliberately read from the frozen ST11 exports. Panel a uses the
replicate thinning experiment; panel b uses the independently computed
station-level ``events_orphaned`` values. No station-level values are
reconstructed from aggregate totals.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from sf_common import *


EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"


def _curve(ax, curves, scheme, color, label):
    """Draw a mean thinning response with the frozen 5--95% replicate band."""
    d = curves[curves["scheme"] == scheme]
    p = np.sort(d["p"].unique().astype(float))
    x = 100.0 * p
    mean = np.array([100.0 * d.loc[d["p"] == q, "attributable_frac_all"].mean()
                     for q in p])
    lo = np.array([100.0 * d.loc[d["p"] == q, "attributable_frac_all"].quantile(0.05)
                   for q in p])
    hi = np.array([100.0 * d.loc[d["p"] == q, "attributable_frac_all"].quantile(0.95)
                   for q in p])
    ax.fill_between(x, lo, hi, color=color, alpha=0.16, linewidth=0,
                    zorder=1)
    ax.plot(x, mean, color=color, lw=1.45, marker="o", ms=3.8,
            mfc=color, mec="white", mew=0.55, label=label, zorder=3)


def _n_for_share(values, fraction):
    total = float(values.sum())
    if total <= 0:
        return 0
    return int(np.searchsorted(np.cumsum(values), fraction * total) + 1)


@plt.rc_context()
def main():
    curves = read(EXPAB / "table_thinning_curves.csv")
    value = read(EXPAB / "table_station_attribution_value.csv")

    # The source table defines this as event loss caused by removal of the
    # station's sole admissible upstream witness. Include all sole-witness
    # stations, including a possible zero-event tail, so the station count
    # agrees with the ST11 summary rather than silently dropping a station.
    orphan = np.sort(
        value.loc[value["n_sole_witness"].astype(float) > 0,
                  "events_orphaned"].astype(float).to_numpy())[::-1]
    cumulative = 100.0 * np.cumsum(orphan) / orphan.sum()
    rank = np.arange(1, len(orphan) + 1)

    fig = new_fig(64)
    # Keep the manuscript's preferred font explicit in editable SVG text.
    plt.rcParams["font.family"] = plt.rcParams["font.sans-serif"]
    gs = fig.add_gridspec(1, 2, left=0.105, right=0.975, bottom=0.20,
                          top=0.82, wspace=0.25, width_ratios=[1, 1])
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1])

    # Panel a: the ST11 thinning response. The full-network point is the
    # baseline row and is shown separately because it has no replicate band.
    baseline_row = curves[curves["scheme"] == "baseline"].iloc[0]
    baseline = 100.0 * float(baseline_row["attributable_frac_all"])
    a.axhline(baseline, color=INK, lw=0.75, ls=(0, (3, 2)), zorder=1)
    a.text(0.02, baseline + 0.55, f"Full network: {baseline:.1f}%",
           transform=a.get_yaxis_transform(), ha="left", va="bottom",
           fontsize=S.FS_ANNOT, color=INK)
    _curve(a, curves, "random", BLUE, "Uniform random")
    _curve(a, curves, "stratified", ORANGE, "Basin/Strahler stratified")
    a.set_xlim(-2, 92)
    a.set_ylim(5, 42.5)
    a.set_xticks([0, 20, 40, 60, 80, 90])
    a.set_yticks([10, 20, 30])
    a.set_xlabel("Monitoring sites withdrawn (%)", fontsize=S.FS_AXIS)
    a.set_ylabel("Onsets retaining support (%)", fontsize=S.FS_AXIS)
    # The legend uses the headroom above the full-network reference.
    a.legend(loc="upper left", ncol=2,
             fontsize=S.FS_ANNOT, handlelength=1.6, borderpad=0.2,
             labelspacing=0.25, columnspacing=0.9, handletextpad=0.35,
             frameon=False)
    clean_axes(a)

    # Panel b: deterministic concentration of the station-level loss. This
    # is not a deletion simulation: it ranks stations by their computed
    # sole-witness consequence and accumulates that already-computed value.
    b.plot(rank, cumulative, color=BLUE, lw=1.65, zorder=3)
    b.fill_between(rank, cumulative, 0, color=PALE_BLUE, alpha=0.22,
                   linewidth=0, zorder=1)
    b.scatter(rank[[0, -1]], cumulative[[0, -1]], s=15, color=BLUE,
              edgecolors="white", linewidths=0.5, zorder=4)
    for frac in (0.50, 0.80, 0.90):
        n = _n_for_share(orphan, frac)
        b.axhline(100 * frac, color=GRAY, lw=0.6, ls=(0, (2, 2)), zorder=0)
        b.axvline(n, color=GRAY, lw=0.6, ls=(0, (2, 2)), zorder=0)
        b.scatter([n], [100 * frac], s=18, color=ORANGE, edgecolors="white",
                  linewidths=0.55, zorder=4)
        b.text(n + max(3, len(rank) * 0.018), 100 * frac - 1.5,
               f"{n} stations ({frac:.0%})", fontsize=S.FS_ANNOT,
               color=INK, va="top")
    b.set_xlim(0, max(260, len(rank) * 1.04))
    b.set_ylim(0, 104)
    b.set_xticks([0, 50, 100, 150, 200, 250])
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_xlabel("Sole-upstream stations ranked by impact",
                 fontsize=S.FS_AXIS)
    b.set_ylabel("Onsets losing sole upstream site (%)", fontsize=S.FS_AXIS)
    clean_axes(b)

    add_heading(fig, a, "a", "Site removal")
    add_heading(fig, b, "b", "Unique-support concentration")
    finish(fig, "SF6")


if __name__ == "__main__":
    main()
