"""Supplementary Fig. 5 | Onset intervals and upstream corridor concentration.

Panels a and b use every upstream-dominant onset terminating a chain of
at least two links, with one pair of intervals per terminal onset. Panels c
and d use the largest single-corridor fraction of upstream support for each
onset with U >= 0.30. This is the archived top1_u_share, computed by summing
over lags within each upstream-to-event edge and dividing the largest edge
support by the total across edges.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib import patheffects
import numpy as np

from sf_common import BLUE, GRAY, INK, ORANGE, PALE_BLUE, ROOT, S
from sf_common import add_heading, clean_axes, finish, new_fig, read
from publication_layout import slot_axes

LEAD = (ROOT / "draft" / "SI" / "data" / "expAB" / "chain_leadtime" / "work"
        / "terminal_chain_leads_C1_dominant_upstream.csv")
CORRIDORS = (ROOT / "0511_ana" / "06_causal_attribution"
             / "06.10_high_u_event_decomposition.csv")
INTERVALS = ["single_link_lead_h", "cum_lead_max_h"]
INTERVAL_NAMES = ["Single link", "Cumulative chain"]
CORRIDOR_CUTOFF = 0.60


def load_intervals():
    lead = read(LEAD, usecols=["row_dst", "depth", *INTERVALS])
    if (len(lead) != 556 or len(lead) != lead.row_dst.nunique()
            or not lead.depth.ge(2).all()):
        raise ValueError("Expected 556 unique upstream-dominant terminals of chains with ≥2 links.")
    intervals = lead[INTERVALS].to_numpy(float)
    if not np.isfinite(intervals).all():
        raise ValueError("Every terminal onset must have both intervals.")
    return intervals


def load_corridor_shares():
    corridors = read(CORRIDORS, usecols=["event_id", "u_share_pos", "top1_u_share"])
    if (len(corridors) != 19494 or len(corridors) != corridors.event_id.nunique()
            or not corridors.u_share_pos.ge(0.30).all()
            or not corridors.top1_u_share.between(0, 1).all()):
        raise ValueError("Expected 19,494 unique U ≥ 0.30 onsets with valid corridor shares.")
    return corridors.top1_u_share.to_numpy(float)


def draw_interval_ecdf(ax, intervals, medians):
    for values, median, name, color in zip(intervals.T, medians, INTERVAL_NAMES, [GRAY, BLUE]):
        x, counts = np.unique(values, return_counts=True)
        cumulative = 100 * np.cumsum(counts) / len(values)
        ax.step(np.r_[0, x, 750], np.r_[0, cumulative, 100], where="post",
                color=color, lw=1.45, label=f"{name} ({median:.0f} h)")
        ax.plot(median, 50, "o", color=color, ms=4.3, mec="white", mew=.65, zorder=4)
    ax.axhline(50, color=S.GRID, lw=.65, ls="--", zorder=0)
    ax.set(xlim=(0, 750), ylim=(0, 103), xlabel="Onset interval (h)",
           ylabel="Cumulative onsets (%)", xticks=[0, 150, 300, 450, 600, 750],
           yticks=[0, 25, 50, 75, 100])
    ax.legend(loc="lower right", title="Medians", title_fontsize=S.FS_ANNOT,
              frameon=False, fontsize=S.FS_ANNOT, handlelength=1.65,
              handletextpad=.45, borderaxespad=.6)
    clean_axes(ax)


def draw_paired_intervals(ax, intervals, medians):
    # Keep the two intervals paired by terminal onset.
    x = np.broadcast_to([0, 1], intervals.shape)
    segments = np.stack([x, intervals], axis=2)
    ax.add_collection(LineCollection(segments, colors="#B3CCDE", linewidths=.38,
                                     alpha=.25, zorder=1))
    line, = ax.plot([0, 1], medians, color=ORANGE, lw=2.25, marker="o",
                    ms=4.8, mec="white", mew=.65, zorder=3)
    line.set_path_effects([patheffects.withStroke(linewidth=3.7, foreground="white")])
    for i, median in enumerate(medians):
        ax.annotate(f"{median:.0f} h", (i, median), xytext=(-7 if i == 0 else 7, 0),
                    textcoords="offset points", ha="right" if i == 0 else "left",
                    va="center", fontsize=S.FS_ANNOT, color=INK, zorder=4)
    ax.set(xlim=(-.27, 1.29), ylim=(0, 750), ylabel="Onset interval (h)",
           yticks=[0, 250, 500, 750])
    ax.set_xticks([0, 1], INTERVAL_NAMES)
    clean_axes(ax)


def draw_corridor_panels(curve, hist, shares):
    x = np.unique(np.r_[0., shares, CORRIDOR_CUTOFF, 1.])
    # Pre steps and left-sided counting give the inclusive share >= x even
    # at exactly 1.00, where many events put all U on a single corridor.
    at_or_above = 100 * (len(shares) - np.searchsorted(np.sort(shares), x, side="left")) / len(shares)
    curve.step(x, at_or_above, where="pre", color=BLUE, lw=1.55)
    n_above = np.count_nonzero(shares >= CORRIDOR_CUTOFF)
    pct_above = 100 * n_above / len(shares)
    curve.plot(CORRIDOR_CUTOFF, pct_above, "o", color=ORANGE, ms=4.6,
               mec="white", mew=.65, zorder=4)
    curve.annotate(f"{pct_above:.1f}% at or above 0.60",
                   (CORRIDOR_CUTOFF, pct_above), xytext=(.05, 69),
                   fontsize=S.FS_ANNOT, ha="left", va="top",
                   arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": .75})
    curve.set(ylim=(0, 103), ylabel="Onsets at or above (%)", yticks=[0, 25, 50, 75, 100])
    hist.hist(shares, bins=np.linspace(0, 1, 21), color=PALE_BLUE, edgecolor=BLUE,
              lw=.55, log=True)
    hist.set(ylim=(.8, 30000), ylabel="Onsets per bin (log scale)",
             yticks=[1, 10, 100, 1000, 10000])
    hist.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
    hist.annotate("0.60", (CORRIDOR_CUTOFF, 16000), xytext=(4, 0),
                  textcoords="offset points", va="top", fontsize=S.FS_ANNOT,
                  color=ORANGE)
    for ax in (curve, hist):
        ax.axvline(CORRIDOR_CUTOFF, color=ORANGE, ls="--", lw=.9, zorder=2)
        ax.set(xlim=(0, 1), xlabel="Fraction of U on largest corridor",
               xticks=[0, .2, .4, .6, .8, 1])
        clean_axes(ax)
    return n_above, pct_above


@plt.rc_context()
def main():
    intervals = load_intervals()
    corridor_shares = load_corridor_shares()
    medians = np.median(intervals, axis=0)

    fig = new_fig(108)
    a = slot_axes(fig, [.106, .59, .368, .285])
    b = slot_axes(fig, [.61, .59, .36, .285])
    c = slot_axes(fig, [.106, .13, .368, .285])
    d = slot_axes(fig, [.61, .13, .36, .285])
    draw_interval_ecdf(a, intervals, medians)
    draw_paired_intervals(b, intervals, medians)
    n_above, pct_above = draw_corridor_panels(c, d, corridor_shares)

    panels = [
        (a, "a", "Onset-interval ECDF"),
        (b, "b", "Paired onset intervals"),
        (c, "c", "Corridor concentration curve"),
        (d, "d", "Corridor share distribution"),
    ]
    for ax, letter, title in panels:
        add_heading(fig, ax, letter, title)
    print(f"Panel a/b: {len(intervals):,} paired terminal onsets, "
          f"single-link median {medians[0]:g} h, cumulative median {medians[1]:g} h")
    print(f"Panel c/d: {n_above:,}/{len(corridor_shares):,} onsets "
          f"({pct_above:.2f}%) at or above {CORRIDOR_CUTOFF:.2f}")
    finish(fig, "SF5")


if __name__ == "__main__":
    main()
