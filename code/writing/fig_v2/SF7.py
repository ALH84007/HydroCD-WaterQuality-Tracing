"""Supplementary Fig. 7 | Stability across eight fitted HydroCD models.

Panel a averages normalized U/L/R shares over each fit's own onsets with
nonzero raw U. Its summary gives the unweighted mean and sample standard
deviation across the eight fits. Panels b–d show chain and seasonal effects
in percentage points.

Data sources
------------
* draft/SI/data/robust8_refresh/per_run_events/events_<run>.parquet
* draft/SI/data/expAB/chains/followup_r2_per_run.csv
* draft/SI/data/robust8_refresh/followup_r3_season.csv
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sf_common import (BLUE, GRAY, INK, MUTED, ORANGE, ROOT, S, add_heading,
                       clean_axes, finish, new_fig, read)


DATA = ROOT / "draft" / "SI" / "data"
ROBUST = DATA / "robust8_refresh"
CHAINS = DATA / "expAB" / "chains"

ORDER = ["baseline", "seed52", "seed62", "seed72", "sparse005",
         "sparse02", "temp03", "temp07"]
RUN_LABELS = ["seed 42 (ref.)", "seed 52", "seed 62", "seed 72",
              "λ = 0.05", "λ = 0.20", "τ = 0.3", "τ = 0.7"]
SHARE_COLS = [("u_share_pos", "U", BLUE),
              ("l_share_pos", "L", ORANGE),
              ("r_share_pos", "R", GRAY)]


def ordered(df):
    out = df.copy()
    out["ord"] = out["run"].map({name: i for i, name in enumerate(ORDER)})
    out = out.sort_values("ord").reset_index(drop=True)
    if list(out["run"]) != ORDER:
        raise ValueError("SF7 requires one record for each of the eight fitted runs")
    return out


def load_shares():
    columns = [col for col, _, _ in SHARE_COLS]
    means = []
    for run in ORDER:
        events = pd.read_parquet(ROBUST / "per_run_events" / f"events_{run}.parquet",
                                 columns=["u_raw", *columns])
        raw_u = events["u_raw"]
        comparable = events.loc[np.isfinite(raw_u) & raw_u.ne(0), columns]
        if comparable.empty or not np.isfinite(comparable.to_numpy()).all():
            raise ValueError(f"Missing or invalid comparable-onset shares for {run}")
        means.append(comparable.mean().to_numpy())
    return np.asarray(means)


def load_data():
    shares = load_shares()
    chain = ordered(read(CHAINS / "followup_r2_per_run.csv"))
    season = read(ROBUST / "followup_r3_season.csv")
    season = ordered(season[season["subset"] == "all variables"])
    return shares, chain, season


def label_rows(ax, summary=False):
    y = np.arange(len(RUN_LABELS))[::-1]
    ticks, labels = y, RUN_LABELS
    if summary:
        ticks = [*y, -1]
        labels = [*RUN_LABELS, "Mean ± s.d."]
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(ticks[-1] - 0.6, y[0] + 0.6)
    return y


def display_pct(share):
    """Round the manuscript's hundredths of a percent half-up to tenths."""
    percent = Decimal(str(share)) * 100
    hundredths = percent.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return str(hundredths.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def panel_matrix(ax, values):
    """Draw editable fitted values and their across-fit summary."""
    y = label_rows(ax, summary=True)
    lo = values.min(axis=0)
    hi = values.max(axis=0)
    colors = [color for _, _, color in SHARE_COLS]

    for i, yy in enumerate(y):
        for j, color in enumerate(colors):
            frac = (values[i, j] - lo[j]) / max(hi[j] - lo[j], 1e-9)
            alpha = 0.15 + 0.55 * frac
            ax.add_patch(Rectangle((j - 0.47, yy - 0.38), 0.94, 0.76,
                                   facecolor=to_rgba(color, alpha),
                                   edgecolor="none", zorder=1))
            ax.text(j, yy, display_pct(values[i, j]), ha="center", va="center",
                    fontsize=S.FS_ANNOT, color=INK, zorder=3)

    ax.axhline(-0.5, color=MUTED, lw=0.7, zorder=2)
    for j, (mean, sd) in enumerate(zip(values.mean(axis=0), values.std(axis=0, ddof=1))):
        ax.text(j, -1, f"{display_pct(mean)} ± {display_pct(sd)}", ha="center", va="center",
                fontsize=S.FS_ANNOT, fontweight="bold", color=INK, zorder=3)

    # Separate seed perturbations from parameter perturbations.
    ax.axhline(3.5, color=MUTED, lw=0.7, zorder=2)
    ax.set_xlim(-1.15, 2.55)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([label for _, label, _ in SHARE_COLS])
    for tick, color in zip(ax.xaxis.get_ticklabels(), colors):
        tick.set_color(color)
    ax.set_xlabel("Mean support share (%)", fontsize=S.FS_AXIS)
    clean_axes(ax)


def panel_effect(ax, df, est, lo, hi, xlabel, xlim, marker="o", color=BLUE):
    """One estimand per small multiple; all coordinates are percentage points."""
    y = label_rows(ax)
    for yy, (_, row) in zip(y, df.iterrows()):
        estimate = 100.0 * float(row[est])
        lower = 100.0 * float(row[lo])
        upper = 100.0 * float(row[hi])
        ax.plot([lower, upper], [yy, yy], color=color, lw=1.35,
                solid_capstyle="butt", zorder=2)
        ax.plot(estimate, yy, marker=marker, ms=5.2, mfc=color,
                mec="white", mew=0.7, zorder=3)
    ax.axvline(0, color=INK, lw=0.75, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=S.FS_AXIS)
    clean_axes(ax)


@plt.rc_context()
def main():
    shares, chain, season = load_data()

    fig = new_fig(86)
    # Keep the manuscript's preferred font explicit in editable SVG text.
    plt.rcParams["font.family"] = plt.rcParams["font.sans-serif"]
    plt.rcParams["axes.unicode_minus"] = True
    gs = fig.add_gridspec(2, 2, left=0.14, right=0.975, bottom=0.17,
                          top=0.90, wspace=0.40, hspace=0.62,
                          height_ratios=[9.2, 8.2],
                          width_ratios=[1, 1])
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, 0])
    d = fig.add_subplot(gs[1, 1])

    panel_matrix(a, shares)
    panel_effect(b, chain, "excess", "excess_lo", "excess_hi",
                 "Chain excess (percentage points)", (0.0, 2.65), marker="o",
                 color=BLUE)
    b.set_ylim(a.get_ylim())
    panel_effect(c, chain, "fwd_minus_bwd", "fwd_minus_bwd_lo",
                 "fwd_minus_bwd_hi", "Forward − backward (percentage points)",
                 (0.0, 2.65), marker="D", color=ORANGE)
    panel_effect(d, season, "dU", "dU_lo", "dU_hi",
                 "Flood − dry U difference (percentage points)", (0.0, 11.0),
                 marker="o", color=BLUE)

    add_heading(fig, a, "a", "Support shares by fit")
    add_heading(fig, b, "b", "Sequence excess")
    add_heading(fig, c, "c", "Forward versus backward")
    add_heading(fig, d, "d", "Seasonal U difference")
    finish(fig, "SF7")


if __name__ == "__main__":
    main()
