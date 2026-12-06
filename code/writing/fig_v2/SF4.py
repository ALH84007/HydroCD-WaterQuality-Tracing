"""Supplementary Fig. 4 | Learned versus fixed upstream-selection rules.

The figure uses the event-level anomaly ranks from the candidate-rule audit.
Lower normalized anomaly rank means that the selected upstream candidate has
stronger observed support. Therefore ``rank_fixed - rank_learned`` is positive
when the learned rule performs better than the fixed rule.

B0 minimizes direct along-channel distance. B1 (nearest admissible) minimizes
the feasible lag among observed candidates, with exact travel time breaking
ties. Panel c uses the original nearest-admissible audit's site-clustered
interval for the events on which B1 and the learned rule select different sites.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from sf_common import BLUE, GREEN, INK, MUTED, ORANGE, PURPLE, ROOT, S
from sf_common import add_heading, clean_axes, finish, new_fig, read
from publication_layout import slot_axes


CAND = ROOT / "draft" / "SI" / "data" / "expAB" / "candidate_b0_b2"
EVENTS = CAND / "work" / "table_03_five_rules_events.csv"
PAIRED = CAND / "table_04_paired_differences.csv"
REACHABLE_MARGINS = CAND.parent / "table_edge_lag_reachable_margins.csv"


RULES = [
    ("b1_traveltime", "Nearest\nadmissible", "rank_b1_check", GREEN),
    ("b0", "Minimum channel\ndistance", "rank_b0", BLUE),
    ("b2", "Prewhitened\ncorrelation", "rank_b2", PURPLE),
]


def paired_rows(paired):
    """Read all-event, site-clustered paired estimates for panel a."""
    out = []
    for code, label, _, colour in RULES:
        q = paired[(paired.stratum == "all") &
                   (paired.rule_a == code) &
                   (paired.rule_b == "model")]
        if q.empty:
            raise ValueError(f"No paired estimate found for {code}")
        r = q.iloc[0]
        out.append({"label": label,
                    "est": float(r.mean_paired_difference),
                    "lo": float(r.ci_low), "hi": float(r.ci_high),
                    "colour": colour, "n_events": int(r.n_events),
                    "n_sites": int(r.n_sections)})
    return out


def outcome_rows(events):
    """Count event-level learned-better/tie/learned-worse outcomes."""
    rows = []
    for _, label, rank_col, _ in RULES:
        x = events[["rank_model", rank_col]].dropna().copy()
        delta = x[rank_col].to_numpy(float) - x["rank_model"].to_numpy(float)
        tol = 1e-12
        counts = np.array([
            np.count_nonzero(delta > tol),
            np.count_nonzero(np.isclose(delta, 0.0, rtol=0.0, atol=tol)),
            np.count_nonzero(delta < -tol),
        ], dtype=int)
        rows.append({"label": label, "counts": counts, "n": int(len(delta))})
    return rows


def discordant_ranks(events, margins):
    """Select disagreements by station identity and verify the archived estimate."""
    if events[["model_pick", "b1_pick_check"]].isna().any().any():
        raise ValueError("Both rules must identify a selected station at every evaluable event.")
    discordant = events[events.b1_pick_check.ne(events.model_pick)]
    delta = (discordant.rank_b1_check - discordant.rank_model).to_numpy(float)
    match = margins[(margins.stratum == "agreement") &
                    (margins.group == "rules disagree") &
                    (margins.comparison == "model minus travel-time")]
    if len(match) != 1:
        raise ValueError("Expected one archived estimate for B1 and learned disagreements.")
    row = match.iloc[0]
    if (len(delta) != row.n_events or discordant.target_station_id.nunique() != row.n_sections
            or not np.isfinite(delta).all()
            or not np.isclose(delta.mean(), -row.mean_paired_difference, atol=1e-12, rtol=0)):
        raise ValueError("The discordant event data do not reproduce the archived paired estimate.")
    # The original audit uses the opposite sign. Reverse the interval's bounds.
    ci = (-float(row.ci_high_section), -float(row.ci_low_section))
    return delta, ci, int(row.n_sections)


def plot_effects(ax, rows):
    y = np.arange(len(rows))[::-1]
    for yy, row in zip(y, rows):
        ax.plot([row["lo"], row["hi"]], [yy, yy], color=row["colour"],
                lw=1.7, solid_capstyle="butt", zorder=3)
        ax.plot(row["est"], yy, "o", ms=5.6, mfc=row["colour"],
                mec="white", mew=0.85, zorder=4)

    ax.axvline(0.0, color=INK, lw=0.85, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=S.FS_TICK)
    ax.set_xlim(-0.004, 0.045)
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.set_xlabel("Fixed-rule rank − learned rank", fontsize=S.FS_AXIS,
                  fontweight="normal")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: f"{x:.2f}"))
    ax.grid(axis="x", color="#E5E5E5", lw=0.55, zorder=0)
    clean_axes(ax, keep=("left", "bottom"))


def plot_outcomes(ax, rows):
    colours = [BLUE, "#C9C9C9", ORANGE]
    labels = ["Learned better", "Same rank", "Learned worse"]
    y = np.arange(len(rows))
    left = np.zeros(len(rows), dtype=float)
    height = 0.45
    for j, (colour, label) in enumerate(zip(colours, labels)):
        values = np.array([100.0 * r["counts"][j] / r["n"] for r in rows])
        ax.barh(y, values, left=left, height=height, color=colour,
                edgecolor="white", linewidth=0.7, label=label, zorder=2)
        for yy, start, value in zip(y, left, values):
            centre = start + value / 2
            label_text = f"{value:.1f}%"
            if value < 14:
                # With the row order inverted, the top edge is yy - height/2.
                # Move edge labels slightly inward to keep them in the panel.
                x_shift = 5 if centre < 10 else (-5 if centre > 90 else 0)
                ax.annotate(label_text, (centre, yy - height / 2),
                            xytext=(x_shift, 4), textcoords="offset points",
                            ha="center", va="bottom", fontsize=S.FS_ANNOT,
                            color=colour, fontweight="bold", zorder=4,
                            arrowprops={"arrowstyle": "-", "color": colour, "lw": .65,
                                        "shrinkA": 1.2, "shrinkB": 0})
            else:
                ax.text(centre, yy, label_text, ha="center", va="center",
                        fontsize=S.FS_ANNOT, color=INK if j == 1 else "white",
                        fontweight="bold", zorder=3)
        left += values

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=S.FS_TICK)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.92, len(rows) - 0.55)
    ax.set_xlabel("Events (%)", fontsize=S.FS_AXIS, fontweight="normal")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: f"{x:.0f}"))
    ax.grid(axis="x", color="#E5E5E5", lw=0.55, zorder=0)
    # Keep the key above the bars, in the reserved heading gutter.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
              frameon=False, prop={"size": S.FS_ANNOT, "weight": "normal"},
              handlelength=1.0,
              columnspacing=0.8, handletextpad=0.35)
    ax.invert_yaxis()
    clean_axes(ax, keep=("left", "bottom"))


def plot_disagreements(ax, delta, ci):
    """Show the event distribution and the site-clustered CI of its mean."""
    bins = np.linspace(-1., 1., 21)
    counts, _ = np.histogram(delta, bins=bins)
    percentages = 100 * counts / len(delta)
    colours = [ORANGE if stop <= 0 else BLUE for stop in bins[1:]]
    ax.bar(bins[:-1], percentages, width=np.diff(bins), align="edge", color=colours,
           alpha=.59, edgecolor="white", linewidth=.55, zorder=2)
    ax.axvline(0, color=MUTED, ls="--", lw=.8, zorder=3)

    mean = float(delta.mean())
    ci_y = 1.16 * percentages.max()
    ax.errorbar(mean, ci_y, xerr=[[mean - ci[0]], [ci[1] - mean]],
                fmt="o", ms=4.5, color=BLUE, mfc=BLUE, mec="white",
                mew=.6, elinewidth=1.7, capsize=2.6, zorder=4)
    ax.annotate(f"Mean {mean:.4f}",
                (ci[1], ci_y), xytext=(7, 0), textcoords="offset points",
                ha="left", va="center", fontsize=S.FS_ANNOT, color=INK)
    ax.set(xlim=(-1, 1), ylim=(0, 1.44 * percentages.max()),
           xticks=[-1, -.5, 0, .5, 1], yticks=[0, 5, 10],
           ylabel="Events per bin (%)",
           xlabel="Nearest-admissible rank − learned rank (positive favours learned)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5E5E5", lw=.55)
    clean_axes(ax)


@plt.rc_context()
def main():
    events = read(EVENTS, dtype={"b1_pick_check": str, "model_pick": str})
    paired = read(PAIRED)
    rows_a = paired_rows(paired)
    rows_b = outcome_rows(events)
    delta, ci, n_sites = discordant_ranks(events, read(REACHABLE_MARGINS))

    fig = new_fig(116)
    a = slot_axes(fig, [.164, .58, .30, .285])
    b = slot_axes(fig, [.635, .58, .339, .285])
    c = slot_axes(fig, [.124, .13, .850, .254])

    plot_effects(a, rows_a)
    plot_outcomes(b, rows_b)
    plot_disagreements(c, delta, ci)

    add_heading(fig, a, "a", "Learned versus fixed")
    add_heading(fig, b, "b", "Rank outcomes")
    add_heading(fig, c, "c", "Discordant site selections")
    print(f"Panel c: {len(delta):,} events at {n_sites} sites, "
          f"mean {delta.mean():.4f}, site-clustered 95% CI {ci[0]:.4f}–{ci[1]:.4f}")
    finish(fig, "SF4")


if __name__ == "__main__":
    main()
