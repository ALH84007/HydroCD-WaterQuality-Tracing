"""Fig. 3 | Following support up the channel.

Built to the Nature sub-journal specification of 2026-08-15: 183 mm double
column, Arial 8-10 pt, editable text in SVG and PDF, PNG at 600 dpi. The map
uses one river-network blue; station roles use green, red and yellow. Laid out
directly with `fig.add_axes`, as Fig. 4 is, rather than through the solver in
`style.py`.

A different form in every panel, chosen for the quantity it carries:
    a   a cumulative count against depth, observed against the permuted
        expectation and its spread. Log count axis, six positions.
    b   five permutation controls on one signed axis, with the zero rule
        carrying the panel.
    c   a vertical interval dot plot: p10--p90 ranges, IQR bands and median
        points for one link and for chains of two to six links.
    d   a worked branched trace, led by a Shanxi prefecture map, with a larger
        China locator, one river-network layer, a three-colour station key and
        the NH3-N record below.

Every number drawn, with its file:
    a  observed 5,044 / 556 / 138 / 31 / 10 / 5 at depth >= 1 .. 6, longest 6
                        expAB/chains/table_window_placebo.csv (row: admissible)
                        expAB/chains/table_chain_length_distribution.csv
       permuted mean and 2.5-97.5 percentile at depth >= 1 .. 5, 500 replicates
                        expAB/chains/table_null_replicates.csv
                        (C1_dominant_upstream, N1_month_stratified)
       10,432 eligible onsets
                        expAB/chains/table_window_placebo.csv
    b  no conditioning           +0.0144 [+0.0080, +0.0215]
                        expAB/chains/table_excess_overall.csv
       antecedent precipitation  +0.0110 [+0.0054, +0.0168]
       backward window           -0.0073 [-0.0130, -0.0016]
                        expAB/chains_precip/table_excess_overall_apcp.csv
       antecedent discharge      +0.0135 [+0.0075, +0.0203]
                        expAB/chains_discharge/table_excess_overall_q.csv
       both jointly              +0.0085 [+0.0037, +0.0137]
                        expAB/chains_discharge/table_excess_overall_pq.csv
       forward minus backward    +0.0183 [+0.0107, +0.0264]
                        expAB/chains_precip/CHAINS_PRECIP_SUMMARY.md, sec. 6
    d  selected chain 677 -> 664 -> 639; four candidate sections 677, 684,
       689 and 715; NH3-N series from the real case record
                         data/real/stations_info.csv
                         data/real/water_quality.parquet
                         data/geo/admin/gadm41_CHN_{1,2}.shp
    c  median 140 h [136, 144] from the immediate upstream neighbour,
       256 h [236, 272] from the head of the chain, 84.7% beyond 168 h,
       longest 728 h
                        expAB/chain_leadtime/table_cumulative_vs_single.csv
       quantiles of both distributions, and the median by number of links
                        expAB/chain_leadtime/table_cumulative_lead.csv
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG = Path(__file__).resolve().parent
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"
CHAINS = EXPAB / "chains"
PRECIP = EXPAB / "chains_precip"
DISCH = EXPAB / "chains_discharge"
LEAD = EXPAB / "chain_leadtime"
RELIEF_CACHE = FIG / "cache" / "gebco_2025_china_albers_relief_v3.npz"
ADMIN_DIR = ROOT / "data" / "geo" / "admin"
ADMIN1_PATH = ADMIN_DIR / "gadm41_CHN_1.shp"
ADMIN2_PATH = ADMIN_DIR / "gadm41_CHN_2.shp"
TENLINE_PATH = ROOT / "data" / "geo" / "tenline" / "tenline.shp"
RIVER_GPKG = ROOT / "data" / "geo" / "river_network_varden.gpkg"
RIVERS_CN = FIG / "cache" / "rivers_s5_cn.gpkg"

# Use the same equal-area projection and relief cache as Fig. 1.  The locator
# and the local case map therefore share a geographic frame without drawing
# an illustrative or AI-generated terrain surface.
ALBERS = ("+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 "
          "+x_0=0 +y_0=0 +ellps=WGS84 +datum=WGS84 +units=m +no_defs")

# --------------------------------------------------------------------------
# typography and palette, from the specification of 2026-08-15

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.labelsize": 9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
})

BLUE_MAIN = "#3B82C4"
BLUE_SECONDARY = "#5A9BC8"
NEUTRAL_LIGHT = "#CFCECE"
NEUTRAL_MID = "#767676"
NEUTRAL_DARK = "#4D4D4D"
NEUTRAL_BLACK = "#272727"
RED_STRONG = "#C94B4B"

# panel b's five rows are one purple family: the four forward comparisons
# step from dark to light with how conditioned the permutation is, and the
# backward window reuses the family's darkest step (its open marker already
# sets it apart from the four forward comparisons).
PURPLE_FAMILY = ["#792A6F", "#A85195", "#BE83B9", "#D5AFD4"]
B_COLOR = PURPLE_FAMILY[0]

# One colour per chain depth (1 through 6), shared between panel a's bars
# and panel c's lead-time-by-depth plot. Chosen to stay clear of Fig4.py's
# palette (blue #3B82C4, teal #35A7A0, violet #8E63B0, orange #E69F00).
DEPTH_COLOR = ["#045275", "#089099", "#7CCBA2",
              "#F0746E", "#DC3977", "#7C1D6F"]


def _tint(hexcolor, frac=0.20):
    """The given colour blended toward white, for a band under a line."""
    r, g, b = mpl.colors.to_rgb(hexcolor)
    return mpl.colors.to_hex((1 - frac + frac * r,
                              1 - frac + frac * g,
                              1 - frac + frac * b))


# The river network is a single geographic layer. Three colours are reserved
# for station roles: green for the upstream path, red for the downstream onset,
# and yellow for other admissible upstream candidates.
STATION_FAMILY = ["#3EAE8A", "#D95F59", "#E7B65F"]
CANDIDATE_COLOR = STATION_FAMILY[2]
RIVER_COLOR = "#4F91B2"

def _mathtext_full_size():
    """Set a mathtext subscript at the size of the type around it.

    Matplotlib sets a subscript at 0.7 of its base, which puts the "3" of
    NH$_3$-N at 4.2 pt under an 8 pt title -- the only type in the figure
    below the 8 pt floor. The shrink factor is a module constant rather
    than an rcParam, so it is set here (same fix as writing/fig/Fig4.py
    and writing/fig/Fig5.py).
    """
    try:
        from matplotlib import _mathtext
    except Exception:                     # pragma: no cover
        return
    _mathtext.SHRINK_FACTOR = 1.0
    fn = getattr(mpl.mathtext.MathTextParser, "parse", None)
    if fn is not None and hasattr(fn, "cache_clear"):
        fn.cache_clear()


_mathtext_full_size()

FS_TICK = 8
FS_AXIS = 9
FS_LEAD = 10          # only where a label carries the panel's point
FS_LETTER = 10

# Match the compact height used by the other main figures.  The case map is
# given the visual weight that previously went to several small boxed maps.
# The negative layout offset trims the unused lower canvas margin while
# preserving all panel-to-panel distances in the drawing coordinates below.
W_IN, H_IN = 183 / 25.4, 133 / 25.4
Y_OFFSET = -0.75

N_ELIGIBLE_C1 = 10_432          # onsets whose support is dominantly upstream
N_ELIGIBLE_C2 = 19_494          # onsets with an upstream share at or above 0.3
CEILING_H = 168                 # the widest any one admissible relation can be


def read(path: Path, **kw) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig", **kw)
    d.columns = [c.lstrip("\ufeff") for c in d.columns]
    return d


def ax_in(fig, x, y, w, h):
    """An axes placed in inches from the lower-left corner of the canvas."""
    return fig.add_axes([x / W_IN, (y + Y_OFFSET) / H_IN,
                         w / W_IN, h / H_IN])


def head(fig, ch, text, x, y, gap=0.20):
    """A small bold lowercase panel letter and the line that follows it."""
    yy = (y + Y_OFFSET) / H_IN
    fig.text(x / W_IN, yy, ch, fontsize=FS_LETTER, fontweight="bold",
             ha="left", va="baseline", color=NEUTRAL_BLACK)
    fig.text((x + gap) / W_IN, yy, text, fontsize=FS_AXIS,
             ha="left", va="baseline", color=NEUTRAL_BLACK,
             fontweight="bold")


def subhead(fig, text, x, y, color=NEUTRAL_MID, fs=FS_TICK):
    fig.text(x / W_IN, (y + Y_OFFSET) / H_IN, text, fontsize=fs, ha="left",
             va="baseline", color=color)


def bare(ax, keep=("left", "bottom")):
    for k, sp in ax.spines.items():
        sp.set_visible(k in keep)
        sp.set_color(NEUTRAL_DARK)


# --------------------------------------------------------------------------
# a -- how far up the channel the chains run


def panel_a(ax):
    """Observed count at each depth against what permutation produces.

    A cumulative count rather than a histogram of exact lengths: the counts
    the manuscript states are cumulative, and the permutation table records
    the same cumulative statistic, so the two are drawn on one footing. The
    permuted band is the 2.5th to 97.5th percentile over 500 replicates that
    shuffle onset times within each section, preserving its rate and its
    seasonality; the replicates do not record a count past five links, so the
    permuted curve stops there and the observed one does not.
    """
    plac = read(CHAINS / "table_window_placebo.csv")
    row = plac[(plac["criterion"] == "C1_dominant_upstream")
               & plac["window"].str.startswith("admissible")].iloc[0]

    dist = read(CHAINS / "table_chain_length_distribution.csv")
    dist = dist[dist["criterion"] == "C1_dominant_upstream"]
    exact = dict(zip(dist["depth"], dist["n_onsets"]))
    obs = [int(sum(v for d, v in exact.items() if d >= k)) for k in range(1, 7)]
    assert obs[:5] == [int(row[f"n_depth_ge_{k}"]) for k in range(1, 6)]

    rep = read(CHAINS / "table_null_replicates.csv")
    rep = rep[(rep["criterion"] == "C1_dominant_upstream")
              & (rep["generator"] == "N1_month_stratified")]
    ks = np.arange(1, 6)
    nm = np.array([rep[f"n_depth_ge_{k}"].mean() for k in ks])
    nlo = np.array([np.percentile(rep[f"n_depth_ge_{k}"], 2.5) for k in ks])
    nhi = np.array([np.percentile(rep[f"n_depth_ge_{k}"], 97.5) for k in ks])

    x = np.arange(1, 7)
    ax.fill_between(ks, nlo, nhi, facecolor=NEUTRAL_LIGHT, edgecolor="none",
                    zorder=1)
    ax.bar(x, obs, width=0.55, color=DEPTH_COLOR, edgecolor="none",
           zorder=3)
    ax.plot(ks, nm, ls=(0, (3.2, 1.6)), lw=1.1, color=NEUTRAL_DARK, zorder=4)

    for xi, v in zip(x, obs):
        ax.annotate(f"{v:,}", xy=(xi, v), xytext=(0, 6.0),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=FS_TICK, color=NEUTRAL_BLACK, zorder=6)

    # key, in the corner neither curve reaches -- each bar's colour already
    # ties it to its x-axis depth, so only the permuted comparison needs one
    ax.add_patch(mpl.patches.Rectangle((4.15, 2.0e3), 0.57, 2.6e3,
                                       facecolor=NEUTRAL_LIGHT,
                                       edgecolor="none", zorder=5))
    ax.plot([4.15, 4.72], [3.0e3, 3.0e3], ls=(0, (3.2, 1.6)), lw=1.1,
            color=NEUTRAL_DARK, zorder=6)
    ax.text(4.85, 3.0e3, "Permuted", fontsize=FS_TICK,
            color=NEUTRAL_DARK, ha="left", va="center", zorder=6)

    ax.set_yscale("log")
    ax.set_ylim(1.0, 7.0e4)
    ax.set_xlim(0.62, 6.80)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in x], fontsize=FS_TICK)
    ax.set_yticks([1, 10, 100, 1000, 10000])
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_xlabel("Chain depth", fontsize=FS_AXIS)
    ax.set_ylabel("Onsets", fontsize=FS_AXIS)
    bare(ax)
    ax.tick_params(colors=NEUTRAL_BLACK)


# --------------------------------------------------------------------------
# b -- the excess over each time-shuffled comparison in turn

B_NAMES = ["Time shuffle", "Precipitation", "Discharge", "Joint"]


def b_values():
    """The five comparisons, each read from its own collation."""
    o = read(CHAINS / "table_excess_overall.csv")
    o = o[(o["criterion"] == "C1_dominant_upstream") & (o["depth_level"] == 2)
          & (o["generator"] == "N1_month_stratified")].iloc[0]

    p = read(PRECIP / "table_excess_overall_apcp.csv")
    p = p[(p["criterion"] == "C1_dominant_upstream") & (p["depth_level"] == 2)
          & (p["generator"] == "R5_month_x_precip")]
    pf = p[p["window"] == "admissible"].iloc[0]
    pb = p[p["window"] == "future"].iloc[0]

    q = read(DISCH / "table_excess_overall_q.csv")
    q = q[(q["criterion"] == "C1_dominant_upstream") & (q["depth_level"] == 2)
          & (q["generator"] == "Q2_month_x_discharge")
          & (q["window"] == "admissible")].iloc[0]

    j = read(DISCH / "table_excess_overall_pq.csv")
    j = j[(j["criterion"] == "C1_dominant_upstream") & (j["depth_level"] == 2)
          & (j["generator"] == "Q3_month_x_precip_x_discharge")
          & (j["window"] == "admissible")].iloc[0]

    def pack(r):
        return (float(r["excess"]), float(r["excess_lo"]),
                float(r["excess_hi"]), int(r["n_eligible"]))

    return [pack(o), pack(pf), pack(q), pack(j)], pack(pb)


def panel_b(ax):
    """Compact dot-and-whisker plot for time-shuffled comparisons.

    The four forward comparisons differ only in which measured covariates are
    preserved during the time shuffle. The fifth row uses the same window
    run backwards in time and is shown as a separate reference.
    """
    fwd, back = b_values()
    # Reserve a left label column inside the panel so the plain-language
    # comparison names do not run through the zero line or the estimates.
    # The labels are deliberately short so the estimate axis can occupy more
    # of the panel width.
    # Display probability differences as percentage points. The underlying
    # estimates remain fractions in the source tables.
    x0, x1 = -5.0, 3.2

    ax.axvspan(x0, 0.0, facecolor="#F4F4F4", edgecolor="none", zorder=0)
    ax.axvline(0.0, lw=1.2, color=NEUTRAL_BLACK, zorder=6)

    ys = [4.55, 3.55, 2.55, 1.55]
    for name, (e, lo, hi, n), y, c in zip(B_NAMES, fwd, ys, PURPLE_FAMILY):
        e, lo, hi = 100 * e, 100 * lo, 100 * hi
        ax.plot([lo, hi], [y, y], lw=1.35, color=c,
                solid_capstyle="butt", zorder=4)
        ax.plot([e], [y], "o", ms=4.8, mfc=c, mec="white", mew=0.75,
                ls="none", zorder=5)
        ax.text(x0, y, name, fontsize=FS_TICK, color=NEUTRAL_BLACK,
                ha="left", va="center", zorder=6)
        ax.text(x1, y + 0.15, f"+{e:.2f}", fontsize=FS_TICK,
                color=NEUTRAL_BLACK, ha="right", va="bottom", zorder=6)

    e, lo, hi, n = back
    e, lo, hi = 100 * e, 100 * lo, 100 * hi
    yb = 0.55
    ax.plot([lo, hi], [yb, yb], lw=1.35, color=B_COLOR,
            solid_capstyle="butt", zorder=4)
    ax.plot([e], [yb], "o", ms=4.8, mfc="white", mec=B_COLOR, mew=1.15,
            ls="none", zorder=5)
    ax.text(x0, yb, "Backward window",
            fontsize=FS_TICK, color=NEUTRAL_BLACK, ha="left", va="center",
            zorder=6)
    ax.text(x1, yb + 0.15, f"{e:.2f}".replace("-", "\u2212"),
            fontsize=FS_TICK, color=NEUTRAL_BLACK, ha="right", va="bottom",
            zorder=6)

    ax.set_ylim(-0.20, 5.05)
    ax.set_xlim(x0, x1)
    ax.set_yticks([])
    ax.set_xticks([-1.0, 0.0, 1.0, 2.0, 3.0])
    ax.set_xticklabels(["\u22121", "0", "1", "2", "3"],
                       fontsize=FS_TICK)
    ax.set_xlabel("Chain-ending excess (percentage points)",
                  fontsize=FS_TICK, labelpad=2)
    bare(ax, keep=("bottom",))
    ax.tick_params(colors=NEUTRAL_BLACK)


# --------------------------------------------------------------------------
# c -- where the chains of two links or more occur

C_GROUPS = [("strahler_band", "Strahler band"),
            ("basin", "Water-resource region"),
            ("waterbody", "Water body")]

C_RENAME = {"order<=3": "Order 3 and below", "order 4-6": "Order 4\u20136",
            "order>=7": "Order 7 and above",
            "NW-rivers": "Northwest rivers", "SE-rivers": "Southeast rivers",
            "SW-rivers": "Southwest rivers",
            "impounded": "Impounded", "riverine": "Flowing"}


def panel_c(ax):
    """Every stratum fixed in advance, resolved or not, on one rate axis.

    Each stratum is one pair: the rate permutation produces, open, and the
    rate observed, closed. A stratum whose interval on the difference clears
    zero is joined by a solid rule in blue; one whose interval covers zero is
    joined by a dashed neutral rule and its observed mark left open, so it is
    on the page and legible as unresolved rather than dropped.
    """
    # C1 (dominance-based), not C2: the main text's "Among the 10,432
    # upstream-dominant onsets... resolved in Strahler bands 4-6 and 7 and
    # above, at flowing reaches, and in the Liao, southeastern rivers,
    # Yangtze and Yellow regions" describes the C1 population this panel is
    # cited for. C2 (u_share >= 0.30, n = 19,494) gives a different pattern
    # of resolved strata and was being read here by mistake.
    d = read(CHAINS / "table_excess_by_stratum.csv")
    d = d[(d["criterion"] == "C1_dominant_upstream") & (d["depth_level"] == 2)
          & (d["generator"] == "N1_month_stratified")]

    x0, x1 = 0.0, 0.128
    lab_x = -0.0035          # right edge of the stratum names
    grp_x = -0.0560          # left edge of the group headers
    n_x = 0.134              # right edge of the section counts
    v_x = 0.142              # left edge of the verdict word

    rows, ys, heads = [], [], []
    y = 0.0
    for dim, title in reversed(C_GROUPS):
        g = d[d["dimension"] == dim].sort_values("excess")
        for _, r in g.iterrows():
            rows.append(r)
            ys.append(y)
            y += 1.0
        heads.append((y + 0.05, title))
        y += 1.55
    top = y - 1.55

    for r, yy in zip(rows, ys):
        ok = r["excess_verdict"] == "PASS"
        po, pn = float(r["p_obs"]), float(r["p_null"])
        col = BLUE_MAIN if ok else NEUTRAL_MID
        ax.plot([pn, po], [yy, yy], lw=1.4 if ok else 0.9, color=col,
                ls="-" if ok else (0, (2.4, 1.6)), zorder=3,
                solid_capstyle="butt")
        ax.plot([pn], [yy], "o", ms=3.8, mfc="white", mec=NEUTRAL_MID,
                mew=0.9, ls="none", zorder=4)
        ax.plot([po], [yy], "o", ms=4.8, mfc=col if ok else "white",
                mec=col, mew=1.1, ls="none", zorder=5)

        ax.text(lab_x, yy, C_RENAME.get(r["stratum"], r["stratum"]),
                fontsize=FS_TICK, color=NEUTRAL_BLACK, ha="right",
                va="center")
        ax.text(n_x, yy, f"{int(r['n_sections']):,}", fontsize=FS_TICK,
                color=NEUTRAL_MID, ha="right", va="center")
        if ok:
            ax.text(v_x, yy, "resolved", fontsize=FS_TICK, color=BLUE_MAIN,
                    ha="left", va="center")
        elif int(r["n_chain"]) < 5:
            ax.text(v_x, yy, "too few chains", fontsize=FS_TICK,
                    color=NEUTRAL_MID, ha="left", va="center")

    for yy, title in heads:
        ax.text(grp_x, yy, title, fontsize=FS_TICK, color=NEUTRAL_BLACK,
                ha="left", va="center", fontweight="bold")

    # key, above the panel
    ky = top + 1.5
    ax.text(n_x, ky, "Sections", fontsize=FS_TICK, color=NEUTRAL_MID,
            ha="right", va="center", clip_on=False)
    ax.plot([0.008], [ky], "o", ms=3.8, mfc="white", mec=NEUTRAL_MID,
            mew=0.9, ls="none", clip_on=False)
    ax.text(0.014, ky, "permuted", fontsize=FS_TICK, color=NEUTRAL_MID,
            ha="left", va="center")
    ax.plot([0.052], [ky], "o", ms=4.8, mfc=BLUE_MAIN, mec=BLUE_MAIN,
            mew=1.1, ls="none", clip_on=False)
    ax.text(0.058, ky, "observed", fontsize=FS_TICK, color=BLUE_MAIN,
            ha="left", va="center")

    ax.set_ylim(-1.1, top + 2.3)
    ax.set_xlim(x0, x1)
    ax.set_yticks([])
    ax.set_xticks([0.0, 0.04, 0.08, 0.12])
    ax.set_xticklabels(["0", "0.04", "0.08", "0.12"], fontsize=FS_TICK)
    ax.set_xlabel("Fraction of onsets ending a chain of two links or more",
                  fontsize=FS_AXIS)
    bare(ax, keep=("bottom",))
    ax.tick_params(colors=NEUTRAL_BLACK)


def panel_case_heatmap(ax):
    """A compact matrix of upstream-support shares for the worked chain.

    Rows are the two receiver onsets and columns are the admissible candidate
    groups.  The three alternatives at Wangzhuangqiaonan are intentionally
    combined because the available event record does not resolve their shares
    separately.  Grey cells are structurally unavailable, not zero-valued
    observations.
    """
    from matplotlib.colors import LinearSegmentedColormap

    # Wangzhuangqiaonan receives support from Nanyao and the other three
    # admissible candidates; Shangpingwang receives support from Wangzhuang.
    values = np.array([[0.911224, 0.088776, np.nan],
                       [np.nan, np.nan, 1.0]])
    cmap = LinearSegmentedColormap.from_list(
        "support_blue", ["#EEF5F8", "#A9CDE0", BLUE_MAIN])
    masked = np.ma.masked_invalid(values)
    ax.imshow(masked, cmap=cmap, vmin=0, vmax=1, aspect="auto",
              interpolation="nearest", zorder=1)

    # Structural gaps are deliberately pale rather than left as white holes.
    for i, j in zip(*np.where(np.isnan(values))):
        ax.add_patch(mpl.patches.Rectangle(
            (j - 0.5, i - 0.5), 1, 1, facecolor="#F1F3F3",
            edgecolor="white", linewidth=1.0, zorder=2))
    ax.set_xticks(np.arange(-0.5, values.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, values.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Nanyao", "other", "Wangz."],
                       fontsize=6.1, linespacing=1.0)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Wangzhuang", "Shangping"], fontsize=5.8)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{100 * v:.1f}%", ha="center", va="center",
                    fontsize=6.8, color="white" if v > 0.55 else NEUTRAL_BLACK,
                    fontweight="bold" if v > 0.55 else "normal", zorder=4)

    ax.set_title("U share", fontsize=7.0, loc="left",
                 pad=2, color=NEUTRAL_BLACK)
    ax.set_xlabel("Admissible group", fontsize=6.2, labelpad=1)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.tick_params(axis="y", length=0, pad=2)
    # Maps and the matrix are graphic elements rather than statistical axes;
    # leaving their perimeter open gives the same quiet treatment as Fig. 1b.
    for sp in ax.spines.values():
        sp.set_visible(False)


CASE_IDS = [677, 684, 689, 715, 664, 639]
CASE_NAME = {677: "Nanyao", 684: "Anguqiao", 689: "Beiyukou",
             715: "Hanwucun", 664: "Wangzhuangqiaonan", 639: "Shangpingwang"}
SELECTED_IDS = {677, 664, 639}
CASE_COLOR = {sid: (BLUE_MAIN if sid in SELECTED_IDS else NEUTRAL_MID)
              for sid in CASE_IDS}
CHAIN_COLOR = {677: STATION_FAMILY[0], 664: STATION_FAMILY[0],
               639: STATION_FAMILY[1]}


def panel_case_map(ax):
    """Local DEM view of the selected cross-city chain.

    Administrative context is drawn from GADM separately in the China and
    Shanxi panels.  This map is intentionally quiet: it carries the actual
    terrain, mapped river hierarchy, four admissible upstream sections and
    the highest-support illustrative branch, while the topology panel carries
    names and support values.
    """
    import geopandas as gpd
    from shapely.geometry import box

    st = read(ROOT / "data" / "real" / "stations_info.csv")
    st = st[st.station_id.isin(CASE_IDS)].set_index("station_id")
    st_geo = gpd.GeoDataFrame(
        st, geometry=gpd.points_from_xy(st.longitude, st.latitude),
        crs="EPSG:4326").to_crs(ALBERS)
    riv = gpd.read_file(RIVER_GPKG, layer="centerline",
                        bbox=(111.05, 35.45, 112.55, 37.72),
                        columns=["strahler_order"]).to_crs(ALBERS)
    local_box = (gpd.GeoSeries([box(111.05, 35.45, 112.55, 37.72)],
                               crs="EPSG:4326")
                 .to_crs(ALBERS).total_bounds)

    # GADM level 2 is the prefecture-city level in China.  Only the four
    # cities represented by the candidate sections are shown at this scale.
    cities = gpd.read_file(ADMIN2_PATH)
    cities = cities[(cities["GID_0"] == "CHN") &
                    (cities["NAME_1"] == "Shanxi")].to_crs(ALBERS)
    shown = {"Luliang", "Jinzhong", "Linfen", "Taiyuan"}
    for _, row in cities.iterrows():
        name = row["NAME_2"]
        if name not in shown:
            continue
        selected_city = name in {"Luliang", "Jinzhong", "Linfen"}
        gpd.GeoSeries([row.geometry], crs=ALBERS).plot(
            ax=ax, facecolor="#EAF1F5" if selected_city else "#F3F5F6",
            edgecolor=BLUE_MAIN if selected_city else "#AAB5BA",
            linewidth=0.75 if selected_city else 0.45, alpha=0.72, zorder=0.6)

    if RELIEF_CACHE.exists():
        z = np.load(RELIEF_CACHE)
        ax.imshow(z["rgba"], extent=tuple(z["extent"]), origin="lower",
                  interpolation="bilinear", alpha=0.72, zorder=0,
                  rasterized=True)

    for order, col, lw in ((5, "#E8EDF0", 0.45), (6, "#D9E2E6", 0.75),
                           (7, "#C8D4D9", 1.35)):
        g = riv[riv.strahler_order == order]
        if len(g):
            g.plot(ax=ax, color=col, linewidth=lw, zorder=1.5)

    x, y = st_geo.geometry.x, st_geo.geometry.y
    edges = [(677, 664, BLUE_MAIN, 2.0, 0.08, "-"),
             (684, 664, "#AEB7BC", 0.75, -0.07, (0, (2.2, 1.6))),
             (689, 664, "#AEB7BC", 0.75, -0.11, (0, (2.2, 1.6))),
             (715, 664, "#AEB7BC", 0.75, -0.15, (0, (2.2, 1.6))),
             (664, 639, BLUE_MAIN, 2.0, 0.05, "-")]
    for a, b, col, lw, rad, ls in edges:
        ax.annotate("", xy=(x[b], y[b]), xytext=(x[a], y[a]),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=7,
                                    connectionstyle=f"arc3,rad={rad}",
                                    color=col, lw=lw, ls=ls,
                                    shrinkA=5, shrinkB=5), zorder=4)

    order_label = {677: "1", 664: "2", 639: "3"}
    for sid in CASE_IDS:
        selected = sid in SELECTED_IDS
        ax.plot(x[sid], y[sid], "o", ms=5.8,
                mfc=BLUE_MAIN if selected else "white",
                mec=BLUE_MAIN if selected else NEUTRAL_MID,
                mew=1.0, zorder=6)
        if selected:
            ax.text(x[sid], y[sid], order_label[sid], ha="center",
                    va="center", fontsize=6.2, color="white",
                    fontweight="bold", zorder=7)

    # Station names and city labels are readable in the locator and topology
    # panels; keeping them off the DEM avoids covering the river hierarchy.
    bx0, by0, bx1, by1 = local_box
    ax.text(bx0 + 0.04 * (bx1 - bx0), by1 - 0.035 * (by1 - by0),
            "selected chain", fontsize=6.7, color=BLUE_MAIN,
            ha="left", va="top", zorder=7)

    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(bx0, bx1)
    ax.set_ylim(by0, by1)
    ax.set_aspect("equal", adjustable="box")


def panel_case_locator(ax):
    """China-scale locator highlighting Shanxi Province."""
    import geopandas as gpd

    st = read(ROOT / "data" / "real" / "stations_info.csv")
    st = st[st.station_id.isin(CASE_IDS)]
    st_geo = gpd.GeoDataFrame(
        st, geometry=gpd.points_from_xy(st.longitude, st.latitude),
        crs="EPSG:4326").to_crs(ALBERS)
    admin1 = gpd.read_file(ADMIN1_PATH)
    admin1 = admin1[admin1["GID_0"] == "CHN"].to_crs(ALBERS)
    # The China-scale locator is geographic context, not the analytical map.
    # Simplify its administrative outlines before keeping them as SVG paths;
    # the enlarged Shanxi map below retains the detailed boundary geometry.
    admin1["geometry"] = admin1.geometry.simplify(5000)
    ax.set_axis_off()
    # Reuse the Fig. 1 neutral relief and the simplified Strahler network so
    # the locator carries geographic structure without the dense station
    # layer used in the national monitoring map.
    if RELIEF_CACHE.exists():
        z = np.load(RELIEF_CACHE)
        ax.imshow(z["rgba"], extent=tuple(z["extent"]), origin="lower",
                  interpolation="bilinear", alpha=0.68, zorder=0,
                  rasterized=True)
    admin1.plot(ax=ax, facecolor="#F5F7F8", alpha=0.14,
                edgecolor="#AEBCC0", linewidth=0.28, zorder=1)
    shanxi = admin1[admin1["NAME_1"] == "Shanxi"]
    shanxi.plot(ax=ax, facecolor="#F0E6D2", alpha=0.76,
                edgecolor="#C79B4D", linewidth=0.68, zorder=2)
    if RIVERS_CN.exists():
        riv_cn = gpd.read_file(
            RIVERS_CN, layer="rivers_s5_cn",
            columns=["strahler_order"]).to_crs(ALBERS)
        riv_cn["strahler_order"] = pd.to_numeric(
            riv_cn["strahler_order"], errors="coerce").fillna(5).astype(int)
        river_styles = ((5, "#B8D7E0", 0.20, 0.45),
                        (6, "#91C1D0", 0.30, 0.54),
                        (7, "#6CA7BC", 0.42, 0.64),
                        (8, "#4F91B2", 0.60, 0.75),
                        (9, "#3B7898", 0.76, 0.86),
                        (10, "#2F607E", 0.95, 0.96))
        for order, col, lw, alpha in river_styles:
            part = riv_cn[riv_cn["strahler_order"] == order]
            if len(part):
                # Keep even the dense locator network as editable SVG paths;
                # the optional relief image remains a fixed raster layer.
                part.plot(ax=ax, color=col, linewidth=lw, alpha=alpha,
                          zorder=2.2)
    shanxi.boundary.plot(ax=ax, color=BLUE_MAIN, linewidth=0.70,
                         zorder=3)
    ax.plot(st_geo.geometry.x.mean(), st_geo.geometry.y.mean(), marker="o",
            ms=2.8, mfc=CHAIN_COLOR[677], mec="white", mew=0.45, zorder=5)
    extent = tuple(admin1.total_bounds)
    # The label is placed in the eastern whitespace so it does not cover the
    # relief or the river hierarchy.
    p = shanxi.geometry.iloc[0].representative_point()
    # Reserve a narrow sea-side strip on the right for the conventional
    # ten-dash inset, so the mainland outline remains unobscured.
    xspan = extent[2] - extent[0]
    ax.set_xlim(extent[0] - 0.015 * xspan,
                extent[2] + 0.16 * xspan)
    ax.set_ylim(extent[1], extent[3])
    if TENLINE_PATH.exists():
        tenline = (gpd.read_file(TENLINE_PATH)
                   .set_crs("EPSG:4490", allow_override=True)
                   .to_crs(ALBERS))
        ins = ax.inset_axes([0.80, 0.02, 0.18, 0.34])
        ins.set_facecolor("white")
        admin1.plot(ax=ins, facecolor="#F5F7F8", edgecolor="#C5CED1",
                    linewidth=0.17, zorder=1)
        tenline.plot(ax=ins, color=NEUTRAL_DARK, linewidth=0.55, zorder=3)
        tx0, ty0, tx1, ty1 = tenline.total_bounds
        ins.set_xlim(tx0 - 1.4e5, tx1 + 1.4e5)
        ins.set_ylim(ty0 - 1.4e5, ty1 + 2.2e5)
        ins.set_aspect("equal", adjustable="box")
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_visible(True)
            sp.set_color("#B8C1C4")
            sp.set_linewidth(0.45)
    ax.text(extent[2] + 0.025 * xspan, p.y, "Shanxi", fontsize=FS_TICK,
            color=NEUTRAL_BLACK, ha="left", va="center",
            fontweight="bold", zorder=6, clip_on=False)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def panel_tenline(ax):
    """Small South-China-Sea locator kept outside the mainland map."""
    import geopandas as gpd

    ax.set_axis_off()
    if not TENLINE_PATH.exists():
        return
    admin1_geo = gpd.read_file(ADMIN1_PATH).to_crs("EPSG:4326")
    tenline = gpd.read_file(TENLINE_PATH)
    if tenline.crs is None:
        tenline = tenline.set_crs("EPSG:4490", allow_override=True)
    tenline = tenline.to_crs("EPSG:4326")
    admin1_geo.plot(ax=ax, facecolor="#F5F7F8", edgecolor="#C5CED1",
                    linewidth=0.18, zorder=1)
    tenline.plot(ax=ax, color=NEUTRAL_DARK, linewidth=0.62, zorder=3)
    tx0, ty0, tx1, ty1 = tenline.total_bounds
    ax.set_xlim(tx0 - 1.5, tx1 + 1.5)
    ax.set_ylim(max(0.0, ty0 - 1.5), ty1 + 1.5)
    ax.set_aspect("equal", adjustable="box")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#B8C1C4")
        sp.set_linewidth(0.45)


def add_locator_zoom_connectors(fig, locator_ax, province_ax):
    """Connect the highlighted Shanxi locator to the enlarged province map."""
    import geopandas as gpd
    from matplotlib.patches import ConnectionPatch

    admin1 = gpd.read_file(ADMIN1_PATH)
    shanxi = admin1[(admin1["GID_0"] == "CHN") &
                    (admin1["NAME_1"] == "Shanxi")]
    if shanxi.empty:
        return
    geom = shanxi.to_crs(ALBERS).geometry.iloc[0]
    # Use actual points on the province boundary rather than the middle of
    # its bounding box; the latter can lie outside an irregular polygon.
    boundary = geom.boundary
    if boundary.geom_type == "LineString":
        boundary_coords = list(boundary.coords)
    else:
        boundary_coords = [xy for part in boundary.geoms
                           for xy in part.coords]
    north = max(boundary_coords, key=lambda xy: xy[1])
    south = min(boundary_coords, key=lambda xy: xy[1])

    # Use the same geographic points in both axes.  The locator is a map in
    # the same Albers projection as the enlarged province map, so the two
    # rules should leave the highlighted province at its north and south
    # bounds and arrive at those exact bounds in the zoomed panel.
    links = [(north, north), (south, south)]
    for src, dst in links:
        con = ConnectionPatch(
            xyA=src, coordsA=locator_ax.transData,
            xyB=dst, coordsB=province_ax.transData,
            color="#8D989C", lw=0.55, ls=(0, (2.2, 1.7)),
            zorder=20, clip_on=False)
        fig.add_artist(con)


def panel_station_key(ax, horizontal=False):
    """Three-colour point key for the worked trace.

    The key is horizontal when it sits above the case map.  Keeping the
    labels on one line lets the map carry the geographic story without a
    second legend block underneath it.
    """
    ax.set_axis_off()
    entries = (("selected U path", CHAIN_COLOR[677]),
               ("downstream onset", CHAIN_COLOR[639]),
               ("other candidates", CANDIDATE_COLOR))
    if horizontal:
        ys = (0.83, 0.50, 0.17)
        for yy, (name, col) in zip(ys, entries):
            ax.plot(0.05, yy, marker="o", ms=4.2,
                    mfc=col, mec="white", mew=0.55,
                    transform=ax.transAxes, clip_on=False)
            ax.text(0.16, yy, name, transform=ax.transAxes,
                    ha="left", va="center", fontsize=FS_TICK,
                    color=NEUTRAL_BLACK)
        return
    ax.text(0.0, 0.98, "Station roles", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.0, color=NEUTRAL_DARK,
            fontweight="bold")
    for i, (name, col) in enumerate(entries):
        yy = 0.73 - 0.28 * i
        ax.plot(0.08, yy, marker="o", ms=4.2,
                mfc=col, mec="white", mew=0.55,
                transform=ax.transAxes, clip_on=False)
        ax.text(0.19, yy, name, transform=ax.transAxes,
                ha="left", va="center", fontsize=5.0,
                color=NEUTRAL_BLACK)


def panel_selection_branch(ax):
    """Candidate-upstream relation at the stations' observed positions.

    Unlike an abstract fan diagram, the six nodes retain their relative
    longitude/latitude positions from the Shanxi map.  The straight segments
    therefore show the candidate relations without implying that they are
    river geometries.
    """
    ax.set_axis_off()
    station_xy = {
        677: (111.8639, 37.0611),  # selected upstream
        684: (111.9775, 37.2579),
        689: (112.0382, 37.5055),
        715: (112.3147, 37.4650),
        664: (111.6826, 36.6692),  # receiving node
        639: (111.2948, 35.6458),  # downstream onset
    }
    arr = np.asarray(list(station_xy.values()), dtype=float)
    lo, hi = arr.min(axis=0), arr.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    # Use the same normalized positions as the map, with a small breathing
    # margin for point markers in this narrow vertical panel.
    pos = {sid: (0.10 + 0.80 * (xy[0] - lo[0]) / span[0],
                 0.08 + 0.84 * (xy[1] - lo[1]) / span[1])
           for sid, xy in station_xy.items()}
    target = pos[664]
    for sid in (677, 684, 689, 715):
        selected = sid == 677
        col = CHAIN_COLOR[677] if selected else CANDIDATE_COLOR
        x0, y0 = pos[sid]
        ax.plot([x0, target[0]], [y0, target[1]],
                color=col if selected else "#9AA5A8",
                lw=1.45 if selected else 0.72,
                ls="-" if selected else (0, (2.0, 1.3)),
                solid_capstyle="round", zorder=1)
    # This is the observed downstream link in the station relation graph;
    # the geographic map below still carries the actual river geometry.
    ax.plot([target[0], pos[639][0]], [target[1], pos[639][1]],
            color=CHAIN_COLOR[664], lw=1.45,
            solid_capstyle="round", zorder=2)
    for sid in (684, 689, 715):
        ax.plot(*pos[sid], marker="o", ms=3.0, mfc=CANDIDATE_COLOR,
                mec="white", mew=0.55, zorder=3)
    ax.plot(*pos[677], marker="o", ms=3.4, mfc=CHAIN_COLOR[677],
            mec="white", mew=0.60, zorder=4)
    ax.plot(*pos[664], marker="o", ms=3.4, mfc=CHAIN_COLOR[664],
            mec="white", mew=0.60, zorder=4)
    ax.plot(*pos[639], marker="o", ms=3.2, mfc=CHAIN_COLOR[639],
            mec="white", mew=0.60, zorder=4)


def _river_chain_segments(riv, station_points, pairs, province_geom):
    """Return actual network reaches along each selected station pair.

    The cached river layer is made of short connected reaches.  A weighted
    endpoint graph lets the figure follow those reaches instead of drawing a
    straight arrow across the map.  The returned geometries are clipped to
    Shanxi before plotting.
    """
    import networkx as nx
    from shapely.geometry import LineString

    graph = nx.Graph()
    edge_geom = {}
    for _, row in riv.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        parts = list(geom.geoms) if geom.geom_type == "MultiLineString" else [geom]
        for part in parts:
            coords = list(part.coords)
            if len(coords) < 2:
                continue
            a = tuple(round(float(v), 3) for v in coords[0])
            b = tuple(round(float(v), 3) for v in coords[-1])
            if a == b:
                continue
            length = float(part.length)
            # Keep the shortest duplicate edge; duplicate reaches otherwise
            # make the graph choose a geometrically identical but arbitrary
            # path.
            if graph.has_edge(a, b) and graph[a][b]["weight"] <= length:
                continue
            graph.add_edge(a, b, weight=length)
            edge_geom[(a, b)] = part
            edge_geom[(b, a)] = part

    nearest = {}
    for sid, point in station_points.items():
        distances = riv.geometry.distance(point)
        if distances.empty:
            continue
        idx = distances.idxmin()
        geom = riv.loc[idx].geometry
        parts = list(geom.geoms) if geom.geom_type == "MultiLineString" else [geom]
        part = min(parts, key=lambda g: g.distance(point))
        coords = list(part.coords)
        nearest[sid] = (tuple(round(float(v), 3) for v in coords[0]),
                        tuple(round(float(v), 3) for v in coords[-1]))

    result = {pair: [] for pair in pairs}
    for pair in pairs:
        if pair[0] not in nearest or pair[1] not in nearest:
            continue
        best = None
        for start in nearest[pair[0]]:
            for end in nearest[pair[1]]:
                try:
                    nodes = nx.shortest_path(graph, start, end, weight="weight")
                    length = nx.path_weight(graph, nodes, weight="weight")
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
                if best is None or length < best[0]:
                    best = (length, nodes)
        if best is None:
            continue
        _, nodes = best
        for a, b in zip(nodes[:-1], nodes[1:]):
            geom = edge_geom.get((a, b))
            if geom is None:
                geom = LineString([a, b])
            clipped = geom.intersection(province_geom)
            if clipped is not None and not clipped.is_empty:
                result[pair].append(clipped)
    return result


def panel_case_province(ax):
    """Shanxi prefecture map with the river network and station roles."""
    import geopandas as gpd

    st = read(ROOT / "data" / "real" / "stations_info.csv")
    st = st[st.station_id.isin(CASE_IDS)]
    st_geo = gpd.GeoDataFrame(
        st, geometry=gpd.points_from_xy(st.longitude, st.latitude),
        crs="EPSG:4326").to_crs(ALBERS)
    cities = gpd.read_file(ADMIN2_PATH)
    cities = cities[(cities["GID_0"] == "CHN") &
                    (cities["NAME_1"] == "Shanxi")].to_crs(ALBERS)
    # Keep the province polygon as the clipping mask for the river layer. The
    # network cache is read on a slightly wider window, but only its
    # in-province part is drawn below.
    province = gpd.read_file(ADMIN1_PATH)
    province = province[(province["GID_0"] == "CHN") &
                        (province["NAME_1"] == "Shanxi")].to_crs(ALBERS)
    province_geom = province.geometry.iloc[0]
    ax.set_axis_off()
    ax.patch.set_alpha(0.0)
    # Keep the administrative background neutral so the map remains a
    # geographic frame rather than another categorical data layer.
    cities.plot(ax=ax, facecolor="#F5F6F5", edgecolor="#B8C1C4",
                linewidth=0.36, zorder=1)
    riv_all = gpd.read_file(RIVER_GPKG, layer="centerline",
                            bbox=(110.0, 34.5, 114.5, 40.5),
                            columns=["strahler_order"]).to_crs(ALBERS)
    # This is the visible layer: no river segment outside Shanxi can appear
    # in the main case map.
    riv_all["strahler_order"] = pd.to_numeric(
        riv_all["strahler_order"], errors="coerce").fillna(1).astype(int)
    # Keep the full in-province network for tracing the selected path.  Only
    # station-neighbouring reaches are drawn, while the highlighted path can
    # still follow lower-order reaches rather than jumping between stations.
    riv_network = gpd.clip(riv_all, province_geom)
    # Use the main-order network for graph tracing; lower-order reaches are
    # retained in ``riv_network`` for the station-neighbouring display layer.
    riv_path = riv_network[riv_network["strahler_order"] >= 3]
    selected_cities = {"Luliang", "Jinzhong", "Linfen"}
    for _, row in cities.iterrows():
        name = row["NAME_2"]
        if name not in {"Luliang", "Jinzhong", "Linfen", "Taiyuan"}:
            continue
        gpd.GeoSeries([row.geometry], crs=ALBERS).plot(
            ax=ax,
            facecolor="#F0E6D2" if name in selected_cities else "#F5F6F5",
            edgecolor="#8F9699" if name in selected_cities else "#B8C1C4",
            linewidth=0.72 if name in selected_cities else 0.34, zorder=2)

    xy = st_geo.set_index("station_id").geometry
    x, y = xy.x, xy.y

    # Highlight the selected trace by thickening the actual river reaches.
    # No geometric line is drawn directly between station coordinates.
    station_points = {
        int(sid): xy.loc[sid]
        for sid in (677, 664, 639, 684, 689, 715)
        if sid in xy.index
    }

    # Show only the river reaches occupied by the six stations.  The full
    # network remains available for path tracing, but an all-network map
    # obscures the case geometry at publication scale.
    focus_rows = []
    for point in station_points.values():
        distances = riv_network.geometry.distance(point)
        if distances.empty:
            continue
        idx = distances.idxmin()
        focus_rows.append(riv_network.loc[idx])
    if focus_rows:
        focus = gpd.GeoDataFrame(focus_rows, crs=ALBERS)
        focus = focus.drop_duplicates(subset=["geometry"])
        for order in sorted(focus["strahler_order"].astype(int).unique()):
            part = focus[focus["strahler_order"].astype(int) == order]
            lw = float(np.clip(0.32 + 0.065 * order, 0.35, 0.95))
            part.plot(ax=ax, color=RIVER_COLOR, linewidth=lw, alpha=0.88,
                      zorder=3)

    # A single outer boundary keeps the province identifiable without a
    # rectangular axes frame.  The level-1 polygon supplies the outline
    # directly and is much lighter than dissolving every prefecture polygon.
    province.boundary.plot(ax=ax, color="#7F8B90", linewidth=0.78,
                           zorder=3.2)

    selected_pairs = ((677, 664), (664, 639))
    path_segments = _river_chain_segments(
        riv_path, station_points, selected_pairs, province_geom)
    for pair in selected_pairs:
        geoms = path_segments.get(pair, [])
        if not geoms:
            continue
        gpd.GeoSeries(geoms, crs=ALBERS).plot(
            ax=ax, color=RIVER_COLOR, linewidth=1.95, alpha=0.98,
            zorder=4.25)

    # The three unselected candidates remain visible as quiet open points;
    # their shares are pooled and are not individually resolved in this case.
    for sid in (684, 689, 715):
        ax.plot(x[sid], y[sid], "o", ms=3.8, mfc=CANDIDATE_COLOR,
                mec="white", mew=0.7, zorder=4.8)
    for sid in (677, 664, 639):
        ax.plot(x[sid], y[sid], "o", ms=4.8, mfc=CHAIN_COLOR[sid],
                mec="white", mew=0.85, zorder=5)

    city_label_offset = {"Jinzhong": (-13, -13)}
    for name in ["Luliang", "Jinzhong", "Linfen"]:
        row = cities[cities["NAME_2"] == name]
        if row.empty:
            continue
        p = row.geometry.iloc[0].representative_point()
        dx, dy = city_label_offset.get(name, (0, 0))
        ax.annotate(name, xy=(p.x, p.y), xytext=(dx, dy),
                    textcoords="offset points", fontsize=FS_TICK,
                    color=NEUTRAL_DARK, ha="center", va="center", zorder=6,
                    annotation_clip=False,
                    bbox=dict(facecolor="white", edgecolor="none",
                              alpha=0.72, pad=0.45))
    # The support shares are attached to the receiving links, rather than
    # separated into a fourth matrix panel.
    for sid, text, offset in ((677, "91.1% U", (14, -12)),
                              (664, "100% U", (14, 12))):
        ax.annotate(text, xy=(x[sid], y[sid]), xytext=offset,
                    textcoords="offset points", fontsize=FS_TICK,
                    color=CHAIN_COLOR[sid], ha="left", va="center",
                    annotation_clip=False, zorder=8)

    bx0, by0, bx1, by1 = province.total_bounds
    padx, pady = 0.04 * (bx1 - bx0), 0.025 * (by1 - by0)
    ax.set_xlim(bx0 - padx, bx1 + padx)
    # Keep no top margin so the province outline reaches the same upper
    # alignment line as the China locator; retain a small lower breathing
    # space for the downstream point.
    ax.set_ylim(by0 - pady, by1)
    ax.set_aspect("equal", adjustable="box")
    # The panel is right-aligned in d; anchor the equal-aspect map to its
    # right edge instead of leaving a large internal white margin.
    ax.set_anchor("NE")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def panel_case_series(ax):
    """Four-hourly ammonia nitrogen around the three onset times."""
    q = pd.read_parquet(ROOT / "data" / "real" / "water_quality.parquet",
                        columns=["tm", "station_id", "NH_N"])
    q = q[q.station_id.isin(CASE_IDS) &
          (q.tm >= "2021-02-03") & (q.tm <= "2021-02-12")]
    chain_col = CHAIN_COLOR
    # Candidate stations remain in the record as yellow dashed traces; the
    # upstream path is green and the downstream onset is red.
    for sid in [684, 689, 715]:
        d = q[q.station_id == sid]
        ax.plot(d.tm, d.NH_N, lw=0.65, color=CANDIDATE_COLOR, alpha=0.72,
                ls=(0, (2.0, 1.4)), zorder=2)
    for sid in [677, 664, 639]:
        d = q[q.station_id == sid]
        ax.plot(d.tm, d.NH_N, lw=1.45, color=chain_col[sid], alpha=1.0,
                zorder=3)
    onset = {677: pd.Timestamp("2021-02-05 16:00"),
             664: pd.Timestamp("2021-02-06 16:00"),
             639: pd.Timestamp("2021-02-09 20:00")}
    for sid, t in onset.items():
        d = q[(q.station_id == sid) & (q.tm == t)]
        if len(d):
            ax.plot(t, d.NH_N.iloc[0], marker="v", ms=5.5,
                    mfc=chain_col[sid], mec="white", mew=.65, zorder=6)
    # The marker is an event-time key, not a fourth station category.
    onset_handle = mpl.lines.Line2D(
        [], [], marker="v", linestyle="None", markersize=4.8,
        markerfacecolor=NEUTRAL_DARK, markeredgecolor="white",
        markeredgewidth=0.55, label="onset")
    ax.legend(handles=[onset_handle], loc="upper right", frameon=False,
              fontsize=FS_TICK, handlelength=0.7, handletextpad=0.35,
              borderpad=0.05, labelspacing=0.1, borderaxespad=0.1)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 16)
    ax.set_yticks([0.5, 1, 10])
    ax.set_yticklabels(["0.5", "1", "10"])
    ax.set_title("NH$_3$-N", loc="left", fontsize=FS_TICK, pad=0,
                 color=NEUTRAL_BLACK)
    ticks = pd.to_datetime(["2021-02-04", "2021-02-08", "2021-02-12"])
    ax.set_xticks(ticks)
    ax.set_xticklabels(["4", "8", "12"])
    ax.set_xlabel("Feb 2021", labelpad=1)
    ax.tick_params(axis="y", pad=1)
    bare(ax)


# --------------------------------------------------------------------------
# b -- the cumulative interval preceding an onset

X_LO, X_HI = -50, 900


def d_values():
    cv = read(LEAD / "table_cumulative_vs_single.csv")
    cv = cv[cv["criterion"] == "C1_dominant_upstream"].iloc[0]
    cl = read(LEAD / "table_cumulative_lead.csv")
    cl = cl[cl["criterion"] == "C1_dominant_upstream"]
    allrow = cl[cl["chain_depth"] == "all depth>=2"].iloc[0]
    bydepth = cl[cl["chain_depth"].str.startswith("depth ==")]
    return cv, allrow, bydepth


def _spread(ax, y, q, color, h=0.15, fill="white"):
    """Draw a compact p10--p90 range with an IQR band and median point."""
    p10, q1, med, q3, p90 = q
    ax.plot([p10, p90], [y, y], lw=0.9, color=color, zorder=3,
            solid_capstyle="butt")
    for v in (p10, p90):
        ax.plot([v, v], [y - h * 0.55, y + h * 0.55], lw=0.9, color=color,
                zorder=3)
    ax.add_patch(mpl.patches.Rectangle((q1, y - h), q3 - q1, 2 * h,
                                       facecolor=fill, edgecolor=color,
                                       lw=0.9, zorder=4, alpha=0.88))
    ax.plot([med], [y], marker="o", ms=4.3, mfc=color, mec="white",
            mew=0.75, ls="none", zorder=5)


def panel_d1(ax):
    """Paired lead-time ranges against the single-relation ceiling."""
    cv, allrow, _ = d_values()

    single = [float(allrow[f"single_{k}_h"])
              for k in ("p10", "q1", "median", "q3", "p90")]
    cum = [float(allrow[f"cum_max_{k}_h"])
           for k in ("p10", "q1", "median", "q3", "p90")]

    ax.axvspan(CEILING_H, X_HI, facecolor="#F7F1F1", edgecolor="none",
               zorder=0)
    ax.axvline(CEILING_H, lw=1.05, color=RED_STRONG,
               ls=(0, (3.0, 2.0)), zorder=6)

    _spread(ax, 2.05, single, NEUTRAL_DARK, h=0.17, fill="white")
    _spread(ax, 0.65, cum, BLUE_MAIN, h=0.17, fill="#DCE7F2")

    ax.text(single[2], 2.52, "140 h", fontsize=FS_TICK,
            color=NEUTRAL_DARK, ha="center", va="center", zorder=7)
    ax.text(cum[2], 1.10, "256 h", fontsize=FS_TICK,
            color=BLUE_MAIN, ha="center", va="center", zorder=7)

    ax.text(CEILING_H + 16, 3.26,
            f"{100 * float(cv['frac_cum_gt_168h']):.1f}% >168 h; "
            f"max {int(float(allrow['cum_max_max_h']))} h",
            fontsize=FS_TICK, color=RED_STRONG, ha="left", va="top")

    ax.set_xlim(X_LO, X_HI)
    ax.set_ylim(-0.15, 3.45)
    ax.set_yticks([0.65, 2.05])
    ax.set_yticklabels(["Chain head", "Immediate"], fontsize=FS_TICK)
    ax.set_xticks([0, 168, 336, 504, 672])
    ax.set_xticklabels(["0", "168", "336", "504", "672"], fontsize=FS_TICK)
    ax.set_xlabel("Hours before onset", fontsize=FS_AXIS)
    bare(ax, keep=("bottom",))
    ax.spines["bottom"].set_bounds(0, 728)
    ax.tick_params(colors=NEUTRAL_BLACK)


def panel_d2(ax):
    """Median lead time by chain depth as a compact step plot."""
    _, _, bd = d_values()
    depths = [int(s.split("==")[1]) for s in bd["chain_depth"]]
    med = [float(v) for v in bd["cum_max_median_h"]]
    ax.axvspan(CEILING_H, X_HI, facecolor="#F7F1F1", edgecolor="none",
               zorder=0)
    ax.axvline(CEILING_H, lw=1.0, color=RED_STRONG,
               ls=(0, (3.0, 2.0)), zorder=2)
    ax.step(med, depths, where="mid", lw=1.35, color=BLUE_MAIN, zorder=3)
    ax.plot(med, depths, "o", ms=4.2, mfc=BLUE_MAIN, mec="white", mew=0.8,
            ls="none", zorder=4)

    for m, k in zip(med, depths):
        if k == max(depths):
            offset, va = (10, -8), "top"
            ha = "left"
        else:
            offset, va = (0, 5.5), "bottom"
            ha = "center"
        ax.annotate(f"{int(m)} h", xy=(m, k), xytext=offset,
                    textcoords="offset points", ha=ha, va=va,
                    fontsize=FS_TICK, color=BLUE_MAIN)
    ax.set_xlim(X_LO, X_HI)
    ax.set_ylim(1.45, 6.55)
    ax.set_yticks([2, 3, 4, 5, 6])
    ax.set_yticklabels(["2", "3", "4", "5", "6"], fontsize=FS_TICK)
    ax.set_ylabel("Chain links", fontsize=FS_AXIS)
    ax.set_xticks([0, 168, 336, 504, 672])
    ax.set_xticklabels(["0", "168", "336", "504", "672"], fontsize=FS_TICK)
    ax.set_xlabel("Median lead time (h)", fontsize=FS_AXIS)
    bare(ax)
    ax.spines["bottom"].set_bounds(0, 728)
    ax.spines["left"].set_bounds(2, 6)
    ax.tick_params(colors=NEUTRAL_BLACK)


def panel_chain_time(ax):
    """Vertical interval dot plot for cumulative lead time by chain depth."""
    cv, allrow, bd = d_values()
    single = [float(allrow[f"single_{k}_h"])
              for k in ("p10", "q1", "median", "q3", "p90")]

    depth_rows = bd.sort_values("chain_depth")
    depths = [int(s.split("==")[1]) for s in depth_rows["chain_depth"]]
    q_depth = [[float(row[f"cum_max_{k}_h"])
                for k in ("p10", "q1", "median", "q3", "p90")]
               for _, row in depth_rows.iterrows()]

    q_rows = [single] + q_depth
    x = np.asarray([1] + depths, dtype=float)

    # The terminal-chain file contains the event-level values behind the
    # summary quantiles. A restrained, deterministic jitter makes their density
    # visible without suggesting a continuous distribution.
    raw = read(LEAD / "work" /
               "terminal_chain_leads_C1_dominant_upstream.csv")
    raw["depth"] = pd.to_numeric(raw["depth"], errors="coerce")
    cloud = [raw["single_link_lead_h"].to_numpy(dtype=float)]
    cloud.extend(raw.loc[raw["depth"] == depth, "cum_lead_max_h"].
                 to_numpy(dtype=float) for depth in depths)
    cloud_colors = DEPTH_COLOR

    ax.axhspan(CEILING_H, 760, facecolor="#F4F4F4", edgecolor="none",
               zorder=0)
    ax.axhline(CEILING_H, lw=1.0, color="#B3B3B3",
               ls=(0, (3.0, 2.0)), zorder=6)

    rng = np.random.default_rng(20260820)
    for i, (xx, vals) in enumerate(zip(x, cloud)):
        vals = np.asarray(vals, dtype=float)
        jitter = rng.uniform(-0.13, 0.13, len(vals))
        ax.scatter(np.full(len(vals), xx) + jitter, vals,
                   s=5.0 if i == 0 else 5.4, color=cloud_colors[i],
                   alpha=0.24 if i == 0 else 0.28, linewidths=0,
                   zorder=2)

    # Summary overlays retain the pre-computed p10--p90, IQR and median
    # estimands, so the cloud is descriptive rather than a new estimator.
    for i, q in enumerate(q_rows):
        p10, q1, med, q3, p90 = q
        color = DEPTH_COLOR[i]
        band = _tint(color)
        xx = x[i]
        ax.plot([xx, xx], [p10, p90], lw=0.8, color=color, zorder=3,
                solid_capstyle="butt")
        ax.plot([xx - 0.09, xx + 0.09], [p10, p10], lw=0.8, color=color,
                zorder=3)
        ax.plot([xx - 0.09, xx + 0.09], [p90, p90], lw=0.8, color=color,
                zorder=3)
        ax.plot([xx, xx], [q1, q3], lw=5.2, color=band,
                solid_capstyle="round", zorder=4)
        ax.plot([xx, xx], [q1, q3], lw=1.0, color=color,
                alpha=0.72, solid_capstyle="round", zorder=5)
        ax.plot([xx], [med], marker="o", ms=4.7, mfc=color, mec="white",
                mew=0.8, ls="none", zorder=6)

    ax.text(6.35, 742,
            f"{100 * float(cv['frac_cum_gt_168h']):.1f}% > 168 h",
            fontsize=FS_TICK, color=NEUTRAL_BLACK, ha="right", va="top")

    ax.set_xlim(0.55, 6.45)
    ax.set_ylim(0, 760)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in range(1, len(q_rows) + 1)],
                       fontsize=FS_TICK)
    ax.set_xlabel("Chain depth", fontsize=FS_AXIS)
    ax.set_yticks([0, 168, 336, 504, 672])
    ax.set_yticklabels(["0", "168", "336", "504", "672"],
                       fontsize=FS_TICK)
    ax.set_ylabel("Lead time (h)", fontsize=FS_AXIS)
    bare(ax, keep=("left", "bottom"))
    ax.spines["bottom"].set_bounds(1, 6)
    ax.spines["left"].set_bounds(0, 728)
    ax.tick_params(colors=NEUTRAL_BLACK)


# --------------------------------------------------------------------------


def audit(fig, svg):
    """Smallest type in the rendered SVG, and overlapping text boxes."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = mpl.text.Text.get_window_extent(t, rend)
        if bb.width <= 0 or bb.height <= 0:
            continue
        boxes.append((t.get_text(), bb))
    hits, pairs = 0, []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 0.5 and oy > 0.5:
                hits += 1
                pairs.append((boxes[i][0][:36], boxes[j][0][:36],
                              round(ox, 1), round(oy, 1)))
    sizes = {}
    txt = Path(svg).read_text(encoding="utf-8", errors="ignore")
    for m in re.finditer(r"font-size\s*[:=]\s*\"?([0-9.]+)", txt):
        v = round(float(m.group(1)), 2)
        sizes[v] = sizes.get(v, 0) + 1
    return (min(sizes) if sizes else float("nan")), sizes, hits, pairs


def main():
    fig = plt.figure(figsize=(W_IN, H_IN))

    # The top row pairs observed chain depth with the compact permutation
    # controls. The lower row then moves from chain time to the worked trace.
    a = ax_in(fig, 0.66, 4.42, 2.85, 1.18)
    panel_a(a)

    b_controls = ax_in(fig, 3.78, 4.42, 3.02, 1.18)
    panel_b(b_controls)

    # c uses the full lower-left block for the vertical lead-time intervals.
    # Match the top of the chain-time panel to the top of the Shanxi map.
    # This removes the apparent drop between the two lower-row panels while
    # keeping the chain-time x-axis clear of the compact key below.
    # Further reduce the chain-time panel while preserving its upper alignment
    # with the lower-right trace block.
    c_time = ax_in(fig, 0.66, 1.40, 1.65, 2.10)
    panel_chain_time(c_time)

    # d is map-led.  Its enlarged China locator and NH3-N record sit at the
    # left of the lower-right block, while the Shanxi map carries the focused
    # river reaches and station roles are paired with a compact topology key.
    # The locator (China + ten-segment line) and the NH3-N record form one
    # aligned column: their left and right edges are identical.  The locator
    # is tall enough for an equal-aspect map to occupy that full column width.
    # Move the China locator column right while retaining a clear gap from the
    # shortened chain-time panel.
    c_loc = ax_in(fig, 2.85, 2.00, 1.75, 1.50)
    c2 = ax_in(fig, 2.85, 1.30, 1.75, 0.58)
    # The station-role labels now form a compact strip above the enlarged
    # case map.  The candidate-upstream topology is placed vertically in the
    # narrow white column at the map's left.
    c_key = ax_in(fig, 4.95, 3.08, 1.85, 0.65)
    # Shorten and right-align the observed-position relation graph so it reads
    # as a side annotation of the Shanxi map rather than a separate panel.
    c_topo = ax_in(fig, 4.69, 1.45, 0.24, 1.20)
    # Align the right edge of the reduced Shanxi map with the right edge of
    # panel b (3.78 + 3.02 = 6.80 inches).
    c_prov = ax_in(fig, 4.95, 0.95, 1.85, 2.05)
    panel_case_locator(c_loc)
    panel_case_series(c2)
    panel_station_key(c_key, horizontal=True)
    panel_selection_branch(c_topo)
    panel_case_province(c_prov)
    add_locator_zoom_connectors(fig, c_loc, c_prov)

    fig.text(0.16 / W_IN, (5.83 + Y_OFFSET) / H_IN, "a", fontsize=FS_LETTER,
             fontweight="bold", ha="left", va="baseline",
             color=NEUTRAL_BLACK)
    fig.text(3.64 / W_IN, (5.83 + Y_OFFSET) / H_IN, "b", fontsize=FS_LETTER,
             fontweight="bold", ha="left", va="baseline",
             color=NEUTRAL_BLACK)
    head(fig, "c", "Chain time", 0.56, 3.68)
    head(fig, "d", "Branched trace", 2.85, 3.68)

    # SVG retains editable paths and embeds only the DEM at high resolution.
    for ext, kw in ((".png", dict(dpi=600)), (".pdf", {}),
                    (".svg", dict(dpi=600))):
        fig.savefig(FIG / f"Fig3{ext}", **kw)

    smallest, sizes, hits, pairs = audit(fig, FIG / "Fig3.svg")
    print(f"Fig3  smallest type in SVG: {smallest} pt")
    print(f"      sizes: {sizes}")
    print(f"      overlapping text pairs: {hits}")
    for p in pairs[:24]:
        print("       ", str(p).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
