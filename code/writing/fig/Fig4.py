"""Fig. 4 | What the event definition can see, and one documented release.

Built to the Nature sub-journal specification of 2026-08-15: 183 mm double
column, Arial 8-10 pt, editable text in SVG and PDF, PNG at 600 dpi, one
neutral family and one signal family with a single accent reserved for the
two callouts (the release window and the class-IV boundary). The figure is
laid out directly with `fig.add_axes` rather than through the solver in
`style.py`, which is shared with three other figures.

The four Liao sections are ordered along the channel and are coloured as a
sequence -- grey above the release, then two blues, then dark grey -- and that
one mapping is reused throughout panel b, so a reader follows a named section
from the map through the record to the decomposition without a legend.

Panel forms:
    a   a determinand-resolved alluvial diagram and variable-level summary of
        events absorbed by the composite rule.
    b   one documented Liao release, shown as a map, concentration record,
        support composition and admissible lag interval.

Every number drawn, with its file:
    a  n_composite, n_pv and pct_pv_swallowed per determinand
                 expAB/per_variable_events/01_event_set_by_variable.csv (PV)
    b  section coordinates     data/real/stations_info.csv
       channel                 writing/fig/cache/rivers_s5_cn.gpkg
       along-channel distances expAB/table_ext2_301_plume_summary.csv
       four ammonia records    writing/fig/cache/liao_apr2021.csv
       onset times             expAB/per_variable_events/04_liao_case_onsets.csv
       release window 18 Apr 14:50 to 21 Apr 13:09
                               Supplementary_Information_v4.md, Text 17
       u/l/r shares            expAB/per_variable_events/04_liao_case_onsets.csv
       44 h active weight      expAB/per_variable_events/04_liao_edge_lag_contrib.csv
       k_min 36 h and 32 h, onset lags 60 h and 16 h
                               expAB/per_variable_events/04_liao_chain_lags.csv
       9.60 mg l-1 at 1795, 44 h before the 1783 onset
                               writing/fig/cache/liao_apr2021.csv
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import offset_copy

ROOT = Path(__file__).resolve().parents[2]
FIG = Path(__file__).resolve().parent
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"
PVE = EXPAB / "per_variable_events"
CACHE = FIG / "cache"
TENLINE_PATH = ROOT / "data" / "geo" / "tenline" / "tenline.shp"
RELIEF_CACHE = FIG / "cache" / "gebco_2025_china_albers_relief_v3.npz"

# Palette trial based on the supplied palette sheet: pale stone/grey context,
# then mid-tone blue, teal, green, orange and purple data colours.  The red is
# reserved for the release window and the Class-IV reference line.
BLUE_MAIN = "#3C93C2"
BLUE_SECONDARY = "#46AEA0"
NEUTRAL_LIGHT = "#D3D3D3"
NEUTRAL_MID = "#8C8C8C"
NEUTRAL_DARK = "#5A5A5A"
NEUTRAL_BLACK = "#272727"
RED_STRONG = "#D62B1F"
TEAL = "#46AEA0"
VIOLET = "#9F5DA4"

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
    "text.color": NEUTRAL_BLACK,
    "axes.labelcolor": NEUTRAL_BLACK,
    "xtick.color": NEUTRAL_BLACK,
    "ytick.color": NEUTRAL_BLACK,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.labelsize": 9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
})


def _mathtext_full_size():
    """Set a mathtext exponent at the size of the type around it.

    Matplotlib sets a superscript at 0.7 of its base, which puts the -1 of
    `mg l^-1` at 5.6 pt under an 8 pt label -- the only type in the figure
    below the 8 pt floor. Arial carries no U+207B, so the exponent cannot be
    set as literal text without falling back to a second typeface. The shrink
    factor is a module constant rather than an rcParam, so it is set here.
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

# The b-case row is intentionally compact: a landscape canvas gives the map
# and the three right-hand analytical views comparable visual weight while
# retaining the 183-mm double-column width.
# Keep the double-column width while trimming excess vertical whitespace
# between the event-definition row and the compact case-study block.
W_IN, H_IN = 183 / 25.4, 145 / 25.4
UNIT = "mg l$^{-1}$"

# The four sections in channel order. The release entered the reach between
# the first and the second.
LIAO = [1800, 1795, 1783, 1778]
SEC_COLOR = {1800: NEUTRAL_MID, 1795: BLUE_SECONDARY,
             1783: BLUE_MAIN, 1778: NEUTRAL_DARK}
SEC_NAME = {1800: "Sanhetun", 1795: "Zhuershan",
            1783: "Mahushan", 1778: "Juliuhe Bridge"}

# The three supports use the same fill colours as Fig. 2: blue for upstream,
# orange for local persistence and light grey for residual support.
SUP_COLOR = {"U": BLUE_MAIN, "L": "#EEB479", "R": NEUTRAL_LIGHT}
SUP_NAME = {"U": "upstream", "L": "local persistence", "R": "residual"}

# a colour-graded tile: light to full colour, one ramp per quantity, used
# by panels a and b so a value reads as a shade rather than a length
CMAP_BLUE = LinearSegmentedColormap.from_list("t_blue", ["#E4F1F7", BLUE_MAIN])
CMAP_DARK = LinearSegmentedColormap.from_list("t_dark", ["#EDEDED", NEUTRAL_DARK])
CMAP_GREY = LinearSegmentedColormap.from_list("t_grey", ["#F2F2F2", NEUTRAL_MID])
CMAP_U = LinearSegmentedColormap.from_list("t_u", ["#E4F1F7", BLUE_MAIN])
CMAP_L = LinearSegmentedColormap.from_list("t_l", ["#FCE1A4", "#EEB479"])
CMAP_R = LinearSegmentedColormap.from_list("t_r", ["#F2F2F2", NEUTRAL_DARK])

CLASS_IV = 1.0        # Chinese surface-water class-IV boundary for ammonia nitrogen
RELEASE = (pd.Timestamp("2021-04-18 14:50"), pd.Timestamp("2021-04-21 13:09"))
WIN = (pd.Timestamp("2021-04-14"), pd.Timestamp("2021-04-29"))

# same flattened abbreviations as writing/fig/style.py's VAR_SHORT, kept as a
# local copy rather than an import since this file's layout is deliberately
# independent of the style.py solver
VAR_SHORT = {"NH_N": "NH3-N", "TN": "TN", "TP": "TP",
             "IMN": "COD-Mn",
             "DO": "DO"}


def read(path: Path, **kw) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig", **kw)
    d.columns = [c.lstrip("\ufeff") for c in d.columns]
    return d


def ax_in(fig, x, y, w, h):
    """An axes placed in inches from the lower-left corner of the canvas."""
    return fig.add_axes([x / W_IN, y / H_IN, w / W_IN, h / H_IN])


def head(fig, ch, text, x, y, gap=0.20):
    """A small bold lowercase panel letter and the line that follows it."""
    fig.text(x / W_IN, y / H_IN, ch, fontsize=FS_LETTER, fontweight="bold",
             ha="left", va="baseline", color=NEUTRAL_BLACK)
    fig.text((x + gap) / W_IN, y / H_IN, text, fontsize=FS_AXIS,
             ha="left", va="baseline", color=NEUTRAL_BLACK)


def bare(ax, keep=("left", "bottom")):
    for k, sp in ax.spines.items():
        sp.set_visible(k in keep)
        sp.set_color(NEUTRAL_DARK)


def _luminance(rgb):
    r, g, b = rgb[:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def tile(ax, x, y, w, h, frac, cmap, text, fontsize=FS_TICK, rounding=0.09,
         zorder=3):
    """A rounded, colour-graded cell: fill shade carries the value, the
    exact number is still printed inside it. Used in place of a bar's
    length or a dot's size wherever a small fixed grid of values is drawn.
    """
    frac = min(max(float(frac), 0.0), 1.0)
    fc = cmap(frac)
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h,
                 boxstyle=f"round,pad=0,rounding_size={rounding}",
                 fc=fc, ec="white", lw=1.1, zorder=zorder))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=fontsize,
            fontweight="bold", color=NEUTRAL_BLACK, zorder=zorder + 1)


def draw_var_label(ax, x, y, variable, fontsize=FS_TICK, transform=None,
                   ha="left", va="center", color=NEUTRAL_BLACK,
                   fontweight="normal", clip_on=False, zorder=4):
    """Draw a determinand label, with Mn set as a true smaller subscript.

    Mathtext is configured globally to keep unit exponents at the 8-pt floor;
    drawing the COD-Mn label as two text objects avoids making that global
    choice affect the chemical subscript. The horizontal offset is measured
    in points, so the construction remains stable across the two axes that
    use the label.
    """
    if transform is None:
        transform = ax.transData
    if variable != "IMN":
        return ax.text(x, y, VAR_SHORT[variable], transform=transform,
                       fontsize=fontsize, color=color, fontweight=fontweight,
                       ha=ha, va=va, clip_on=clip_on, zorder=zorder)

    base_fs = fontsize
    # Keep the complete visible label within the 8–10 pt figure specification;
    # the subscript is indicated by its baseline, not by reducing its type.
    sub_fs = max(fontsize, 8.0)
    prop = FontProperties(family="DejaVu Sans", size=base_fs)
    base_w = TextPath((0, 0), "COD", size=base_fs, prop=prop).get_extents().width
    sub_w = TextPath((0, 0), "Mn", size=sub_fs, prop=prop).get_extents().width

    if ha == "right":
        base_transform = offset_copy(
            transform, fig=ax.figure, x=-(base_w + sub_w), y=0,
            units="points")
        sub_transform = offset_copy(
            base_transform, fig=ax.figure, x=base_w, y=-1.2,
            units="points")
        text_ha = "left"
    else:
        base_transform = transform
        sub_transform = offset_copy(
            transform, fig=ax.figure, x=base_w, y=-1.2,
            units="points")
        text_ha = "left"

    ax.text(x, y, "COD", transform=base_transform, fontsize=base_fs,
            color=color, fontweight=fontweight, ha=text_ha, va=va,
            clip_on=clip_on, zorder=zorder)
    ax.text(x, y, "Mn", transform=sub_transform, fontsize=sub_fs,
            color=color, fontweight=fontweight, ha="left", va=va,
            clip_on=clip_on, zorder=zorder)


# --------------------------------------------------------------------------
# a -- what the composite definition absorbs, and the two event sets

# Ammonia is set one row clear of the other four: it is the determinand the
# rest of the figure is about, and the gap is where its two rates are printed.
A_ROWS = ["NH_N", "TN", "TP", "IMN", "DO"]
VAR_FLOW_COL = {
    # The five variables use distinct mid-tone stops from the supplied
    # extended palette; the lighter version of each colour denotes the
    # composite part and the full colour denotes an added onset.
    "NH_N": BLUE_MAIN,
    "TN": BLUE_SECONDARY,
    "TP": "#9BC985",
    "IMN": "#EEB479",
    "DO": VIOLET,
}


def panel_a(ax):
    """Show the event-definition mechanism, then its observed consequences.

    The source column contains the composite and added portions of each
    determinand in one stack. These flows form the variable-specific set and
    continue into the variable-specific set, so exact counts and the set
    inclusion are read in one panel. Ribbon widths are event counts, not
    pollutant mass; exact counts are written inside the destination nodes.
    """
    ev = read(PVE / "01_event_set_by_variable.csv")
    ev = ev[ev["arm"] == "PV"].set_index("variable")

    c_tot = float(ev["n_composite"].sum()) / 1e3
    v_tot = float(ev["n_pv"].sum()) / 1e3

    # One source column contains two stacked event sets: the composite set and
    # the added variable-specific set. Each is partitioned by determinand.
    # The destination column is partitioned by determinand and split into the
    # shared composite part and the additional part.
    x_src, w_src = 7.0, 13.0
    x_dst, w_dst = 78.0, 25.0
    y0, y1 = 4.0, 98.0
    gap = 2.0
    dest_gap = 1.5
    src_comp_gap = 2.5
    scale = (y1 - y0 - max(gap + 4.0 * src_comp_gap,
                            4.0 * dest_gap)) / v_tot if v_tot else 0.0

    def pale(color, amount=0.72):
        rgb = np.asarray(mpl.colors.to_rgb(color))
        return tuple(rgb * (1.0 - amount) + amount)

    src_comp, src_add, dst_seg = {}, {}, {}
    y = y1
    for i, v in enumerate(A_ROWS):
        c = float(ev.loc[v, "n_composite"]) / 1e3
        hc = c * scale
        src_comp[v] = (y - hc, y)
        y -= hc
        if i < len(A_ROWS) - 1:
            y -= src_comp_gap
    comp_bottom = y
    y -= gap
    for v in A_ROWS:
        c = float(ev.loc[v, "n_composite"]) / 1e3
        a = max(float(ev.loc[v, "n_pv"]) / 1e3 - c, 0.0)
        ha = a * scale
        src_add[v] = (y - ha, y)
        y -= ha

    y = y1
    for v in A_ROWS:
        c = float(ev.loc[v, "n_composite"]) / 1e3
        a = max(float(ev.loc[v, "n_pv"]) / 1e3 - c, 0.0)
        hc, ha = c * scale, a * scale
        add_seg = (y - ha, y)
        comp_seg = (y - ha - hc, y - ha)
        dst_seg[v] = (comp_seg, add_seg)
        y = comp_seg[0] - dest_gap

    def smooth_ribbon(x0, w0, y0, y1, x1, z0, z1, color, alpha=0.72):
        tt = np.linspace(0.0, 1.0, 80)
        ss = tt * tt * (3.0 - 2.0 * tt)
        xx = (x0 + w0) + (x1 - (x0 + w0)) * tt
        lo = y0 + (z0 - y0) * ss
        hi = y1 + (z1 - y1) * ss
        ax.fill_between(xx, lo, hi, color=color, alpha=alpha,
                        linewidth=0, zorder=1)

    for v in A_ROWS:
        c0, c1 = src_comp[v]
        a0, a1 = src_add[v]
        (d0, d1), (e0, e1) = dst_seg[v]
        col = VAR_FLOW_COL[v]
        smooth_ribbon(x_src, w_src, c0, c1, x_dst, d0, d1,
                      pale(col), alpha=0.65)
        smooth_ribbon(x_src, w_src, a0, a1, x_dst, e0, e1,
                      col, alpha=0.70)

    # Variable-resolved source and destination nodes.
    for v in A_ROWS:
        c0, c1 = src_comp[v]
        a0, a1 = src_add[v]
        (d0, d1), (e0, e1) = dst_seg[v]
        col = VAR_FLOW_COL[v]
        for x, lo, hi, fc in ((x_src, c0, c1, pale(col)),
                              (x_src, a0, a1, col),
                              (x_dst, d0, d1, pale(col)),
                              (x_dst, e0, e1, col)):
            ax.add_patch(FancyBboxPatch(
                (x, lo), w_src if x == x_src else w_dst, hi - lo,
                boxstyle="round,pad=0,rounding_size=0.65",
                facecolor=fc, edgecolor="white", linewidth=0.7, zorder=3))

    # Labels are placed at fixed, non-overlapping heights beside the
    # destination column. The vertical order follows the five destination
    # bands, so no connector lines are needed.
    label_y = {"NH_N": 95.0, "TN": 84.0, "TP": 72.0, "IMN": 52.0,
               "DO": 23.0}
    comp_count_y = {"NH_N": 97.2, "TN": 89.4, "TP": 82.0, "IMN": 70.0,
                    "DO": 48.0}
    dest_count_y = {"NH_N": 94.0, "TN": 85.0, "TP": 73.0, "IMN": 51.0,
                    "DO": 23.0}
    for v in A_ROWS:
        yl = label_y[v]
        draw_var_label(
            ax, x_dst + w_dst + 2.0, yl, v,
            fontsize=FS_TICK, color=NEUTRAL_BLACK,
            fontweight="bold" if v == "NH_N" else "normal",
            ha="left", va="center", clip_on=False, zorder=4)
    ax.text(x_src + w_src / 2, y1 + 7.0, "Event sets",
            fontsize=FS_TICK, color=NEUTRAL_BLACK,
            ha="center", va="bottom")
    ax.text(x_dst + w_dst / 2, y1 + 7.0,
            "Variable-specific set (n × 10³)",
            fontsize=FS_TICK, color=NEUTRAL_BLACK,
            ha="center", va="bottom")
    ax.text(51.0, 69.0, "shared onsets", fontsize=FS_TICK,
            color=NEUTRAL_BLACK, ha="center", va="center")
    ax.text(51.0, 22.0, "additional crossings", fontsize=FS_TICK,
            color=NEUTRAL_BLACK, ha="center", va="center")

    # Name the two source blocks at their left edge. Their shared x position
    # makes the event-set nesting explicit without adding a fourth column.
    ax.text(x_src - 2.0, (y1 + comp_bottom) / 2, "Composite",
            fontsize=FS_TICK, color=NEUTRAL_BLACK,
            ha="right", va="center")
    ax.text(x_src - 2.0, (y0 + (comp_bottom - gap)) / 2, "Added",
            fontsize=FS_TICK, color=NEUTRAL_BLACK,
            ha="right", va="center")

    # Counts are written on the nodes to which they belong: composite counts
    # on the left source segments and variable-specific totals on the right
    # destination segments. No arrow or second numerical column is needed.
    for v in A_ROWS:
        c = float(ev.loc[v, "n_composite"]) / 1e3
        total = float(ev.loc[v, "n_pv"]) / 1e3
        c0, c1 = src_comp[v]
        (d0, _d1), (_e0, e1) = dst_seg[v]
        ax.text(x_src + w_src / 2.0, comp_count_y[v], f"{c:.1f}",
                fontsize=FS_TICK, color=NEUTRAL_BLACK,
                ha="center", va="center", zorder=4)
        ax.text(x_dst + w_dst / 2.0, dest_count_y[v], f"{total:.1f}",
                fontsize=FS_TICK, color=NEUTRAL_BLACK,
                ha="center", va="center", zorder=4)
    # The panel is deliberately narrower than the previous single-row
    # layout, leaving room for the new variable-level summary at right.
    ax.set_xlim(0, 135)
    ax.set_ylim(0, 112)
    ax.set_xticks([])
    ax.set_yticks([])
    bare(ax, keep=())


# --------------------------------------------------------------------------
# a -- variable-level omission summary


def panel_a_omission(ax):
    """Variable-level fraction of PV events absorbed by the composite rule.

    The values are the existing ``pct_pv_swallowed`` audit quantities.  This
    panel is a compact complement to the event-count Sankey: it shows how much
    of each variable-specific set is already represented by the composite set.
    """
    ev = read(PVE / "01_event_set_by_variable.csv")
    ev = ev[ev["arm"] == "PV"].set_index("variable")
    ys = np.arange(len(A_ROWS))[::-1]
    for y, v in zip(ys, A_ROWS):
        pct = float(ev.loc[v, "pct_pv_swallowed"])
        ax.barh(y, pct, height=0.56, color=VAR_FLOW_COL[v],
                edgecolor="white", linewidth=0.8, zorder=2)
        ax.text(min(pct + 1.2, 58.0), y, f"{pct:.1f}",
                fontsize=FS_TICK, color=NEUTRAL_BLACK,
                ha="left", va="center", zorder=3)

    ax.set_yticks(ys)
    ax.set_yticklabels([])
    for y, v in zip(ys, A_ROWS):
        draw_var_label(
            ax, -0.08, y, v, fontsize=FS_TICK,
            transform=ax.get_yaxis_transform(), ha="right", va="center",
            color=NEUTRAL_BLACK, clip_on=False, zorder=4)
    ax.set_xlim(0, 60)
    ax.set_ylim(-0.70, 4.70)
    ax.set_xticks([0, 25, 50])
    ax.set_xlabel("Omitted (%)", fontsize=FS_AXIS, labelpad=1.5)
    ax.grid(axis="x", color="#E3E8EA", linewidth=0.6, zorder=0)
    bare(ax, keep=("left", "bottom"))


# b -- the documented corridor


def panel_b_map(ax, *, station_colors=None):
    """Local Liao corridor with the four monitored sections."""
    import geopandas as gpd
    from shapely.geometry import Point

    pts = read(ROOT / "data" / "real" / "stations_info.csv")
    pts = pts[pts["station_id"].isin(LIAO)].set_index("station_id")
    lon, lat = pts["longitude"], pts["latitude"]

    riv = gpd.read_file(CACHE / "rivers_s5_cn.gpkg",
                        bbox=(122.55, 41.80, 124.15, 42.90))
    # Keep the surrounding hierarchy quiet and make the monitored corridor a
    # single blue geographic object, consistent with the other main figures.
    for order, col, lw in ((5, "#C5E1EF", 0.70), (6, "#6CB0D6", 1.15),
                           (7, BLUE_MAIN, 2.35)):
        g = riv[riv["strahler_order"] == order]
        if len(g):
            g.plot(ax=ax, color=col, linewidth=lw, zorder=1)

    # the release point, on the channel between 1800 and 1795 and near the
    # lower of the two, which is the section at the documented release point
    p0 = np.array([lon[1800], lat[1800]])
    p1 = np.array([lon[1795], lat[1795]])
    guess = Point(*(p0 + 0.72 * (p1 - p0)))
    stem = riv[riv["strahler_order"] == 7]
    near = stem.geometry.apply(lambda g: g.distance(guess)).idxmin()
    rel = stem.geometry.loc[near].interpolate(
        stem.geometry.loc[near].project(guess))

    # Keep the release location as a small data marker.  The explanatory
    # release label and arrow are omitted here because the shaded interval in
    # the record already identifies the same window without adding a second
    # legend-like annotation to the map.
    ax.plot([rel.x], [rel.y], marker="v", ms=7.0, mfc=RED_STRONG,
            mec="white", mew=0.9, zorder=6, ls="none")

    colors = SEC_COLOR if station_colors is None else station_colors
    for sid in LIAO:
        ax.plot([lon[sid]], [lat[sid]], "o", ms=6.4, mfc=colors[sid],
                mec="white", mew=1.0, zorder=7, ls="none")

    lab = {1800: (-0.055, 0.028, "right", "center"),
           # Keep the upper release-adjacent station label inside the narrow
           # map column so it cannot meet the record's y-axis label.
           1795: (-0.045, 0.065, "right", "bottom"),
           1783: (-0.055, -0.045, "right", "top"),
           1778: (0.060, -0.030, "left", "top")}
    for sid in LIAO:
        dx, dy, ha, va = lab[sid]
        # Use station names in the map; numeric database identifiers are not
        # reader-facing labels and are therefore suppressed in the figure.
        ax.text(lon[sid] + dx, lat[sid] + dy, SEC_NAME[sid],
                fontsize=FS_TICK, color=NEUTRAL_BLACK, ha=ha, va=va,
                zorder=8)

    # along-channel distances, expAB/table_ext2_301_plume_summary.csv
    plume = read(EXPAB / "table_ext2_301_plume_summary.csv").set_index(
        "station_id")
    # The short 125-km annotation is removed; the remaining distances and
    # the scale bar are sufficient to orient the reach at print size.
    place = {1783: (123.48, 42.17, "center"),
             1778: (122.84, 42.22, "center")}
    # each distance is the leg ending at sid; colouring it in sid's own
    # colour ties the number to the downstream end of the measured leg,
    # the number to the downstream end of the leg it measures, without
    # adding a second, redundant "from-to" label to an already small map
    for sid, (x, y, ha) in place.items():
        ax.text(x, y, f"{plume.loc[sid, 'km_from_previous_section']:.0f} km",
                fontsize=FS_TICK, color=NEUTRAL_BLACK, ha=ha, va="center",
                zorder=8)

    # The corridor map is deliberately zoomed to the monitored reach so it
    # can occupy the left column while the three analytical views sit to its
    # right.
    # Expand the western margin so the detailed corridor sits to the right of
    # the enlarged locator inset, while retaining the upstream section at the
    # eastern edge of the map.
    # Include the full eastern extent of the plotted Strahler 5–7 network;
    # the previous maximum clipped the reach beyond 123.72°E.
    ax.set_xlim(122.70, 124.25)
    ax.set_ylim(41.95, 42.68)
    ax.set_aspect(1 / np.cos(np.deg2rad(42.3)))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    km_deg = 25.0 / (111.32 * np.cos(np.deg2rad(42.3)))
    # Place the scale bar in the lower-right blank part of the map.
    x0, y0 = 123.78, 41.99
    ax.plot([x0, x0 + km_deg], [y0, y0], lw=1.8, color=NEUTRAL_BLACK,
            solid_capstyle="butt", zorder=8)
    ax.text(x0 + km_deg / 2, y0 + 0.030, "25 km", fontsize=FS_TICK,
            color=NEUTRAL_BLACK, ha="center", va="bottom")


def panel_b_locator(ax):
    """Projected China locator with administrative boundaries and inset."""
    import geopandas as gpd
    from shapely.geometry import Point

    # Use province polygons rather than watershed outlines.  This follows the
    # administrative locator style in Fig. 3d and identifies the province
    # containing the documented Liao case.
    admin1 = gpd.read_file(ROOT / "data" / "geo" / "admin"
                           / "gadm41_CHN_1.shp")
    if admin1.crs is None:
        admin1 = admin1.set_crs("EPSG:4326", allow_override=True)
    # Use a national Albers projection for the locator.  Plotting longitude
    # and latitude directly with a manually chosen aspect ratio displaces the
    # eastern coastline and the ten-dash inset at this scale.  The projected
    # layers share one coordinate system, so their relative positions remain
    # geographic rather than being adjusted by eye.
    locator_crs = "+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 " \
                  "+datum=WGS84 +units=m +no_defs"
    admin1 = admin1.to_crs(locator_crs)
    # Keep the locator editable without embedding tens of megabytes of coastal
    # micro-vertices; the detailed corridor geometry is drawn separately below.
    admin1["geometry"] = admin1.geometry.simplify(5000)
    # A very light neutral relief provides geographic structure without
    # competing with the administrative boundaries or the highlighted
    # province.  The cache is the same equal-area GEBCO relief used in Fig. 3.
    if RELIEF_CACHE.exists():
        z = np.load(RELIEF_CACHE)
        ax.imshow(z["rgba"], extent=tuple(z["extent"]), origin="lower",
                  interpolation="bilinear", alpha=0.58, zorder=0,
                  rasterized=True)
    admin1.plot(ax=ax, facecolor="#F5F7F8", edgecolor="#AEBCC0",
                linewidth=0.28, alpha=0.16, zorder=1)
    liaoning = admin1[admin1["NAME_1"] == "Liaoning"]
    if len(liaoning):
        liaoning.plot(ax=ax, facecolor="#F0E6D2", edgecolor="#C79B4D",
                      linewidth=0.68, alpha=0.86, zorder=2)
    # A sparse main-stem overlay gives the locator geographic structure at
    # print size without turning it into a second map.  The detailed river
    # network remains in the large corridor view below.
    try:
        nat_riv = gpd.read_file(CACHE / "rivers_s5_cn.gpkg",
                                bbox=(72, 16, 137, 55))
        nat_riv["strahler_order"] = pd.to_numeric(
            nat_riv["strahler_order"], errors="coerce").fillna(0).astype(int)
        nat_riv = nat_riv[nat_riv["strahler_order"] >= 8].to_crs(locator_crs)
        for order, col, lw, alpha in (
                (8, "#C5E1EF", 0.24, 0.52),
                (9, "#9EC9E2", 0.36, 0.72),
                (10, BLUE_MAIN, 0.50, 0.88)):
            part = nat_riv[nat_riv["strahler_order"] == order]
            if len(part):
                # The China-scale locator is a dense overview; the detailed
                # corridor map below remains vector geometry.
                # Keep river geometry editable; only the optional relief
                # image is intentionally fixed-raster.
                part.plot(ax=ax, color=col, linewidth=lw, alpha=alpha,
                          zorder=2)
    except Exception:
        pass
    marker = gpd.GeoSeries([Point(123.3, 42.3)], crs="EPSG:4326").to_crs(
        locator_crs)
    marker.plot(ax=ax, color=RED_STRONG, markersize=18, edgecolor="white",
                linewidth=0.5, zorder=4)
    ax.set_xticks([])
    ax.set_yticks([])
    lx0, ly0, lx1, ly1 = admin1.total_bounds
    xspan, yspan = lx1 - lx0, ly1 - ly0
    # Reserve a narrow eastern strip for the inset, as in Fig. 1b.
    ax.set_xlim(lx0 - 0.015 * xspan, lx1 + 0.16 * xspan)
    ax.set_ylim(ly0, ly1)
    ax.set_aspect("equal", adjustable="box")
    if len(liaoning):
        p = liaoning.geometry.iloc[0].representative_point()
        ax.text(p.x + 0.012 * xspan, p.y + 0.004 * yspan, "Liaoning",
                fontsize=FS_TICK, color=NEUTRAL_BLACK, ha="left",
                va="center", fontweight="bold", zorder=5,
                path_effects=[patheffects.withStroke(
                    linewidth=1.6, foreground="white")])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_facecolor("white")

    if TENLINE_PATH.exists():
        tenline = gpd.read_file(TENLINE_PATH).to_crs(locator_crs)
        # Match the lower-right relative position used by Fig. 1b.
        ten = ax.inset_axes([0.845, 0.020, 0.145, 0.300])
        ten.set_facecolor("white")
        admin1.plot(ax=ten, facecolor="#F5F7F8", edgecolor="#C5CED1",
                    linewidth=0.17, zorder=1)
        tenline.plot(ax=ten, color=NEUTRAL_BLACK, linewidth=0.45, zorder=3)
        tx0, ty0, tx1, ty1 = tenline.total_bounds
        ten.set_xlim(tx0 - (tx1 - tx0) * 0.12,
                     tx1 + (tx1 - tx0) * 0.12)
        ten.set_ylim(ty0 - (ty1 - ty0) * 0.10,
                     ty1 + (ty1 - ty0) * 0.10)
        ten.set_aspect("equal", adjustable="box")
        ten.set_xticks([])
        ten.set_yticks([])
        for sp in ten.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#B8C1C4")
            sp.set_linewidth(0.45)


# --------------------------------------------------------------------------
# b -- the record


def panel_b_series(ax):
    """Ammonia-nitrogen records around the documented release."""
    ser = read(CACHE / "liao_apr2021.csv")
    ser["tm"] = pd.to_datetime(ser["tm"])
    ser = ser[(ser["tm"] >= WIN[0]) & (ser["tm"] < WIN[1])]
    ons = read(PVE / "04_liao_case_onsets.csv")
    ons["event_ts"] = pd.to_datetime(ons["event_timestamp"])
    ons = ons[ons["event_ts"] >= pd.Timestamp("2021-04-19")]

    ax.axvspan(RELEASE[0], RELEASE[1], color=RED_STRONG, alpha=0.08,
               zorder=0, lw=0)
    for t in RELEASE:
        ax.axvline(t, color=RED_STRONG, lw=0.7, ls=(0, (3, 2)), zorder=1,
                   alpha=0.8)
    ax.axhline(CLASS_IV, color=RED_STRONG, lw=1.0, zorder=2, alpha=0.9)

    for sid in LIAO:
        g = ser[ser["station_id"] == sid].sort_values("tm")
        ax.plot(g["tm"], g["NH_N"].astype(float),
                lw=1.4 if sid != 1800 else 1.1, color=SEC_COLOR[sid],
                zorder=4, solid_capstyle="round")

    # Onset markers are placed on the observed value.  Individual dates are
    # intentionally not printed: the time axis and the marker key carry the
    # timing without a stack of overlapping date labels.
    for _, r in ons.iterrows():
        sid = int(r["target_station_id"])
        g = ser[(ser["station_id"] == sid) & (ser["tm"] == r["event_ts"])]
        if not len(g):
            continue
        value = float(g["NH_N"].iloc[0])
        ax.plot([r["event_ts"]], [value], marker="v", ms=5.2,
                mfc="white", mec=SEC_COLOR[sid], mew=1.1,
                ls="none", zorder=6)
    onset_handle = mpl.lines.Line2D([], [], color=NEUTRAL_DARK,
                                    marker="v", markersize=5.0,
                                    markerfacecolor="white",
                                    markeredgewidth=0.9, linestyle="none",
                                    label="onset")
    # Put the onset key at the left of the two-row legend, aligned with the
    # station keys rather than floating inside the time-series panel.
    handles = [onset_handle] + [
        mpl.lines.Line2D([], [], color=SEC_COLOR[sid], lw=1.5,
                         label=SEC_NAME[sid]) for sid in LIAO]
    ax.legend(handles=handles, loc="upper left",
              bbox_to_anchor=(0.0, 1.04), fontsize=FS_TICK, frameon=False,
              ncol=3, handlelength=1.05, handletextpad=0.30,
              columnspacing=0.75, labelspacing=0.15, borderpad=0.1)

    ax.set_yscale("log")
    ax.set_ylim(0.018, 60)
    ax.set_yticks([0.02, 0.1, 1, 10])
    ax.set_yticklabels(["0.02", "0.1", "1", "10"], fontsize=FS_TICK)
    # Keep the determinand name consistent with the event definition: use
    # NH3-N rather than introducing an undefined AN abbreviation.
    ax.set_ylabel("NH3-N", fontsize=FS_AXIS, labelpad=-5)
    ax.set_xlim(WIN[0], WIN[1] - pd.Timedelta(hours=4))
    ticks = pd.date_range("2021-04-14", "2021-04-26", freq="4D")
    ax.set_xticks(ticks)
    ax.set_xticklabels([t.strftime("%Y.%m.%d") for t in ticks],
                       fontsize=FS_TICK)
    ax.set_xlabel("")
    bare(ax)
    ax.tick_params(axis="both", pad=2)

    # The class-IV boundary remains as a horizontal reference line.  Its
    # numeric/unit label is omitted because the panel title already identifies
    # NH3-N and the line itself is the intended visual reference.


# --------------------------------------------------------------------------
# b -- the decomposition and the lag against the floor


D1_COL = {"U": 0.0, "L": 0.68, "R": 1.36}
D1_W, D1_H = 0.58, 0.72
D1_CMAP = {"U": CMAP_U, "L": CMAP_L, "R": CMAP_R}


def panel_b_support(ax):
    """Support composition for the three downstream variable-specific onsets."""
    ons = read(PVE / "04_liao_case_onsets.csv")
    ons["event_ts"] = pd.to_datetime(ons["event_timestamp"])
    ons = ons[ons["event_ts"] >= pd.Timestamp("2021-04-19")]
    ons = ons.set_index("target_station_id")

    rows = [1795, 1783, 1778]
    ys = np.arange(len(rows))[::-1]
    for y, sid in zip(ys, rows):
        r = ons.loc[sid]
        left = 0.0
        for k in ("U", "L", "R"):
            w = float(r[f"{k.lower()}_share_pos"])
            ax.barh(y, w, left=left, height=0.52, color=SUP_COLOR[k],
                    edgecolor="white", linewidth=0.8, zorder=2)
            if w >= 0.12:
                txt = f"{100 * w:.0f}%"
                ax.text(left + w / 2, y, txt, fontsize=FS_TICK,
                        color=NEUTRAL_BLACK, ha="center", va="center", zorder=3)
            left += w
    ax.set_yticks(ys)
    ax.set_yticklabels([SEC_NAME[sid].replace(" Bridge", "") for sid in rows],
                       fontsize=FS_TICK)
    ax.set_xlim(0, 1.12)
    ax.set_ylim(-0.55, 2.55)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "50", "100"], fontsize=FS_TICK)
    ax.set_xlabel("Support share (%)", fontsize=FS_AXIS, labelpad=1.0)
    handles = [mpl.patches.Patch(facecolor=SUP_COLOR[k], edgecolor="none",
                                 label=k)
               for k in ("U", "L", "R")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.20),
              frameon=False, fontsize=FS_TICK, ncol=3, handlelength=0.75,
              handletextpad=0.22, columnspacing=0.45, borderpad=0.1)
    bare(ax)


def panel_b_lag(ax):
    """Connected lag dot plot for the selected Zhuershan--Mahushan edge."""
    lags = read(PVE / "04_liao_chain_lags.csv").set_index("edge")
    contrib = read(PVE / "04_liao_edge_lag_contrib.csv")
    key = "1795->1783"
    kmin = float(lags.loc[key, "k_min_steps"]) * 4.0
    obs = float(lags.loc[key, "onset_lag_hours"])
    act = float(contrib[(contrib["edge_key"] == key)
                        & (contrib["edge_weight_norm"] != 0)]
                ["lag_hours"].iloc[0])

    ax.axvspan(kmin, 168.0, color=TEAL, alpha=0.08, zorder=0)
    rows = [(3, kmin, "min", NEUTRAL_DARK, "|"),
            (2, act, "weighted", BLUE_SECONDARY, "D"),
            (1, obs, "observed", NEUTRAL_BLACK, "o"),
            (0, 168.0, "limit", TEAL, "|")]
    xs = [h for _, h, _, _, _ in rows]
    ys = [y for y, _, _, _, _ in rows]
    ax.plot(xs, ys, color=TEAL, linewidth=1.1, alpha=0.65, zorder=1)
    for y, h, _, col, mk in rows:
        ax.plot(h, y, marker=mk, ms=7.0 if mk != "|" else 10,
                mfc=col if mk != "o" else "white", mec=col, mew=1.2,
                ls="none", zorder=3)
        if h < 150:
            ax.text(h + 3.0, y, f"{h:.0f}", fontsize=FS_TICK,
                    color=NEUTRAL_BLACK, ha="left", va="center",
                    fontweight="bold")
        else:
            ax.text(h - 3.0, y, f"{h:.0f}", fontsize=FS_TICK,
                    color=NEUTRAL_BLACK, ha="right", va="center",
                    fontweight="bold")
    ax.set_xlim(28, 176)
    # Explicit ticks keep the terminal ``200`` label outside the axis range
    # from being emitted into the narrow gap beside the time-series panel.
    ax.set_xticks([40, 80, 120, 160])
    ax.set_ylim(-0.45, 3.45)
    ax.set_yticks([3, 2, 1, 0])
    ax.set_yticklabels(["min", "weighted", "observed", "limit"],
                       fontsize=FS_TICK)
    ax.set_xlabel("Lag (h)", fontsize=FS_AXIS, labelpad=1.0)
    ax.text(0.97, 0.96, "Zhuershan \u2192 Mahushan",
            transform=ax.transAxes, fontsize=FS_TICK,
            color=NEUTRAL_BLACK, ha="right", va="top")
    # Prevent Matplotlib's automatic scientific/offset text (for example
    # ``+200``) from appearing above the lag axis and colliding with the
    # adjacent time-series tick labels in the compact two-column layout.
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.xaxis.get_offset_text().set_visible(False)
    bare(ax, keep=("bottom",))


def panel_b_diag_strip(ax):
    """Compact support-and-lag strip integrated into the map column.

    The full-size support and lag views are useful during checking, but a
    separate third column made the main figure too wide.  This strip keeps the
    same values and encodings in one compact diagnostic: stacked support bars
    on the left and the selected 1795-to-1783 lag interval on the right.
    """
    ons = read(PVE / "04_liao_case_onsets.csv")
    ons["event_ts"] = pd.to_datetime(ons["event_timestamp"])
    ons = ons[ons["event_ts"] >= pd.Timestamp("2021-04-19")]
    ons = ons.set_index("target_station_id")

    lags = read(PVE / "04_liao_chain_lags.csv").set_index("edge")
    contrib = read(PVE / "04_liao_edge_lag_contrib.csv")
    key = "1795->1783"
    kmin = float(lags.loc[key, "k_min_steps"]) * 4.0
    obs = float(lags.loc[key, "onset_lag_hours"])
    act = float(contrib[(contrib["edge_key"] == key)
                        & (contrib["edge_weight_norm"] != 0)]
                ["lag_hours"].iloc[0])

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Left: support shares at the three downstream sections.
    ax.text(0.01, 1.04, "support", fontsize=FS_TICK - 0.4,
            color=NEUTRAL_BLACK, ha="left", va="bottom", clip_on=False)
    for x, k in zip((0.18, 0.30, 0.42), ("U", "L", "R")):
        ax.add_patch(mpl.patches.Rectangle((x, 0.84), 0.018, 0.045,
                                           facecolor=SUP_COLOR[k],
                                           edgecolor="none", clip_on=False))
        ax.text(x + 0.025, 0.862, k, fontsize=FS_TICK - 0.7,
                color=NEUTRAL_BLACK, ha="left", va="center")

    rows = [1795, 1783, 1778]
    for y, sid in zip((0.66, 0.43, 0.20), rows):
        r = ons.loc[sid]
        ax.text(0.01, y, f"{sid}", fontsize=FS_TICK - 0.3,
                color=NEUTRAL_BLACK, ha="left", va="center")
        left = 0.16
        for k in ("U", "L", "R"):
            w = float(r[f"{k.lower()}_share_pos"])
            ax.add_patch(mpl.patches.Rectangle(
                (left, y - 0.055), w * 0.31, 0.11,
                facecolor=SUP_COLOR[k], edgecolor="white", linewidth=0.5))
            left += w * 0.31
        ax.text(0.315, y, "1.00", fontsize=FS_TICK - 0.4,
                color=NEUTRAL_BLACK, ha="center", va="center")

    # Right: the four lag markers, compressed to the same visual height.
    ax.text(0.54, 0.98, "lag (h), 1795 \u2192 1783",
            fontsize=FS_TICK - 0.4, color=NEUTRAL_BLACK,
            ha="left", va="top")
    xlo, xhi = 0.60, 0.99
    def xlag(h):
        return xlo + (float(h) - 28.0) / (176.0 - 28.0) * (xhi - xlo)

    lag_rows = [(0.68, kmin, NEUTRAL_DARK, "min"),
                (0.47, act, BLUE_SECONDARY, "wt"),
                (0.27, obs, NEUTRAL_BLACK, "obs"),
                (0.07, 168.0, TEAL, "lim")]
    for y, h, col, lab in lag_rows:
        ax.hlines(y, xlo, xhi, color="#E1EAEC", linewidth=2.0, zorder=1)
        x = xlag(h)
        marker = "|" if lab in {"min", "lim"} else ("D" if lab == "wt" else "o")
        ax.plot(x, y, marker=marker, ms=6.0 if marker != "|" else 9.0,
                mfc=col if marker != "o" else "white", mec=col,
                mew=1.0, ls="none", zorder=3)
        ax.text(0.535, y, lab, fontsize=FS_TICK - 0.7,
                color=NEUTRAL_BLACK, ha="right", va="center")
        if h < 150:
            ax.text(x + 0.012, y, f"{h:.0f}", fontsize=FS_TICK - 0.4,
                    color=NEUTRAL_BLACK, ha="left", va="center",
                    fontweight="bold")
        else:
            ax.text(x - 0.012, y, f"{h:.0f}", fontsize=FS_TICK - 0.4,
                    color=NEUTRAL_BLACK, ha="right", va="center",
                    fontweight="bold")
    ax.text(0.79, -0.02, "h", fontsize=FS_TICK - 0.5,
            color=NEUTRAL_BLACK, ha="center", va="top")


def panel_b_diag_column(ax):
    """Vertical support/lag diagnostic placed between map and record."""
    ons = read(PVE / "04_liao_case_onsets.csv")
    ons["event_ts"] = pd.to_datetime(ons["event_timestamp"])
    ons = ons[ons["event_ts"] >= pd.Timestamp("2021-04-19")]
    ons = ons.set_index("target_station_id")

    lags = read(PVE / "04_liao_chain_lags.csv").set_index("edge")
    contrib = read(PVE / "04_liao_edge_lag_contrib.csv")
    key = "1795->1783"
    kmin = float(lags.loc[key, "k_min_steps"]) * 4.0
    obs = float(lags.loc[key, "onset_lag_hours"])
    act = float(contrib[(contrib["edge_key"] == key)
                        & (contrib["edge_weight_norm"] != 0)]
                ["lag_hours"].iloc[0])

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Support composition in the upper half.  Use names rather than database
    # identifiers so the diagnostic remains interpretable when read alone.
    ax.text(0.01, 1.03, "support", fontsize=FS_TICK,
            color=NEUTRAL_BLACK, ha="left", va="bottom", clip_on=False)
    for x, k in zip((0.43, 0.64, 0.85), ("U", "L", "R")):
        ax.add_patch(mpl.patches.Rectangle((x, 0.965), 0.028, 0.035,
                                           facecolor=SUP_COLOR[k],
                                           edgecolor="none", clip_on=False))
        ax.text(x + 0.036, 0.982, k, fontsize=FS_TICK,
                color=NEUTRAL_BLACK, ha="left", va="center")

    short_name = {1795: "Zhuershan", 1783: "Mahushan",
                  1778: "Juliuhe"}
    for y, sid in zip((0.87, 0.76, 0.65), (1795, 1783, 1778)):
        r = ons.loc[sid]
        ax.text(0.01, y, short_name[sid], fontsize=FS_TICK,
                color=NEUTRAL_BLACK, ha="left", va="center")
        left = 0.43
        for k in ("U", "L", "R"):
            w = float(r[f"{k.lower()}_share_pos"])
            ax.add_patch(mpl.patches.Rectangle(
                (left, y - 0.032), w * 0.52, 0.064,
                facecolor=SUP_COLOR[k], edgecolor="white", linewidth=0.4))
            left += w * 0.52
        ax.text(0.72, y, "1.00", fontsize=FS_TICK,
                color=NEUTRAL_BLACK, ha="center", va="center")

    # Lag interval in the lower half.  A single interval strip replaces the
    # former four horizontal tracks: the admissible range is the band, while
    # the weighted and observed lags are points on the same scale.
    ax.text(0.01, 0.52, "lag (h)", fontsize=FS_TICK,
            color=NEUTRAL_BLACK, ha="left", va="bottom")
    ax.text(0.01, 0.445, "Zhuershan \u2192 Mahushan", fontsize=FS_TICK,
            color=NEUTRAL_BLACK, ha="left", va="center")
    xlo, xhi = 0.31, 0.99
    def xlag(h):
        return xlo + (float(h) - 28.0) / (176.0 - 28.0) * (xhi - xlo)

    x_min, x_lim = xlag(kmin), xlag(168.0)
    # A translucent admissible band and a connected sequence of points make
    # the temporal ordering visible without four competing horizontal rules.
    ax.add_patch(mpl.patches.Rectangle(
        (x_min, 0.02), x_lim - x_min, 0.42,
        facecolor=TEAL, edgecolor="none", alpha=0.08, zorder=0))
    lag_points = [
        (0.36, kmin, "min", NEUTRAL_DARK, "|"),
        (0.26, act, "wt", BLUE_SECONDARY, "D"),
        (0.16, obs, "obs", NEUTRAL_BLACK, "o"),
        (0.06, 168.0, "lim", TEAL, "|"),
    ]
    xs = [xlag(h) for _, h, _, _, _ in lag_points]
    ys = [y for y, _, _, _, _ in lag_points]
    ax.plot(xs, ys, color=TEAL, linewidth=1.1, alpha=0.60, zorder=1)
    for y, h, lab, col, marker in lag_points:
        x = xlag(h)
        ax.plot(x, y, marker=marker,
                ms=6.0 if marker != "|" else 8.0,
                mfc=col if marker != "o" else "white", mec=col,
                mew=1.0, ls="none", zorder=3)
        ax.text(0.25, y, lab, fontsize=FS_TICK,
                color=NEUTRAL_BLACK, ha="right", va="center")
        if h < 150:
            ax.text(x + 0.014, y, f"{h:.0f}", fontsize=FS_TICK,
                    color=NEUTRAL_BLACK, ha="left", va="center",
                    fontweight="bold")
        else:
            ax.text(x - 0.085, y, f"{h:.0f}", fontsize=FS_TICK,
                    color=NEUTRAL_BLACK, ha="right", va="center",
                    fontweight="bold")



# --------------------------------------------------------------------------
# audit and export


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
            # COD-Mn is intentionally drawn as two text objects so that Mn
            # is smaller and lower than COD. Their bounding boxes therefore
            # overlap by design, although the rendered label is legible.
            if {boxes[i][0], boxes[j][0]} == {"COD", "Mn"}:
                continue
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

    # Top row: the event-definition mechanism and its variable-level audit.
    # The Sankey receives more vertical room than in the previous version;
    # the reduced width is compensated by removing unused horizontal white
    # space from its right side.
    a = ax_in(fig, 0.42, 3.60, 4.45, 1.55)
    panel_a(a)

    a_omission = ax_in(fig, 5.02, 3.60, 1.85, 1.55)
    panel_a_omission(a_omission)

    # Panel b uses a compact 2 x 2 evidence block on the left (locator,
    # corridor, support and lag) and the concentration record on the right.
    # The shorter block removes unused lower whitespace while preserving the
    # 8--10 pt type scale.
    b_locator = ax_in(fig, 0.10, 1.70, 1.45, 1.02)
    panel_b_locator(b_locator)

    b_map = ax_in(fig, 1.86, 1.70, 1.95, 1.02)
    panel_b_map(b_map)

    # Reserve enough left margin for the station names in the support panel;
    # the panel remains the lower-left member of the evidence block.
    b_support = ax_in(fig, 0.68, 0.37, 0.92, 0.98)
    panel_b_support(b_support)

    b_lag = ax_in(fig, 2.08, 0.37, 1.72, 0.98)
    panel_b_lag(b_lag)

    b_series = ax_in(fig, 4.45, 0.37, 2.42, 2.35)
    panel_b_series(b_series)

    # The top two views share panel a; the complete documented Liao case
    # below shares panel b. Descriptors identify the internal views without
    # introducing additional subpanel letters.
    head(fig, "a", "Composite events omit later crossings", 0.16, 5.40)
    fig.text(5.02 / W_IN, 5.40 / H_IN,
             "Variable-specific events omitted", fontsize=FS_AXIS,
             ha="left", va="baseline", color=NEUTRAL_BLACK)
    fig.text(0.04 / W_IN, 3.18 / H_IN, "b", fontsize=FS_LETTER,
             fontweight="bold", ha="left", va="baseline",
             color=NEUTRAL_BLACK)

    # SVG retains editable paths and embeds only the DEM at high resolution.
    for ext, kw in ((".png", dict(dpi=600)), (".pdf", {}),
                    (".svg", dict(dpi=600))):
        fig.savefig(FIG / f"Fig4{ext}", **kw)

    smallest, sizes, hits, pairs = audit(fig, FIG / "Fig4.svg")
    print(f"Fig4  smallest type in SVG: {smallest} pt")
    print(f"      sizes: {sizes}")
    print(f"      overlapping text pairs: {hits}")
    for p in pairs[:24]:
        safe = repr(p).encode("ascii", "backslashreplace").decode("ascii")
        print("       ", safe)
    plt.close(fig)


if __name__ == "__main__":
    main()
