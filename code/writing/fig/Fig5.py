"""Fig. 5 | Where the ordering of the two supports varies.

Built to the Nature sub-journal specification of 2026-08-15: 183 mm double
column, Arial 8-10 pt, editable text in SVG and PDF, PNG at 600 dpi, one blue
family and one neutral family, with a single red reserved for callouts and
never used as a data series. Laid out directly with `fig.add_axes`, as Fig. 4
is, rather than through the solver in `style.py`.

The lead is the mean share of the observed state carried by local persistence
minus the mean share carried by the upstream section, positive wherever local
persistence is ahead. A different form in every panel:
    a   a choropleth of the ten first-level water-resource regions, one blue
        ramp, the value printed inside each region.
    b   two shares against Strahler order as curves with their intervals, the
        three orders that do not separate marked by open circles and a hatched
        column rather than by a hue of their own.
    c   a slope graph, dry to flood, one line per region and one heavier line
        for the whole record.
    d   a proportion bar for corridor concentration, and a descending set of
        boundary scales beneath it.

Every number drawn, with its file:
    a  standardised lead per region, +0.1392 (Huai) to +0.2500 (Songhua),
       all ten positive           expAB/het_h1_variable_standardised.csv,
                                  corrected per region label at
                                  writing/audit41/h1_recomputed.csv
       region polygons            data/geo/basin_shp/china_10_river_basins.shp
       ten-dash line              data/geo/tenline/tenline.shp
    b  U_mean, L_mean and their intervals for Strahler 1..9, and the verdict
       on the difference; orders 1, 2 and 3 not resolved, at 6, 5 and 13
       sections                   expAB/het_main_strata.csv (H3_strahler_order)
       0.3534 for order 3 and below against 0.2408 over all sections
                                  expAB/het_main_strata.csv
                                  (H3_strahler_band, OVERALL)
    c  dry +0.2099 over 15,361 onsets and flood +0.1727 over 21,680
                                  expAB/het_main_strata.csv
                                  (H2_season[basin-specific])
       twenty region-by-season cells, 17 resolved, none reversed
                                  expAB/het_h2_season_by_region.csv
    d  19,494 onsets with an upstream share at or above 0.3; one corridor
       carries at least three-fifths of the upstream support in 94.16%; at
       least half the support crosses an administrative boundary in 35.49% of
       them, from 48.10% at river boundaries to 0.06% at the boundaries of the
       first-level water-resource regions (coordinate-adjudicated labels)
       712 corridors              expAB/lag_precision/LAG_PRECISION_SUMMARY.md

The boundary values match the coordinate-adjudicated station-region labels
(writing/41_AUDIT_section_geometry.md); this correction materially reduces
the first-level-region share relative to the recorded labels.
The event-level values are read from `table_boundary_crossing_corrected.csv`
and the exclusive structure partition from `table_structure_split_corrected.csv`.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
import matplotlib.transforms as mtransforms

ROOT = Path(__file__).resolve().parents[2]
FIG = Path(__file__).resolve().parent
CACHE = FIG / "cache"
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"
BASINS = ROOT / "data" / "geo" / "basin_shp" / "china_10_river_basins.shp"
TENLINE = ROOT / "data" / "geo" / "tenline" / "tenline.shp"
# Resolution used for deliberately rasterized background layers in SVG.
# Text, axes and annotations remain native SVG objects.
DPI_SVG_RASTER = 600

ALBERS = ("+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 "
          "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs")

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


def _mathtext_full_size():
    """Set a mathtext subscript at the size of the type around it.

    Matplotlib sets a subscript at 0.7 of its base, which puts the "Mn" of
    COD$_{Mn}$ at 5.6 pt under an 8 pt label -- the only type in the figure
    below the 8 pt floor. The shrink factor is a module constant rather
    than an rcParam, so it is set here (same fix as writing/fig/Fig4.py).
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

BLUE_MAIN = "#3B82C4"
BLUE_SECONDARY = "#35A7A0"
NEUTRAL_LIGHT = "#CFCECE"
NEUTRAL_MID = "#767676"
NEUTRAL_DARK = "#4D4D4D"
NEUTRAL_BLACK = "#272727"
RED_STRONG = "#E69F00"
COAST = "#BFBFBF"

FS_TICK = 8
FS_AXIS = 9
FS_LEAD = 10
FS_LETTER = 10

# 176mm is the sub-journal spec's own maximum, not a height every figure
# has to fill -- panel d's own bottom margin (once d was anchored to
# a_grid's own bottom rather than to the page's) left far more blank page
# below it than panel a keeps above the "a" header, so the canvas itself
# is trimmed by that same amount (Y_SHIFT) rather than leaving the slack
# in place. Every absolute y ax_in/head/subhead place a panel or a label
# at is still stated in the original 176mm frame -- these two constants
# are what convert that into the trimmed canvas's own coordinates, so no
# call site anywhere else in this file needed to change.
Y_SHIFT = 0.40
W_IN, H_IN = 183 / 25.4, 176 / 25.4 - Y_SHIFT

N_SUBSET = 19_494        # onsets with an upstream share at or above 0.3
N_CORRIDORS = 712

REGION_EN = {"SE-rivers": "Southeast rivers", "NW-rivers": "Northwest rivers",
             "SW-rivers": "Southwest rivers", "Songhua": "Songhua",
             "Hai": "Hai", "Huai": "Huai", "Pearl": "Pearl", "Liao": "Liao",
             "Yangtze": "Yangtze", "Yellow": "Yellow"}

# the shapefile's own English names, back to the tags the het tables use
SHP_TO_TAG = {"Songhua River": "Songhua", "Liao River": "Liao",
              "Hai River": "Hai", "Yellow River": "Yellow",
              "Huai River": "Huai", "Yangtze River": "Yangtze",
              "Pearl River": "Pearl", "Southeast Rivers": "SE-rivers",
              "Southwest Rivers": "SW-rivers",
              "Northwest Rivers": "NW-rivers"}

# label nudges, in Albers metres, so no label leaves its own region
NUDGE = {"Songhua": (1.6e5, -1.0e5), "Liao": (2.9e5, 0.7e5),
         "Hai": (3.2e5, 0.4e5), "Yellow": (1.2e5, 0.4e5),
         "Huai": (3.0e5, -0.6e5), "Yangtze": (-1.8e5, 0.7e5),
         "Pearl": (-1.8e5, -0.8e5), "SE-rivers": (2.4e5, 2.4e5),
         "SW-rivers": (-1.6e5, -0.5e5), "NW-rivers": (-4.8e5, -1.6e5)}

# region order used by the a-grid and c-grid, west-interior to east-coast,
# matching no particular published order but held fixed across both panels
REGION_ORDER = ["NW-rivers", "SW-rivers", "Yellow", "Yangtze", "Pearl",
                "Huai", "Hai", "Liao", "Songhua", "SE-rivers"]
VAR_SHORT = {"NH_N": "NH3-N", "TN": "TN", "TP": "TP", "IMN": "COD$_{Mn}$",
             "DO": "DO"}
VAR_ORDER = ["NH_N", "TN", "TP", "IMN", "DO"]

CMAP_TILE = LinearSegmentedColormap.from_list(
    "a_grid", ["#EEF6FB", "#9FD4E5", "#3B82C4"])


def _luminance(rgb):
    r, g, b = rgb[:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def tile(ax, x, y, w, h, frac, cmap, text, fontsize=FS_TICK, rounding=0.10,
         zorder=3, textcolor=None):
    """A rounded, colour-graded cell: fill shade carries the value, the
    exact number or verdict is still printed inside it."""
    frac = min(max(float(frac), 0.0), 1.0)
    fc = cmap(frac)
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h,
                 boxstyle=f"round,pad=0,rounding_size={rounding}",
                 fc=fc, ec="white", lw=1.0, zorder=zorder))
    if text:
        txtcol = textcolor or ("white" if _luminance(fc) < 0.6
                                else NEUTRAL_BLACK)
        ax.text(x + w / 2, y, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=txtcol,
                zorder=zorder + 1)


def read(path: Path, **kw) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8", **kw)
    d.columns = [c.lstrip("\ufeff") for c in d.columns]
    return d


def tag(s: str) -> str:
    """The English tag inside the parentheses of a het stratum label."""
    m = re.search(r"\(([^)]+)\)", str(s))
    return m.group(1).strip() if m else str(s).strip()


def ax_in(fig, x, y, w, h):
    return fig.add_axes([x / W_IN, (y - Y_SHIFT) / H_IN, w / W_IN, h / H_IN])


def head(fig, ch, text, x, y, gap=0.20):
    fig.text(x / W_IN, (y - Y_SHIFT) / H_IN, ch, fontsize=FS_LETTER,
             fontweight="bold", ha="left", va="baseline",
             color=NEUTRAL_BLACK)
    fig.text((x + gap) / W_IN, (y - Y_SHIFT) / H_IN, text, fontsize=FS_AXIS,
             ha="left", va="baseline", color=NEUTRAL_BLACK)


def subhead(fig, text, x, y, color=NEUTRAL_BLACK, fs=FS_TICK):
    fig.text(x / W_IN, (y - Y_SHIFT) / H_IN, text, fontsize=fs, ha="left",
             va="baseline", color=color)


def bare(ax, keep=("left", "bottom")):
    for k, sp in ax.spines.items():
        sp.set_visible(k in keep)
        sp.set_color(NEUTRAL_DARK)


# --------------------------------------------------------------------------
# a -- the ten first-level water-resource regions


def panel_a(ax):
    """The standardised lead of local persistence, region by region.

    One hue, light to dark, on the region fill -- the region-by-variable
    grid below repeats this colour language at a finer grain. The label is
    one style throughout: dark text with a white halo, legible on every
    shade the ramp produces, rather than switching to white ink on the
    darkest regions.
    """
    import geopandas as gpd
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    d = read(EXPAB / "het_h1_variable_standardised.csv")
    d["tag"] = d["region"].map(tag)
    val = dict(zip(d["tag"], d["L_minus_U_standardised"]))

    # het_h1_variable_standardised.csv carries region labels from the
    # station registry, 34 of which a later audit
    # (writing/41_AUDIT_section_geometry.md) found do not match the
    # section's own coordinates; four of those sections carry analysed
    # events. writing/audit41/h1_recomputed.csv's "shapefile" rows rerun
    # the same estimator under the coordinate-derived labels -- the largest
    # single-region change is 0.0063 and no PASS/FAIL verdict changes, but
    # the standardised value is what panel a prints, so the corrected
    # version is used here.
    fix = read(ROOT / "writing" / "audit41" / "h1_recomputed.csv")
    fix = fix[fix["labels"] == "shapefile"].set_index("region")
    val.update(fix["std"].to_dict())

    g = gpd.read_file(BASINS).to_crs(ALBERS)
    g["tag"] = g["basin_na_1"].str.strip().map(SHP_TO_TAG)
    g["v"] = g["tag"].map(val)

    # this panel's own 10-region range -- each of the three L-U grids in
    # this figure (here, the region-by-variable grid and the season grid)
    # uses its own value range, so the colour bars below are not comparable
    # across panels; each carries its own tick marks for that reason.
    lo, hi = float(min(val.values())), float(max(val.values()))
    vmin, vmax = lo - 0.006, hi + 0.004
    norm = Normalize(vmin=vmin, vmax=vmax)
    # each region polygon carries thousands of interior rings (small
    # islands, lake holes, digitisation artefacts); plotting the fill with
    # an edgecolor draws every one of those rings as a line, which is the
    # "extra sub-basin outline" clutter. The fill uses the full geometry
    # (interior rings correctly cut out of the colour); the boundary is
    # drawn separately from exterior rings only, ten lines and no more.
    g.plot(ax=ax, color=[CMAP_TILE(norm(v)) for v in g["v"]],
           edgecolor="none", zorder=2, rasterized=True, aspect=None)

    def parts(geom):
        return geom.geoms if geom.geom_type == "MultiPolygon" else [geom]

    outline = unary_union([LineString(p.exterior.coords)
                           for geom in g.geometry for p in parts(geom)])
    gpd.GeoSeries([outline], crs=g.crs).plot(
        ax=ax, color="#8C8C8C", linewidth=0.35, zorder=3, rasterized=True,
        aspect=None)

    for _, r in g.iterrows():
        geom = r.geometry
        geom = (max(geom.geoms, key=lambda p: p.area)
                if geom.geom_type == "MultiPolygon" else geom)
        p = geom.representative_point()
        dx, dy = NUDGE.get(r["tag"], (0.0, 0.0))
        v = val[r["tag"]]
        ax.text(p.x + dx, p.y + dy,
                f"{REGION_EN[r['tag']]}\n+{100 * v:.1f}",
                fontsize=FS_TICK, color=NEUTRAL_BLACK, ha="center",
                va="center", linespacing=1.15, zorder=8,
                bbox=dict(boxstyle="round,pad=0.04", facecolor="white",
                          edgecolor="none", alpha=0.58))

    b = g.total_bounds
    pad = 0.012 * (b[2] - b[0])
    # a wider margin on the east side only, empty sea for the ten-dash-line
    # inset to sit in -- Fig. 1b's own solution to the same placement
    # problem, rather than a box that overlaps the coastline or Taiwan
    ax.set_xlim(b[0] - pad, b[2] + 0.16 * (b[2] - b[0]))
    ax.set_ylim(b[1] - pad, b[3] + pad)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    cb = ax.inset_axes([0.035, 0.048, 0.24, 0.030])
    grad = np.linspace(0, 1, 256)[None, :]
    cb.imshow(grad, aspect="auto", cmap=CMAP_TILE, origin="lower",
              extent=[vmin, vmax, 0, 1])
    cb.set_yticks([])
    ticks = [round(lo, 2), round((lo + hi) / 2, 2), round(hi, 2)]
    cb.set_xticks(ticks)
    cb.set_xticklabels([f"{100 * t:.0f}" for t in ticks], fontsize=FS_TICK)
    cb.tick_params(length=2.0, pad=1.6, colors=NEUTRAL_BLACK)
    for sp in cb.spines.values():
        sp.set_visible(False)
    ax.text(0.035, 0.115, "Standardised L − U\n(percentage points)",
            transform=ax.transAxes, fontsize=FS_TICK, color=NEUTRAL_BLACK,
            ha="left", va="bottom", linespacing=1.05)

    # the ten-dash line, in the sea margin reserved above, at the same
    # relative position Fig. 1b places it
    ins = ax.inset_axes([0.855, 0.035, 0.125, 0.25])
    ins.set_facecolor("white")
    g.plot(ax=ins, facecolor="#EDEDED", edgecolor="none", zorder=1,
           rasterized=True)
    tl = (gpd.read_file(TENLINE).set_crs("EPSG:4490", allow_override=True)
          .to_crs(ALBERS))
    tl.plot(ax=ins, color=NEUTRAL_BLACK, linewidth=0.5, zorder=3)
    tb = tl.total_bounds
    ins.set_xlim(tb[0] - 1.4e5, tb[2] + 1.4e5)
    ins.set_ylim(tb[1] - 1.4e5, tb[3] + 2.2e5)
    ins.set_aspect("equal", adjustable="box")
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(COAST)
        sp.set_linewidth(0.45)


# two letters throughout, not a mix of two-letter and full-word tags: at
# the width the grids run under panel a alone, a full "Yangtze" or
# "Songhua" is wider than the column it labels and overlaps its neighbour.
# Panel a's own map still carries the full names, one tap away above.
REGION_TAG_SHORT = {"NW-rivers": "NW", "SW-rivers": "SW", "Yellow": "YL",
                     "Yangtze": "YZ", "Pearl": "PL", "Huai": "HU",
                     "Hai": "HA", "Liao": "LI", "Songhua": "SH",
                     "SE-rivers": "SE"}
AGRID_W, AGRID_H = 0.82, 0.76


def panel_a_grid(ax):
    """Every region-by-variable cell behind the '36 of 42 separate' claim.

    Ten regions by up to five determinands -- total nitrogen exists only
    where the standard evaluates it, at impounded sections, so eight of the
    ten regions leave that column blank rather than showing a zero. Fill
    shade carries the standardised lead; a dashed outline rather than a
    filled one marks a cell whose interval still covers zero.
    """
    d = read(EXPAB / "table_het_corrected_h1_region_by_variable.csv")
    d = d[d["arm"] == "C"].copy()
    parts = d["stratum"].str.split("|", expand=True)
    d["region"] = parts[0].str.strip()
    d["variable"] = parts[1].str.strip()
    d = d.set_index(["region", "variable"])

    # this grid's own 42-cell range -- not panel a's 10-region range, see
    # the note at panel_a's own norm
    vlo = float(d["L_minus_U"].min())
    vhi = float(d["L_minus_U"].max())

    for ci, reg in enumerate(REGION_ORDER):
        for ri, var in enumerate(VAR_ORDER):
            if (reg, var) not in d.index:
                continue
            row = d.loc[(reg, var)]
            y = len(VAR_ORDER) - 1 - ri
            resolved = row["LU_verdict"] == "PASS"
            fc = CMAP_TILE((row["L_minus_U"] - vlo) / (vhi - vlo))
            ax.add_patch(FancyBboxPatch(
                (ci, y - AGRID_H / 2), AGRID_W, AGRID_H,
                boxstyle="round,pad=0,rounding_size=0.07",
                fc=fc if resolved else "white",
                ec="white" if resolved else NEUTRAL_MID,
                lw=0.8, ls="-" if resolved else (0, (1.6, 1.2)), zorder=3))

    for ri, var in enumerate(VAR_ORDER):
        y = len(VAR_ORDER) - 1 - ri
        ax.text(-0.22, y, VAR_SHORT[var], fontsize=FS_TICK,
                color=NEUTRAL_BLACK, ha="right", va="center")
    for ci, reg in enumerate(REGION_ORDER):
        ax.text(ci + AGRID_W / 2, len(VAR_ORDER) - 1 + 0.62,
                REGION_TAG_SHORT[reg], fontsize=FS_TICK, color=NEUTRAL_BLACK,
                ha="center", va="bottom")

    # legend sits below the grid rather than beside it, so the panel needs
    # no more width than the ten columns themselves -- this is what lets it
    # sit directly under the map at the map's own width, rather than
    # spanning the full figure below both a and b. one row, not two -- the
    # "Standardised L - U" phrase is dropped here since panel a's own
    # colour bar and panel c both already carry it; the tick numbers on
    # this gradient still carry the scale.
    ly = -1.05
    ax.add_patch(FancyBboxPatch((0.0, ly - AGRID_H / 2), AGRID_W, AGRID_H,
                 boxstyle="round,pad=0,rounding_size=0.07",
                 fc=CMAP_TILE(0.7), ec="white", lw=0.8, zorder=3))
    ax.text(AGRID_W + 0.14, ly, "Resolved", fontsize=FS_TICK,
            color=NEUTRAL_BLACK, ha="left", va="center")
    ax.add_patch(FancyBboxPatch((3.03, ly - AGRID_H / 2), AGRID_W, AGRID_H,
                 boxstyle="round,pad=0,rounding_size=0.07",
                 fc="white", ec=NEUTRAL_MID, lw=0.8, ls=(0, (1.6, 1.2)),
                 zorder=3))
    ax.text(3.03 + AGRID_W + 0.14, ly, "Not resolved", fontsize=FS_TICK,
            color=NEUTRAL_BLACK, ha="left", va="center")

    # second row, not sharing the first with "Resolved"/"Not resolved" --
    # this grid's own column is too narrow for both pairs on one line --
    # but the label and its own bar are on the very same row as each
    # other here, immediately next to it, the way panel a's own colour
    # bar keeps its label with it rather than on a line of its own.
    ly2 = ly - 0.60
    ax.text(0, ly2, "L − U (pp)", fontsize=FS_TICK,
            color=NEUTRAL_BLACK, ha="left", va="center")
    cbx0 = 4.35
    cb = ax.inset_axes([cbx0, ly2 - 0.24, 1.55, 0.48], transform=ax.transData)
    grad = np.linspace(0, 1, 256)[None, :]
    cb.imshow(grad, aspect="auto", cmap=CMAP_TILE, origin="lower",
              extent=[vlo, vhi, 0, 1])
    cb.set_yticks([])
    # two ticks, not three -- this grid's own gradient bar is too narrow at
    # column width for three 4-character labels without crowding
    gticks = [round(vlo, 2), round(vhi, 2)]
    cb.set_xticks(gticks)
    cb.set_xticklabels([f"{100 * t:.0f}" for t in gticks], fontsize=FS_TICK)
    cb.tick_params(length=2.0, pad=1.6, colors=NEUTRAL_BLACK)
    for sp in cb.spines.values():
        sp.set_visible(False)

    ax.set_xlim(-1.55, len(REGION_ORDER) + 0.15)
    ax.set_ylim(-2.15, len(VAR_ORDER) + 1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# --------------------------------------------------------------------------
# b -- all nine Strahler orders


def panel_b(ax):
    """Both supports against channel order, as a widening channel profile.

    A pale wedge behind the data widens left to right, standing for the
    channel itself getting physically larger with Strahler order -- it
    carries no value and is not on the y-axis. The data are two ribbons
    drawn from a centre line, local persistence above and upstream support
    below, at their real share of the observed state; the three orders
    whose difference does not clear zero are hatched rather than filled, so
    they stay on the page rather than being dropped.
    """
    d = read(EXPAB / "het_main_strata.csv")
    o = d[d["dimension"] == "H3_strahler_order"].copy()
    o["order"] = o["stratum"].str.extract(r"(\d+)").astype(int)
    o = o.sort_values("order")
    overall = d[d["dimension"] == "OVERALL"].iloc[0]

    x = o["order"].to_numpy()
    L, U = o["L_mean"].to_numpy(), o["U_mean"].to_numpy()
    unres = (o["LU_verdict"] != "PASS").to_numpy()

    # the backdrop: a schematic widening of the channel with order, no
    # value attached, drawn well behind the data ribbons
    xf = np.linspace(x.min(), x.max(), 200)
    depth = 0.10 + 0.050 * (xf - x.min())
    ax.fill_between(xf, -depth, depth, color="#EFF4F8", zorder=0, lw=0)

    xs = np.linspace(x.min(), x.max(), 400)
    Ls = np.interp(xs, x, L)
    Us = np.interp(xs, x, U)
    ax.plot(xs, Ls, lw=0.9, color=BLUE_MAIN, zorder=3)
    ax.plot(xs, -Us, lw=0.9, color=NEUTRAL_DARK, zorder=3)
    ax.fill_between(xs, 0, Ls, color=BLUE_MAIN, alpha=0.28, zorder=2, lw=0)
    ax.fill_between(xs, 0, -Us, color=NEUTRAL_DARK, alpha=0.24, zorder=2,
                    lw=0)
    ax.axhline(0.0, lw=0.8, color=NEUTRAL_DARK, zorder=4)

    # the three unresolved orders: hatched rather than coloured in, both
    # ribbons, over the same span the data occupy there
    for xi in x[unres]:
        lo, hi = xi - 0.5, xi + 0.5
        m = (xs >= lo) & (xs <= hi)
        ax.fill_between(xs[m], 0, Ls[m], facecolor="none", edgecolor=BLUE_MAIN,
                        hatch="/////", linewidth=0.0, alpha=0.9, zorder=2.5)
        ax.fill_between(xs[m], 0, -Us[m], facecolor="none",
                        edgecolor=NEUTRAL_DARK, hatch="/////", linewidth=0.0,
                        alpha=0.9, zorder=2.5)

    # interval whiskers and the mean mark, at each integer order
    for xi, lv, llo, lhi, uv, ulo, uhi, bad in zip(
            x, L, o["L_lo"], o["L_hi"], U, o["U_lo"], o["U_hi"], unres):
        ax.plot([xi, xi], [llo, lhi], lw=0.9, color=BLUE_MAIN, zorder=5)
        ax.plot([xi, xi], [-ulo, -uhi], lw=0.9, color=NEUTRAL_DARK, zorder=5)
        ax.plot([xi], [lv], "o", ms=4.0, mfc="white" if bad else BLUE_MAIN,
                mec=BLUE_MAIN, mew=1.1, ls="none", zorder=6)
        ax.plot([xi], [-uv], "o", ms=4.0,
                mfc="white" if bad else NEUTRAL_DARK, mec=NEUTRAL_DARK,
                mew=1.1, ls="none", zorder=6)

    ax.axhline(-float(overall["U_mean"]), ls=(0, (3.0, 1.8)), lw=0.8,
               color=NEUTRAL_MID, zorder=1)
    ax.text(9.20, -float(overall["U_mean"]) - 0.028,
            f"Overall U: {100 * float(overall['U_mean']):.1f}%",
            fontsize=FS_TICK, color=NEUTRAL_BLACK, ha="right", va="top")

    # key, one line above the axes -- where the panel title used to sit,
    # now that the title text is gone and the ribbons fill the plot itself.
    # fractions are wider apart than they would need to be at panel b's old,
    # wider box -- at the narrower box now in use, the same absolute text
    # width takes up a larger share of the axes, and the previous fractions
    # ran "Local persistence" straight into the second sample line.
    ax.plot([0.02, 0.075], [1.06, 1.06], transform=ax.transAxes, lw=1.5,
            color=BLUE_MAIN, solid_capstyle="butt", clip_on=False, zorder=9)
    ax.text(0.09, 1.06, "Local persistence", transform=ax.transAxes,
            fontsize=FS_TICK, color=BLUE_MAIN, ha="left", va="center",
            clip_on=False, zorder=9)
    ax.plot([0.49, 0.545], [1.06, 1.06], transform=ax.transAxes, lw=1.5,
            color=NEUTRAL_DARK, solid_capstyle="butt", clip_on=False,
            zorder=9)
    ax.text(0.56, 1.06, "Upstream support", transform=ax.transAxes,
            fontsize=FS_TICK, color=NEUTRAL_DARK, ha="left", va="center",
            clip_on=False, zorder=9)

    ax.set_xlim(0.55, 9.30)
    ax.set_ylim(-0.66, 0.50)
    ax.set_xticks(range(1, 10))
    ax.set_xticklabels([str(i) for i in range(1, 10)], fontsize=FS_TICK)
    # trimmed to two ticks a side -- 0.1 and 0.5 are enough to read the
    # scale, and each half keeps its own colour so the lower numbers do not
    # read as negative values of the upper ones
    ax.set_yticks([-0.5, -0.1, 0.1, 0.5])
    ax.set_yticklabels(["50", "10", "10", "50"], fontsize=FS_TICK)
    for t, v in zip(ax.get_yticklabels(), [-0.5, -0.1, 0.1, 0.5]):
        t.set_color(NEUTRAL_DARK if v < 0 else BLUE_MAIN)
    ax.set_xlabel("Strahler order", fontsize=FS_AXIS)
    ax.set_ylabel("Mean support share (%)", fontsize=FS_AXIS,
                   linespacing=1.20)
    bare(ax, keep=("bottom",))
    ax.tick_params(colors=NEUTRAL_BLACK)


# --------------------------------------------------------------------------
# c -- flood against dry season


DRY_COL, FLOOD_COL = "#9FD4E5", BLUE_MAIN


def panel_c(ax):
    """Ten regions by two seasons, as grouped bars, plus a network-wide pair.

    A light bar for dry and a dark bar for flood, side by side per region;
    an unfilled, hatched bar marks the four region-season readings whose
    interval still covers zero. An eleventh pair, set off by a rule, carries
    the same two numbers for the network as a whole.
    """
    d = read(EXPAB / "het_main_strata.csv")
    se = d[d["dimension"] == "H2_season[basin-specific]"].set_index("stratum")
    r = read(EXPAB / "het_h2_season_by_region.csv")
    r["tag"] = r["stratum"].str.split("|").str[0].str.strip()
    r["season"] = r["stratum"].str.split("|").str[1].str.strip()
    r = r.set_index(["tag", "season"])

    n = len(REGION_ORDER)
    # a bit further than the 1.0 spacing between two regions, so "All"
    # still reads as set apart, but not the full extra unit this used to
    # leave -- that read as more of a gap than the dotted rule alone
    # already says
    xall = n + 0.7
    bw = 0.36

    def bars(x, reg_have):
        for season, row in reg_have:
            resolved = row["LU_verdict"] == "PASS"
            col = DRY_COL if season == "dry" else FLOOD_COL
            k = -0.5 if season == "dry" else 0.5
            ax.bar(x + k * bw, row["L_minus_U"], width=bw * 0.92,
                   color=col if resolved else "white",
                   edgecolor=NEUTRAL_BLACK if not resolved else "none",
                   lw=0.8, hatch="///" if not resolved else None, zorder=3)

    for ci, reg in enumerate(REGION_ORDER):
        have = [(s, r.loc[(reg, s)]) for s in ("dry", "flood")
                if (reg, s) in r.index]
        bars(ci, have)
        ax.text(ci, -0.022, REGION_TAG_SHORT[reg], fontsize=FS_TICK,
                color=NEUTRAL_BLACK, ha="center", va="top")

    bars(xall, [("dry", se.loc["dry"]), ("flood", se.loc["flood"])])
    ax.text(xall, -0.022, "All", fontsize=FS_TICK, color=NEUTRAL_BLACK,
            ha="center", va="top", fontweight="bold")
    ax.axvline((n - 1 + xall) / 2, ymin=0.0, ymax=1.0, lw=0.7,
               color=NEUTRAL_MID, ls=(0, (1.0, 1.4)), zorder=1)

    # hand-placed axis, matching the rest of this figure's own custom text
    # rather than matplotlib's automatic label layout -- the automatic
    # margin an axis label and its tick labels reserve does not fit in the
    # gap between this column and a_grid's own right edge, hence this
    # panel's own wider left margin in main()
    blend = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for v in (0.10, 0.20, 0.30):
        ax.text(-0.06, v, f"{100 * v:.0f}", transform=blend, fontsize=FS_TICK,
                color=NEUTRAL_BLACK, ha="right", va="center", clip_on=False)
        ax.plot([-0.03, -0.015], [v, v], transform=blend, lw=0.7,
                color=NEUTRAL_DARK, clip_on=False, zorder=9)
    ax.text(-0.155, 0.19, "Standardised L − U\n(percentage points)",
            transform=blend,
            fontsize=FS_TICK, color=NEUTRAL_BLACK, ha="center", va="center",
            rotation=90, rotation_mode="anchor", clip_on=False,
            linespacing=1.05)

    # key sits at the height of the 0.30 tick, one row, over SE/All where
    # the bars stay well below that height -- no separate network-wide
    # caption: the All group two columns to its right already carries
    # that comparison, and repeating it in words was one text block too
    # many for what this panel needs
    lx0 = 8.85
    ax.add_patch(mpl.patches.Rectangle((lx0, 0.286), 0.26, 0.030,
                 facecolor=DRY_COL, edgecolor="none", clip_on=False,
                 zorder=9))
    ax.text(lx0 + 0.36, 0.301, "Dry", fontsize=FS_TICK, color=NEUTRAL_BLACK,
            ha="left", va="center", clip_on=False, zorder=9)
    ax.add_patch(mpl.patches.Rectangle((lx0 + 1.15, 0.286), 0.26, 0.030,
                 facecolor=FLOOD_COL, edgecolor="none", clip_on=False,
                 zorder=9))
    ax.text(lx0 + 1.51, 0.301, "Flood", fontsize=FS_TICK,
            color=NEUTRAL_BLACK, ha="left", va="center", clip_on=False,
            zorder=9)

    ax.set_xlim(-0.8, xall + 0.8)
    ax.set_ylim(0.0, 0.335)
    ax.set_xticks([])
    ax.set_yticks([])
    bare(ax, keep=())


# --------------------------------------------------------------------------
# d -- corridor concentration and boundary crossing

D_BOUNDS = [("between rivers", "River"),
            ("between cities", "City"),
            ("between provinces", "Province"),
            ("between basins", "First-level water-resource region")]


# d1 and d2-left (the two ring charts) sit close together in a shared
# column pair, narrower than d2-right's own column -- close enough to
# read as one visual unit, per width DW each; d2-right gets the width
# left over, so the row still fills the same 6.65in total it always did
DW = 2.00
GAP_CLOSE = 0.12
GAP_WIDE = 0.35
D_ROW_H = 1.55
D2R_W = 6.65 - 2 * DW - GAP_CLOSE - GAP_WIDE

# d1's ring and d2-left's outermost ring are drawn inside a fixed-size
# inset (not directly in data coordinates) so they come out the same
# physical size on the page -- letting matplotlib's own equal-aspect
# box-fit decide the size, as the first version of this panel did, means
# two axes with different amounts of surrounding text (a legend under one,
# not the other) end up shrinking their circles by different amounts, even
# with the same data radius
RING_BOX_IN = 1.15


def panel_d1(ax):
    """One pie, four mutually exclusive slices: how each onset is resolved.

    This is the corrected exclusive cascade classification (every onset falls
    into exactly one slice, in the stated priority order), not the unconditional
    single-corridor statistic reported in the text. It is a complementary view
    of the onset-level structure. Solid wedges carry the percentages, with the
    short category key below.
    """
    split = read(EXPAB / "table_structure_split_corrected.csv")
    split = split[split["labels"] == "corrected"].set_index("pattern")["pct"].astype(float)
    single_p = split["single_corridor"]
    cross_p = split["cross_boundary"]
    diffuse_p = split["diffuse"]
    other_p = (split["local_river_chain"] + split["long_lag"]
               + split["multi_source"])

    # the pie itself sits in the top ~75% of this column's box, at a
    # fixed physical size shared with d2-left's own ring (see the note
    # there); the bottom ~25% holds a compact name-only key -- every
    # number is on the pie itself, nowhere else, and the number is all
    # that lives at a size this small; the name for each slice is in the
    # key below rather than fighting for room inside a wedge already
    # carrying a number.
    R = 1.20
    ring_scale = RING_BOX_IN / 2.36
    fw, fh = ring_scale * 2 * R / DW, ring_scale * 2 * R / D_ROW_H
    rax = ax.inset_axes([(1 - fw) / 2, 1 - fh, fw, fh])

    shades4 = [BLUE_MAIN, BLUE_SECONDARY, "#9FD4E5", NEUTRAL_MID]
    names4 = ["Single", "Boundary", "Diffuse", "Other"]
    vals4 = [single_p, cross_p, diffuse_p, other_p]
    start = 90.0
    for v, col in zip(vals4, shades4):
        end = start - v * 3.6
        mid = np.radians((start + end) / 2)
        rax.add_patch(mpl.patches.Wedge((0, 0), 1.0, end, start,
                      facecolor=col, edgecolor="white", lw=1.2, zorder=3))
        if v >= 8:
            # big enough to hold its own number inside the wedge
            txtcol = "white"
            rax.text(0.58 * np.cos(mid), 0.58 * np.sin(mid), f"{v:.1f}%",
                      fontsize=FS_TICK + 1, color=txtcol, ha="center",
                      va="center", zorder=4)
        start = end

    # diffuse and "other" are both slivers of only a few degrees, right
    # next to each other at the top -- side by side above the pie, in
    # their own colours, rather than at their literal (and shared)
    # position
    rax.text(-0.38, 1.05, f"{diffuse_p:.1f}%", fontsize=FS_TICK,
             color="#4A9AC0", ha="center", va="bottom", zorder=4)
    rax.text(0.38, 1.05, f"{other_p:.1f}%", fontsize=FS_TICK,
             color=NEUTRAL_MID, ha="center", va="bottom", zorder=4)

    rax.set_xlim(-R, R)
    rax.set_ylim(-R, R)
    rax.set_aspect("equal")
    rax.set_xticks([])
    rax.set_yticks([])
    for sp in rax.spines.values():
        sp.set_visible(False)

    # name-only key, one row of four short words -- shortened from the
    # wedges' own full names so this and d2-left's own one-row key (right
    # next to this column) read as two distinct short rows rather than
    # one running the full width of both columns
    kx = [0.0, 0.245, 0.55, 0.79]
    ky = 1 - fh - 0.13
    for x, nm, col in zip(kx, names4, shades4):
        ax.add_patch(Rectangle((x, ky - 0.017), 0.021, 0.021,
                     transform=ax.transAxes, facecolor=col,
                     edgecolor="none", clip_on=False, zorder=4))
        ax.text(x + 0.030, ky - 0.006, nm, transform=ax.transAxes,
                fontsize=FS_TICK, color=NEUTRAL_BLACK, ha="left",
                va="center", clip_on=False, zorder=4)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    bare(ax, keep=())


def panel_d2(ax_left, ax_right):
    """Boundary crossing at two grains: the onset and the corridor itself.

    Left, the share of the 19,494 onsets whose support crosses at least
    each boundary scale. Right, the corridors themselves: how many of the
    712 distinct upstream-to-event corridors fall in each boundary class,
    by their own share of the 712. The two counts are not the same
    construction -- a corridor is classed by the largest boundary any of
    its onsets cross, an onset by a >=50% support threshold -- and the
    corridor counts are not monotonic with scale, so the two are given
    separate axes rather than one shared scale.
    """
    # Use the coordinate-adjudicated event table for the nested onset shares.
    # This is the same table used for the values in the manuscript and SI.
    bc = read(EXPAB / "table_boundary_crossing_corrected.csv")
    bc = bc[bc["labels"] == "corrected"].set_index("row")
    rows = ["Different river", "Prefecture (city)",
            "Province (province-or-region, as published)",
            "First-level water-resource region"]
    names = ["River", "City", "Province+", "Region"]
    pct = [float(bc.loc[r, "pct"]) for r in rows]

    cc = read(EXPAB / "table_corridor_class_corrected.csv")
    cc = cc[cc["labels"] == "corrected"].set_index("corridor_class")
    corr_rows = ["Within one river", "Between rivers", "Between cities",
                 "Between provinces", "Between first-level regions"]
    corr_names = ["Same river", "River", "City", "Province", "Region"]
    corr_n = [int(cc.loc[r, "n_corridors"]) for r in corr_rows]
    corr_pct = [float(cc.loc[r, "pct"]) for r in corr_rows]

    # ---- left: onset share, at least this boundary scale -- drawn as
    # four activity rings (same idea as a watch's move/exercise/stand
    # rings), not four nested circles. A nested circle sized by area (r ~
    # sqrt(pct)) put Region's own ring at a radius of a few percent of the
    # outermost one -- effectively a point, not a ring anyone could read.
    # Four rings of the same thickness at different radii, each filled
    # clockwise from the top by its own share of a full turn, keeps every
    # one of the four visible regardless of how small its share is; the
    # nesting itself (River outermost in to Region innermost) still says
    # "at least this scale" the same way the circles did.
    #
    # sized the same way, and to the same R, as d1's own inset (pinned to
    # the top of the box, not centred, so the two ring charts line up
    # when the two columns sit close together) -- see the note there.
    shades = ["#3B82C4", "#35A7A0", "#74B9D6", "#B9DCEC"]
    R = 1.20
    ring_scale = RING_BOX_IN / 2.36
    fw, fh = ring_scale * 2 * R / DW, ring_scale * 2 * R / D_ROW_H
    rax = ax_left.inset_axes([(1 - fw) / 2, 1 - fh, fw, fh])

    t, gap = 0.185, 0.03
    r_out = [1.00, 1.00 - (t + gap), 1.00 - 2 * (t + gap),
             1.00 - 3 * (t + gap)]
    lw_pts = t * ring_scale * 72
    bg = np.linspace(0, 2 * np.pi, 120)
    for r0, v, col in zip(r_out, pct, shades):
        rm = r0 - t / 2
        rax.plot(rm * np.cos(bg), rm * np.sin(bg), lw=lw_pts,
                 color=NEUTRAL_LIGHT, solid_capstyle="butt", zorder=3)
        th = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi * v / 100, 80)
        rax.plot(rm * np.cos(th), rm * np.sin(th), lw=lw_pts, color=col,
                 solid_capstyle="butt", zorder=4)

    # every number sits on its own ring, at that ring's own radius, just
    # past the end of that ring's own fill in the grey remainder -- not on
    # the fill itself. Straight horizontal text does not bend to follow a
    # ring's own curve, and text centred on a point right at the fill's
    # own edge still reaches past it (a centred version of this, even in
    # the grey, put City's own tail end back over its own fill). Anchored
    # by its own right edge instead, growing left/counterclockwise, away
    # from every fill (each one starts at 12 o'clock and sweeps clockwise,
    # so counterclockwise of 12 is grey for all four regardless of how
    # far any one fill reaches round), keeps the whole string clear of it.
    txtcols = [shades[0], shades[1], "#4F8FA8", NEUTRAL_DARK]
    r_mid = [r0 - t / 2 for r0 in r_out]
    for ang, r, v, col in zip((100, 122, 148, 178), r_mid, pct, txtcols):
        th = np.radians(ang)
        label = f"{v:.2f}%" if v < 0.1 else f"{v:.1f}%"
        rax.text(r * np.cos(th), r * np.sin(th), label,
                 fontsize=FS_TICK, color=col, ha="right", va="center",
                 zorder=5)

    rax.set_xlim(-R, R)
    rax.set_ylim(-R, R)
    rax.set_aspect("equal")
    rax.set_xticks([])
    rax.set_yticks([])
    for sp in rax.spines.values():
        sp.set_visible(False)

    # name-only key, one row of four -- these names are short enough
    # (unlike d1's) to fit across in one line rather than two
    kx = [0.0, 0.27, 0.52, 0.80]
    ky = 1 - fh - 0.13
    for x, nm, col in zip(kx, names, shades):
        ax_left.add_patch(Rectangle((x, ky - 0.017), 0.021, 0.021,
                           transform=ax_left.transAxes, facecolor=col,
                           edgecolor="none", clip_on=False, zorder=4))
        ax_left.text(x + 0.030, ky - 0.006, nm, transform=ax_left.transAxes,
                     fontsize=FS_TICK, color=NEUTRAL_BLACK, ha="left",
                     va="center", clip_on=False, zorder=4)

    ax_left.set_xlim(0, 1)
    ax_left.set_ylim(0, 1)
    ax_left.set_xticks([])
    ax_left.set_yticks([])
    bare(ax_left, keep=())

    # ---- right: the 712 corridors themselves -- not monotonic with scale,
    # so it was never a cascade to begin with; a row of small squares per
    # class, one square standing for 10 corridors and a partial square for
    # the remainder, so the count is something a reader can literally count
    # rather than a size a reader has to estimate -- the concern with a
    # bubble's or a treemap tile's area is exactly that it is estimated,
    # not counted.
    UNIT = 10
    icon_w, icon_gap = 0.80, 0.22
    row_h = 1.15
    # rows start right at the top of the box now (no "1 square = ..." line
    # above them any more), so the first row lines up with the top of the
    # ring charts in the two columns to its left instead of sitting well
    # below them
    row_y0 = 0.60
    for ri, (nm, v) in enumerate(zip(corr_names, corr_n)):
        y = row_y0 - ri * row_h
        full, rem = divmod(v, UNIT)
        for i in range(full):
            xi = i * (icon_w + icon_gap)
            ax_right.add_patch(Rectangle(
                (xi, y - icon_w / 2), icon_w, icon_w,
                facecolor=NEUTRAL_MID, edgecolor="none", zorder=3))
        if rem:
            xi = full * (icon_w + icon_gap)
            ax_right.add_patch(Rectangle(
                (xi, y - icon_w / 2), icon_w, icon_w,
                facecolor=NEUTRAL_LIGHT, edgecolor="none", zorder=3))
            ax_right.add_patch(Rectangle(
                (xi, y - icon_w / 2), icon_w * rem / UNIT, icon_w,
                facecolor=NEUTRAL_MID, edgecolor="none", zorder=3))
        ax_right.text(-0.35, y, f"{nm.replace(chr(10), ' ')}  {v}",
                     fontsize=FS_TICK, color=NEUTRAL_BLACK, ha="right",
                     va="center")
    nmax = max(corr_n)
    ax_right.set_xlim(-6.6, (nmax // UNIT + 1) * (icon_w + icon_gap) + 0.4)
    ax_right.set_ylim(row_y0 - 4 * row_h - 0.65, row_y0 + 0.55)
    ax_right.set_xticks([])
    ax_right.set_yticks([])
    bare(ax_right, keep=())


# --------------------------------------------------------------------------


def audit(fig, svg):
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

    # Left column: the map and the region-by-variable grid stacked at the
    # same width, so the grid reads as part of panel a rather than as a
    # free-floating strip under both a and b. Right column: b and c stacked
    # to match. a_map keeps the data aspect panel_a's own xlim/ylim produce
    # (width / height = 1.3654: the basin bounds' own 1.1985 widened by the
    # extra east-side sea margin panel_a reserves for the ten-dash-line
    # inset) -- a box off that ratio makes matplotlib's own aspect-lock
    # silently shrink or reflow the map inside it.
    AB_H = 2.15
    W_L = AB_H * 1.3654
    a_map = ax_in(fig, 0.10, 4.45, W_L, AB_H)
    panel_a(a_map)

    a_grid = ax_in(fig, 0.10, 2.75, W_L, 1.55)
    panel_a_grid(a_grid)

    RX = 0.10 + W_L + 0.35
    RW = 7.05 - RX
    # b sits narrower than the c/a_grid column width, and further right of
    # the left column than they are, rather than sharing their full RX/RW
    # box -- the wider left gap keeps it visually apart from the map's own
    # edge, and a narrower right margin (0.25in, not the a_grid/c column's
    # own 0in) than before gives the channel-profile shape more width to
    # sit in. b's own axes box is shorter than its visual footprint:
    # matplotlib draws its xlabel and tick numbers below the box rather
    # than inside it, and that strip is what the gap to c below accounts
    # for.
    b = ax_in(fig, RX + 0.35, 4.90, RW - 0.35 - 0.25, 1.70)
    panel_b(b)

    # top is unchanged (4.55, so the "c" header above and the gap to b
    # above that both stay put) but the box is a little shorter than the
    # a_grid-matched 1.80in -- bottom sits 0.15in above a_grid's own,
    # a gap small enough not to read as a mismatch between the two
    # columns' total height. left edge is shifted right of a_grid/b's own
    # RX -- c carries a real y-axis (bar height = value, not a fill
    # shade), and that axis's own tick numbers and label need more room
    # than the plain 0.35in gap a_grid and b share, or they land on top
    # of a_grid's own right column.
    c = ax_in(fig, RX + 0.45, 2.90, RW - 0.45, 1.65)
    panel_c(c)

    # three columns, not a wide bar plus a two-up row below it -- d1 is a
    # ring now, not a strip, and needs a box close to square rather than
    # 6.65 x 0.22in. d1 and d2-left sit close together (GAP_CLOSE) since
    # both are ring charts at the same physical size and read as a pair;
    # d2-right is a different chart entirely and keeps a normal gap
    # (GAP_WIDE) plus the width left over (D2R_W) from narrowing the
    # other two.
    #
    # the whole row sits close under a_grid's own bottom (2.75) now, not
    # anchored to a fixed distance from the page's own bottom edge -- that
    # anchoring was what left a large strip of empty page between c above
    # (which sits well above a_grid's own bottom) and d below.
    D_TOP = 2.75 - 0.30
    D_Y0 = D_TOP - 0.35 - D_ROW_H
    d1 = ax_in(fig, 0.30, D_Y0, DW, D_ROW_H)
    panel_d1(d1)

    d2l = ax_in(fig, 0.30 + DW + GAP_CLOSE, D_Y0, DW, D_ROW_H)
    d2r = ax_in(fig, 0.30 + 2 * DW + GAP_CLOSE + GAP_WIDE, D_Y0, D2R_W,
                D_ROW_H)
    panel_d2(d2l, d2r)

    head(fig, "a", "Regional heterogeneity", 0.16, 6.72)
    head(fig, "b", "", RX + 0.06, 6.72)
    head(fig, "c", "", RX + 0.06, 4.72)
    # bare letter, no section-wide title -- each of the three charts below
    # carries its own instead, right above its own box, rather than one
    # combined sentence standing in for all three at once
    head(fig, "d", "", 0.16, D_TOP)
    d1_x = 0.30
    d2l_x = 0.30 + DW + GAP_CLOSE
    d2r_x = 0.30 + 2 * DW + GAP_CLOSE + GAP_WIDE
    for x, t in ((d1_x, f"{N_SUBSET:,} onsets by resolution"),
                 (d2l_x, "Onsets by boundary reached"),
                 (d2r_x, f"{N_CORRIDORS} flow paths by boundary crossed")):
        fig.text(x / W_IN, (D_TOP - 0.20 - Y_SHIFT) / H_IN, t,
                  fontsize=FS_AXIS, color=NEUTRAL_BLACK, ha="left",
                  va="baseline")

    # The map/background layers are intentionally rasterized for file-size
    # control, so use the shared high-resolution SVG raster setting. Text,
    # axes and annotations remain editable SVG objects.
    for ext, kw in ((".png", dict(dpi=600)), (".pdf", dict(dpi=600)),
                    (".svg", dict(dpi=DPI_SVG_RASTER))):
        fig.savefig(FIG / f"Fig5{ext}", **kw)

    smallest, sizes, hits, pairs = audit(fig, FIG / "Fig5.svg")
    print(f"Fig5  smallest type in SVG: {smallest} pt")
    print(f"      sizes: {sizes}")
    print(f"      overlapping text pairs: {hits}")
    for p in pairs[:24]:
        print("       ", str(p).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
