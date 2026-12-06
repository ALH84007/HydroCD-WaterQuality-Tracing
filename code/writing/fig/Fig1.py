"""Fig. 1 | The observing system and the events it records.

Built 2026-08-15 against `writing/last/Manuscript_v2.md` (Results 1),
`writing/last/FRAMEWORK.md` section 6B and `writing/fig/FIG1_DEFECTS.md`.

Typography and palette follow the author's Nature sub-journal specification of
2026-08-15: Arial 8-10 pt, editable text in SVG and PDF, 600 dpi raster, one
neutral family, one signal family and one accent used only for callouts. The
layout is set directly in millimetres rather than through `style.py`'s ink
solver, so that the map can be given the size panel **a** needs.

Panels
    a   a generated watershed schematic with deterministic station symbols and
        the observed-to-admissible topology transition below it.
    b   the national monitoring network on a neutral DEM relief, with the
        first-level water-resource regions, river hierarchy, water-body symbols,
        scale bar and ten-dash-line inset.
    c   the class transition that defines an onset and its episode duration.
    d   the distribution of direct-link minimum lag bins and the 42-step bound.
    e   the distribution of episode duration in hours, with the median and
        168-h guide shown as dashed lines.
    f   the number of admissible upstream candidates per monitored section.

Data, and every number this figure draws
    a, b, c  draft/SI/data/expAB/scale_and_stations/station_event_counts.csv
        (1,918 rows) and edge_travel_time_distance.csv (1,604 directly
        connected pairs; `admissible` == k_min <= 42 steps == 168 h). The four
        classes are derived here and checked in `main`:
            an admissible upstream section exists     751 sections  61,869
            a directly connected one beyond 168 h      43            3,780
            head of its own reach                     900           84,347
            in no edge of the topology                224           28,700
        and the admissible count over the 751 has mean 1.8708, median 1 and
        maximum 12, with 314 above one.
    d   draft/SI/data/table_regime_duration_event_details.csv, raw_bad_steps
        times four hours over all 178,696 onsets: median 16 h and 93.47%
        strictly inside 168 h, which is the manuscript's 93.5%.
    geometry  data/geo/basin_shp/china_10_river_basins.shp,
        data/geo/tenline/tenline.shp and the Strahler-graded network cached in
        fig/cache/rivers_s5_cn.gpkg.

Wording
    `source`, `traced to`, `came from` and `propagated` appear nowhere on this
    figure or in its legend.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Ellipse, FancyBboxPatch
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.ndimage import map_coordinates
from shapely import contains_xy
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style as S                                    # QA helpers only

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "writing" / "fig_v2"))
from publication_layout import (WIDTH_IN, PAD_IN, SUBHEADING_PT, FRAME_COLOR, slot_axes, export_box,
                                add_panel_headings, align_axis_titles)
SCALE = ROOT / "draft" / "SI" / "data" / "expAB" / "scale_and_stations"
COUNTS = SCALE / "station_event_counts.csv"
EDGES = SCALE / "edge_travel_time_distance.csv"
BASINS = ROOT / "data" / "geo" / "basin_shp" / "china_10_river_basins.shp"
TENLINE = ROOT / "data" / "geo" / "tenline" / "tenline.shp"
RIVERS = HERE / "cache" / "rivers_s5.gpkg"
RIVERS_CN = HERE / "cache" / "rivers_s5_cn.gpkg"
DURATION = (ROOT / "draft" / "SI" / "data"
            / "table_regime_duration_event_details.csv")
GENERATED_A = HERE / "generate" / "fig1a-3.png"
GEBCO_RELIEF = HERE / "cache" / "GEBCO_2025_China_relief.png"
GEBCO_RELIEF_CACHE = HERE / "cache" / "gebco_2025_china_albers_relief_v3.npz"
GEBCO_BBOX = (72.0, 16.0, 136.0, 55.0)  # west, south, east, north

ALBERS = ("+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 "
          "+x_0=0 +y_0=0 +ellps=WGS84 +datum=WGS84 +units=m +no_defs")

# --------------------------------------------------------------------------
# the author's palette, 2026-08-15

BLUE_MAIN = "#3F82B5"
BLUE_SECONDARY = "#65A9C7"
NEUTRAL_LIGHT = "#CFCECE"
NEUTRAL_MID = "#767676"
NEUTRAL_DARK = "#4D4D4D"
NEUTRAL_BLACK = "#272727"
RED_STRONG = "#E77D6B"
GREEN = "#43AD8A"
# Shared categorical colours for water-body type. The river network remains
# blue; these colours are only for riverine and lake/reservoir symbols.
WATER_RIVER = S.WATERBODY_COLOR["River"]
WATER_LAKE = S.WATERBODY_COLOR["Lake/Reservoir"]
BLUE_PALE = "#DCEAF2"

FS_TICK = 8.0
FS_ANNOT = 8.0
FS_AXIS = 9.0
FS_LEAD = 10.0        # a label that carries the panel's point
FS_PANEL = 9.0        # panel letter, small bold lowercase

LAND = "#FAFAF7"
COAST = "#BFBFBF"
REGION_LINE = "#8A8A8A"
ORDER_BINS = [5, 6, 7, 8, 9]
ORDER_COLOR = ["#C8E1E8", "#A9CFDC", "#83B9CC", "#5F9FBB", "#3F82B5"]
ORDER_LW = [0.12, 0.20, 0.34, 0.56, 0.88]
# The national river layer contains about 158,000 short reaches. It remains a
# high-resolution raster background in Fig. 1; the site symbols, boundaries,
# labels and all local case-map rivers in Figs. 3–4 remain vector paths.

K_WINDOW = 42                     # four-hourly steps; 42 steps is 168 h

# The four classes run from most upstream geometry to none, and take the
# blue-to-grey sequence in that order. RED_STRONG is spent once, on 128.1.
CLASSES = ["A", "B", "C", "D"]
CLS_COLOR = {"A": BLUE_MAIN, "B": BLUE_SECONDARY,
             "C": NEUTRAL_LIGHT, "D": NEUTRAL_MID}
CLS_NAME = {"A": "Admissible upstream section",
            "B": "Upstream section beyond the window",
            "C": "Head of its own reach",
            "D": "No connected monitored section"}
CLS_SHORT = {"A": "Admissible\nupstream section",
             "B": "Beyond the window",
             "C": "Head of its own reach",
             "D": "No connected\nmonitored section"}

ONSET_CMAP = LinearSegmentedColormap.from_list(
    "onset_rate", ["#EEF5F8", "#C5DEE9", "#79B7D0", "#3F82B5"])

DUR_MAX = 1440.0
DUR_TICKS = [4, 8, 24, 168, 720, 1440]
DUR_LAB = ["4 h", "8 h", "24 h", "168 h", "1 mo", "2 mo"]

W_MM = 183.0
H_MM = 138.0

# Region names, placed by hand off the rendered map. The offsets are in map
# metres and move a name off the densest part of the network without taking it
# out of the region it names.
REGION_NUDGE = {
    "Songhua": (1.6e5, -1.0e5),
    "Liao": (2.4e5, 0.6e5),
    "Hai": (2.9e5, 0.5e5),
    "Yellow": (-3.6e5, 1.1e5),
    "Huai": (2.4e5, -0.4e5),
    "Yangtze": (-4.4e5, 0.5e5),
    "Pearl": (-2.0e5, -0.7e5),
    "Southeast": (0.4e5, 2.6e5),
    "Southwest": (-0.5e5, 1.0e5),
    "Northwest": (0.0, 1.2e5),
}


def read(path: Path, **kw) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig", **kw)
    d.columns = [c.lstrip("\ufeff") for c in d.columns]
    return d


def apply_style() -> None:
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": FS_TICK,
        "axes.labelsize": FS_AXIS,
        "axes.titlesize": FS_AXIS,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_ANNOT,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": NEUTRAL_BLACK,
        "axes.labelcolor": NEUTRAL_BLACK,
        "text.color": NEUTRAL_BLACK,
        "xtick.color": NEUTRAL_BLACK,
        "ytick.color": NEUTRAL_BLACK,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "legend.frameon": False,
        "lines.linewidth": 1.0,
        "figure.dpi": 160,
        "savefig.dpi": 600,
        "savefig.bbox": None,
        "savefig.pad_inches": 0.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def ax_mm(fig, x, y, w, h):
    """Axes at (x, y) millimetres from the top-left of a W_MM x H_MM canvas."""
    return slot_axes(fig, [x / W_MM, 1.0 - (y + h) / H_MM, w / W_MM, h / H_MM])


def letter(fig, s, x, y):
    """A small bold lowercase panel letter, top-left of its panel."""
    return fig.text(x / W_MM, 1.0 - y / H_MM, s, fontsize=FS_PANEL,
                    fontweight="bold", ha="left", va="top",
                    color=NEUTRAL_BLACK)


# --------------------------------------------------------------------------
# the geographic base


def exterior_only(g):
    if g.geom_type == "Polygon":
        return Polygon(g.exterior)
    if g.geom_type == "MultiPolygon":
        return MultiPolygon([Polygon(p.exterior) for p in g.geoms])
    return g


def dissolved_land(basins):
    u = unary_union(list(basins.geometry))
    parts = list(u.geoms) if u.geom_type == "MultiPolygon" else [u]
    solid = [Polygon(p.exterior) for p in parts]
    fill = gpd.GeoSeries([MultiPolygon(solid)], crs=basins.crs)
    coast = gpd.GeoSeries(
        [unary_union([LineString(p.exterior.coords) for p in solid])],
        crs=basins.crs)
    return fill, coast


def region_outline(basins):
    rings = [LineString(p.exterior.coords)
             for g in basins.geometry
             for p in (g.geoms if g.geom_type == "MultiPolygon" else [g])]
    return gpd.GeoSeries([unary_union(rings)], crs=basins.crs)


def clipped_rivers():
    if not RIVERS_CN.exists():
        rv = gpd.read_file(RIVERS)
        bs = gpd.read_file(BASINS).to_crs(rv.crs)
        land = bs.geometry.simplify(500 / 111_000).union_all().buffer(0)
        inside = sorted(rv.sindex.query(land, predicate="contains"))
        hit = set(rv.sindex.query(land, predicate="intersects"))
        edge = rv.iloc[sorted(hit - set(inside))]
        cut = pd.concat([rv.iloc[inside], gpd.clip(edge, land)])
        cut = cut[~cut.geometry.is_empty & cut.geometry.notna()]
        cut.to_file(RIVERS_CN, driver="GPKG")
    return gpd.read_file(RIVERS_CN)


# --------------------------------------------------------------------------
# a


def panel_a(ax, gst, fill, outline, basins, rivers, tenline, bounds):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    bx0, by0, bx1, by1 = bounds
    pad = 0.012 * (bx1 - bx0)
    ax.set_xlim(bx0 - pad, bx1 + pad)
    ax.set_ylim(by0 - pad, by1 + pad)
    ax.set_aspect("equal", adjustable="datalim")

    fill.plot(ax=ax, facecolor=LAND, edgecolor="none", zorder=1,
              aspect=None)
    for lo, col, lw in zip(ORDER_BINS, ORDER_COLOR, ORDER_LW):
        hi = 99 if lo == ORDER_BINS[-1] else lo
        sub = rivers[(rivers["strahler_order"] >= lo)
                     & (rivers["strahler_order"] <= hi)]
        # Keep the network as editable SVG paths; only the optional relief
        # image below is intentionally fixed-raster.
        sub.plot(ax=ax, color=col, linewidth=lw, zorder=2 + lo * 0.1,
                 aspect=None)
    outline.plot(ax=ax, color=REGION_LINE, linewidth=0.5, zorder=4,
                 aspect=None)

    # largest class first, so the 43 sections of class B are not buried
    for c in ("C", "A", "D", "B"):
        sub = gst[gst["cls"] == c]
        ax.scatter(sub.geometry.x, sub.geometry.y, s=4.2,
                   facecolor=CLS_COLOR[c], linewidths=0.18,
                   edgecolors=NEUTRAL_DARK,
                   zorder=7 + CLASSES.index(c) * 0.1)

    halo = [pe.withStroke(linewidth=1.9, foreground="white")]
    for _, r in basins.iterrows():
        g = r.geometry
        g = (max(g.geoms, key=lambda p: p.area)
             if g.geom_type == "MultiPolygon" else g)
        p = g.representative_point()
        name = (r["basin_na_1"].replace(" Rivers", "")
                .replace(" River", "").strip())
        dx, dy = REGION_NUDGE.get(name, (0.0, 0.0))
        ax.text(p.x + dx, p.y + dy, name, fontsize=FS_TICK,
                color=NEUTRAL_BLACK, ha="center", va="center", zorder=12,
                path_effects=halo)

    # the four classes named on the map, in the ocean, where no data reaches
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    kx = x0 + 0.012 * (x1 - x0)
    ky = y0 + 0.157 * (y1 - y0)
    ax.text(kx, ky + 0.032 * (y1 - y0), "Section topology class",
            fontsize=FS_ANNOT, ha="left", va="bottom", color=NEUTRAL_BLACK,
            path_effects=halo, zorder=12, linespacing=1.20)
    for i, c in enumerate(CLASSES):
        yy = ky - i * 0.046 * (y1 - y0)
        ax.plot([kx + 0.012 * (x1 - x0)], [yy], marker="o", ms=3.6,
                mfc=CLS_COLOR[c], mec=NEUTRAL_DARK, mew=0.4, ls="none",
                zorder=12)
        ax.text(kx + 0.032 * (x1 - x0), yy, CLS_NAME[c], fontsize=FS_ANNOT,
                ha="left", va="center", color=NEUTRAL_BLACK, zorder=12,
                path_effects=halo)

    # the ten-dash line, boxed, where the map has no land
    ins = ax.inset_axes([0.845, 0.020, 0.145, 0.300])
    ins.set_facecolor("white")
    fill.plot(ax=ins, facecolor=LAND, edgecolor=COAST, lw=0.3, zorder=1)
    tenline.plot(ax=ins, color=NEUTRAL_BLACK, linewidth=0.55, zorder=3)
    tx0, ty0, tx1, ty1 = tenline.total_bounds
    ins.set_xlim(tx0 - 1.4e5, tx1 + 1.4e5)
    ins.set_ylim(ty0 - 1.4e5, ty1 + 2.2e5)
    ins.set_aspect("equal", adjustable="box")
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(COAST)
        sp.set_linewidth(0.5)
    return ins


# --------------------------------------------------------------------------
# b


def _ribbon(ax, x0a, x1a, ya, x0b, x1b, yb, color, n=96):
    t = np.linspace(0.0, 1.0, n)
    e = 0.5 - 0.5 * np.cos(np.pi * t)
    y = ya + (yb - ya) * e
    left = x0a + (x0b - x0a) * e
    right = x1a + (x1b - x1a) * e
    ax.fill(np.concatenate([left, right[::-1]]),
            np.concatenate([y, y[::-1]]),
            facecolor=color, edgecolor="none", alpha=0.34, zorder=2)


def panel_b_flow(ax, n_sec, n_ev):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.004, 1.004)
    ax.set_ylim(0.0, 1.0)

    top_hi, top_lo = 0.720, 0.635
    bot_hi, bot_lo = 0.345, 0.260
    fs = n_sec / n_sec.sum()
    fe = n_ev / n_ev.sum()
    xs, xe = np.r_[0.0, np.cumsum(fs)], np.r_[0.0, np.cumsum(fe)]

    for i, c in enumerate(CLASSES):
        col = CLS_COLOR[c]
        ax.add_patch(plt.Rectangle((xs[i], top_lo), fs[i], top_hi - top_lo,
                                   facecolor=col, edgecolor="white", lw=0.5,
                                   zorder=4))
        ax.add_patch(plt.Rectangle((xe[i], bot_lo), fe[i], bot_hi - bot_lo,
                                   facecolor=col, edgecolor="white", lw=0.5,
                                   zorder=4))
        _ribbon(ax, xs[i], xs[i + 1], top_lo, xe[i], xe[i + 1], bot_hi, col)

    for i, c in enumerate(CLASSES):
        mid_s = (xs[i] + xs[i + 1]) / 2
        mid_e = (xe[i] + xe[i + 1]) / 2
        if c == "B":            # 2.2% of the measure: its own tier, on leaders
            ax.plot([mid_s, mid_s], [top_hi + 0.010, top_hi + 0.085],
                    color=NEUTRAL_MID, lw=0.5, zorder=3)
            ax.plot([mid_e, mid_e], [bot_lo - 0.010, bot_lo - 0.085],
                    color=NEUTRAL_MID, lw=0.5, zorder=3)
            ax.text(mid_s, top_hi + 0.093, f"{n_sec[i]:,}", ha="center",
                    va="bottom", fontsize=FS_TICK, color=NEUTRAL_BLACK)
            ax.text(mid_e, bot_lo - 0.093, f"{n_ev[i]:,}", ha="center",
                    va="top", fontsize=FS_TICK, color=NEUTRAL_BLACK)
        else:
            ax.text(mid_s, top_hi + 0.018, f"{n_sec[i]:,}", ha="center",
                    va="bottom", fontsize=FS_TICK, color=NEUTRAL_BLACK)
            ax.text(mid_e, bot_lo - 0.018, f"{n_ev[i]:,}", ha="center",
                    va="top", fontsize=FS_TICK, color=NEUTRAL_BLACK)

    ax.text(1.0, 1.0, f"{n_sec.sum():,} monitored sections", ha="right",
            va="top", fontsize=FS_AXIS, color=NEUTRAL_BLACK)
    ax.text(1.0, 0.0, f"{n_ev.sum():,} deterioration onsets", ha="right",
            va="bottom", fontsize=FS_AXIS, color=NEUTRAL_BLACK)


def panel_b_rate(ax, rate, n_sec, n_ev):
    y = np.arange(4)[::-1]
    ax.barh(y, rate, height=0.62,
            color=[CLS_COLOR[c] for c in CLASSES], edgecolor="none", zorder=3)
    mean = n_ev.sum() / n_sec.sum()
    ax.axvline(mean, color=NEUTRAL_DARK, lw=0.7, ls=(0, (3.0, 2.0)), zorder=4)
    ax.text(mean - 3.0, 3.70, f"{mean:.1f} over all sections", ha="right",
            va="center", fontsize=FS_TICK, color=NEUTRAL_DARK)
    for i, v in enumerate(rate):
        hot = (i == 3)
        ax.text(v + 3.0, y[i], f"{v:.1f}", ha="left", va="center",
                fontsize=FS_LEAD if hot else FS_TICK,
                color=RED_STRONG if hot else NEUTRAL_BLACK,
                fontweight="bold" if hot else "normal")
    ax.set_ylim(-0.62, 4.10)
    ax.set_xlim(0, 140)
    ax.set_yticks(y)
    ax.set_yticklabels([CLS_SHORT[c] for c in CLASSES], fontsize=FS_TICK,
                       linespacing=1.12)
    ax.tick_params(axis="y", length=0, pad=2.4)
    ax.set_xticks([0, 40, 80, 120])
    ax.set_xlabel("Onsets per section")
    ax.spines["left"].set_visible(False)


# --------------------------------------------------------------------------
# c


def panel_c(ax, hist, zero_parts):
    x = np.arange(5)
    base = 0.0
    for c in ("B", "C", "D"):
        ax.bar(0, zero_parts[c], bottom=base, width=0.68,
               color=CLS_COLOR[c], edgecolor="white", lw=0.5, zorder=3)
        base += zero_parts[c]
    ax.bar(x[1:], hist[1:], width=0.68, color=CLS_COLOR["A"],
           edgecolor="none", zorder=3)

    for i, v in enumerate(hist):
        ax.text(i, v + 26, f"{int(v):,}", ha="center", va="bottom",
                fontsize=FS_TICK, color=NEUTRAL_BLACK)
    # the three ways of having none, counted inside the stack that makes them
    ax.text(0.0, zero_parts["B"] + zero_parts["C"] + zero_parts["D"] / 2,
            f"{zero_parts['D']}", ha="center", va="center", fontsize=FS_TICK,
            color="white", zorder=5)
    ax.text(0.0, zero_parts["B"] + zero_parts["C"] / 2, f"{zero_parts['C']}",
            ha="center", va="center", fontsize=FS_TICK,
            color=NEUTRAL_BLACK, zorder=5)
    ax.annotate(f"{zero_parts['B']}", xy=(0.35, zero_parts["B"] / 2),
                xytext=(0.62, 190), fontsize=FS_TICK, color=NEUTRAL_BLACK,
                ha="right", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=NEUTRAL_MID,
                                shrinkA=1.0, shrinkB=1.0))

    ax.plot([1.60, 1.60, 4.40, 4.40], [580, 620, 620, 580],
            color=NEUTRAL_DARK, lw=0.7, zorder=4)
    ax.text(3.0, 640, ">1 candidate: 314 sections",
            ha="center", va="bottom", fontsize=FS_ANNOT, color=NEUTRAL_BLACK)
    ax.text(4.55, 1300, "Among 751 sections\nmean 1.87; median 1; maximum 12",
            ha="right", va="top", fontsize=FS_TICK, color=NEUTRAL_DARK,
            linespacing=1.22)

    ax.set_xlim(-0.62, 4.62)
    ax.set_ylim(0, 1400)
    ax.set_xticks(x)
    ax.set_xticklabels(["0", "1", "2", "3", "4 or more"], fontsize=FS_TICK)
    ax.set_yticks([0, 400, 800, 1200])
    ax.set_xlabel("Admissible upstream sections")
    ax.set_ylabel("Monitored sections")


# --------------------------------------------------------------------------
# d


def panel_d_schematic(ax):
    """What an onset is: a composite class series crossing into class IV."""
    cls = np.array([2, 2, 3, 2, 3, 4, 5, 4, 4, 4, 3, 2, 2, 3, 2])
    t = np.arange(cls.size)
    ax.axhspan(3.5, 5.9, color="#F0F0F0", zorder=1)
    ax.step(t, cls, where="post", color=BLUE_MAIN, lw=1.1, zorder=4)
    ax.axhline(3.5, color=NEUTRAL_DARK, lw=0.7, zorder=3)
    ax.plot([5], [4], marker="o", ms=4.0, mfc=RED_STRONG, mec="white",
            mew=0.7, ls="none", zorder=6)
    ax.annotate("onset", xy=(5.0, 4.0), xytext=(4.4, 5.55),
                fontsize=FS_ANNOT, color=RED_STRONG, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=RED_STRONG,
                                shrinkA=1.0, shrinkB=2.0))
    ax.annotate("", xy=(5.0, 1.62), xytext=(10.0, 1.62),
                arrowprops=dict(arrowstyle="<->", lw=0.6,
                                color=NEUTRAL_BLACK, shrinkA=0, shrinkB=0))
    ax.text(7.5, 1.28, "duration", ha="center", va="top", fontsize=FS_ANNOT,
            color=NEUTRAL_BLACK)
    ax.text(14.7, 4.62, "class IV or worse", ha="right", va="center",
            fontsize=FS_ANNOT, color=NEUTRAL_DARK)
    ax.text(0.0, 6.35, "Composite water-quality class at one section",
            ha="left", va="bottom", fontsize=FS_ANNOT, color=NEUTRAL_BLACK)
    ax.set_xlim(-0.35, 14.7)
    ax.set_ylim(0.9, 6.3)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def panel_d(ax, hours):
    edges = np.exp(np.linspace(np.log(3.6), np.log(DUR_MAX), 37))
    med = float(np.median(hours))
    inside = float((hours < 168).mean())

    ax.axvspan(3.6, 168, color="#F2F2F2", zorder=1)
    ax.hist(np.clip(hours, 3.6, DUR_MAX), bins=edges, color=BLUE_SECONDARY,
            edgecolor="white", linewidth=0.3, zorder=3)
    ax.axvline(168, color=NEUTRAL_DARK, lw=0.8, zorder=4)
    ax.axvline(med, color=NEUTRAL_DARK, lw=0.7, ls=(0, (2.6, 1.8)), zorder=4)
    ax.text(med * 1.28, 50500, f"median {med:.0f} h", ha="left", va="top",
            fontsize=FS_TICK, color=NEUTRAL_DARK)
    ax.text(DUR_MAX, 41000, f"≤1 week  {100 * inside:.1f}%",
            ha="right", va="center", fontsize=FS_LEAD, color=NEUTRAL_BLACK)
    ax.set_xscale("log")
    ax.set_xlim(3.6, DUR_MAX)
    ax.set_ylim(0, 52000)
    ax.set_xticks(DUR_TICKS)
    ax.set_xticklabels(DUR_LAB, fontsize=FS_TICK)
    ax.minorticks_off()
    ax.set_yticks([0, 10000, 20000, 30000, 40000])
    ax.set_yticklabels(["0", "10,000", "20,000", "30,000", "40,000"])
    ax.set_xlabel("Onset duration")
    ax.set_ylabel("Onsets")
    return med, inside


# --------------------------------------------------------------------------


def classify(cnt, ed):
    adm = set(ed.loc[ed["admissible"].astype(bool), "downstream_id"])
    down = set(ed["downstream_id"])
    in_edge = down | set(ed["upstream_id"])

    def cls(s):
        if s in adm:
            return "A"
        if s in down:
            return "B"
        if s in in_edge:
            return "C"
        return "D"

    return cnt["station_id"].map(cls)


def load():
    cnt = read(COUNTS)
    ed = read(EDGES)
    dur = read(DURATION, usecols=["event_id", "variable", "raw_bad_steps"])
    dur["hours"] = dur["raw_bad_steps"].astype(float) * 4.0
    cnt["cls"] = classify(cnt, ed)
    return cnt, ed, dur


# --------------------------------------------------------------------------
# Three-column Fig. 1


def prepare_relief(bounds, land_geometry):
    """Reproject and neutralise the official GEBCO 2025 shaded-relief WMS image."""
    if GEBCO_RELIEF_CACHE.exists():
        saved = np.load(GEBCO_RELIEF_CACHE)
        return saved["rgba"], tuple(saved["extent"])
    if not GEBCO_RELIEF.exists():
        return None, None

    src = plt.imread(GEBCO_RELIEF)[..., :3].astype(float)
    if src.max() > 1.0:
        src /= 255.0
    bx0, by0, bx1, by1 = map(float, bounds)
    # Relief is deliberately subtle; 800 projected columns are sufficient at
    # the final 94-mm panel width and keep regeneration inexpensive.
    width = 800
    height = max(1, int(round(width * (by1 - by0) / (bx1 - bx0))))
    xs = np.linspace(bx0, bx1, width)
    ys = np.linspace(by0, by1, height)
    xx, yy = np.meshgrid(xs, ys)
    inverse = Transformer.from_crs(ALBERS, "EPSG:4326", always_xy=True)
    lon, lat = inverse.transform(xx, yy)

    west, south, east, north = GEBCO_BBOX
    col = (lon - west) / (east - west) * (src.shape[1] - 1)
    row = (north - lat) / (north - south) * (src.shape[0] - 1)
    valid = ((col >= 0) & (col <= src.shape[1] - 1)
             & (row >= 0) & (row <= src.shape[0] - 1))
    rgb = np.empty((height, width, 3), float)
    for band in range(3):
        rgb[..., band] = map_coordinates(src[..., band], [row, col],
                                         order=1, mode="nearest")

    # Convert the coloured WMS rendering to a restrained neutral relief.
    luminance = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1]
                 + 0.0722 * rgb[..., 2])
    land = contains_xy(land_geometry, xx, yy) & valid
    lo, hi = np.percentile(luminance[land], [3, 97])
    shade = np.clip((luminance - lo) / max(hi - lo, 1e-6), 0, 1)
    # The first pass was too close to white after the basin wash was applied.
    # This restrained neutral range keeps relief legible in print without
    # introducing a second categorical colour scale.
    tone = 0.780 + 0.180 * shade
    rgba = np.empty((height, width, 4), np.float32)
    rgba[..., 0] = tone - 0.015
    rgba[..., 1] = tone
    rgba[..., 2] = tone - 0.010
    rgba[..., 3] = land.astype(float)
    extent = np.array([bx0, bx1, by0, by1], float)
    np.savez_compressed(GEBCO_RELIEF_CACHE, rgba=rgba, extent=extent)
    return rgba, tuple(extent)


def _map_base(ax, fill, outline, rivers, bounds, strong_boundary=False,
              relief=None):
    ax.set_axis_off()
    bx0, by0, bx1, by1 = bounds
    pad = 0.012 * (bx1 - bx0)
    # Reserve an eastern sea margin for the conventional ten-dash-line inset.
    # The inset therefore never covers Taiwan or data on the mainland.
    ax.set_xlim(bx0 - pad, bx1 + 0.13 * (bx1 - bx0))
    ax.set_ylim(by0 - pad, by1 + pad)
    ax.set_aspect("equal", adjustable="datalim")
    if relief is not None and relief[0] is not None:
        rgba, extent = relief
        ax.imshow(rgba, extent=extent, origin="lower", interpolation="bilinear",
                  zorder=0.8, rasterized=True)
        land_face = "none"
    else:
        land_face = LAND
    fill.plot(ax=ax, facecolor=land_face, edgecolor="none", zorder=1,
              aspect=None)
    for lo, col, lw in zip(ORDER_BINS, ORDER_COLOR, ORDER_LW):
        hi = 99 if lo == ORDER_BINS[-1] else lo
        sub = rivers[(rivers["strahler_order"] >= lo)
                     & (rivers["strahler_order"] <= hi)]
        sub.plot(ax=ax, color=col, linewidth=lw, zorder=2 + lo * 0.1,
                 aspect=None)
    outline.plot(ax=ax, color=REGION_LINE if strong_boundary else "#BDBDBD",
                 linewidth=0.58 if strong_boundary else 0.36, zorder=5,
                 aspect=None)


def _scatter_waterbody(ax, data, color, size=5.0, zorder=8,
                       edge=NEUTRAL_DARK, alpha=1.0):
    river = data[data["waterbody"] == "River"]
    lake = data[data["waterbody"] == "Lake/Reservoir"]
    ax.scatter(river.geometry.x, river.geometry.y, s=size, marker="o",
               facecolor=color, edgecolor=edge, linewidths=0.16,
                alpha=alpha, zorder=zorder)
    ax.scatter(lake.geometry.x, lake.geometry.y, s=size * 1.45, marker="^",
               facecolor=color, edgecolor=edge, linewidths=0.20,
                alpha=alpha, zorder=zorder + 0.1)


def _tenline_inset(ax, fill, tenline, position):
    """Place the ten-dash-line box in sea-side whitespace, outside land."""
    ins = ax.inset_axes(position)
    ins.set_facecolor("white")
    fill.plot(ax=ins, facecolor=LAND, edgecolor=COAST, lw=0.25, zorder=1)
    tenline.plot(ax=ins, color=NEUTRAL_BLACK, linewidth=0.50, zorder=3)
    tx0, ty0, tx1, ty1 = tenline.total_bounds
    ins.set_xlim(tx0 - 1.4e5, tx1 + 1.4e5)
    ins.set_ylim(ty0 - 1.4e5, ty1 + 2.2e5)
    ins.set_aspect("equal", adjustable="box")
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_edgecolor(FRAME_COLOR); sp.set_linewidth(0.6)
    return ins


def map_network(ax, gst, gedges, fill, outline, basins, rivers, tenline, bounds,
                relief=None):
    _map_base(ax, fill, outline, rivers, bounds, strong_boundary=True,
              relief=relief)
    # Very light basin tints add geographic hierarchy without competing with
    # the blue river network or station symbols.
    basin_tints = ["#F4F8F7", "#F5F7FA", "#FAF8F2", "#F3F7F5"]
    basins.plot(ax=ax,
                facecolor=[basin_tints[i % len(basin_tints)]
                           for i in range(len(basins))],
                edgecolor="none", alpha=0.18, zorder=1.2,
                aspect=None)
    for lo, col, lw in zip(ORDER_BINS, ORDER_COLOR, ORDER_LW):
        hi = 99 if lo == ORDER_BINS[-1] else lo
        sub = rivers[(rivers["strahler_order"] >= lo)
                     & (rivers["strahler_order"] <= hi)]
        sub.plot(ax=ax, color=col, linewidth=lw, zorder=2 + lo * 0.1,
                 aspect=None)
    outline.plot(ax=ax, color=REGION_LINE, linewidth=0.58, zorder=5,
                 aspect=None)
    _scatter_waterbody(ax, gst[gst["waterbody"] == "River"],
                       WATER_RIVER, size=3.1, edge="white", alpha=0.80)
    _scatter_waterbody(ax, gst[gst["waterbody"] == "Lake/Reservoir"],
                       WATER_LAKE, size=5.2, edge=NEUTRAL_MID, alpha=0.92)
    halo = [pe.withStroke(linewidth=1.8, foreground="white")]
    for _, row in basins.iterrows():
        geom = row.geometry
        geom = (max(geom.geoms, key=lambda p: p.area)
                if geom.geom_type == "MultiPolygon" else geom)
        p = geom.representative_point()
        name = (row["basin_na_1"].replace(" Rivers", "")
                .replace(" River", "").strip())
        dx, dy = REGION_NUDGE.get(name, (0.0, 0.0))
        ax.text(p.x + dx, p.y + dy, name, fontsize=FS_TICK,
                color=NEUTRAL_DARK, ha="center", va="center", zorder=12,
                path_effects=halo)
    # Use the southern edge of Hainan in the same projected outline as the map.
    hainan_center = Point(Transformer.from_crs("EPSG:4326", ALBERS, always_xy=True)
                          .transform(109.7, 19.2))
    hainan = next(part for part in fill.iloc[0].geoms if part.covers(hainan_center))
    ax.apply_aspect()
    hainan_bottom = ax.transData.transform((0, hainan.bounds[1]))[1]
    baseline = ax.transAxes.inverted().transform((0, hainan_bottom))[1]
    inset = _tenline_inset(ax, fill, tenline, [0.855, baseline, 0.125, 0.25])
    inset.set_anchor("S")

    # Cartographic furniture occupies the reserved eastern sea margin.
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    dx, dy = x1 - x0, y1 - y0
    # Centre the scale bar over the ten-dash-line inset.
    sx, sy = x0 + 0.9175 * dx - 1.5e5, y0 + 0.375 * dy
    ax.plot([sx, sx + 3.0e5], [sy, sy], color=NEUTRAL_DARK,
            lw=0.85, solid_capstyle="butt", zorder=15)
    ax.plot([sx, sx], [sy - 0.008*dy, sy + 0.008*dy],
            color=NEUTRAL_DARK, lw=0.65, zorder=15)
    ax.plot([sx + 3.0e5, sx + 3.0e5], [sy - 0.008*dy, sy + 0.008*dy],
            color=NEUTRAL_DARK, lw=0.65, zorder=15)
    ax.text(sx + 1.5e5, sy - 0.018*dy, "300 km", fontsize=FS_TICK,
            ha="center", va="top", color=NEUTRAL_DARK, zorder=15)
    nx, ny = x0 + 0.90 * dx, y0 + 0.80 * dy
    ax.annotate("", xy=(nx, ny + 0.06*dy), xytext=(nx, ny),
                arrowprops=dict(arrowstyle="-|>", color=NEUTRAL_DARK,
                                lw=0.75), zorder=15)
    ax.text(nx, ny + 0.068*dy, "N", fontsize=FS_TICK,
            ha="center", va="bottom", color=NEUTRAL_DARK, zorder=15)
    ax.plot([], [], marker="o", ms=3.4, mfc=WATER_RIVER, mec=NEUTRAL_DARK,
            mew=0.3, ls="none", label=f"River  {len(gst[gst['waterbody'] == 'River']):,}")
    ax.plot([], [], marker="^", ms=3.8, mfc=WATER_LAKE, mec=NEUTRAL_DARK,
            mew=0.3, ls="none",
            label=f"Lake–reservoir  {len(gst[gst['waterbody'] == 'Lake/Reservoir']):,}")
    border = plt.rcParams["legend.borderaxespad"]
    border_y = border * FS_TICK * ax.figure.dpi / (72 * ax.bbox.height)
    legend = ax.legend(loc="lower left", frameon=False, fontsize=FS_TICK,
                       handletextpad=0.35, labelspacing=0.25, borderpad=0.0,
                       borderaxespad=border, bbox_to_anchor=(0.015, baseline - border_y))
    return hainan_bottom, inset, legend


def map_topology(ax, gst, gedges, fill, outline, rivers, tenline, bounds):
    _map_base(ax, fill, outline, rivers, bounds)
    gedges.plot(ax=ax, color="#72BE9B", linewidth=0.34, alpha=0.48,
                zorder=6, aspect=None)
    ax.scatter(gst.geometry.x, gst.geometry.y, s=3.2, marker="o",
               facecolor="#087F83", edgecolor="white", linewidths=0.10,
               zorder=8)
    _tenline_inset(ax, fill, tenline, [0.855, 0.035, 0.125, 0.25])


def _mini_axes(ax, position):
    ins = ax.inset_axes(position)
    ins.set_facecolor((1, 1, 1, 0.92))
    return ins


def mini_waterbody(ax, cnt):
    ins = _mini_axes(ax, [0.025, 0.735, 0.30, 0.18])
    n = cnt["waterbody"].value_counts().reindex(
        ["River", "Lake/Reservoir"]).to_numpy(float)
    f = n / n.sum()
    ins.barh([0], [f[0]], height=0.30, color=WATER_RIVER)
    ins.barh([0], [f[1]], left=[f[0]], height=0.30, color=WATER_LAKE)
    ins.text(0, 0.30, f"River  {int(n[0]):,}", ha="left", va="bottom",
             fontsize=FS_TICK, color=WATER_RIVER)
    ins.text(1, -0.30, f"Lake–reservoir  {int(n[1]):,}", ha="right",
             va="top", fontsize=FS_TICK, color=WATER_LAKE)
    ins.set_xlim(0, 1); ins.set_ylim(-0.62, 0.62); ins.set_axis_off()


def mini_order(ax, cnt):
    ins = _mini_axes(ax, [0.025, 0.69, 0.31, 0.23])
    z = cnt.groupby("strahler_order").size().reindex(range(1, 10), fill_value=0)
    ins.bar(z.index, z.values, width=0.72, color="#8FC9AE",
            edgecolor="white", linewidth=0.25)
    ins.set_title("Sections by river order", loc="left", fontsize=FS_TICK, pad=1)
    ins.set_xticks([1, 3, 5, 7, 9]); ins.set_yticks([])
    for side in ("left", "right", "top"): ins.spines[side].set_visible(False)


def mini_duration(ax, hours):
    ins = _mini_axes(ax, [0.025, 0.69, 0.31, 0.23])
    h = np.asarray(hours, float)
    edges = np.geomspace(4, DUR_MAX, 18)
    ins.hist(np.clip(h, 4, DUR_MAX), bins=edges, color="#8FC9AE",
             edgecolor="white", linewidth=0.25)
    ins.axvline(16, color=BLUE_MAIN, lw=0.65, ls=(0, (2, 2)))
    ins.axvline(168, color=NEUTRAL_MID, lw=0.55)
    ins.set_title("Episode duration", loc="left", fontsize=FS_TICK, pad=1)
    ins.set_xscale("log"); ins.set_xlim(4, DUR_MAX)
    ins.set_xticks([4, 168, 720]); ins.set_xticklabels(["4 h", "1 wk", "1 mo"])
    ins.set_yticks([]); ins.minorticks_off()
    for side in ("left", "right", "top"): ins.spines[side].set_visible(False)


def mini_classes(ax, n_sec):
    ins = _mini_axes(ax, [0.025, 0.735, 0.30, 0.18])
    colors = [GREEN, RED_STRONG, "#B9DDAA", "#D5D5D5"]
    frac = n_sec / n_sec.sum(); left = 0.0
    for w, col in zip(frac, colors):
        ins.barh([0], [w], left=left, height=0.30, color=col,
                 edgecolor="white", linewidth=0.4)
        left += w
    ins.text(0, 0.31, "Section topology", ha="left", va="bottom",
             fontsize=FS_TICK)
    ins.text(0, -0.31, "A", ha="left", va="top", fontsize=FS_TICK)
    ins.text(1, -0.31, "D", ha="right", va="top", fontsize=FS_TICK)
    ins.set_xlim(0, 1); ins.set_ylim(-0.62, 0.62); ins.set_axis_off()


def mini_travel(ax, ed):
    ins = _mini_axes(ax, [0.025, 0.69, 0.31, 0.23])
    values = ed["travel_hours"].to_numpy(float)
    hi = max(168.0, float(np.quantile(values, 0.98)))
    edges = np.geomspace(max(1.0, values[values > 0].min()), hi, 16)
    ins.hist(np.clip(values, edges[0], hi), bins=edges, color="#8FC9AE",
             edgecolor="white", linewidth=0.25)
    ins.axvline(168, color=RED_STRONG, lw=0.60)
    ins.set_title("Direct-link travel time", loc="left", fontsize=FS_TICK, pad=1)
    ins.set_xscale("log"); ins.set_xticks([4, 24, 168])
    ins.set_xticklabels(["4 h", "1 d", "1 wk"]); ins.set_yticks([])
    ins.minorticks_off()
    for side in ("left", "right", "top"): ins.spines[side].set_visible(False)


def mini_candidates(ax, hist):
    ins = _mini_axes(ax, [0.025, 0.66, 0.31, 0.27])
    vals = np.asarray(hist, float)
    pos = np.arange(5)
    ins.bar(pos, vals, width=0.68,
            color=plt.get_cmap("GnBu")(np.linspace(0.25, 0.68, 5)),
            edgecolor="none")
    ins.set_title("Admissible upstream count", loc="left",
                  fontsize=FS_TICK, pad=1)
    ins.set_xticks(pos); ins.set_xticklabels(["0", "1", "2", "3", "≥4"])
    ins.set_yticks([])
    for side in ("left", "right", "top"): ins.spines[side].set_visible(False)


def constraint_schematic(ax):
    """Direct topology filtered by the fixed 168-h travel-time window."""
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.set_axis_off()

    target = (8.7, 3.0)
    branches = [((1.0, 5.0), (4.7, 4.3), GREEN),
                ((0.8, 2.9), (4.5, 3.1), GREEN),
                ((1.2, 0.9), (4.8, 1.8), RED_STRONG)]
    for start, bend, col in branches:
        x = np.array([start[0], bend[0], target[0]])
        y = np.array([start[1], bend[1], target[1]])
        ax.plot(x, y, color=col, lw=1.25, solid_capstyle="round", zorder=2)
        ax.plot(start[0], start[1], marker="o", ms=5.0, mfc=col,
                mec="white", mew=0.7, zorder=4)
    ax.plot(target[0], target[1], marker="o", ms=6.0, mfc=BLUE_MAIN,
            mec="white", mew=0.8, zorder=5)

    ax.text(0.9, 5.55, "Direct upstream", fontsize=FS_TICK,
            ha="left", va="bottom", color=NEUTRAL_DARK)
    ax.text(5.15, 4.55, "≤168 h", fontsize=FS_TICK, ha="center",
            va="bottom", color=GREEN)
    ax.text(5.05, 1.20, ">168 h", fontsize=FS_TICK, ha="center",
            va="top", color=RED_STRONG)
    ax.text(8.55, 3.48, "Target", fontsize=FS_TICK, ha="right",
            va="bottom", color=BLUE_MAIN)



def summary_panel(ax, cnt, n_events):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
    ax.text(0.02, 0.96, f"{len(cnt):,}", fontsize=18, color=BLUE_MAIN,
            ha="left", va="top", fontweight="bold")
    ax.text(0.02, 0.865, "monitoring sections", fontsize=FS_AXIS,
            color=NEUTRAL_DARK, ha="left", va="top")
    ax.text(0.02, 0.745, f"{n_events:,}", fontsize=18, color=GREEN,
            ha="left", va="top", fontweight="bold")
    ax.text(0.02, 0.650, "deterioration onsets", fontsize=FS_AXIS,
            color=NEUTRAL_DARK, ha="left", va="top")

    counts = cnt["waterbody"].value_counts().reindex(
        ["River", "Lake/Reservoir"]).fillna(0).to_numpy(float)
    frac = counts / counts.sum()
    ax.text(0.02, 0.535, "Waterbody", fontsize=FS_AXIS, ha="left", va="bottom")
    ax.barh([0.49], [frac[0]], left=0.02, height=0.035,
            color=WATER_RIVER, edgecolor="none")
    ax.barh([0.49], [frac[1]], left=0.02 + frac[0] * 0.94,
            height=0.035, color=WATER_LAKE, edgecolor="none")
    ax.text(0.02, 0.445, f"River  {int(counts[0]):,}", fontsize=FS_TICK,
            color=WATER_RIVER, ha="left", va="top")
    ax.text(0.96, 0.445, f"Lake–reservoir  {int(counts[1]):,}",
            fontsize=FS_TICK, color=WATER_LAKE, ha="right", va="top")

    z = cnt.groupby("strahler_order").size().reindex(range(1, 10), fill_value=0)
    x = np.arange(1, 10)
    y = z.to_numpy(float)
    y = y / y.max() * 0.19
    ax.text(0.02, 0.335, "Sections by river order", fontsize=FS_AXIS,
            ha="left", va="bottom")
    ax.bar(0.04 + (x - 1) * 0.105, y, width=0.068, bottom=0.075,
           color="#B9DDAA", edgecolor="none")
    for order in (1, 3, 5, 7, 9):
        ax.text(0.04 + (order - 1) * 0.105, 0.045, str(order),
                fontsize=FS_TICK, ha="center", va="top", color=NEUTRAL_DARK)


def landscape_schematic(ax):
    """Generated watershed base with deterministic vector station overlays."""
    if not GENERATED_A.exists():
        raise FileNotFoundError(GENERATED_A)
    img = plt.imread(GENERATED_A)
    ax.imshow(img, interpolation="lanczos")
    ax.set_axis_off()

    # Axes-fraction coordinates, positioned on visible reaches in the 3:2 base.
    points = [
        (0.258, 0.575, GREEN, 18),       # admissible upstream
        (0.398, 0.657, GREEN, 18),       # admissible upstream
        (0.462, 0.493, GREEN, 18),       # admissible upstream
        (0.590, 0.545, RED_STRONG, 18), # beyond the window
        (0.340, 0.505, BLUE_MAIN, 16),  # direct upstream
        (0.792, 0.292, "#286F9B", 24), # downstream target
    ]
    for x, y, color, size in points:
        ax.scatter([x], [y], s=size, color=color, edgecolors="none",
                   transform=ax.transAxes, zorder=10, clip_on=True)


def traceability_strip(ax):
    """Compact topology-to-admissible-subgraph abstraction below panel a."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()

    left_nodes = {
        "u1": (0.04, 0.73), "u2": (0.04, 0.28), "m1": (0.18, 0.67),
        "m2": (0.18, 0.34), "m3": (0.29, 0.50), "t": (0.39, 0.50),
    }
    left_edges = [("u1", "m1"), ("u2", "m2"), ("m1", "m3"),
                  ("m2", "m3"), ("m3", "t")]
    for u, v in left_edges:
        ax.plot([left_nodes[u][0], left_nodes[v][0]],
                [left_nodes[u][1], left_nodes[v][1]],
                color=BLUE_SECONDARY, lw=1.0, solid_capstyle="round")
    for key, (x, y) in left_nodes.items():
        ax.scatter(x, y, s=18 if key != "t" else 25,
                   color="#286F9B" if key == "t" else BLUE_MAIN,
                   edgecolors="none", zorder=3)

    right_nodes = {
        "u1": (0.61, 0.73), "u2": (0.61, 0.28), "m1": (0.75, 0.67),
        "m2": (0.75, 0.34), "m3": (0.86, 0.50), "t": (0.98, 0.50),
    }
    right_edges = [("u1", "m1", GREEN, "-"),
                   ("u2", "m2", RED_STRONG, (0, (2, 2))),
                   ("m1", "m3", GREEN, "-"),
                   ("m2", "m3", RED_STRONG, (0, (2, 2))),
                   ("m3", "t", GREEN, "-")]
    for u, v, col, style in right_edges:
        ax.plot([right_nodes[u][0], right_nodes[v][0]],
                [right_nodes[u][1], right_nodes[v][1]],
                color=col, lw=1.05, ls=style, solid_capstyle="round")
    for key, (x, y) in right_nodes.items():
        if key == "t":
            col, size = "#286F9B", 25
        elif key in ("u2", "m2"):
            col, size = RED_STRONG, 18
        else:
            col, size = GREEN, 18
        ax.scatter(x, y, s=size, color=col, edgecolors="none", zorder=3)

    ax.annotate("", xy=(0.55, 0.50), xytext=(0.46, 0.50),
                arrowprops=dict(arrowstyle="->", color=NEUTRAL_MID, lw=0.75))
    ax.text(0.215, 0.94, "Observed network", fontsize=SUBHEADING_PT,
            ha="center", va="top", color=NEUTRAL_DARK)
    ax.text(0.785, 0.94, "Admissible subgraph", fontsize=SUBHEADING_PT,
            ha="center", va="top", color=NEUTRAL_DARK)
    # Compact key for the coloured station dots over the physical landscape.
    key = [(0.035, BLUE_MAIN, "Direct"),
           (0.280, GREEN, "Admissible"),
           (0.530, RED_STRONG, "Excluded"),
           (0.780, "#286F9B", "Target")]
    for x, col, label in key:
        ax.scatter([x], [0.055], s=15, color=col, edgecolors="none", zorder=4)
        ax.text(x + 0.025, 0.055, label, fontsize=FS_TICK,
                ha="left", va="center", color=NEUTRAL_DARK)


def event_schematic(ax):
    cls = np.array([2, 2, 3, 2, 3, 4, 5, 4, 4, 4, 3, 2, 2])
    t = np.arange(cls.size) * 4
    ax.axhspan(3.5, 5.5, color="#F6ECE8", zorder=1)
    ax.step(t, cls, where="post", color=BLUE_MAIN, lw=1.25, zorder=4)
    ax.axhline(3.5, color=NEUTRAL_MID, lw=0.70)
    onset_t, end_t = 20, 40
    ax.axvspan(onset_t, end_t, color=RED_STRONG, alpha=0.08, zorder=2)
    ax.plot(onset_t, 4, marker="o", ms=4.5, mfc=RED_STRONG,
            mec="white", mew=0.7, zorder=6)
    ax.text(onset_t - 2.4, 5.25, "Onset", fontsize=FS_TICK, color=RED_STRONG,
            ha="right", va="top")
    ax.annotate("", xy=(onset_t, 2.05), xytext=(end_t, 2.05),
                 arrowprops=dict(arrowstyle="<->", color=NEUTRAL_DARK, lw=0.6))
    ax.text((onset_t + end_t) / 2, 1.82, "Duration", fontsize=FS_TICK,
            ha="center", va="top")
    ax.set_xlim(0, 48); ax.set_ylim(0.9, 5.45)
    ax.set_xticks([0, 24, 48]); ax.set_xlabel("Time (h)")
    ax.set_yticks([1, 2, 3, 4, 5]); ax.set_yticklabels(["I", "II", "III", "IV", "V"])
    ax.set_ylabel("Water-quality class")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)


def travel_filter_distribution(ax, ed):
    # Steps 0 and 1 share the first bin because the logarithmic axis starts at 1.
    lag = np.maximum(ed["k_min"].to_numpy(float), 1.0)
    upper = max(84.0, float(np.quantile(lag, 0.99)))
    edges = np.geomspace(1.0, upper, 17)
    admissible = lag <= K_WINDOW
    ax.hist(lag[admissible], bins=edges, color="#8FC9AE",
            edgecolor="white", linewidth=0.35, label="≤42")
    ax.hist(lag[~admissible], bins=edges, color=RED_STRONG,
            edgecolor="white", linewidth=0.35, label=">42")
    ax.axvline(K_WINDOW, color=NEUTRAL_DARK, lw=0.75, ls=(0, (3, 2)))
    ymax = ax.get_ylim()[1]
    ax.text(K_WINDOW * 1.08, ymax * 0.95, "42 steps\n(168 h)",
            fontsize=FS_TICK, ha="left", va="top", color=NEUTRAL_DARK)
    ax.set_xscale("log"); ax.set_xlim(1, upper)
    ax.set_xticks([1, 4, 12, 42, 84])
    ax.set_xticklabels(["0–1", "4", "12", "42", "84"])
    ax.get_xticklabels()[-1].set_ha("left")
    ax.minorticks_off()
    ax.set_xlabel("Minimum lag (steps)")
    ax.set_ylabel("Direct links", labelpad=2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)


def map_onsets(ax, gst, fill, outline, rivers, tenline, bounds):
    _map_base(ax, fill, outline, rivers, bounds)
    vmax = float(gst["rate_per_1k_steps"].quantile(0.95))
    norm = Normalize(0.0, vmax, clip=True)
    ax.scatter(gst.geometry.x, gst.geometry.y, s=3.8,
               c=gst["rate_per_1k_steps"].to_numpy(float),
               cmap=ONSET_CMAP, norm=norm, marker="o", edgecolors="white",
               linewidths=0.12, alpha=0.88, zorder=8)
    _tenline_inset(ax, fill, tenline, [0.855, 0.035, 0.125, 0.25])
    cbax = ax.inset_axes([0.05, 0.035, 0.32, 0.025])
    grad = np.linspace(0, 1, 128)[None, :]
    cbax.imshow(grad, aspect="auto", cmap=ONSET_CMAP, extent=[0, vmax, 0, 1])
    cbax.set_yticks([]); cbax.set_xticks([0, vmax])
    cbax.set_xticklabels(["0", f"{vmax:.1f}"])
    cbax.tick_params(axis="x", labelsize=FS_TICK, length=0, pad=1)
    cbax.set_xlabel("Onsets per 1,000 steps", fontsize=FS_TICK, labelpad=1)
    for sp in cbax.spines.values(): sp.set_visible(False)
    return vmax


def map_admissible(ax, gst, gedges, fill, outline, rivers, tenline, bounds):
    _map_base(ax, fill, outline, rivers, bounds)
    adm = gedges[gedges["admissible"].astype(bool)]
    beyond = gedges[~gedges["admissible"].astype(bool)]
    beyond.plot(ax=ax, color=RED_STRONG, linewidth=0.38, alpha=0.55,
                zorder=6, aspect=None)
    adm.plot(ax=ax, color=GREEN, linewidth=0.42, alpha=0.50,
             zorder=7, aspect=None)
    _scatter_waterbody(ax, gst[gst["cls"].isin(["C", "D"])],
                       "#D5D5D5", size=2.4, edge="#A0A0A0", zorder=7)
    _scatter_waterbody(ax, gst[gst["cls"] == "B"], RED_STRONG, size=5.0,
                       zorder=8)
    _scatter_waterbody(ax, gst[gst["cls"] == "A"], GREEN, size=5.0,
                       zorder=9)
    _tenline_inset(ax, fill, tenline, [0.855, 0.035, 0.125, 0.25])
    ax.plot([], [], marker="o", ms=3.4, mfc=GREEN, mec=NEUTRAL_DARK,
            mew=0.3, ls="none", label="Admissible")
    ax.plot([], [], marker="o", ms=3.4, mfc=RED_STRONG, mec=NEUTRAL_DARK,
            mew=0.3, ls="none", label="Beyond window")
    ax.legend(loc="lower left", frameon=False, fontsize=FS_TICK,
              handletextpad=0.35, labelspacing=0.25, borderpad=0.0,
              bbox_to_anchor=(0.0, -0.01))


def stat_waterbody(ax, cnt):
    counts = cnt["waterbody"].value_counts().reindex(
        ["River", "Lake/Reservoir"]).fillna(0).astype(int)
    total = int(counts.sum())
    widths = counts / total
    left = 0.0
    for name, col in zip(counts.index, [WATER_RIVER, WATER_LAKE]):
        w = float(widths[name])
        ax.barh([0], [w], left=left, height=0.34, color=col,
                edgecolor="white", linewidth=0.5)
        left += w
    ax.text(0, 0.34, "Waterbody", fontsize=FS_AXIS, ha="left", va="bottom")
    ax.text(0, -0.35, f"River  {counts.iloc[0]:,}", fontsize=FS_TICK,
            color=WATER_RIVER, ha="left", va="top")
    ax.text(1, -0.35, f"Lake–reservoir  {counts.iloc[1]:,}",
            fontsize=FS_TICK, color=WATER_LAKE, ha="right", va="top")
    ax.set_xlim(0, 1); ax.set_ylim(-0.72, 0.72); ax.set_axis_off()


def stat_order(ax, cnt):
    z = cnt.groupby("strahler_order").size().reindex(range(1, 10), fill_value=0)
    x = z.index.to_numpy(); y = z.to_numpy()
    ax.bar(x, y, width=0.72, color="#8FC9AE", edgecolor="white",
           linewidth=0.45, zorder=3)
    ax.set_title("Sections by river order", loc="left", fontsize=FS_AXIS, pad=2)
    ax.set_xlabel("Strahler order"); ax.set_ylabel("Sections")
    ax.set_xticks([1, 3, 5, 7, 9]); ax.set_ylim(0, 400)


def stat_rate(ax, cnt):
    values = cnt["rate_per_1k_steps"].dropna().to_numpy(float)
    q95 = float(np.quantile(values, 0.95))
    shown = np.clip(values, 0, q95)
    ax.boxplot(shown, vert=False, widths=0.34, patch_artist=True,
               showfliers=False,
               boxprops=dict(facecolor="#E8DFA0", edgecolor=RED_STRONG,
                             linewidth=0.7),
               medianprops=dict(color=NEUTRAL_DARK, linewidth=1.0),
               whiskerprops=dict(color=NEUTRAL_MID, linewidth=0.7),
               capprops=dict(color=NEUTRAL_MID, linewidth=0.7))
    sample = shown[::max(1, len(shown) // 90)]
    ax.plot(sample, np.full_like(sample, 0.72), "|", color=RED_STRONG,
            ms=3.0, alpha=0.45)
    ax.set_title("Deterioration-onset rate", loc="left", fontsize=FS_AXIS, pad=2)
    ax.set_xlabel("Onsets per 1,000 steps")
    ax.set_yticks([]); ax.set_ylim(0.55, 1.34); ax.set_xlim(0, q95 * 1.03)
    return q95


def stat_duration(ax, hours):
    h = np.asarray(hours, float)
    edges = np.geomspace(4, DUR_MAX, 22)
    ax.hist(np.clip(h, 4, DUR_MAX), bins=edges, color="#8FC1D7",
            edgecolor="white", linewidth=0.35)
    ax.axvline(16, color=BLUE_MAIN, lw=0.75, ls=(0, (2, 2)))
    max_lag_h = 4 * K_WINDOW
    ax.axvline(max_lag_h, color=NEUTRAL_MID, lw=0.65, ls=(0, (3, 2)))
    ymax = ax.get_ylim()[1]
    ax.text(16, ymax * 0.96, "16 h", rotation=90, ha="right", va="top",
            fontsize=FS_TICK, color=BLUE_MAIN)
    ax.text(max_lag_h, ymax * 0.96, f"{max_lag_h} h (max lag)",
            rotation=90, ha="right", va="top",
            fontsize=FS_TICK, color=NEUTRAL_DARK)
    ax.set_xscale("log"); ax.set_xlim(4, DUR_MAX)
    ax.set_xticks([4, 24, 168, 720]); ax.set_xticklabels(["4", "24", "168", "720"])
    ax.set_xlabel("Episode duration (h)")
    ax.minorticks_off(); ax.set_ylabel("Onsets (×10³)")
    ax.set_yticks([0, 20000, 40000]); ax.set_yticklabels(["0", "20", "40"])


def stat_variables(ax, dur):
    order = ["DO", "IMN", "TP", "NH_N", "TN"]
    labels = ["DO", "COD-Mn", "TP", "NH₃-N", "TN"]
    counts = dur.groupby("variable").size().reindex(order, fill_value=0)
    frac = counts.to_numpy(float) / counts.sum()
    colors = plt.get_cmap("Blues")(np.linspace(0.30, 0.72, len(order)))
    left = 0.0
    centres = []
    for i, (label, n, w, col) in enumerate(zip(labels, counts, frac, colors)):
        ax.barh([0], [w], left=left, height=0.34, color=col,
                edgecolor="white", linewidth=0.5)
        centre = left + w / 2
        centres.append(centre)
        if i < 3:
            ax.text(centre, 0, f"{label}\n{100*w:.0f}%", ha="center",
                    va="center", fontsize=FS_TICK, linespacing=1.0)
        left += w
    for i, (tx, ty, ha) in zip((3, 4), ((0.79, 0.47, "center"),
                                             (0.99, 0.72, "right"))):
        ax.annotate(f"{labels[i]}  {100*frac[i]:.0f}%",
                    xy=(centres[i], 0.18), xytext=(tx, ty),
                    ha=ha, va="bottom", fontsize=FS_TICK,
                    arrowprops=dict(arrowstyle="-", color=NEUTRAL_MID,
                                    lw=0.45, shrinkA=1, shrinkB=1))
    ax.set_title("Deterioration onsets by variable", loc="left",
                 fontsize=FS_AXIS, pad=2)
    ax.set_xlim(0, 1); ax.set_ylim(-0.48, 0.92); ax.set_axis_off()


def stat_candidates(ax, hist):
    y = np.asarray(hist, float)
    colors = ["#DCEAF2", "#C5DEE9", "#9BC9DC", "#6BAEC9", "#3F82B5"]
    pos = np.arange(5)[::-1]
    ax.barh(pos, y, height=0.58, color=colors, edgecolor="none")
    for yy, n in zip(pos, y):
        ax.text(n + 28, yy, f"{int(n)}", ha="left", va="center",
                fontsize=FS_TICK, color=NEUTRAL_BLACK)
    ax.set_yticks(pos); ax.set_yticklabels(["0", "1", "2", "3", "≥4"])
    ax.set_xlabel("Sites"); ax.set_ylabel("Upstream count")
    ax.set_xlim(0, 1300); ax.set_xticks([0, 500, 1000])
    ax.tick_params(axis="y", length=0)
    for side in ("right", "top"): ax.spines[side].set_visible(False)


def stat_classes(ax, n_sec):
    names = ["Admissible", "Beyond", "Reach head", "Unconnected"]
    colors = [GREEN, RED_STRONG, BLUE_PALE, NEUTRAL_LIGHT]
    frac = n_sec / n_sec.sum(); left = 0.0
    for name, col, n, w in zip(names, colors, n_sec, frac):
        ax.barh([0], [w], left=left, height=0.30, color=col,
                edgecolor="white", linewidth=0.5)
        left += w
    ax.set_title("Topology classes", loc="left", fontsize=FS_AXIS, pad=2)
    ypos = [-0.38, -0.66, -0.94, -1.22]
    for yy, name, n, col in zip(ypos, names, n_sec, colors):
        ax.plot(0.02, yy, marker="o", ms=3.5, color=col, ls="none")
        ax.text(0.06, yy, name, fontsize=FS_TICK, ha="left", va="center")
        ax.text(0.98, yy, f"{int(n):,}", fontsize=FS_TICK,
                ha="right", va="center")
    ax.set_xlim(0, 1); ax.set_ylim(-1.40, 0.42); ax.set_axis_off()


def main() -> None:
    apply_style()
    cnt, ed, dur = load()

    k_is_floor = bool((ed["k_min"]
                       == np.floor(ed["travel_hours"] / 4.0)).all())
    adm_is_window = bool((ed["admissible"].astype(bool)
                          == (ed["k_min"] <= K_WINDOW)).all())
    g = cnt.groupby("cls")
    n_sec = np.array([int(g.size().get(c, 0)) for c in CLASSES])
    n_ev = np.array([int(g["n_events"].sum().get(c, 0)) for c in CLASSES])
    rate = n_ev / n_sec

    adm = ed[ed["admissible"].astype(bool)]
    per = adm.groupby("downstream_id").size()
    hist = np.array([len(cnt) - len(per),
                     int((per == 1).sum()), int((per == 2).sum()),
                     int((per == 3).sum()), int((per >= 4).sum())], float)
    zero_parts = {c: int((cnt["cls"] == c).sum()) for c in ("B", "C", "D")}

    basins = gpd.read_file(BASINS).to_crs(ALBERS)
    basins["geometry"] = basins.geometry.simplify(1500)
    basins["geometry"] = basins.geometry.apply(exterior_only)
    outline = region_outline(basins)
    fill, _coast = dissolved_land(basins)
    tenline = (gpd.read_file(TENLINE).set_crs("EPSG:4490", allow_override=True)
               .to_crs(ALBERS))
    rivers = clipped_rivers().to_crs(ALBERS)
    gst = gpd.GeoDataFrame(cnt,
                           geometry=gpd.points_from_xy(cnt.longitude,
                                                       cnt.latitude),
                            crs="EPSG:4326").to_crs(ALBERS)
    point_by_id = gst.set_index("station_id").geometry.to_dict()
    edge_rows, edge_geom = [], []
    for _, row in ed.iterrows():
        up, down = row["upstream_id"], row["downstream_id"]
        if up in point_by_id and down in point_by_id:
            edge_rows.append(row.to_dict())
            edge_geom.append(LineString([point_by_id[up], point_by_id[down]]))
    gedges = gpd.GeoDataFrame(edge_rows, geometry=edge_geom, crs=ALBERS)
    bounds = basins.total_bounds
    map_aspect = (bounds[2] - bounds[0]) / (bounds[3] - bounds[1])
    relief = prepare_relief(bounds, fill.geometry.iloc[0])

    fig = plt.figure(figsize=(WIDTH_IN, H_MM / 25.4))

    # ---- conceptual overview + anchor map, followed by method/data summaries ----
    MAIN_W = 87.0
    top_height = MAIN_W / map_aspect
    summary_y = 90.0 - (93.0 - MAIN_W) / map_aspect
    ax_a = ax_mm(fig, 5.0, 5.0, 78.0, 46.0)
    ax_al = ax_mm(fig, 5.0, 57.0, 78.0, top_height - 52.0)
    ax_b = ax_mm(fig, 85.0, 5.0, MAIN_W, top_height)
    # Keep the four summary axes equally tall. The row layout uses the
    # shared Hainan baseline below to place their headings 5 mm below a/b.
    summary_height = 25.0
    ax_c = ax_mm(fig, 11.0, summary_y, 25.5, summary_height)
    ax_d = ax_mm(fig, 55.0, summary_y, 24.0, summary_height)
    ax_e = ax_mm(fig, 101.0, summary_y, 27.7, summary_height)
    ax_f = ax_mm(fig, 146.0, summary_y, 30.0, summary_height)

    landscape_schematic(ax_a)
    traceability_strip(ax_al)
    hainan_bottom, inset, station_legend = map_network(
        ax_b, gst, gedges, fill, outline, basins, rivers, tenline, bounds, relief=relief)
    renderer = fig.canvas.get_renderer()
    strip_labels = [label for label in ax_al.texts if label.get_text()]
    strip_bottom = min(label.get_window_extent(renderer).y0 for label in strip_labels)
    shift = (hainan_bottom - strip_bottom) / fig.bbox.height
    ax_al.set_position(ax_al.get_position().translated(0, shift))
    event_schematic(ax_c)
    travel_filter_distribution(ax_d, ed)
    stat_duration(ax_e, dur["hours"].to_numpy())
    stat_candidates(ax_f, hist)
    q95_rate = float(cnt["rate_per_1k_steps"].quantile(0.95))

    groups = {"a": [ax_a, ax_al], "b": [ax_b], "c": [ax_c],
              "d": [ax_d], "e": [ax_e], "f": [ax_f]}
    rows = ("ab", "cdef")
    align_axis_titles(fig, groups, rows)
    add_panel_headings(fig, groups, rows, {
        "a": "Observation and traceability", "b": "Monitoring network",
        "c": "Event definition", "d": "Travel admissibility",
        "e": "Episode duration", "f": "Upstream candidates",
    }, ink=NEUTRAL_BLACK, row_bottoms={"ab": hainan_bottom / fig.bbox.height})
    bounds_out = export_box(fig)

    panels = [("a", ax_a), ("a-legend", ax_al), ("b-map", ax_b), ("c-map", ax_c),
              ("d", ax_d), ("e", ax_e), ("f", ax_f)]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    aligned_bottoms = (min(label.get_window_extent(renderer).y0 for label in strip_labels),
                       inset.bbox.y0, station_legend.get_window_extent(renderer).y0)
    np.testing.assert_allclose(aligned_bottoms, hainan_bottom, rtol=0, atol=0.05)
    counts, hits = S.text_audit(fig, panels)
    h = dur["hours"].to_numpy()

    print(f"canvas {bounds_out.width * 25.4:.1f} x {bounds_out.height * 25.4:.1f} mm at 600 dpi")
    print(f"a    sections {len(cnt):,}  direct links {len(gedges):,}  "
          f"network {len(rivers):,} features  map aspect {map_aspect:.4f}  "
          f"axes {MAIN_W:.1f} x {MAIN_W / map_aspect:.1f} mm")
    print(f"b    onset-rate map clipped at the 95th percentile {q95_rate:.3f}")
    print(f"b    k_min = floor(travel/4): {k_is_floor}   "
          f"admissible = (k_min <= {K_WINDOW} steps = 168 h): {adm_is_window}")
    for i, c in enumerate(CLASSES):
        print(f"b    {c} {CLS_NAME[c]:<36s} sections {n_sec[i]:5,d}  "
              f"onsets {n_ev[i]:7,d}  per section {rate[i]:6.1f}")
    print(f"b    totals sections {n_sec.sum():,}  onsets {n_ev.sum():,}  "
          f"per section {n_ev.sum() / n_sec.sum():.1f}")
    print(f"c    0/1/2/3/4+ {[int(v) for v in hist]}  sum {int(hist.sum()):,}"
          f"  more than one {int(hist[2:].sum()):,}")
    print(f"c    zero column {zero_parts}  sum "
          f"{sum(zero_parts.values()):,}")
    print(f"c    over the {int(per.size)} with one or more: mean "
          f"{per.mean():.4f}  median {per.median():.0f}  max {per.max()}")
    print(f"d    n {h.size:,}  median {np.median(h):.0f} h  "
          f"< 168 h {100 * (h < 168).mean():.2f}%  <= 168 h "
          f"{100 * (h <= 168).mean():.2f}%  beyond the axis "
          f"{int((h > DUR_MAX).sum()):,} ({100 * (h > DUR_MAX).mean():.2f}%)")
    print("  non-tick text  " + "  ".join(f"{n} {c}" for n, c in counts)
          + f"   total {sum(c for _n, c in counts)}")
    print(f"  text-box overlaps {len(hits)}"
          + ("".join("\n    " + s for s in hits) if hits else ""))
    tov = S.type_over_ink(fig, panels)
    worst = [r for r in tov if r[2] > 0][:10]
    print(f"  labels with any non-white pixel under them "
          f"{sum(1 for r in tov if r[2] > 0)} of {len(tov)}"
          + "".join(f"\n    {p}:{l!r}  {n} px of {a}"
                    for p, l, n, a in worst))
    print(f"  smallest declared font {S.smallest_font_pt(fig):.2f} pt")

    # Keep the DEM as a high-resolution embedded raster while all map geometry
    # and text remain vector artists in the SVG.
    for fmt, dpi in (("pdf", 600), ("svg", S.DPI_SVG_RASTER), ("png", 600)):
        p = HERE / f"Fig1.{fmt}"
        fig.savefig(p, format=fmt, dpi=dpi, bbox_inches=bounds_out, pad_inches=PAD_IN,
                    facecolor="white")
        print(f"  {p}  {p.stat().st_size / 1e6:.2f} MB")
    plt.close(fig)
    lo, tally = S.svg_font_report(HERE / "Fig1.svg")
    print(f"  smallest font in the rendered SVG {lo:.2f} pt   {tally}")


if __name__ == "__main__":
    main()
