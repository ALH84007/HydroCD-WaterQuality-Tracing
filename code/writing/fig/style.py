"""Shared style for the HydroCD main figures.

Journal contract
    Nature Water, double column 183 mm, editable text in SVG and PDF,
    400 dpi for raster export. Every figure imports this module so that type
    size, line weight and colour meaning stay identical across the set.

Colour semantics
    Three families and no more: one neutral, one signal, one accent. Nothing is
    fully saturated, and red is used for direction and emphasis rather than for
    the identity of a category.

    The signal family is a single blue ramp and it carries EVERY sequential
    quantity in the set -- the five class-defining variables, the map's onset
    rate, every density and every count. A second ramp for a second sequential
    quantity is what makes a figure set look like six figures rather than one.

    The five class-defining variables are an ORDERED set, ranked by transport
    scale (total nitrogen longest, ammonia nitrogen shortest), so they take the
    five stops of that ramp rather than a categorical palette: a categorical
    palette would imply the five are unordered and would let a reader read the
    ordering out of the legend rather than out of the data.

    The neutral family carries the channel network, the basemap, the reference
    rules and any quantity the design does not resolve. The accent is a single
    muted dark red, used at most once per figure, for the one thing the reader
    must not miss: an observed value against a null distribution, a stratum
    whose interval crosses zero, the class boundary in a case panel.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import cm
from pathlib import Path

# --------------------------------------------------------------------------
# geometry

MM = 1.0 / 25.4
W_DOUBLE = 183 * MM          # 7.20 in
W_SINGLE = 89 * MM           # 3.50 in
DPI_RASTER = 400
# Embedded DEM and any deliberately rasterized background remain sharp when an
# SVG is enlarged in Illustrator or Inkscape. Vector artists are unaffected by
# this value, but map rasters are sampled at this resolution during export.
DPI_SVG_RASTER = 600

OUT_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# colour

# GeoDataViz palettes (Ordnance Survey). Chosen per semantics, not per taste:
# an ordered quantity gets a sequential ramp, a quantity with a meaningful
# centre gets a diverging ramp, and a composition gets a restrained
# qualitative triple. All are checked for colour-vision deficiency.
GDV_SEQ = {
    "s1": ["#E4F1F7", "#C5E1EF", "#9EC9E2", "#6CB0D6", "#3C93C2", "#226E9C", "#0D4A70"],
    "s2": ["#E1F2E3", "#CDE5D2", "#9CCEA7", "#6CBA7D", "#40AD5A", "#228B3B", "#06592A"],
    "s3": ["#F9D8E6", "#F2ACCA", "#ED85B0", "#E95694", "#E32977", "#C40F5B", "#8F003B"],
    "m1": ["#B7E6A5", "#7CCBA2", "#46AEA0", "#089099", "#00718B", "#045275", "#003147"],
    "m2": ["#FCE1A4", "#FABF7B", "#F08F6E", "#E05C5C", "#D12959", "#AB1866", "#6E005F"],
    "m3": ["#FFF3B2", "#FED976", "#FEB24C", "#FD8D3C", "#FC4E2A", "#E31A1C", "#B10026"],
}
GDV_DIV = {
    "d1": ["#009392", "#39B185", "#9CCB86", "#E9E29C", "#EEB479", "#E88471", "#CF597E"],
    "d2": ["#045275", "#089099", "#7CCBA2", "#FCDE9C", "#F0746E", "#DC3977", "#7C1D6F"],
    "d3": ["#443F90", "#685BA7", "#A599CA", "#F5DDEB", "#F492A5", "#EA6E8A", "#D21C5E"],
}
# WITHDRAWN from the six main figures. These are cartographic qualitative sets,
# built for maximum separation on a map, and they read as garish on a journal
# page. No main figure references them; they are kept only because the extended
# data and supplementary scripts in this directory still import them, and they
# must not be reintroduced into Fig1-Fig6. The main set's palette is the three
# families defined further down: BLUES, NEUTRALS and ACCENT.
GDV_QUAL = {"pink": "#FF1F5B", "green": "#00CD6C", "blue": "#009ADE",
            "purple": "#AF58BA", "yellow": "#FFC61E", "orange": "#F28522",
            "grey": "#A0B1BA", "brown": "#A6761D"}

# A single-hue orange ramp anchored on the accent above. It exists so that the
# warm arm of the diverging ramp is the accent family the figures already use,
# rather than a magenta that appears nowhere else in the set. Blue against
# orange is also the safest diverging pair under deuteranopia and protanopia.
GDV_SEQ["o1"] = ["#FEEBDA", "#FDD5AE", "#FAB877", "#F28522", "#DE6A12",
                 "#C2510B", "#9E3D06"]


def gdv_cmap(name: str, kind: str = "seq", lo: float = 0.0, hi: float = 1.0):
    """Continuous colormap from a GeoDataViz ramp.

    `lo` trims the pale end. A sequential ramp that starts at near-white loses
    its lightest classes against a white page, so quantitative maps and bars
    start one or two stops in.
    """
    import numpy as _np
    from matplotlib.colors import LinearSegmentedColormap
    stops = (GDV_SEQ if kind == "seq" else GDV_DIV)[name]
    cm = LinearSegmentedColormap.from_list(f"gdv_{name}", stops)
    if lo == 0.0 and hi == 1.0:
        return cm
    return LinearSegmentedColormap.from_list(
        f"gdv_{name}_{lo:.2f}_{hi:.2f}", cm(_np.linspace(lo, hi, 256)))


def diverging_about_white(cool: str = "s1", warm: str = "o1"):
    """Diverging ramp whose midpoint is white, built from two GDV sequentials.

    A quantity read against a reference needs the reference to look like
    absence. The bundled diverging ramps pass through a saturated pale yellow
    or pink, so a value at the reference reads as a category rather than as
    zero. Joining two sequential ramps at white removes that.
    """
    import numpy as _np
    from matplotlib.colors import LinearSegmentedColormap
    c = LinearSegmentedColormap.from_list("c", GDV_SEQ[cool])
    w = LinearSegmentedColormap.from_list("w", GDV_SEQ[warm])
    left = c(_np.linspace(0.92, 0.02, 128))    # dark cool -> white
    right = w(_np.linspace(0.02, 0.92, 128))   # white -> dark warm
    return LinearSegmentedColormap.from_list("gdv_div_white",
                                             _np.vstack([left, right]))


# The five class-defining variables. They are ordered by transport scale, and
# they are an identity set, not an ordered one: no panel asks a reader to read
# "more" or "less" off the variable axis. They therefore take five hues rather
# than five stops of one ramp -- see VAR_COLOR below for why the ramp failed.
VAR_ORDER = ["TN", "DO", "IMN", "TP", "NH_N"]
VAR_LABEL = {"TN": "Total nitrogen", "DO": "Dissolved oxygen",
             "IMN": "Permanganate index", "TP": "Total phosphorus",
             "NH_N": "Ammonia nitrogen"}
# No mathtext in a variable name, anywhere in the set.
#
# `COD$_{Mn}$` and `NH$_3$-N` were the only glyphs in any figure set below the
# 8 pt floor: mathtext draws a subscript at a fixed fraction of the type around
# it, so at 8 pt they came out at 5.6 pt. Forcing that fraction to 1 puts the
# subscript back on the scale but drops a full-size "Mn" below the baseline,
# which reads as a rendering fault and not as a subscript. Arial carries no
# Unicode subscript glyphs either (U+2080-U+209F are absent from arial.ttf), so
# a literal subscript character would silently fall back to a second typeface
# and break the single-family requirement of the journal contract.
#
# `VAR_LABEL` above -- the name the manuscript itself uses in prose -- is the
# default in every figure.
#
# The short forms are set as RUNS instead: a list of (text, is_subscript)
# pieces, each drawn as its own Text at the full 8 pt and a subscript run
# offset perpendicular to the baseline by `SUB_DROP_PT`. Both parts are
# therefore 8 pt in the file, which is what the floor is about, and the drop
# carries the subscript relation that the missing size cue would otherwise
# have carried. `run_text` and `run_ticklabels` below do the placing; every
# figure in the set goes through them, so `COD` with a true subscript `Mn` is
# the same object in all six.
#
# `VAR_SHORT` remains, flattened, for the two places a run cannot go: a
# matplotlib legend entry and any string handed to a formatter. Prefer a run.
VAR_PARTS = {
    "TN": [("TN", False)],
    "DO": [("DO", False)],
    "IMN": [("COD", False), ("Mn", True)],
    "TP": [("TP", False)],
    "NH_N": [("NH", False), ("3", True), ("-N", False)],
}
VAR_SHORT = {"TN": "TN", "DO": "DO", "IMN": "COD-Mn", "TP": "TP",
             "NH_N": "NH3-N"}


def parts(text):
    """Runs for a label, whether it is a variable key or a literal string.

    `parts("IMN")` and `parts("Ammonia nitrogen")` both return something
    `run_text` can draw, so a caller does not have to branch on whether the
    thing it is labelling is one of the five.
    """
    if isinstance(text, list):
        return text
    if text in VAR_PARTS:
        return VAR_PARTS[text]
    return [(str(text), False)]

# --------------------------------------------------------------------------
# the palette
#
# REWRITTEN 2026-08-12 against `55_FIGURE_AESTHETIC.md`, which withdraws the
# rule this block used to state -- one neutral family, one signal family, one
# accent used at most once per figure. That rule was written from principle
# rather than from the page, and it is what made six figures read as one grey
# figure. What replaces it is read off the three Nature Sustainability papers
# in `good_paper/fig/`:
#
#   1. CONTEXT IS GREY, DATA IS COLOURED. Land, basemap, reference rules and
#      unselected categories are grey; the quantity under discussion is
#      saturated. The withdrawn rule had this exactly backwards -- data in ink
#      and grey, colour reserved for "emphasis".
#   2. A SEQUENTIAL RAMP PER JOB, not one blue ramp for every ordered quantity.
#      Spatial magnitude takes a saturated warm ramp and fills the frame; a
#      rate takes the green-to-navy ramp; a lag or a time takes blue; a joint
#      density takes the warm-to-magenta ramp. Six figures that share one ramp
#      look like six printings of one figure.
#   3. TWO-GROUP COMPARISONS TAKE MUTED PAIRED COLOURS -- sage against steel,
#      grey against muted red -- with the individual observations drawn over
#      them.
#   4. RED IS FOR KEY ANNOTATION AND NOT FOR DATA. In the Tarim paper the
#      "+41%", "+46%" and "P = 0.001" are red while every mark on the panel is
#      green, blue or grey. `ANNOT` below is that red. The warm arm of a
#      diverging ramp is not this red and is not covered by the rule: a signed
#      quantity still takes blue-white-red.
#
# `BLUES`, `SIGNAL`, `NEUTRALS` and `ACCENT` survive as names because the whole
# set and the supplementary scripts refer to them, but `ACCENT` is now the
# annotation red and is no longer rationed to one use per figure.

# Four greys, for everything that is not the quantity: land, the channel
# network, the basemap, reference rules, and the ground a comparison is read
# against.
NEUTRALS = ["#D3D3D3", "#8C8C8C", "#5A5A5A", "#272727"]
NEUTRAL = NEUTRALS[1]
NEUTRAL_PALE = NEUTRALS[0]
GREYS = NEUTRALS

# The one red. Annotation only: a value called out in text, a threshold rule a
# reader must not miss, the excluded tail of a distribution. Never a category
# of data competing with other categories of data.
ANNOT = "#D62B1F"
ACCENT = ANNOT             # the name the six figures already use

# --------------------------------------------------------------------------
# sequential ramps, one per job
#
# Every one of these is a published, CVD-checked ramp; what is new is that the
# set now uses FOUR of them, chosen by what the quantity is, rather than one.

# spatial magnitude, filling a frame with one coloured mark per observation.
# This is the reservoir paper's decadal-sedimentation ramp and it is the one
# that makes a map of observations read as a map of a quantity.
RAMP_MAG = ["#FFF3B2", "#FED976", "#FEB24C", "#FD8D3C", "#FC4E2A", "#E31A1C",
            "#B10026"]
# a rate or an incidence: pale green through teal to navy. Ordered by
# lightness over its whole length, so it survives a greyscale proof.
RAMP_RATE = ["#B7E6A5", "#7CCBA2", "#46AEA0", "#089099", "#00718B", "#045275",
             "#003147"]
# a lag, a travel time, a duration -- anything whose axis is time
RAMP_TIME = ["#E4F1F7", "#C5E1EF", "#9EC9E2", "#6CB0D6", "#3C93C2", "#226E9C",
             "#0D4A70"]
# a joint density or a count per cell, where the point is where the mass is
RAMP_DENS = ["#FCE1A4", "#FABF7B", "#F08F6E", "#E05C5C", "#D12959", "#AB1866",
             "#6E005F"]

BLUES = ["#9EC9E2", "#6CB0D6", "#3C93C2", "#226E9C", "#0D4A70"]
SIGNAL = "#0F4D92"         # one categorical blue, darker than the blue ramp

# dark = large, on every ordered scale in the set
SEQ_ORDERED = list(BLUES)

# --------------------------------------------------------------------------
# paired colours for a two-group comparison
#
# Both from the Tarim figures: the violins are sage against steel, the paired
# time series grey against muted red and grey against blue. Low chroma, because
# the individual observations are drawn on top of them and have to stay
# separable from the fill they sit on.

PAIR_GB = ("#7FAE9B", "#6E93B0")     # sage green / steel blue
PAIR_KR = ("#8C8C8C", "#C0605F")     # grey / muted red -- observed vs control
PAIR_KB = ("#8C8C8C", "#4C7FB1")     # grey / blue      -- before vs after

# The three predictive supports are a composition, and a composition of three
# is the one place the set spends three hues. Upstream and local persistence
# are the two the paper compares, so they take the paired blue and orange; the
# residual is what neither explains and so takes a grey, which is also what
# lets the two that are being compared read as a pair rather than as two of
# three. Fills are light enough to take 8 pt ink at 4.5:1 or better.
SUPPORT_FILL = {"U": "#5A9BC8", "L": "#F0AC59", "R": "#DCDCDC"}
SUPPORT_LINE = {"U": "#20699B", "L": "#C9781A", "R": "#8C8C8C"}

# Variable identity uses a fixed, restrained blue gradient across figures.
# The shades are categorical labels rather than an ordered effect scale; the
# row names remain the primary identifier and colour is a redundant cue.
VAR_COLOR = {"TN": "#0D4A70",      # deep steel blue
             "DO": "#226E9C",
             "IMN": "#3C93C2",
             "TP": "#6CB0D6",
             "NH_N": "#9EC9E2"}    # pale blue
VAR_COLORS = [VAR_COLOR[v] for v in VAR_ORDER]

# The same three at line width, where a fill tone is too pale to be seen.
SUPPORT_COLOR = dict(SUPPORT_LINE)
SUPPORT_LABEL = {"U": "Upstream", "L": "Local persistence", "R": "Residual"}

# The four fixed upstream-weighting rules. Every one of them weights the same
# admissible edge set and none of them estimates anything from the record --
# two use no water-quality observation at all -- which is the property the
# comparison turns on and so is stated on the panel rather than in the legend.
RULE_ORDER = ["b1", "b0", "b0free", "b2"]
RULE_LABEL = {"b1": "Nearest admissible section",
              "b0": "Inverse channel distance",
              "b0free": "Inverse distance, bound removed",
              "b2": "Cross-correlation above 0.30"}
SHORT_RULE = {"b1": "Nearest\nadmissible section",
              "b0": "Inverse channel\ndistance",
              "b0free": "Inverse distance,\nno bound",
              "b2": "Cross-correlation\n> 0.30"}

# An interval that excludes zero, against one that covers it. Whether an
# interval covers zero is a verdict and not a magnitude, so it is drawn as an
# open marker against a filled one -- a channel that is not colour -- and the
# red stays free for the annotation that names the group.
STATE_COLOR = {"resolved": SIGNAL, "unresolved": NEUTRALS[2]}

# Water-body type is a separate categorical encoding. These colours are
# shared by the Fig. 1 map symbols and the Fig. 2b ternary points. The river
# network itself remains blue because its colour encodes network order.
WATERBODY_COLOR = {"River": "#4E9C91", "Lake/Reservoir": "#9B78B4"}
BINARY = (SIGNAL, NEUTRALS[1])

# Source tables carry the Chinese region names; figures are English-only.
BASIN_EN = {
    "\u957f\u6c5f\u6d41\u57df": "Yangtze", "\u73e0\u6c5f\u6d41\u57df": "Pearl", "\u6dee\u6cb3\u6d41\u57df": "Huai",
    "\u6d77\u6cb3\u6d41\u57df": "Hai", "\u9ec4\u6cb3\u6d41\u57df": "Yellow", "\u4e1c\u5357\u8bf8\u6cb3": "Southeastern rivers",
    "\u8fbd\u6cb3\u6d41\u57df": "Liao", "\u677e\u82b1\u6c5f\u6d41\u57df": "Songhua",
    "\u897f\u5357\u8bf8\u6cb3": "Southwestern rivers", "\u897f\u5317\u8bf8\u6cb3": "Northwestern rivers",
}


def basin_en(name: str) -> str:
    return BASIN_EN.get(str(name), str(name))


# The heterogeneity tables key a region as "<Chinese name> (<short English>)"
# while the station registry carries the Chinese name alone. Both must resolve
# to the one English label the figures use, so that a region is named
# identically wherever it appears.
def region_en(name: str) -> str:
    return basin_en(str(name).split(" (")[0].strip())


WATERBODY_ZH_EN = {"\u6cb3\u6d41": "River", "\u6e56\u5e93": "Lake/Reservoir"}


def waterbody_en(name: str) -> str:
    return WATERBODY_ZH_EN.get(str(name), str(name))

def _ramp(name, stops, lo, hi):
    import numpy as _np
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list(name, stops)
    if lo == 0.0 and hi == 1.0:
        return cm
    return LinearSegmentedColormap.from_list(
        f"{name}_t", cm(_np.linspace(lo, hi, 256)))


def seq_cmap(lo: float = 0.0, hi: float = 1.0):
    """Blue, dark at the large end. For a lag, a travel time, a duration.

    No longer the set's only sequential ramp -- see `mag_cmap`, `rate_cmap`
    and `dens_cmap`. It keeps the name because it keeps the job it was best
    at, which is a quantity whose axis is time.
    """
    return _ramp("blues", BLUES, lo, hi)


def mag_cmap(lo: float = 0.0, hi: float = 1.0):
    """Pale yellow to dark red: a spatial magnitude, filling a frame.

    The ramp the reservoir paper grades every one of its map cells with. Used
    where one coloured mark per observation covers a map and the reader is
    being asked how large, not how many.
    """
    return _ramp("mag", RAMP_MAG, lo, hi)


def rate_cmap(lo: float = 0.0, hi: float = 1.0):
    """Pale green through teal to navy: a rate or an incidence."""
    return _ramp("rate", RAMP_RATE, lo, hi)


def dens_cmap(lo: float = 0.0, hi: float = 1.0):
    """Warm yellow to magenta: a joint density or a count per cell."""
    return _ramp("dens", RAMP_DENS, lo, hi)


def grey_ramp(n: int, lo: float = 0.0, hi: float = 0.72):
    """`n` steps of the neutral family, pale to dark.

    For a background that is ordered but is not the quantity -- the Strahler
    grading of the channel network under the map. It stays a ramp so the
    network still reads as a hierarchy, and it stays grey so the hierarchy
    cannot be mistaken for the value the markers over it carry.
    """
    import numpy as _np
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    cm = LinearSegmentedColormap.from_list("greys", NEUTRALS)
    return [to_hex(cm(v)) for v in _np.linspace(lo, hi, n)]


def div_cmap():
    """Blue through white to red: a SIGNED quantity, centred on zero.

    The reference has to look like absence, so the midpoint is white rather
    than a saturated pale hue, and the two arms are matched in lightness so
    neither end dominates. The warm arm is a diverging arm and is not the
    annotation red: `55_FIGURE_AESTHETIC.md` reserves red as a CATEGORY of
    data, and names blue-white-red as the form a signed quantity takes.
    """
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "div", ["#2166AC", "#92C5DE", "#F7F7F7", "#F4A582", "#B2182B"])


CMAP_COUNT = rate_cmap()         # onsets per section, an incidence on a map
CMAP_MAG = mag_cmap()            # a magnitude filling a map
CMAP_FRACTION = mag_cmap()       # attributable fraction
CMAP_DENSITY = dens_cmap()       # a joint density
CMAP_SIGNED = div_cmap()         # a signed quantity against zero
CMAP_LAG = seq_cmap()            # a lag or a travel time

GRID = "#D9D9D9"
INK = "#272727"
MUTED = "#8C8C8C"

# --------------------------------------------------------------------------
# type scale
#
# One scale for the whole set. 8 pt is the floor: nothing in any figure is set
# smaller, including colorbar ticks, keys and note lines. The figures are
# authored at their final 183 mm width and are not scaled down, so the size on
# the page is the size here.
FS_PANEL = 10.0    # panel letter, bold
FS_AXIS = 8.5      # axis titles
FS_TICK = 8.0      # tick labels
FS_ANNOT = 8.0     # in-panel annotation, keys, direct labels
FS_NOTE = 8.0      # the short title line above a panel

# Mathtext sets a subscript or superscript at a fixed fraction of the type size
# around it. Matplotlib's fraction is 0.7, which turned every `COD_Mn` and
# `NH_3-N` in the set into 5.6 pt glyphs -- below the 8 pt floor the scale
# above declares, and the only thing in the whole set that was. The fraction is
# a module constant, not an rcParam, so it is set here, once, for every figure
# that imports this module.
#
# It is set to 1.0 rather than to some intermediate value because any fraction
# below 1.0 puts the subscript under the floor at the smallest base size the
# scale uses, which is the same 8 pt: 0.94 would keep an 8.5 pt axis title's
# subscript legal and still set an 8 pt annotation's subscript at 7.5 pt. The
# subscript is still lowered on the baseline, so it still reads as a subscript;
# it is no longer smaller than the type around it. Arial carries no Unicode
# subscript glyphs (U+2080-U+209F are absent from arial.ttf), so setting the
# subscript as literal text would fall back to a second typeface and break the
# single-family requirement of the journal contract.
MATHTEXT_SHRINK = 1.0

# Which is why no variable name in the set is mathtext at all. The shrink above
# is kept at 1.0 for the places that do want a mathtext sub- or superscript --
# an exponent on an axis, a unit -- and the five variable names are set as runs
# instead, by `run_text` below.
#
# Subscript offsets, in points, along and perpendicular to the baseline. The
# drop has to be larger than a shrunk subscript's would be, because the size
# cue is missing: at 2.1 pt perpendicular on a 45-degree baseline the vertical
# component is 1.5 pt and "COD" and "Mn" read as the one word CODMn. At 3.4 pt
# it is 2.4 pt, three tenths of the type size, and the 0.5 pt of air before the
# run separates the two without a gap wide enough to read as a space.
SUB_DROP_PT = 3.4
SUB_GAP_PT = 0.5

# --------------------------------------------------------------------------
# spacing
#
# Two systems live here. `gridspec` below fixes margins and gutters between
# *axes boxes*, in inches; it is only the starting point. What a reader sees is
# not the axes box but the ink, and the ink reaches past the axes by whatever
# the tick labels, the axis title, the panel letter and any hanging category
# name happen to occupy on that side -- 0 mm on one panel and 25 mm on the next
# in this set. Equal axes-box gutters therefore produce visibly unequal gaps.
# `relayout` further down measures the rendered ink of every panel and solves
# the placement so that the *ink* gaps and the *ink* margins are the equal
# ones. `gridspec` decides the proportions; `relayout` decides the spacing.
PAD = {"left": 0.52, "right": 0.10, "top": 0.26, "bottom": 0.46}
GUTTER_W = 0.62      # between columns
GUTTER_H = 0.52      # between rows

# --------------------------------------------------------------------------
# ink spacing targets
#
# Every one of these is a distance between drawn ink, in inches, and every one
# is measured off the sampled pages rather than chosen: Nature Water 2024
# (s44221-024-00282-x), Nature Sustainability 2024 (s41893-024-01369-9) and
# Science 2026 (science.aed0399), 41 horizontal and 15 vertical inter-panel
# gaps and 59 panel letters over 12 multi-panel display figures.
#
#   ink to the edge of the measure   +0.3 to +1.7 mm on a full-width figure;
#                                    the figure is sized to its ink, and the
#                                    ink very nearly fills the 184.5 mm measure
#   horizontal ink gap               2.41 to 6.22 mm, median 4.19, and constant
#                                    to +/-0.15 mm inside any one figure
#   vertical ink gap, letter row     1.84 to 3.94 mm, median 2.77
#   vertical ink gap, no letter      2.54 to 2.67 mm, median 2.61
#   axes top to panel-letter baseline  0.12 to 4.70 mm, median 1.29
#
# The sampled pages do NOT open the vertical ink gap for a row that carries a
# panel letter: the ink channel is the same 2 to 4 mm either way. What differs
# is the axes-to-axes distance, which grows by the 3.8 to 4.2 mm the letter and
# its title occupy. That difference is produced here by treating the letter as
# ink and spacing to it, not by carrying a second, larger constant; the two
# constants below therefore sit close together, at the two measured medians.
INK_MARGIN = 1.0 * MM        # ink to canvas edge, identical on all four sides
INK_GAP_W = 4.0 * MM         # between two panels side by side
INK_GAP_H = 2.6 * MM         # between two rows, lower row carries no letter
INK_GAP_H_HEAD = 3.2 * MM    # between two rows, lower row carries a letter
HEAD_LEAD = 1.3 * MM         # panel-letter baseline up off the panel's ink
NOTE_INDENT = 2.2 * MM       # panel letter across to the short title beside it
NOTE_GAP = 3.5 * MM          # a figure-level note block to the nearest panel


def _set_mathtext_shrink(factor: float) -> None:
    """Set the size of a mathtext sub/superscript relative to its base.

    Called from `apply_style`, before anything is drawn, because the mathtext
    parser caches a parsed box tree per string and would otherwise hand back a
    tree laid out at the old fraction.
    """
    try:
        from matplotlib import _mathtext
    except Exception:                      # pragma: no cover - old matplotlib
        return
    _mathtext.SHRINK_FACTOR = float(factor)
    for holder in (_mathtext, mpl.mathtext):
        parser = getattr(holder, "MathTextParser", None)
        for attr in ("_parse_cache", "_parsed_cache"):
            cache = getattr(parser, attr, None)
            if cache is not None and hasattr(cache, "cache_clear"):
                cache.cache_clear()
    fn = getattr(mpl.mathtext.MathTextParser, "parse", None)
    if fn is not None and hasattr(fn, "cache_clear"):
        fn.cache_clear()


def smallest_font_pt(fig) -> float:
    """Smallest type size the figure will actually render, in points.

    Every Text on the canvas, plus the sub/superscript size mathtext will give
    it. This is the check behind the 8 pt floor, and it is measured rather than
    asserted.
    """
    smallest = float("inf")
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text()
        if not s or not t.get_visible():
            continue
        size = t.get_fontsize()
        if "$" in s:
            size *= MATHTEXT_SHRINK
        smallest = min(smallest, size)
    return smallest


# --------------------------------------------------------------------------
# subscripts, set as runs
#
# Three routes to a subscript were tried before this one and each fails a
# constraint the set holds.
#
#   mathtext            sets a subscript at 0.7 of its base, so at the 8 pt
#                       floor it renders 5.6 pt -- which is why the labels had
#                       been flattened to "COD-Mn" and "NH3-N" in the first
#                       place.
#   mathtext at 1.0     fixes the size and breaks the placement: the baseline
#                       drop is chosen for a glyph 0.7 the height, and a
#                       full-size one dropped that far reads as a fallen
#                       letter rather than as a subscript. It is also global,
#                       and other figures in this set use mathtext for things
#                       that do want a smaller subscript.
#   U+2083, U+2098      Arial has no glyphs in U+2080-U+209F, so the character
#                       is silently substituted from a second typeface and the
#                       single-family requirement goes.
#
# So each run is its own Text at the same size, laid along the baseline, and a
# subscript run is offset perpendicular to it by SUB_DROP_PT. Both parts are
# 8 pt in the file, which is what the floor is about, and each figure reads the
# size back out of its own rendered SVG rather than trusting the number asked
# for -- a mathtext sub-element escapes a font-size audit that walks Text
# artists, and a run does not.


def _run_probe(ax, fs, **kw):
    """A throwaway Text carrying the font the runs will be set in."""
    t = ax.figure.text(0, 0, "", fontsize=fs,
                       **{k: v for k, v in kw.items()
                          if k in ("fontweight", "fontstyle", "fontfamily",
                                   "family", "weight", "style")})
    t.set_in_layout(False)
    fp = t.get_fontproperties()
    t.remove()
    return fp


def run_text(ax, x, y, text, *, rot=0.0, fs=None, color=None, ha="left",
             va="baseline", transform=None, dx_pt=0.0, dy_pt=0.0,
             is_tick=False, drop_pt=None, **kw):
    """Draw `text` as runs so that a subscript is full-size type, set lower.

    `text` is a variable key ("IMN"), a plain string, or an explicit list of
    (run, is_subscript) pairs. Returns the Text artists, in order.

    The runs are placed by measurement: each is offset along the text
    direction by the advance width of everything before it, so a right-anchored
    label ends on its tick exactly as matplotlib's own would. `ha` anchors the
    whole block; `va` is handed to every run, so the runs share one baseline
    and a block sits on the same baseline as a plain neighbouring label.
    """
    import numpy as _np
    import matplotlib.transforms as _mt

    runs = parts(text)
    fig = ax.figure
    fs = FS_TICK if fs is None else fs
    color = INK if color is None else color
    transform = ax.transData if transform is None else transform
    rend = getattr(fig.canvas, "get_renderer", lambda: None)()
    if rend is None:                       # a backend without a live renderer
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
    fp = _run_probe(ax, fs, **kw)
    widths = [rend.get_text_width_height_descent(s, fp, False)[0]
              / fig.dpi * 72.0 for s, _ in runs]
    total = sum(widths) + SUB_GAP_PT * sum(1 for _s, sub in runs if sub)
    start = {"left": 0.0, "center": -total / 2.0,
             "right": -total}[ha]

    r = _np.deg2rad(rot)
    ux, uy = _np.cos(r), _np.sin(r)            # along the baseline
    vx, vy = _np.sin(r), -_np.cos(r)           # perpendicular, below it
    # `drop_pt` overrides the set's standard subscript drop. It exists for one
    # case: a stack of labels whose line pitch is smaller than the drop, where
    # a subscript set at 3.4 pt reaches into the label below it. Fig. 5d has
    # nine rows in 28 mm, which is a 3.1 mm pitch against 2.8 mm of type.
    drop = SUB_DROP_PT if drop_pt is None else drop_pt
    out, run = [], start
    for (s, sub), w in zip(runs, widths):
        if sub:
            run += SUB_GAP_PT
        ox = run * ux + (drop * vx if sub else 0.0) + dx_pt
        oy = run * uy + (drop * vy if sub else 0.0) + dy_pt
        tr = _mt.offset_copy(transform, fig=fig, x=ox, y=oy, units="points")
        t = ax.text(x, y, s, transform=tr, rotation=rot,
                    rotation_mode="anchor", ha="left", va=va,
                    fontsize=fs, color=color, **kw)
        if is_tick:
            # a tick label, drawn by hand; a text audit counts it as one
            t._fig1_tick = True
            t._is_tick = True
        out.append(t)
        run += w
    return out


def run_ticklabels(ax, which, positions, labels, *, rot=0.0, fs=None,
                   color=None, pad_pt=None, ha=None, va=None, **kw):
    """Replace one axis's tick labels with runs.

    The ticks themselves are left where they are; only the type is redrawn, so
    the locator, the spine and the tick marks are untouched.
    """
    fs = FS_TICK if fs is None else fs
    out = []
    if which == "x":
        ax.set_xticks(list(positions))
        ax.set_xticklabels([""] * len(positions))
        tr = ax.get_xaxis_transform()
        pad = 3.4 if pad_pt is None else pad_pt
        ha = ("right" if rot else "center") if ha is None else ha
        va = ("baseline" if rot else "top") if va is None else va
        for p, lab in zip(positions, labels):
            out += run_text(ax, p, 0.0, lab, rot=rot, fs=fs, color=color,
                            ha=ha, va=va, transform=tr, dy_pt=-pad,
                            is_tick=True, **kw)
    else:
        ax.set_yticks(list(positions))
        ax.set_yticklabels([""] * len(positions))
        tr = ax.get_yaxis_transform()
        pad = 3.0 if pad_pt is None else pad_pt
        ha = "right" if ha is None else ha
        va = "center_baseline" if va is None else va
        for p, lab in zip(positions, labels):
            out += run_text(ax, 0.0, p, lab, rot=rot, fs=fs, color=color,
                            ha=ha, va=va, transform=tr, dx_pt=-pad,
                            is_tick=True, **kw)
    # matplotlib sets the axis title clear of the tick labels' own box, and the
    # real tick labels here are empty, so the title would come up and sit on
    # the names. The pad absorbs the block the runs occupy instead, measured
    # off the artists just drawn rather than guessed.
    if out:
        fig = ax.figure
        rend = getattr(fig.canvas, "get_renderer", lambda: None)()
        if rend is not None:
            bb = [t.get_window_extent(rend) for t in out]
            if which == "x":
                blk = (max(b.y1 for b in bb) - min(b.y0 for b in bb))
                ax.xaxis.labelpad += blk / fig.dpi * 72.0 + pad
            else:
                blk = (max(b.x1 for b in bb) - min(b.x0 for b in bb))
                ax.yaxis.labelpad += blk / fig.dpi * 72.0 + pad
    return out


def gridspec(fig, nrows: int = 1, ncols: int = 1, *, pad=None,
             gutter_w: float | None = None, gutter_h: float | None = None,
             **kw):
    """A gridspec whose margins and gutters are fixed in inches.

    matplotlib measures `wspace` and `hspace` as a fraction of the *average*
    cell size, so the same fraction means a different physical gap in every
    figure. Converting from inches here is what makes the seven figures share
    one spacing system.
    """
    fw, fh = fig.get_size_inches()
    p = dict(PAD)
    p.update(pad or {})
    gw = GUTTER_W if gutter_w is None else gutter_w
    gh = GUTTER_H if gutter_h is None else gutter_h

    usable_w = fw - p["left"] - p["right"]
    usable_h = fh - p["top"] - p["bottom"]
    mean_w = (usable_w - (ncols - 1) * gw) / ncols
    mean_h = (usable_h - (nrows - 1) * gh) / nrows
    return fig.add_gridspec(
        nrows, ncols,
        left=p["left"] / fw, right=1.0 - p["right"] / fw,
        bottom=p["bottom"] / fh, top=1.0 - p["top"] / fh,
        wspace=0.0 if ncols == 1 else gw / mean_w,
        hspace=0.0 if nrows == 1 else gh / mean_h,
        **kw)


def apply_style() -> None:
    """Nature-width defaults. Call once, before any figure is created."""
    _set_mathtext_shrink(MATHTEXT_SHRINK)
    mpl.rcParams.update({
        # editable text in vector output; non-negotiable for journal submission
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        # Mathtext defaults to DejaVu, which would embed a second typeface for
        # the few symbols the figures use and make the exported files
        # inconsistent. Route mathtext through the same family.
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "it",

        "font.size": FS_ANNOT,
        "axes.labelsize": FS_AXIS,
        "axes.titlesize": FS_AXIS,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_ANNOT,

        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.direction": "out",
        "ytick.direction": "out",

        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.0,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.0,

        "figure.dpi": 150,
        "savefig.dpi": DPI_RASTER,
        # NOT "tight": a tight bounding box trims the canvas and the exported
        # width then depends on how far the outermost label happens to reach.
        # The journal contract is a fixed 183 mm, so the canvas is fixed and
        # the margins are set in the gridspec of each figure.
        "savefig.bbox": None,
        "savefig.pad_inches": 0.0,
    })


def panel_head(ax, letter: str | None = None, note: str | None = None,
               color: str | None = None, dx=None, dy=None, **_ignored):
    """Panel letter, and optionally a short title beside it.

    A title passed here is set in ink unless a colour is named. The grey title
    was the set's way of marking a line as secondary, and a line that has to be
    marked secondary belongs in the caption instead; the few titles that
    survive name something no axis in their panel says, so they are not
    secondary and are not greyed.

    The letter is *not* positioned here. It is registered against its panel and
    placed by `relayout`, at the panel's own left ink edge and a fixed lead
    above the panel's own top ink edge. That is what makes the letter land at
    the same optical position in every panel of every figure: a panel whose
    widest left-hand ink is a y-axis title and a panel whose widest left-hand
    ink is a hanging category name both get their letter on that ink edge, not
    on their axes box, and the two edges are then aligned with one another.

    `dx` and `dy` are accepted and ignored. They were per-panel nudges in
    inches from the axes corner; hand-tuning them is precisely what the
    measured placement removes, and two of them had pushed a letter clear
    across the gutter and over the neighbouring panel.
    """
    fig = ax.figure
    reg = fig.__dict__.setdefault("_ink_heads", {})
    entry = reg.setdefault(ax, {"letter": None, "notes": []})
    if letter is not None:
        entry["letter"] = fig.text(
            0.0, 0.0, letter, fontsize=FS_PANEL, fontweight="bold",
            va="baseline", ha="left", color=INK)
        entry["letter"].set_in_layout(False)
    if note:
        _add_note(fig, entry, note, INK if color is None else color)
    return entry


def _add_note(fig, entry, text, color):
    t = fig.text(0.0, 0.0, text, fontsize=FS_NOTE, va="baseline", ha="left",
                 color=color)
    t.set_in_layout(False)
    t._ink_source = text          # the unwrapped original, for re-wrapping
    entry["notes"].append(t)
    return t


def panel_label(ax, label: str, **_ignored):
    """Panel letter alone. Legacy `x`/`y`/`dx`/`dy`/`size` are ignored."""
    return panel_head(ax, label, None)


def panel_note(ax, text: str, color: str | None = None, **_ignored):
    """The short title beside a panel letter.

    Kept short: a sentence belongs in the caption, not in the panel. It is set
    in ink, for the reason given under `panel_head`. Legacy
    `x`/`y`/`dx`/`dy`/`size`/`ha` are ignored -- the title is set on the type
    scale (8 pt, never smaller) and placed beside the letter by `relayout`.
    """
    fig = ax.figure
    reg = fig.__dict__.setdefault("_ink_heads", {})
    entry = reg.setdefault(ax, {"letter": None, "notes": []})
    _add_note(fig, entry, text, INK if color is None else color)
    return entry


def mute(color, amount: float = 0.55):
    """Blend a colour towards white. Used to demote context series."""
    import numpy as _np
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(color)
    f = 1.0 - amount
    return tuple(_np.array([r, g, b]) * f + (1.0 - f))


def axes_size_in(ax) -> tuple[float, float]:
    """Physical size of an axes in inches. Requires a fixed (non-constrained)
    layout, which every figure here uses."""
    fw, fh = ax.figure.get_size_inches()
    p = ax.get_position()
    return p.width * fw, p.height * fh


def to_albers(lon, lat, crs):
    """Longitude/latitude to the map CRS, for graticule tick placement."""
    from pyproj import Transformer
    tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return tf.transform(lon, lat)


def declutter(values, min_gap: float, lo: float | None = None,
              hi: float | None = None):
    """Smallest vertical shifts that separate labels by `min_gap`.

    Returns label positions in the same order as `values`. The anchor points
    themselves are never moved; only the text is, and a leader line restores
    the link.
    """
    import numpy as _np
    v = _np.asarray(values, float)
    order = _np.argsort(v)
    y = v[order].copy()
    for i in range(1, len(y)):                      # forward pass
        y[i] = max(y[i], y[i - 1] + min_gap)
    if hi is not None and y[-1] > hi:               # pull back inside
        y[-1] = hi
        for i in range(len(y) - 2, -1, -1):
            y[i] = min(y[i], y[i + 1] - min_gap)
    if lo is not None and y[0] < lo:
        y[0] = lo
        for i in range(1, len(y)):
            y[i] = max(y[i], y[i - 1] + min_gap)
    out = _np.empty_like(y)
    out[order] = y
    return out


def clip_violin(parts, lo: float, hi: float):
    """Trim violin bodies to the support of the data.

    A Gaussian kernel on a bounded share leaks past 0 and 1 and draws a spike
    that no event produced. Clipping removes the artefact without touching any
    plotted value.
    """
    import numpy as _np
    for body in parts["bodies"]:
        v = body.get_paths()[0].vertices
        v[:, 1] = _np.clip(v[:, 1], lo, hi)


# --------------------------------------------------------------------------
# the ink layout engine
#
# A panel's visible extent is its *ink*: the axes box plus the tick labels, the
# axis title, any hanging category name, any legend or colorbar, and the panel
# letter. This engine measures that extent for every panel of a figure, then
# solves the placement so that
#
#   * the ink of the whole figure clears the canvas edge by INK_MARGIN on all
#     four sides,
#   * two panels side by side leave exactly INK_GAP_W of white between their
#     ink, whatever each of them hangs into the gutter,
#   * two rows leave INK_GAP_H, or INK_GAP_H_HEAD where the lower row carries
#     a panel letter, because a letter and its title are a heading for the row
#     below and need to sit nearer to it than to the row above,
#   * panels in a column share a left ink edge and panels in a row share a
#     drawn baseline and a top ink edge, so the panel letters line up down the
#     column and across the row.
#
# It works by feedback, not by prediction: draw, measure, move, repeat. That is
# what lets it cope with the equal-aspect maps, whose drawn box is smaller than
# the box they were given, and with colorbars and insets, which follow their
# parent.


def _head_texts(head):
    out = []
    if head.get("letter") is not None:
        out.append(head["letter"])
    out.extend(head.get("notes") or [])
    return out


def _head_artists(heads):
    """Every artist the head system owns, by identity."""
    out = set()
    for v in heads.values():
        if v.get("letter") is not None:
            out.add(id(v["letter"]))
        for t in v.get("notes") or []:
            out.add(id(t))
    return out


def _to_in(bb, fig):
    d = fig.dpi
    return [bb.x0 / d, bb.y0 / d, bb.x1 / d, bb.y1 / d]


def _union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _spec_path(ss):
    """Root-to-leaf (nrows, ncols, row, col) for a subplotspec."""
    path = []
    while ss is not None:
        gs = ss.get_gridspec()
        nr, nc = gs.get_geometry()
        path.append((nr, nc, ss.rowspan.start, ss.colspan.start))
        ss = getattr(gs, "_subplot_spec", None)
    path.reverse()
    return tuple(path)


def _descend(ax):
    """Every inset under `ax`, however deeply nested.

    `Axes.inset_axes` registers its child through `add_child_axes`, which does
    not put it in `figure.axes`; walking the figure's axes list therefore never
    sees a map, a marginal histogram or a colorbar at all.
    """
    out = []
    for c in getattr(ax, "child_axes", []):
        if c.get_visible():
            out.append(c)
            out.extend(_descend(c))
    return out


def _panel_tree(fig, rend=None):
    """Nest the subplot axes by their gridspec, however deeply subdivided.

    A figure that splits a cell into a sub-gridspec has panels that are just as
    adjacent as the top-level ones, and they need the same gutter. Solving only
    the top level would leave those pairs untouched.

    Inset axes -- the maps, the marginal histograms, the colorbars -- carry no
    subplotspec and are not moved directly, since they follow the axes they
    were placed in. Their ink is a different matter: it is most of what the
    reader sees on a map panel, and leaving it out of the measurement is what
    let a marginal histogram and its axis title run off the canvas. Each one is
    therefore attached to the panel whose box it sits in.
    """
    root = {"cells": {}, "grid": None, "axes": [], "extra": []}
    leaves, orphans = [], []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        ss = ax.get_subplotspec()
        if ss is None or ax.get_axes_locator() is not None:
            orphans.append(ax)
            continue
        node = root
        for (nr, nc, r, c) in _spec_path(ss):
            node["grid"] = (nr, nc)
            node = node["cells"].setdefault(
                (r, c), {"cells": {}, "grid": None, "axes": [], "extra": []})
        node["axes"].append(ax)
        node["extra"].extend(_descend(ax))
        if not any(node is nd for nd in leaves):
            leaves.append(node)
    if orphans and leaves and rend is not None:
        boxes = [(nd, _union([_to_in(a.get_window_extent(rend), fig)
                              for a in nd["axes"]])) for nd in leaves]
        for ax in orphans:
            b = _to_in(ax.get_window_extent(rend), fig)
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            best, hit = None, -1.0
            for nd, box in boxes:
                ov = (max(0.0, min(b[2], box[2]) - max(b[0], box[0]))
                      * max(0.0, min(b[3], box[3]) - max(b[1], box[1])))
                inside = box[0] <= cx <= box[2] and box[1] <= cy <= box[3]
                score = ov + (1e3 if inside else 0.0)
                if score > hit:
                    best, hit = nd, score
            if best is not None and hit > 0:
                best["extra"].append(ax)
    return root


LINE_STEP = 1.32 * FS_NOTE / 72.0      # baseline to baseline in a head block


def _text_size(t, fig, rend):
    """Width, and height above the artist's own baseline, in inches."""
    fh = fig.get_size_inches()[1]
    bb = _to_in(t.get_window_extent(rend), fig)
    return bb[2] - bb[0], bb[3] - t.get_position()[1] * fh


def _wrap_note(t, avail, fig, rend):
    """Fold a note onto as few lines as fit `avail` inches.

    A short title that is wider than its own panel is what tipped the previous
    solver over: it made the panel demand more width than the canvas has. The
    title is content and is never cut; it is wrapped.
    """
    import textwrap
    src = getattr(t, "_ink_source", t.get_text())
    if avail <= 0.2:
        return
    floor = getattr(t, "_ink_n", 1)
    n = floor
    for n in range(floor, 13):
        chars = max(8, int(len(src) / n) + 1)
        t.set_text(textwrap.fill(src, chars, break_long_words=False))
        if _text_size(t, fig, rend)[0] <= avail or n == 12:
            break
    # Ratchet on the divisor, never on the resulting line count. Wrapping to
    # len/n characters yields a few more than n lines, so feeding the line
    # count back as the next floor drives the wrap narrower and narrower until
    # the note is a column of five words.
    t._ink_n = n


def _lines(t):
    return 1 + t.get_text().count("\n")


def _note_asc(fig, rend):
    """Height above the baseline of one line of note type, in inches."""
    cached = fig.__dict__.get("_ink_note_asc")
    if cached is not None:
        return cached
    t = fig.text(0.0, 0.0, "Hxg", fontsize=FS_NOTE, va="baseline")
    t.set_in_layout(False)
    asc = _text_size(t, fig, rend)[1]
    t.remove()
    fig.__dict__["_ink_note_asc"] = asc
    return asc


def _head_metrics(head, fig, rend, ink_w=None):
    """Width, height of the block, and ascent of its first line, in inches.

    Line 1 is the panel letter and the title beside it. Any further note lines
    stack under it, left-aligned on the letter. A line wider than the panel is
    wrapped rather than left to hang into the gutter.
    """
    notes = head.get("notes") or []
    lw = asc = w = 0.0
    if head.get("letter") is not None:
        lw, asc = _text_size(head["letter"], fig, rend)
        w = lw
    if ink_w is not None:
        for i, t in enumerate(notes):
            room = ink_w - (lw + NOTE_INDENT if i == 0 and lw else 0.0)
            _wrap_note(t, room, fig, rend)
    one = _note_asc(fig, rend)
    extra = 0.0
    for i, t in enumerate(notes):
        tw, ta = _text_size(t, fig, rend)
        up = max(0.0, ta - one)          # what the note's further lines add
        if i == 0:
            asc = max(asc, ta - up)
            w = max(w, lw + (NOTE_INDENT if lw else 0.0) + tw)
        else:
            w = max(w, tw)
            extra += LINE_STEP
        extra += up
    return w, asc + extra, asc


def _axes_ink(a, fig, rend):
    """Every box an axes puts ink in.

    `get_tightbbox` alone is not enough: matplotlib deliberately narrows a
    centred axis label so that a long label cannot force a layout wider, which
    is exactly the ink we have to count. A two-line x-axis title under a narrow
    marginal histogram was running off the canvas while the tight bbox said it
    was 1 mm inside.
    """
    out = []
    try:
        tb = a.get_tightbbox(rend)
        if tb is not None and tb.width > 0 and tb.height > 0:
            out.append(_to_in(tb, fig))
    except Exception:
        pass
    for art in (a.xaxis.label, a.yaxis.label, a.title):
        if art.get_visible() and art.get_text():
            out.append(_to_in(art.get_window_extent(rend), fig))
    for t in a.texts:
        if t.get_visible() and t.get_text() and not t.get_clip_on():
            out.append(_to_in(t.get_window_extent(rend), fig))
    lg = a.get_legend()
    if lg is not None and lg.get_visible():
        try:
            out.append(_to_in(lg.get_window_extent(rend), fig))
        except Exception:
            pass
    return out


def _measure(node, fig, rend, heads):
    if node["axes"] and not node["cells"]:
        D = _union([_to_in(a.get_window_extent(rend), fig)
                    for a in node["axes"]])
        boxes = [D]
        for a in node["axes"] + node.get("extra", []):
            boxes.extend(_axes_ink(a, fig, rend))
        I = _union(boxes)
        head = next((heads[a] for a in node["axes"] if a in heads), None)
        E = list(I)
        node["head"], node["head_top"] = head, False
        if head is not None and head.get("placed"):
            # once the letter is on the canvas its own box is the truth; the
            # estimate below is only for the iterations that decide where to
            # put it
            E = _union([I] + [_to_in(t.get_window_extent(rend), fig)
                              for t in _head_texts(head)])
            node["head_asc"] = head.get("asc", 0.0)
            node["head_top"] = True
        elif head is not None:
            hw, block, asc0 = _head_metrics(head, fig, rend,
                                            ink_w=I[2] - I[0])
            node["head_w"], node["head_asc"] = hw, asc0
            E[3] = I[3] + HEAD_LEAD + block
            E[2] = max(I[2], I[0] + hw)
            node["head_top"] = True
        node["D"], node["I"], node["E"] = D, I, E
        req = fig.__dict__.get("_ink_req", {}).get(id(node["axes"][0]))
        if req is not None:
            node["lock_w"] = abs((req[2] - req[0]) - (D[2] - D[0])) > 0.006
            node["lock_h"] = abs((req[3] - req[1]) - (D[3] - D[1])) > 0.006
        return
    for cell in node["cells"].values():
        _measure(cell, fig, rend, heads)
    kids = list(node["cells"].values())
    node["D"] = _union([k["D"] for k in kids])
    node["I"] = _union([k["I"] for k in kids])
    node["E"] = _union([k["E"] for k in kids])
    node["head"] = None
    node["lock_w"] = any(k.get("lock_w") for k in kids)
    node["lock_h"] = any(k.get("lock_h") for k in kids)
    node["head_top"] = any(k["head_top"] and k["E"][3] > node["E"][3] - 0.02
                           for k in kids)


def _solve(node, R, out, extra_t=None, extra_b=None, rowrects=None,
           oh=None):
    """Give `node` the ink rectangle R; recurse. Ink fills R exactly.

    `extra_b` reserves a band under a top-level row for a running note; the
    row's panels then sit above the note rather than through it.
    """
    if node["axes"] and not node["cells"]:
        D, E = node["D"], node["E"]
        # Inset by the *column's* and the *row's* overhang, not by this
        # panel's own. That is what the sampled pages do: every axes box in a
        # column starts at the same x to within 0.00 mm even where the tick
        # labels differ in width by 3 mm, and the panel letter is then set at
        # one x per column, far enough out to clear the widest panel in it.
        # Insetting by each panel's own overhang would instead stagger the
        # axes boxes, which no sampled page does.
        L, Rr, T, B = oh if oh else (D[0] - E[0], E[2] - D[2],
                                     E[3] - D[3], D[1] - E[1])
        d = [R[0] + L, R[1] + B, R[2] - Rr, R[3] - T]
        out.append((node, d, R))
        return
    cells = node["cells"]
    rows = sorted({r for r, _ in cells})
    cols = sorted({c for _, c in cells})

    def col_cells(c):
        return [cells[(r, c)] for r in rows if (r, c) in cells]

    def row_cells(r):
        return [cells[(r, c)] for c in cols if (r, c) in cells]

    # the part of a cell that is text, and so does not scale, is held out of
    # the proportional distribution; only the drawn box is scaled
    oL = [max(k["D"][0] - k["E"][0] for k in col_cells(c)) for c in cols]
    oR = [max(k["E"][2] - k["D"][2] for k in col_cells(c)) for c in cols]
    dW = [max(k["D"][2] - k["D"][0] for k in col_cells(c)) for c in cols]
    oT = [max(k["E"][3] - k["D"][3] for k in row_cells(r)) for r in rows]
    oB = [max(k["D"][1] - k["E"][1] for k in row_cells(r)) for r in rows]
    dH = [max(k["D"][3] - k["D"][1] for k in row_cells(r)) for r in rows]
    if extra_b:
        oB = [b + extra_b.get(r, 0.0) for b, r in zip(oB, rows)]
    if extra_t:
        oT = [t + extra_t.get(r, 0.0) for t, r in zip(oT, rows)]

    # A map with a locked aspect ratio cannot be stretched to fill whatever
    # width the distribution hands it; asking it to would leave a slack band
    # inside its cell and pull that cell's ink off the column edge. Such a cell
    # is pinned at the size it actually achieved and the remaining space is
    # shared out among the cells that can use it.
    lockw = [any(k.get("lock_w") for k in col_cells(c)) for c in cols]
    lockh = [any(k.get("lock_h") for k in row_cells(r)) for r in rows]

    gaph = [INK_GAP_H_HEAD if any(k["head_top"] for k in row_cells(rows[i + 1]))
            else INK_GAP_H for i in range(len(rows) - 1)]
    gapw = [INK_GAP_W] * (len(cols) - 1)

    freew = (R[2] - R[0] - sum(gapw) - sum(oL) - sum(oR)
             - sum(w for w, lk in zip(dW, lockw) if lk))
    freeh = (R[3] - R[1] - sum(gaph) - sum(oT) - sum(oB)
             - sum(h for h, lk in zip(dH, lockh) if lk))
    sw = freew / max(sum(w for w, lk in zip(dW, lockw) if not lk), 1e-9)
    sh = freeh / max(sum(h for h, lk in zip(dH, lockh) if not lk), 1e-9)
    sw, sh = max(sw, 1e-3), max(sh, 1e-3)

    X0, X1, x = [], [], R[0]
    for j in range(len(cols)):
        X0.append(x)
        X1.append(x + oL[j] + dW[j] * (1.0 if lockw[j] else sw) + oR[j])
        x = X1[-1] + (gapw[j] if j < len(gapw) else 0.0)
    Y1, Y0, y = [], [], R[3]
    for i in range(len(rows)):
        Y1.append(y)
        Y0.append(y - oT[i] - dH[i] * (1.0 if lockh[i] else sh) - oB[i])
        y = Y0[-1] - (gaph[i] if i < len(gaph) else 0.0)

    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            k = cells.get((r, c))
            if k is None:
                continue
            # a row shares one drawn baseline: a cell that hangs less below its
            # axes starts its ink higher, it does not raise its axis line
            et = extra_t.get(r, 0.0) if extra_t else 0.0
            eb = extra_b.get(r, 0.0) if extra_b else 0.0
            rect = [X0[j], Y0[i] + eb, X1[j], Y1[i] - et]
            if k["axes"] and not k["cells"]:
                _solve(k, rect, out,
                       oh=(oL[j], oR[j], oT[i] - et, oB[i] - eb))
            else:
                _solve(k, rect, out)
    if rowrects is not None:
        for i, r in enumerate(rows):
            rowrects[r] = [X0[0], Y0[i], X1[-1], Y1[i]]


def _apply(out, fig):
    fw, fh = fig.get_size_inches()
    req = fig.__dict__.setdefault("_ink_req", {})
    for node, d, _R in out:
        req[id(node["axes"][0])] = list(d)
    for node, d, _R in out:
        D = node["D"]
        sx = (d[2] - d[0]) / max(D[2] - D[0], 1e-9)
        sy = (d[3] - d[1]) / max(D[3] - D[1], 1e-9)
        for ax in node["axes"]:
            p = ax.get_position()
            x0 = d[0] + (p.x0 * fw - D[0]) * sx
            x1 = d[0] + (p.x1 * fw - D[0]) * sx
            y0 = d[1] + (p.y0 * fh - D[1]) * sy
            y1 = d[1] + (p.y1 * fh - D[1]) * sy
            ax.set_position([x0 / fw, y0 / fh,
                             (x1 - x0) / fw, (y1 - y0) / fh])


def _place_heads(out, fig):
    """Letter on the panel's own left ink edge, block top on the panel's top.

    Every panel letter in the set therefore sits at the same optical place:
    hard against whatever the panel's leftmost ink happens to be, and at the
    top of that panel's ink column.
    """
    rend = fig.canvas.get_renderer()
    fw, fh = fig.get_size_inches()
    one = _note_asc(fig, rend)
    for node, _d, R in out:
        head = node.get("head")
        if head is None:
            continue
        y = R[3] - node["head_asc"]       # baseline of the block's first line
        x = R[0]
        if head.get("letter") is not None:
            head["letter"].set_position((x / fw, y / fh))
            x = x + _text_size(head["letter"], fig, rend)[0] + NOTE_INDENT
        for i, t in enumerate(head.get("notes") or []):
            # a Text anchored on its baseline anchors the *last* line, so a
            # note that wrapped would otherwise climb back over the row above
            up = max(0.0, _text_size(t, fig, rend)[1] - one)
            t.set_position(((x if i == 0 else R[0]) / fw, (y - up) / fh))
            y = y - up - LINE_STEP
        head["placed"] = True
        head["asc"] = node["head_asc"]


def note_block(fig, text: str, above: int | None = None,
               below: int | None = None, color: str | None = None):
    """A running note bound to a row of the figure's top-level grid.

    `above=r` puts it immediately over row r -- which is how a note that reads
    as a heading for a block of panels should sit, nearer the block it
    describes than the block before it -- and `below=r` puts it under row r.
    Nothing is positioned here. `relayout` wraps the note to the figure's own
    ink width and reserves the band, so a note can neither run off the bottom
    of the canvas nor land on top of the panels, which is what the hand-set
    figure-fraction coordinates were doing.
    """
    # Ink, not grey. Only two note blocks survive in the whole set and both are
    # the "Monte-Carlo spread, not a confidence interval" guard, which is the
    # opposite of secondary: it corrects a reading the reader makes on sight.
    t = fig.text(0.0, 0.0, text, fontsize=FS_NOTE, va="top", ha="left",
                 color=INK if color is None else color, linespacing=1.45)
    t.set_in_layout(False)
    t._ink_source = text
    row = 0 if (above is None and below is None) else (
        above if above is not None else below)
    side = "below" if below is not None else "above"
    fig.__dict__.setdefault("_ink_notes", []).append(
        {"t": t, "row": row, "side": side})
    return t


def band(fig, height: float, above: int | None = None,
         below: int | None = None) -> dict:
    """Reserve a strip of canvas beside a row, for a figure-level key.

    Returns a handle whose "rect" is filled in by `relayout` with the strip's
    place on the canvas, in inches. The script draws the key into that strip
    afterwards, so a shared legend is spaced by the same rule as everything
    else instead of being pinned to a hand-chosen figure fraction that shifts
    whenever the canvas height changes.
    """
    row = 0 if (above is None and below is None) else (
        above if above is not None else below)
    h = {"t": None, "row": row, "h": height,
         "side": "below" if below is not None else "above", "rect": None}
    fig.__dict__.setdefault("_ink_notes", []).append(h)
    return h


def _note_bands(fig, rend, width):
    """Wrap the registered note blocks and return the band each row needs."""
    top, bottom = {}, {}
    for n in fig.__dict__.get("_ink_notes", []):
        if n["t"] is not None:
            _wrap_note(n["t"], width, fig, rend)
            bb = _to_in(n["t"].get_window_extent(rend), fig)
            n["h"] = bb[3] - bb[1]
        d = top if n["side"] == "above" else bottom
        d[n["row"]] = d.get(n["row"], 0.0) + n["h"] + NOTE_GAP
    return top, bottom


def _place_notes(fig, rowrects):
    fw, fh = fig.get_size_inches()
    cur = {}
    for n in fig.__dict__.get("_ink_notes", []):
        r = rowrects.get(n["row"])
        if r is None:
            continue
        key = (n["row"], n["side"])
        if n["side"] == "above":
            y = cur.get(key, r[3])
        else:
            y = cur.get(key, r[1] + _note_band(fig, n["row"], "below")
                        - NOTE_GAP)
        if n["t"] is not None:
            n["t"].set_position((INK_MARGIN / fw, y / fh))
        else:
            n["rect"] = [INK_MARGIN, y - n["h"], fw - INK_MARGIN, y]
        cur[key] = y - n["h"] - NOTE_GAP


def _note_band(fig, row, side):
    return sum(n["h"] + NOTE_GAP
               for n in fig.__dict__.get("_ink_notes", [])
               if n["row"] == row and n["side"] == side)


# --------------------------------------------------------------------------
# figure-level keys
#
# A key that names an encoding the whole figure shares is laid out by
# measurement, not by hand-chosen figure fractions. Hand-set offsets are what
# forced these keys down to 5.6 pt: at the type scale's 8 pt floor the entries
# no longer fitted the offsets they had been given, so they were shrunk. Packed
# by measured width they fit, and wrap to a second line when they do not.

KEY_SWATCH = 0.22        # inches of rule or swatch before a label
KEY_TEXT_PAD = 0.055     # swatch to its label
KEY_ITEM_GAP = 0.26      # one entry to the next
KEY_LEAD = 0.055         # extra leading when a key wraps to a second line


def _key_pack(fig, items, width, swatch=None):
    """Greedy left-to-right packing of key entries; returns rows and widths."""
    sw = KEY_SWATCH if swatch is None else swatch
    rend = fig.canvas.get_renderer()
    widths, heights = [], []
    for _draw, label, _color in items:
        t = fig.text(0, 0, label, fontsize=FS_ANNOT, va="baseline")
        t.set_in_layout(False)
        widths.append(sw + KEY_TEXT_PAD + _text_size(t, fig, rend)[0])
        bb = _to_in(t.get_window_extent(rend), fig)
        heights.append(bb[3] - bb[1])
        t.remove()
    # The row height is the tallest entry actually in the key, not the height
    # of a fixed probe string. A label carrying mathtext -- "$n$ = 5,179" --
    # sets a box taller than "Hg", and measuring the probe instead of the
    # labels is what let a key overrun its reserved band and cross the top ink
    # margin by 0.4 mm.
    rows, cur, x = [], [], 0.0
    for it, w, h in zip(items, widths, heights):
        if cur and x + w > width:
            rows.append(cur)
            cur, x = [], 0.0
        cur.append((it, x, w, h))
        x += w + KEY_ITEM_GAP
    if cur:
        rows.append(cur)
    # One height per packed row, not one for the whole key: a key whose tall
    # entry lands on the second row would otherwise reserve that height above
    # the first row too, and the reserved band would stand off the ink margin
    # by half the difference.
    ehs = [max([h for _it, _x, _w, h in r] + [0.090]) for r in rows]
    return rows, ehs


def key_height(fig, items, width: float | None = None,
               swatch: float | None = None) -> float:
    """Height the key will need once packed, in inches."""
    if width is None:
        width = fig.get_size_inches()[0] - 2 * INK_MARGIN
    rows, ehs = _key_pack(fig, items, width, swatch)
    return sum(ehs) + (len(ehs) - 1) * KEY_LEAD


def key_row(fig, rect, items, swatch: float | None = None) -> None:
    """Draw the key inside `rect`, an (x0, y0, x1, y1) box in inches.

    Each item is (draw, label, colour); `draw(fig, x0, y, x1)` puts the
    entry's own mark on the canvas, in inches, so that a line, a line with an
    open marker and a filled swatch are all possible without this function
    knowing which encodings the figure uses.

    `swatch` overrides the run of canvas each entry's mark is given. A rule or
    a filled patch needs the default 0.22 in to read as what it is; a single
    marker does not, and a key of five markers set on the default run spends
    28 mm of a 181 mm strip on white space and wraps to a second line for it.
    """
    fw, fh = fig.get_size_inches()
    sw = KEY_SWATCH if swatch is None else swatch
    rows, ehs = _key_pack(fig, items, rect[2] - rect[0], swatch)
    y = rect[3] - ehs[0] / 2
    for i, row in enumerate(rows):
        for (draw, label, color), x, _w, _h in row:
            x0 = rect[0] + x
            draw(fig, x0, y, x0 + sw)
            t = fig.text((x0 + sw + KEY_TEXT_PAD) / fw, y / fh, label,
                         fontsize=FS_ANNOT, color=color, va="center",
                         ha="left")
            t.set_in_layout(False)
        if i + 1 < len(rows):
            y -= (ehs[i] + ehs[i + 1]) / 2 + KEY_LEAD


def key_line(color, lw=0.9, ls="-", marker=None, mfc=None, ms=3.0):
    """A `draw` for `key_row`: a rule, optionally with a marker on it."""
    def draw(fig, x0, y, x1):
        fw, fh = fig.get_size_inches()
        fig.lines.append(plt.Line2D([x0 / fw, x1 / fw], [y / fh, y / fh],
                                    color=color, lw=lw, ls=ls,
                                    transform=fig.transFigure))
        if marker:
            fig.lines.append(plt.Line2D(
                [(x0 + x1) / 2 / fw], [y / fh], marker=marker, ms=ms,
                mfc=color if mfc is None else mfc, mec=color, mew=0.7,
                ls="none", transform=fig.transFigure))
    return draw


def key_patch(color, h=0.090, w=0.095):
    """A `draw` for `key_row`: a filled swatch."""
    def draw(fig, x0, y, _x1):
        fw, fh = fig.get_size_inches()
        fig.patches.append(plt.Rectangle(
            (x0 / fw, (y - h / 2) / fh), w / fw, h / fh,
            transform=fig.transFigure, facecolor=color, edgecolor="none",
            zorder=6))
    return draw


def canvas_band(fig, margin: float | None = None):
    """The rectangle the ink is allowed to occupy, in inches."""
    m = INK_MARGIN if margin is None else margin
    fw, fh = fig.get_size_inches()
    return m, m, fw - m, fh - m


def relayout(fig, *, margin: float | None = None, reserve_top: float = 0.0,
             reserve_bottom: float = 0.0, fit_height: bool = True,
             iters: int = 14, min_height: float | None = None) -> dict:
    """Place every panel so the *ink* gaps and the *ink* margins are even.

    `reserve_top` / `reserve_bottom` hold back a band, in inches, for a
    figure-level key or note that the panel grid must not run into; the script
    draws into that band itself, off `canvas_band`.

    With `fit_height`, the canvas grows or shrinks to the height the solved
    layout wants, so that no row is squashed to make a fixed height come out.
    The width is never touched: it is the journal's 183 mm.
    """
    m = INK_MARGIN if margin is None else margin
    heads = fig.__dict__.get("_ink_heads", {})
    fig.__dict__["_ink_done"] = True
    out, rowrects, pending = [], {}, None
    best = (float("inf"), None, None, None)
    refits, dh0, lastR = 0, None, None
    band_t, band_b = {}, {}
    for it in range(iters):
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        tree = _panel_tree(fig, rend)
        if not tree["cells"]:
            return {}
        _measure(tree, fig, rend, heads)
        fw, fh = fig.get_size_inches()

        # How well did the last move land? Tick locators re-choose their ticks
        # when a panel changes width, which moves the ink edge the solve was
        # aiming at, so the loop can circle rather than settle. Keep the best
        # iterate seen and restore it at the end instead of the last one, and
        # judge it on the gaps themselves -- see `_gap_error`.
        if pending is not None:
            # gaps and margins together. The rows are laid from the top of the
            # ink rect, so any height the fit over-estimates ends up as slack
            # against the bottom margin and shows up nowhere in the gaps --
            # Fig. 4 carried 0.59 mm there while every one of its gaps was
            # exactly on target.
            res = max(_gap_error(tree, band_t, band_b),
                      _margin_error(tree, lastR) if lastR else 0.0)
            if res < best[0]:
                best = (res, _snapshot(fig), out, rowrects)
        band_t, band_b = _note_bands(fig, rend, fw - 2 * m)

        if fit_height and refits < 24:
            # The height the solve needs follows from the drawn boxes, which
            # keep their authored size, plus every panel's overhang.
            #
            # This used to run on iteration 0 only, against the layout as
            # authored -- and a panel's overhang is not what it will be once
            # the panel has been placed. A rotated two-line y-label on a panel
            # that the solve then makes shorter hangs further below its axes
            # than it did before; the height chosen from the first measurement
            # is then too small for the layout the solve produces, and the
            # shortfall comes out of the gaps, which is where Fig. 5's a|b seam
            # lost 1.4 mm. Re-fitting against the current layout closes it.
            if dh0 is None:
                dh0 = {}
                stack = [tree]
                while stack:
                    nd = stack.pop()
                    if nd["axes"] and not nd["cells"]:
                        dh0[id(nd["axes"][0])] = nd["D"][3] - nd["D"][1]
                    stack.extend(nd["cells"].values())
            need = _needed_height(tree, m, reserve_top, reserve_bottom,
                                  band_t, band_b, dh0)
            if min_height is not None:
                need = max(need, min_height)
            if abs(need - fh) > 0.002:
                _rescale_fig_artists(fig, need)
                fig.set_size_inches(fw, need)
                refits += 1
                continue
        R = [m, m + reserve_bottom,
             fig.get_size_inches()[0] - m,
             fig.get_size_inches()[1] - m - reserve_top]
        out, rowrects = [], {}
        _solve(tree, R, out, extra_t=band_t, extra_b=band_b,
               rowrects=rowrects)
        pending = {id(n["axes"][0]): R2 for n, _d, R2 in out}
        # The rect the panel grid was actually asked to fill: the ink rect less
        # any figure-level band reserved at its OUTER edges. A band bound to an
        # interior row sits in a seam and takes nothing off the outside, so
        # only the strip above the first row and the strip below the last one
        # come off here. Summing all of them instead charged an interior key
        # against the top margin, and the margin error then reported 6.05 mm
        # for a grid whose ink filled its rect exactly.
        _rws = sorted({r for r, _ in tree["cells"]})
        lastR = [R[0], R[1] + (band_b or {}).get(_rws[-1], 0.0),
                 R[2], R[3] - (band_t or {}).get(_rws[0], 0.0)]
        _apply(out, fig)
    if best[1] is not None:
        _restore(fig, best[1])
        out, rowrects = best[2], best[3]
    fig.canvas.draw()
    _place_heads(out, fig)
    _place_notes(fig, rowrects)
    # The worst gap error of the iterate that was kept. It belongs in the
    # report beside the gaps themselves: it states how far the *worst* seam is
    # from its target, which the per-seam listing below would otherwise make
    # the reader search for.
    fig.__dict__["_ink_residual"] = best[0] / MM
    return {"margin": m, "residual_mm": best[0] / MM}


def _residual(node, pending):
    """Largest distance, in inches, between a panel's ink and where it was
    asked to put it.

    Retained for diagnosis only. It is *not* a convergence measure and must not
    be used to choose between iterates: `_solve` insets every panel by its
    column's and its row's overhang rather than by its own, deliberately, so
    that all the axes boxes in a column start at one x. A panel carrying no
    y-label in a column whose widest label is 10 mm therefore sits 10 mm inside
    the rect it was given and this function reports 10 mm -- for a layout that
    is exactly right. Used as the selection metric it made every figure in the
    set look unconverged at 7.6 to 12.1 mm, and it chose iterates on the size
    of that inset rather than on the quality of the fit.
    """
    worst = 0.0
    stack = [node]
    while stack:
        nd = stack.pop()
        if nd["axes"] and not nd["cells"]:
            R = pending.get(id(nd["axes"][0]))
            if R is not None:
                worst = max(worst, max(abs(a - b)
                                       for a, b in zip(nd["E"], R)))
        stack.extend(nd["cells"].values())
    return worst


def _margin_error(node, R):
    """How far the panel grid's outer ink is from the rect it was given.

    The gaps can all be exact while the layout is still wrong: rows are laid
    from the top of the rect, so a height the fit over-estimates leaves slack
    against the bottom margin and appears in no gap at all.
    """
    return max(abs(a - b) for a, b in zip(node["E"], R))


def _gap_error(node, band_t=None, band_b=None):
    """Largest deviation, in inches, of a realised ink gap from its target.

    This is what the solve is actually for, and so it is what an iterate is
    judged on: every gap between adjacent panels, at every level of the grid,
    against the target that level's gap is meant to hold.

    A figure-level key or note reserved beside a top-level row is part of that
    target. `_solve` holds the strip back as extra padding on the row, so the
    ink gap either side of it is the plain gap plus the strip, and measuring it
    against the plain gap alone reports a seam that is exactly right as a
    6 mm error -- which is what a key set between two rows, rather than above
    the first, used to do. The strips are added here to the target they belong
    to, at the top level only, which is the only level `band` can address.
    """
    bt, bb = band_t or {}, band_b or {}
    worst = 0.0
    stack = [(node, True)]
    while stack:
        nd, top = stack.pop()
        cells = nd["cells"]
        if not cells:
            continue
        rows = sorted({r for r, _ in cells})
        cols = sorted({c for _, c in cells})
        for r in rows:
            rc = [cells[(r, c)] for c in cols if (r, c) in cells]
            for a, b in zip(rc, rc[1:]):
                worst = max(worst, abs((b["E"][0] - a["E"][2]) - INK_GAP_W))
        for c in cols:
            cc = [(r, cells[(r, c)]) for r in rows if (r, c) in cells]
            for (r0, a), (r1, b) in zip(cc, cc[1:]):
                tgt = INK_GAP_H_HEAD if b["head_top"] else INK_GAP_H
                if top:
                    tgt += bb.get(r0, 0.0) + bt.get(r1, 0.0)
                worst = max(worst, abs((a["E"][1] - b["E"][3]) - tgt))
        stack.extend((k, False) for k in cells.values())
    return worst


def _snapshot(fig):
    return (fig.get_size_inches().copy(),
            {id(ax): ax.get_position().frozen() for ax in fig.axes})


def _restore(fig, snap):
    size, pos = snap
    fig.set_size_inches(*size)
    for ax in fig.axes:
        if id(ax) in pos and ax.get_axes_locator() is None:
            ax.set_position(pos[id(ax)])


def _needed_height(node, m, reserve_top, reserve_bottom,
                   band_t=None, band_b=None, dh0=None):
    """Height at which the root rows keep their drawn size exactly.

    `dh0` maps an axes to the drawn height it had as authored. It has to be
    supplied on any call after the first, because by then `_apply` has resized
    the drawn boxes to fit the height the previous call chose: measuring them
    again and asking for the height they now need is a contraction, and
    iterating it walks the canvas down to a fixed point far below the authored
    layout -- Fig. 1 went from 104.4 mm to 75.3 mm that way, taking the map
    with it. With `dh0` the drawn sizes stay as authored and only the
    overhangs, which are what actually change once a panel is placed, are
    re-measured.
    """
    bt, bb = band_t or {}, band_b or {}

    def h_of(nd, top=False):
        if nd["axes"] and not nd["cells"]:
            if dh0 is not None:
                d0 = dh0.get(id(nd["axes"][0]))
                if d0 is not None:
                    return (d0 + (nd["E"][3] - nd["D"][3])
                            + (nd["D"][1] - nd["E"][1]))
            return nd["E"][3] - nd["E"][1]
        cells = nd["cells"]
        rows = sorted({r for r, _ in cells})
        cols = sorted({c for _, c in cells})
        tot = 0.0
        for i, r in enumerate(rows):
            rc = [cells[(r, c)] for c in cols if (r, c) in cells]
            tot += max(h_of(k) for k in rc)
            if top:
                tot += bt.get(r, 0.0) + bb.get(r, 0.0)
            if i < len(rows) - 1:
                nxt = [cells[(rows[i + 1], c)] for c in cols
                       if (rows[i + 1], c) in cells]
                tot += (INK_GAP_H_HEAD if any(k["head_top"] for k in nxt)
                        else INK_GAP_H)
        return tot
    return h_of(node, True) + 2 * m + reserve_top + reserve_bottom


def _rescale_fig_artists(fig, new_h):
    """Keep figure-level text and patches the same distance from the canvas
    edge they were anchored to when the canvas height changes."""
    fw, old_h = fig.get_size_inches()
    heads = fig.__dict__.get("_ink_heads", {})
    owned = _head_artists(heads)
    for t in list(fig.texts):
        if id(t) in owned:
            continue
        x, y = t.get_position()
        top_in = old_h - y * old_h
        t.set_position((x, (new_h - top_in) / new_h))
    for p in list(fig.patches):
        try:
            xy = p.get_xy()
            hgt = p.get_height()
        except Exception:
            continue
        top_in = old_h - (xy[1] + hgt) * old_h
        p.set_y((new_h - top_in) / new_h - hgt * old_h / new_h)
        p.set_height(hgt * old_h / new_h)


def finalize(fig, **kw) -> None:
    if not fig.__dict__.get("_ink_done"):
        relayout(fig, **kw)


def text_quad(t, rend):
    """The rectangle a Text actually covers, rotated with it.

    `get_window_extent` returns the axis-aligned box *around* a rotated text,
    which for a label set at 45 degrees is nearly twice the area the glyphs
    occupy and overlaps its neighbour on the same baseline whether or not the
    letters do. Testing those boxes reports collisions between runs that do
    not touch.

    The rotated rectangle is recovered from the same box: matplotlib's is the
    tight bound of the rotated glyphs, so the two share a centre, and the
    unrotated width and height come from the renderer's own metrics. For
    unrotated text this returns the box unchanged.
    """
    from shapely.geometry import Polygon, box
    import numpy as _np
    # An Annotation's own `get_window_extent` returns the union of its type and
    # its leader, so a label with a 30 mm leader reports a box 30 mm long and
    # collides with everything the leader passes. The leader is a rule, not
    # type, and the check here is about type, so the base Text extent is taken.
    bb = mpl.text.Text.get_window_extent(t, rend)
    rot = t.get_rotation()
    if not rot or "\n" in t.get_text():
        return box(bb.x0, bb.y0, bb.x1, bb.y1)
    w, h, _d = rend.get_text_width_height_descent(
        t.get_text(), t.get_fontproperties(), False)
    cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
    r = _np.deg2rad(rot)
    c, s = _np.cos(r), _np.sin(r)
    return Polygon([(cx + px * c - py * s, cy + px * s + py * c)
                    for px, py in ((-w / 2, -h / 2), (w / 2, -h / 2),
                                   (w / 2, h / 2), (-w / 2, h / 2))])


def text_audit(fig, panels):
    """Non-tick text per panel, and every overlapping pair of text boxes.

    Counted rather than asserted, because the specification's budget is a count
    and a figure's own claim about it has to be checkable. A panel's non-tick
    text is its two axis titles, its title, every annotation drawn into it and
    every key entry, taken over the panel and over anything nested inside it,
    plus the panel letter and its short title, which live on the figure and not
    on the axes. Tick labels are excluded everywhere, including a colourbar's
    and including one drawn by hand through `run_ticklabels`.

    The same boxes then give the overlap check: every pair of text boxes on the
    figure, tested for a non-zero intersection on the rotated rectangle rather
    than on the axis-aligned bound. One square pixel at 150 dpi is 0.17 mm
    square, which is well below anything a reader could see, so the threshold
    is where measurement noise ends and not a tolerance for collision.
    """
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    heads = fig.__dict__.get("_ink_heads", {})
    rows, boxes = [], []
    for name, ax in panels:
        texts = []
        for a in [ax] + _descend(ax):
            for t in ([a.xaxis.label, a.yaxis.label, a.title]
                      + list(a.texts)
                      + (list(a.get_legend().texts) if a.get_legend() else [])):
                if t.get_visible() and t.get_text().strip():
                    texts.append(t)
        head = heads.get(ax)
        if head:
            if head.get("letter") is not None:
                texts.append(head["letter"])
            texts.extend(head.get("notes") or [])
        rows.append((name, sum(1 for t in texts
                               if not getattr(t, "_fig1_tick", False))))
        for t in texts:
            boxes.append((name, t.get_text().split("\n")[0][:26],
                          text_quad(t, rend)))
    hits = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            ov = boxes[i][2].intersection(boxes[j][2]).area
            if ov > 1.0:
                hits.append(f"{boxes[i][0]}:{boxes[i][1]!r} x "
                            f"{boxes[j][0]}:{boxes[j][1]!r}  {ov:.0f} px2")
    return rows, hits


def _all_text(fig, panels):
    """Every Text on the figure, panel by panel, as (panel, text, is_tick)."""
    out = []
    for name, ax in panels:
        for a in [ax] + _descend(ax):
            ts = [(a.xaxis.label, False), (a.yaxis.label, False),
                  (a.title, False)]
            ts += [(t, getattr(t, "_fig1_tick", False)) for t in a.texts]
            ts += [(t, True) for t in a.get_xticklabels()]
            ts += [(t, True) for t in a.get_yticklabels()]
            ts += [(a.xaxis.get_offset_text(), True),
                   (a.yaxis.get_offset_text(), True)]
            if a.get_legend() is not None:
                ts += [(t, False) for t in a.get_legend().texts]
            for t, tick in ts:
                if t.get_visible() and t.get_text().strip():
                    out.append((name, t, tick))
    return out


def type_over_ink(fig, panels, pad_pt: float = 1.0, ignore=()):
    """Data pixels lying under each in-panel label, measured off the raster.

    The rule the set is held to is that type never sits on the marks it
    describes, and the only honest way to test it is to look. The figure is
    drawn once to fix every label's box, then drawn again with *all* type
    hidden -- ticks, axis titles, keys and annotations alike -- and the second
    raster is read inside each box. What is counted is therefore ink that is
    not type: marks, fills, rules, spines.

    Tick labels are hidden for the raster but not reported: a tick label always
    has its own tick mark and its own spine a point or two away, so it would
    report ink for reasons that have nothing to do with the rule. What is
    reported is the non-tick text, which is what the rule is about.

    Returns one row per label with a non-empty box, sorted worst first, as
    (panel, text, non-white pixels, box area in pixels).
    """
    import numpy as _np
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    items = _all_text(fig, panels)
    heads = fig.__dict__.get("_ink_heads", {})
    for name, ax in panels:
        h = heads.get(ax)
        if h:
            if h.get("letter") is not None:
                items.append((name, h["letter"], False))
            items.extend((name, t, False) for t in (h.get("notes") or []))
    pad = pad_pt * fig.dpi / 72.0
    boxes = []
    for name, t, tick in items:
        if tick or t.get_text().strip() in ignore:
            continue
        bb = mpl.text.Text.get_window_extent(t, rend)
        boxes.append((name, t.get_text().split("\n")[0][:30],
                      int(_np.floor(bb.x0 - pad)), int(_np.ceil(bb.x1 + pad)),
                      int(_np.floor(bb.y0 - pad)), int(_np.ceil(bb.y1 + pad))))
    vis = [(t, t.get_visible()) for _n, t, _k in items]
    for t, _v in vis:
        t.set_visible(False)
    fig.canvas.draw()
    # `buffer_rgba` is a view on the live Agg buffer, so this has to be a copy:
    # the restoring draw below writes the type straight back into it otherwise,
    # and every label then reports its own glyphs as ink under itself.
    buf = _np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    for t, v in vis:
        t.set_visible(v)
    fig.canvas.draw()
    H, W = buf.shape[:2]
    # a pixel counts as ink if any channel is more than two levels off white,
    # which is below what antialiasing on a white ground produces
    ink = (buf < 253).any(axis=2)
    rows = []
    for name, lab, x0, x1, y0, y1 in boxes:
        # matplotlib's y is up from the bottom, the buffer's is down from the top
        xa, xb = max(0, x0), min(W, x1)
        ya, yb = max(0, H - y1), min(H, H - y0)
        if xb <= xa or yb <= ya:
            continue
        n = int(ink[ya:yb, xa:xb].sum())
        rows.append((name, lab, n, (xb - xa) * (yb - ya)))
    rows.sort(key=lambda r: -r[2])
    return rows


def plaque(ax, texts, pad_pt: float = 1.6, zorder: float = 8.5):
    """Clear a reference wash out from under a label, in the label's own axes.

    `type_over_ink` counts any non-white pixel and cannot be told that a
    shaded band marking a period under discussion is a reference and not a
    mark. The rule it enforces -- type never over the marks it describes -- is
    one the set has to be able to PROVE rather than argue, and the wash is a
    design element the standard asks for by name, so the wash is taken back
    out of each label's own rectangle instead of being deleted: what lies
    under the type is paper, measurably, and the label reads as a plaque on
    the wash rather than as type on a tint.

    Call after the layout has settled; the rectangles are in data coordinates
    and do not move with it.
    """
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for t in texts:
        bb = mpl.text.Text.get_window_extent(t, rend)
        pad = pad_pt * fig.dpi / 72.0
        (x0, y0), (x1, y1) = inv.transform([(bb.x0 - pad, bb.y0 - pad),
                                            (bb.x1 + pad, bb.y1 + pad)])
        ax.add_patch(mpl.patches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0, facecolor="white", edgecolor="none",
            zorder=zorder))


def contrast_ratio(fg: str, bg: str) -> float:
    """WCAG contrast of one colour on another, for a direct label on a band."""
    from matplotlib.colors import to_rgb

    def lum(c):
        r, g, b = to_rgb(c)
        f = [(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
             for v in (r, g, b)]
        return 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]
    a, b = lum(fg), lum(bg)
    lo, hi = min(a, b), max(a, b)
    return (hi + 0.05) / (lo + 0.05)


def svg_font_report(path) -> tuple[float, dict]:
    """Smallest type size in a rendered SVG, read off the file.

    The size guard elsewhere walks Text artists and reads the size each was
    asked for. That is not the same thing: a mathtext sub-element is not a
    Text, it is a glyph placed inside one, and it carries its own font-size in
    the output. This reads every font-size actually written into the SVG --
    on `<g>`, `<text>` and `<tspan>` alike -- and returns the smallest, with
    the full tally.
    """
    import re
    from collections import Counter
    txt = Path(path).read_text(encoding="utf-8", errors="ignore")
    sizes = Counter()
    for m in re.finditer(r"font-size\s*:\s*([0-9.]+)\s*(px|pt)?", txt):
        v = float(m.group(1))
        sizes[round(v, 2)] += 1
    for m in re.finditer(r'font-size\s*=\s*"([0-9.]+)', txt):
        sizes[round(float(m.group(1)), 2)] += 1
    return (min(sizes) if sizes else float("nan")), dict(sorted(sizes.items()))


def ink_report(fig) -> str:
    """Ink margins and ink gaps of the rendered figure, in millimetres.

    This is the check on the spacing, and it is measured off the rendered
    artists rather than off the numbers that were asked for.
    """
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    heads = fig.__dict__.get("_ink_heads", {})
    tree = _panel_tree(fig, rend)
    _measure(tree, fig, rend, heads)
    fw, fh = fig.get_size_inches()
    boxes = [tree["E"]]
    owned = _head_artists(heads)
    for t in fig.texts:
        bb = _to_in(t.get_window_extent(rend), fig)
        boxes.append(bb)
    for p in fig.patches:
        bb = _to_in(p.get_window_extent(rend), fig)
        if bb[2] - bb[0] < fw * 0.999 or bb[3] - bb[1] < fh * 0.999:
            boxes.append(bb)
    F = _union(boxes)
    res = fig.__dict__.get("_ink_residual")
    band_t, band_b = _note_bands(fig, rend, fw - 2 * INK_MARGIN)
    lines = [f"  ink margins mm  L {F[0] / MM:5.2f}  R {(fw - F[2]) / MM:5.2f}"
             f"  B {F[1] / MM:5.2f}  T {(fh - F[3]) / MM:5.2f}"
             + ("" if res is None
                else f"   worst gap/margin error {res:5.3f} mm")]
    for line in _gap_lines(tree, "", band_t, band_b, True):
        lines.append("  " + line)
    return "\n".join(lines)


def _gap_lines(node, prefix, band_t=None, band_b=None, top=False):
    bt, bb = band_t or {}, band_b or {}
    out = []
    if node["axes"] and not node["cells"]:
        return out
    cells = node["cells"]
    rows = sorted({r for r, _ in cells})
    cols = sorted({c for _, c in cells})
    for r in rows:
        rc = [(c, cells[(r, c)]) for c in cols if (r, c) in cells]
        for (c0, a), (c1, b) in zip(rc, rc[1:]):
            out.append(f"{prefix}h-gap r{r} c{c0}|c{c1}  "
                       f"{(b['E'][0] - a['E'][2]) / MM:5.2f} mm")
    for c in cols:
        cc = [(r, cells[(r, c)]) for r in rows if (r, c) in cells]
        for (r0, a), (r1, b) in zip(cc, cc[1:]):
            kind = "letter" if b["head_top"] else "plain "
            # a seam with a reserved key strip in it is reported as the strip
            # plus the seam, so that the number can be read against the target
            res_b = (bb.get(r0, 0.0) + bt.get(r1, 0.0)) if top else 0.0
            extra = f"  [+ {res_b / MM:.2f} mm key]" if res_b else ""
            out.append(f"{prefix}v-gap c{c} r{r0}|r{r1}  "
                       f"{(a['E'][1] - b['E'][3] - res_b) / MM:5.2f} mm"
                       f"  [{kind}]{extra}")
    for (r, c), k in sorted(cells.items()):
        out.extend(_gap_lines(k, f"{prefix}  r{r}c{c} "))
    return out


def save(fig, stem: str, formats=("pdf", "svg", "png")) -> list[str]:
    """Vector first. PNG is a convenience preview, never the only output.

    The canvas is saved at its declared size: no tight bounding box, so every
    file is exactly 183 mm wide. Text stays editable in the .pdf (Type 42) and
    the .svg (fonttype 'none'); the .png carries 400 dpi.

    The ink layout is solved here if the figure has not already done it, so
    that no figure can be written with the axes-box spacing it was built with.
    """
    finalize(fig)
    out = []
    for fmt in formats:
        p = OUT_DIR / f"{stem}.{fmt}"
        # A rasterized layer -- a channel network of 170,000 reaches, a scatter
        # of 1.8e5 events -- is embedded in the vector file at the save dpi. At
        # 400 dpi that put the previous Fig_3.svg and Fig_5.svg at 11.5 MB
        # each, which risks a submission portal's per-file limit. The PDF is
        # the file of record and keeps 400 dpi; the SVG is the editable
        # exchange copy and carries its rasters at DPI_SVG_RASTER.
        dpi = DPI_SVG_RASTER if fmt == "svg" else DPI_RASTER
        fig.savefig(p, format=fmt, dpi=dpi, bbox_inches=None, pad_inches=0.0)
        out.append(f"{p}  {p.stat().st_size / 1e6:.2f} MB")
    plt.close(fig)
    return out


def report_size(fig) -> str:
    """One-line size check for the QA notes."""
    w, h = fig.get_size_inches()
    return f"{w * 25.4:.1f} x {h * 25.4:.1f} mm at {DPI_RASTER} dpi"


def despine_all(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax
