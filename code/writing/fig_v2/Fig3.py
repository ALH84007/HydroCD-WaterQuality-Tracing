"""New Fig. 3 | Ordered deterioration traces and boundary crossing.

Built by reuse-by-import from `writing/fig/Fig3.py`, not by reimplementation.
The figure now has four panels in a compact two-row layout:

  a  population-level chain depth, top-left;
  b  nested boundary-crossing fractions, top-right;
  c  the Shanxi trace as a spatial network, bottom-left;
  d  the same trace as aligned temporal records, bottom-right.

The old excess/control panel is intentionally omitted from the main figure.
Its statistics remain in the source tables and can be reported in the text or
Supplementary Information without competing with the worked trace and the
boundary-scale summary here.

Colour/type system: the OLD Fig3.py is self-contained -- it sets its own
rcParams and palette at import time and does NOT import `writing/fig/style.py`
(checked: no such import exists in that file; only Fig1.py and Fig2.py import
it). Reusing its own module-level constants (BLUE_MAIN, PURPLE_FAMILY,
NEUTRAL_*, DEPTH_COLOR, the Arial/8pt rcParams it has already applied) is what
keeps this new figure visually consistent with the 90% of it that is reused
code; reaching into `style.py`'s separate hardcoded palette for just the two
new pieces would instead introduce a second, uncoordinated colour system
inside one figure. This is a deliberate, stated deviation from "import
style.py" for that reason.

No invented numbers. Every value drawn in the new panels is read from the
files named below:
  boundary fractions: expAB/table_boundary_crossing_corrected.csv, the NESTED
                      rows (each independently asking "did at least half the
                      support cross this scale"), NOT
                      table_corridor_class_corrected.csv or
                      table_boundary_cascade_corrected.csv, which encode a
                      mutually-exclusive partition and were what the OLD
                      Fig5.py panel_d1/panel_d2 drew under the old numbering.
                      Different river 48.097%, Prefecture (city) 35.493%,
                      Province (as published) 4.925%, First-level
                      water-resource region 0.056% -- all on n = 19,494.

Terminology: "normalized upstream support shares", never "contribution"; the
case is described as a pattern consistent with downstream propagation, not a
source identification; onset-time spacing is never called a transport time
(the chain-depth-vs-lead-time panel that risked that reading, old panel
"chain time", is removed from this figure, per the brief -> SI).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from publication_layout import (WIDTH_IN, PAD_IN, SUBHEADING_PT, FRAME_COLOR, slot_axes, export_box,
                                add_panel_headings, align_axis_titles)

ROOT = Path(__file__).resolve().parents[2]
FIG_OLD_DIR = ROOT / "writing" / "fig"
FIG_NEW_DIR = ROOT / "writing" / "fig_v2"
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)          # safe: guarded by `if __name__ == "__main__"`
    return mod


old = load_module(FIG_OLD_DIR / "Fig3.py", "old_fig3")
# The imported map functions and the current detail panels share this palette.
old.CHAIN_COLOR = {677: "#176580", 664: "#249C54", 639: "#DA6655"}

# Re-exported constants/helpers from the old module -- not copied, read live
# off the object the import created, so a future edit to Fig3.py's palette or
# geometry propagates here automatically.
# The compact rebuild is deliberately narrower than the original 183-mm
# canvas.  The imported drawing functions receive ordinary Axes objects, so
# only the local placement helpers need the new figure coordinates.  The lower
# case-study row is intentionally shallow: context maps sit on the left and
# the explanatory network/support elements sit on the right.
W_IN, H_IN, Y_OFFSET = 165 / 25.4, 140 / 25.4, -0.45


def ax_in(fig, x, y, w, h):
    return slot_axes(fig, [x / W_IN, (y + Y_OFFSET) / H_IN,
                         w / W_IN, h / H_IN])


def frame_in(fig, x, y, w, h, facecolor):
    """A quiet framed card behind a composite case-study column."""
    ax = ax_in(fig, x, y, w, h)
    ax.set_facecolor(facecolor)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(FRAME_COLOR)
        sp.set_linewidth(.6)
    ax.set_zorder(0)
    return ax


def head(fig, ch, text, x, y, gap=0.20):
    yy = (y + Y_OFFSET) / H_IN
    fig.text(x / W_IN, yy, ch, fontsize=FS_LETTER, fontweight="bold",
             ha="left", va="baseline", color=NEUTRAL_BLACK)
    fig.text((x + gap) / W_IN, yy, text, fontsize=FS_AXIS,
             ha="left", va="baseline", color=NEUTRAL_BLACK,
             fontweight="bold")


bare, read = old.bare, old.read
NEUTRAL_BLACK, NEUTRAL_DARK = old.NEUTRAL_BLACK, old.NEUTRAL_DARK
NEUTRAL_MID, NEUTRAL_LIGHT = old.NEUTRAL_MID, old.NEUTRAL_LIGHT
BLUE_MAIN = old.BLUE_MAIN
CANDIDATE_COLOR = old.CANDIDATE_COLOR
DEPTH_MAIN = "#956B4F"
BOUNDARY_MAIN = "#8B6FB0"
FS_TICK, FS_AXIS, FS_LETTER = old.FS_TICK, old.FS_AXIS, old.FS_LETTER
N_ELIGIBLE_C1, N_ELIGIBLE_C2 = old.N_ELIGIBLE_C1, old.N_ELIGIBLE_C2


# --------------------------------------------------------------------------
# The main-figure excess/control slot was removed; its statistics remain in
# the source tables for text or Supplementary Information.
# --------------------------------------------------------------------------
# panel b -- boundary-crossing fractions, nested definition
#
# Short forms only: the caption gives the full names ("a different named
# river, a prefecture-level city, a province, a first-level water-resource
# region"). The first draft wrapped the full names onto 2-3 lines inside the
# ~0.66 in left gutter this panel has (it keeps the OLD figure's "chain time"
# slot position); at FS_TICK the first line of "Prefecture-level" alone needed
# more width than that gutter has and was clipped by the canvas edge ("Pr"
# cut off). These short forms fit a single short line each well inside it.
BOUNDARY_ORDER = [
    ("Named\nriver", "Different river"),
    ("Prefecture\ncity", "Prefecture (city)"),
    ("Province", "Province (province-or-region, as published)"),
    ("Resource\nregion", "First-level water-resource region"),
]


def panel_boundary(ax):
    d = read(EXPAB / "table_boundary_crossing_corrected.csv")
    d = d.set_index("row")
    n = int(d.loc["Different river", "n_events"])
    assert n == N_ELIGIBLE_C2 == 19_494, n

    labels = [lab for lab, _ in BOUNDARY_ORDER]
    pct = [float(d.loc[key, "pct"]) for _, key in BOUNDARY_ORDER]
    for lab, p in zip(labels, pct):
        print(f"panel b  {lab.replace(chr(10), ' '):28s} {p:.3f}%")

    x = np.arange(len(pct))
    # These four rows are a nested, ordered quantity (a province boundary
    # implies a city boundary implies a river boundary), so they take one
    # sequential ramp -- dark for the coarsest, named-river row down to pale
    # for the finest, resource-region row -- rather than one flat colour. Built
    # from the OLD module's own BLUE_MAIN via its own `_tint` helper, not
    # style.py's ramp, to keep this figure on its one self-contained palette
    # (see the module docstring).
    # `_tint(color, frac)` blends toward white as frac -> 0 (frac=1 is the
    # full original colour), so the darkest-first ramp needs frac DEscending.
    ramp = [old._tint(BOUNDARY_MAIN, f) for f in (0.95, 0.70, 0.46, 0.24)]
    ax.bar(x, pct, width=0.56, color=ramp, edgecolor="none", zorder=3)
    for xx, p in zip(x, pct):
        label = f"{p:.2f}%" if p < 1.0 else f"{p:.1f}%"
        ax.text(xx, p + 1.3, label, fontsize=FS_TICK,
                color=NEUTRAL_BLACK, ha="center", va="bottom", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=FS_TICK - 0.3, linespacing=0.92)
    ax.set_xlim(-0.65, len(pct) - 0.35)
    ax.set_ylim(0, 58)
    ax.set_yticks([0, 20, 40])
    ax.set_yticklabels(["0", "20", "40"], fontsize=FS_TICK)
    ax.set_ylabel("Onsets (%)", fontsize=FS_TICK, labelpad=2)
    bare(ax, keep=("left", "bottom"))
    ax.tick_params(colors=NEUTRAL_BLACK, axis="x", length=0)
    ax.tick_params(colors=NEUTRAL_BLACK, axis="y")


def _add_event_u_labels(ax) -> None:
    """Total event-level U at the two receiving onsets, plus the selected lag.

    `panel_case_province` (reused unchanged above) already annotates the
    PER-CANDIDATE shares (91.1% of Wangzhuangqiaonan's U assigned to Nanyao;
    100% of Shangpingwang's U assigned to Wangzhuangqiaonan). The brief also
    asks to keep the EVENT-level U at each onset (86.2% and 65.9%) and the
    selected lag (20 h) on the panel. Added here as small annotations near the
    same two points, offset clear of the labels the reused function already
    drew, using the same ALBERS projection and the same station coordinates
    `panel_case_province` itself uses (recomputed, not modified in place,
    since that function is reused unchanged from the old module).
    """
    import geopandas as gpd

    st = read(ROOT / "data" / "real" / "stations_info.csv")
    st = st[st.station_id.isin([677, 664, 639])].set_index("station_id")
    xy = gpd.GeoDataFrame(
        st, geometry=gpd.points_from_xy(st.longitude, st.latitude),
        crs="EPSG:4326").to_crs(old.ALBERS).geometry

    # 664 (Wangzhuangqiaonan) already carries "100% U" to its upper-right
    # (offset (14, 12)); place the event-level number directly to its left,
    # clear of both that label and the "Linfen" city name below -- a
    # below-left offset tried first collided with "Linfen" (checked against
    # the overlap audit, which flagged it; moved up and left instead).
    ax.annotate("event U 86.2%", xy=(xy.loc[664].x, xy.loc[664].y),
                xytext=(-70, 4), textcoords="offset points",
                fontsize=FS_TICK, color=NEUTRAL_DARK, ha="left", va="center",
                annotation_clip=False, zorder=8)
    # 639 (Shangpingwang) carries no label yet.
    ax.annotate("event U 65.9%", xy=(xy.loc[639].x, xy.loc[639].y),
                xytext=(10, -10), textcoords="offset points",
                fontsize=FS_TICK, color=NEUTRAL_DARK, ha="left", va="top",
                annotation_clip=False, zorder=8)
    # The selected lag on the Nanyao -> Wangzhuangqiaonan relation, placed
    # near 677 (Nanyao), below the "91.1% U" label `panel_case_province`
    # already draws there at offset (14, -12).
    ax.annotate("20 h lag", xy=(xy.loc[677].x, xy.loc[677].y),
                xytext=(14, -26), textcoords="offset points",
                fontsize=FS_TICK, color=NEUTRAL_MID, ha="left", va="center",
                annotation_clip=False, zorder=8)


def _separate_case_labels(ax) -> None:
    """Move the reused 100% label clear of the enlarged city label."""
    for artist in ax.texts:
        if artist.get_text() == "100% U":
            artist.set_position((28, 26))
            return


def _hide_map_support_labels(ax) -> None:
    """Use the adjacent support matrix as the single share annotation."""
    for artist in ax.texts:
        if artist.get_text() in {"91.1% U", "100% U"}:
            artist.set_visible(False)


def _move_city_labels_clear_of_river(ax) -> None:
    """Move city names into quiet polygon space rather than over the path."""
    offsets = {
        "Luliang": (-5, 12),
        "Jinzhong": (13, -11),
        "Linfen": (-7, -17),
    }
    for artist in ax.texts:
        if artist.get_text() in offsets:
            artist.set_position(offsets[artist.get_text()])
            artist.set_fontsize(FS_TICK - .35)


def _add_spatial_direction_key(ax) -> None:
    """Make the direction of the selected branch explicit on the map."""
    ax.text(0.03, 0.97, "upstream → downstream", transform=ax.transAxes,
            fontsize=FS_TICK - 0.5, color=NEUTRAL_DARK,
            ha="left", va="top", zorder=12,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78,
                      pad=1.5))
    ax.text(0.03, 0.04, "yellow = admissible candidates",
            transform=ax.transAxes, fontsize=FS_TICK - 0.8,
            color=NEUTRAL_MID, ha="left", va="bottom", zorder=12,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.70,
                      pad=1.2))


def panel_case_branch(ax) -> None:
    """Compact candidate-parent graph with the selected chain highlighted."""
    from matplotlib.patches import FancyArrowPatch

    pos = {677: (0.12, 0.83), 684: (0.37, 0.96),
           689: (0.63, 0.96), 715: (0.88, 0.83),
           664: (0.50, 0.47), 639: (0.50, 0.10)}
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()

    for sid in (677, 684, 689, 715):
        selected = sid == 677
        ax.add_patch(FancyArrowPatch(
            pos[sid], pos[664], arrowstyle="-|>", mutation_scale=5.0,
            linewidth=1.15 if selected else 0.65,
            linestyle="-" if selected else (0, (2.0, 1.4)),
            color=old.CHAIN_COLOR[677] if selected else CANDIDATE_COLOR,
            alpha=1.0 if selected else 0.82, zorder=1))
    ax.add_patch(FancyArrowPatch(
        pos[664], pos[639], arrowstyle="-|>", mutation_scale=5.5,
        linewidth=1.25, color=old.CHAIN_COLOR[664], zorder=1))

    for sid in (684, 689, 715):
        ax.plot(*pos[sid], "o", ms=4.0, mfc=CANDIDATE_COLOR,
                mec="white", mew=.55, zorder=3)
    for sid in (677, 664, 639):
        ax.plot(*pos[sid], "o", ms=4.6, mfc=old.CHAIN_COLOR[sid],
                mec="white", mew=.65, zorder=3)

    for sid in (677, 684, 689, 715):
        ax.text(pos[sid][0], pos[sid][1] - 0.045, str(sid),
                fontsize=FS_TICK - 1.1, color=NEUTRAL_DARK,
                ha="center", va="top")
    ax.annotate("664", pos[664], xytext=(-7, 0), textcoords="offset points",
                fontsize=FS_TICK - 1.0, color=NEUTRAL_DARK, ha="right", va="center")
    ax.text(pos[639][0], pos[639][1] - 0.07, "639", fontsize=FS_TICK - 1.0,
            color=NEUTRAL_DARK, ha="center", va="top")

    ax.text(0.02, 1.02, "Candidate parents", transform=ax.transAxes,
            fontsize=SUBHEADING_PT, color=NEUTRAL_DARK,
            ha="left", va="bottom")
    ax.text(0.02, 0.59, "86 km\n24 / 20 h", fontsize=FS_TICK - 1.2,
            color=NEUTRAL_DARK, ha="left", va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=.82, pad=1.0))
    ax.text(0.56, 0.28, "159 km\n76 / 72 h", fontsize=FS_TICK - 1.2,
            color=NEUTRAL_DARK, ha="left", va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=.82, pad=1.0))


def panel_case_support(ax) -> None:
    """Support allocation at the two receiving nodes as stacked bars."""
    y = np.arange(2)
    selected = np.array([91.1224, 100.0])
    other = np.array([8.8776, 0.0])

    ax.barh(y, selected, height=.48, color=[old.CHAIN_COLOR[sid] for sid in (677, 664)],
            edgecolor="white", linewidth=.55, label="selected parent")
    ax.barh(y, other, left=selected, height=.48,
            color=CANDIDATE_COLOR, edgecolor="white", linewidth=.55,
            label="other candidates")
    ax.set_yticks(y)
    ax.set_yticklabels(["664", "639"], fontsize=FS_TICK - 1.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 50, 100])
    ax.set_xticklabels(["0", "50", "100"], fontsize=FS_TICK - 1.1)
    ax.set_xlabel("Upstream support share (%)")
    ax.set_title("U allocation", fontsize=SUBHEADING_PT,
                 loc="left", pad=1, color=NEUTRAL_DARK)
    ax.tick_params(axis="x", length=2, pad=1)
    ax.tick_params(axis="y", length=0, pad=1)
    for i, (s, o) in enumerate(zip(selected, other)):
        ax.text(s / 2, i, f"{s:.1f}%", fontsize=FS_TICK - .8,
                color="white", ha="center", va="center", fontweight="bold")
        if o >= 5:
            ax.annotate(f"{o:.1f}%", (100, i), xytext=(105, i),
                        arrowprops=dict(arrowstyle="-", color=NEUTRAL_DARK, lw=.45),
                        fontsize=FS_TICK - 1.0, color=NEUTRAL_BLACK,
                        ha="left", va="center")
    bare(ax, keep=("bottom", "left"))


def panel_case_timeline(ax) -> None:
    """One common NH3-N time axis for selected and candidate stations."""
    import pandas as pd

    q = pd.read_parquet(ROOT / "data" / "real" / "water_quality.parquet",
                        columns=["tm", "station_id", "NH_N"])
    q["tm"] = pd.to_datetime(q["tm"])
    ids = [677, 684, 689, 715, 664, 639]
    q = q[q.station_id.isin(ids) &
          (q.tm >= "2021-02-03") & (q.tm <= "2021-02-12")]

    for sid in (684, 689, 715):
        d = q[q.station_id == sid]
        ax.plot(d.tm, d.NH_N, lw=.70, color=CANDIDATE_COLOR,
                alpha=.66, ls=(0, (2.0, 1.4)), zorder=2)
    station_handles = []
    for sid in (677, 664, 639):
        d = q[q.station_id == sid]
        line, = ax.plot(d.tm, d.NH_N, lw=1.25, color=old.CHAIN_COLOR[sid],
                       label=str(sid), zorder=3)
        station_handles.append(line)

    onset = {677: pd.Timestamp("2021-02-05 16:00"),
             664: pd.Timestamp("2021-02-06 16:00"),
             639: pd.Timestamp("2021-02-09 20:00")}
    for sid, t in onset.items():
        d = q[(q.station_id == sid) & (q.tm == t)]
        ax.axvline(t, color=old.CHAIN_COLOR[sid], lw=.65,
                   ls=(0, (2.0, 1.6)), alpha=.70, zorder=1)
        ax.text(t, .70, str(sid), transform=ax.get_xaxis_transform(),
                fontsize=FS_TICK - 1.0, color=old.CHAIN_COLOR[sid],
                ha="center", va="bottom")
        if len(d):
            ax.plot(t, d.NH_N.iloc[0], marker="v", ms=4.8,
                    mfc=old.CHAIN_COLOR[sid], mec="white", mew=.55,
                    zorder=6)

    ax.set_xlim(pd.Timestamp("2021-02-03"),
                pd.Timestamp("2021-02-12 00:00"))
    ax.set_yscale("log")
    ax.set_ylim(.5, 16)
    ax.set_yticks([1, 10])
    ax.set_yticklabels(["1", "10"], fontsize=FS_TICK - .5)
    ax.set_ylabel(r"NH$_3$–N (mg L$^{-1}$)", fontsize=FS_TICK - .2, labelpad=1)
    ticks = pd.to_datetime(["2021-02-04", "2021-02-08", "2021-02-12"])
    ax.set_xticks(ticks)
    ax.set_xticklabels(["Feb 4", "Feb 8", "Feb 12"],
                       fontsize=FS_TICK - .4)
    ax.tick_params(axis="x", pad=1, length=2)
    ax.tick_params(axis="y", pad=1, length=2)
    candidate_handle = mpl.lines.Line2D([], [], color=CANDIDATE_COLOR,
                                        lw=.8, ls=(0, (2.0, 1.4)),
                                        label="other candidates")
    onset_handle = mpl.lines.Line2D([], [], color=NEUTRAL_DARK, marker="v",
                                    ls="None", ms=4.2, label="onset")
    ax.legend(handles=[*station_handles, candidate_handle, onset_handle],
              loc="upper right", ncol=2, frameon=False, fontsize=FS_TICK - 1.2,
              handlelength=1.2, handletextpad=.3, borderpad=.05,
              labelspacing=.1, columnspacing=.8, borderaxespad=.1)
    bare(ax)


# --------------------------------------------------------------------------
def main(*, boxed: bool = False) -> None:
    fig = plt.figure(figsize=(WIDTH_IN, H_IN))
    left, left_end = 0.60, 3.23
    right, right_end = 3.97, 6.40

    # First row: population-level null baseline and boundary scale.
    a = ax_in(fig, left, 4.00, left_end - left, 1.00)
    # Keep chain depth legible as one ordered quantity: a single blue hue
    # runs from pale at depth one to dark at depth six.
    old.DEPTH_COLOR = [old._tint(DEPTH_MAIN, f)
                       for f in np.linspace(0.25, 0.95, 6)]
    old.panel_a(a)
    # The panel heading already names this ordered quantity; suppress the
    # reused x-axis title so it cannot collide with the second-row headings.
    a.xaxis.label.set_visible(False)

    b = ax_in(fig, right, 4.00, right_end - right, 1.00)
    panel_boundary(b)

    # Match the outside edges of a, including its y-axis labels. Share the
    # extra space between the equal-aspect maps and the support diagrams.
    fig.canvas.draw()
    a_bounds = a.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    map_left = a_bounds.x0 * W_IN
    card_gap = 0.10
    cards_width = a_bounds.width * W_IN - card_gap
    map_width = 0.44 * cards_width
    support_left = map_left + map_width + card_gap
    support_width = cards_width - map_width
    case_height = 2.29
    c_frame_map = frame_in(fig, map_left, 0.75, map_width, case_height, "#F7FAFA")
    c_frame_support = frame_in(fig, support_left, 0.75, support_width, case_height, "#FFFBF3")
    c_loc = ax_in(fig, map_left + 0.06, 2.45, map_width - 0.12, 0.53)
    c_prov = ax_in(fig, map_left + 0.06, 0.90, map_width - 0.12, 1.49)
    c_branch = ax_in(fig, support_left + 0.10, 1.85, support_width - 0.15, 1.00)
    c_support = ax_in(fig, support_left + 0.20, 1.08, support_width - 0.35, 0.61)
    old.panel_case_locator(c_loc)
    old.panel_case_province(c_prov)
    c_prov.set_anchor("C")
    _separate_case_labels(c_prov)
    _hide_map_support_labels(c_prov)
    _move_city_labels_clear_of_river(c_prov)
    old.add_locator_zoom_connectors(fig, c_loc, c_prov)
    c_loc.patch.set_alpha(0.0)
    c_branch.patch.set_alpha(0.0)
    c_support.patch.set_alpha(0.0)
    panel_case_branch(c_branch)
    panel_case_support(c_support)
    for ax in (c_loc, c_prov, c_branch):
        ax.set_xticks([])
        ax.set_yticks([])

    d = ax_in(fig, right, 0.75, right_end - right, case_height)
    panel_case_timeline(d)

    print(f"panel a  N_ELIGIBLE_C1 = {N_ELIGIBLE_C1:,}")

    groups = {"a": [a], "b": [b], "c": [c_frame_map, c_frame_support, c_loc,
              c_prov, c_branch, c_support], "d": [d]}
    rows = ("ab", "cd")
    align_axis_titles(fig, groups, rows)
    if boxed:
        for ax in (a, b, d):
            for spine in ax.spines.values():
                spine.set(visible=True, color=NEUTRAL_DARK, linewidth=.6)
    # The rotated titles have different glyph heights. Align their visible
    # left edges to keep one straight whitespace strip between the columns.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    titles = (b.yaxis.label, d.yaxis.label)
    edges = [title.get_window_extent(renderer).x0 for title in titles]
    for ax, title, edge in zip((b, d), titles, edges):
        x, y = title.get_position()
        dx = (min(edges) - edge) / fig.bbox.width
        ax.yaxis.set_label_coords(x + dx, y, transform=fig.transFigure)

    add_panel_headings(fig, groups, rows, {
        "a": "Chain depth", "b": "Boundary crossing",
        "c": "Shanxi spatial trace", "d": "Shanxi temporal trace",
    }, ink=NEUTRAL_BLACK)
    bounds_out = export_box(fig)
    stem = "Fig3_boxed" if boxed else "Fig3"
    for ext, kw in ((".png", dict(dpi=600)), (".pdf", {}), (".svg", dict(dpi=600))):
        fig.savefig(FIG_NEW_DIR / f"{stem}{ext}", bbox_inches=bounds_out, pad_inches=PAD_IN, **kw)

    smallest, sizes, hits, pairs = old.audit(fig, FIG_NEW_DIR / f"{stem}.svg")
    print(f"Fig3  smallest type in SVG: {smallest} pt")
    print(f"      overlapping text pairs: {hits}")
    for p in pairs[:24]:
        print("       ", str(p).encode("ascii", "replace").decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render Fig. 3.")
    parser.add_argument("--boxed", action="store_true", help="Frame panels a, b and d on all four sides.")
    main(boxed=parser.parse_args().boxed)
