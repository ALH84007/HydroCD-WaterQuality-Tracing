"""Fig. 2: onset support composition and the Wei River example.

Panel a: ternary densities with U at the apex, L lower left, R lower right.
Panel b: ordered event compositions. Panel c: mean and dominant support.
Panel d: dated COD_Mn series and 18 onset compositions with season indicators.
Data population: 37,041 onsets with a nonzero learned upstream term.
Coordinates and heights use raw shares; percentage labels use the manuscript's
hundredths rounded half-up to tenths. Finite zero measurements are retained;
missing station-status metadata is distinguished from missing measurements.
Outputs: writing/fig_v2/Fig2.{png,pdf,svg}.
"""
from __future__ import annotations

import importlib.util
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from publication_layout import (WIDTH_IN, PAD_IN, SUBHEADING_PT, slot_axes,
                                export_box, add_panel_headings, align_axis_titles)

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "writing" / "fig"
OUT_DIR = ROOT / "writing" / "fig_v2"
DISP = (ROOT / "draft" / "SI" / "data" / "robust8_refresh"
        / "followup_subset37041_ownpop_dispersion.csv")

sys.path.insert(0, str(FIG_DIR))
import style as S                                     # the shared contract

W_MM = 183.0
H_MM = 134.0


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)      # safe: guarded by `if __name__ == "__main__"`
    return mod


old = load_module(FIG_DIR / "Fig2.py", "old_fig2")


def ax_mm(fig, x, y, w, h):
    return slot_axes(fig, [x / W_MM, 1.0 - (y + h) / H_MM, w / W_MM, h / H_MM])


def letter(fig, s, x, y):
    return fig.text(x / W_MM, 1.0 - y / H_MM, s, fontsize=S.FS_PANEL,
                    fontweight="bold", ha="left", va="top", color=S.INK)


def note(fig, text, x, y, **kw):
    return fig.text(x / W_MM, 1.0 - y / H_MM, text, fontsize=S.FS_NOTE,
                    ha="left", va="top", color=S.INK, **kw)


# ---------------------------------------------------------------------------
# a - ordered composition, 37,041 onsets only (no 178,696-onset inset)


def panel_a(ax, admissible):
    rank = old._composition_landscape(ax, admissible, "")
    # Put the rank ticks below the dominance strip so the short xlabel pad
    # clears both without pushing the title away from its ticks.
    ax.spines["bottom"].set_position(("outward", 0))
    ax.plot([rank, rank], [0.0, 1.0], color=old.NEUTRAL_BLACK, lw=0.75,
            ls=(0, (2.5, 2.0)), zorder=6)
    ax.text(rank + 0.012, 0.88, "mean", fontsize=old.FS_TICK,
            color=old.NEUTRAL_BLACK, ha="left", va="top", rotation=90, zorder=7)
    return rank


TRI_BASE = 0.07
TRI_HEIGHT = 0.86
# Rows always follow the data order U, L, R: apex, lower left, lower right.
TRI_VERTICES = np.array([[0.5, TRI_BASE + TRI_HEIGHT],
                         [0.0, TRI_BASE], [1.0, TRI_BASE]])


def ternary_xy(ulr):
    """Convert unit-sum U/L/R shares without permuting their identities."""
    values = np.asarray(ulr, dtype=float)
    if values.shape[-1] != 3 or not np.all(np.isfinite(values)):
        raise ValueError("Expected finite U/L/R triples")
    if np.any(values < -1e-9) or not np.allclose(values.sum(axis=-1), 1, atol=1e-8):
        raise ValueError("U/L/R shares must be nonnegative and sum to one")
    return values @ TRI_VERTICES


def manuscript_percent(value):
    """Display manuscript hundredths to one decimal, using decimal half-up.

    Preserve the raw values for bar heights/coordinates. In particular, the
    raw U mean is 30.749755%, reported as 30.75% in the manuscript (30.8% here).
    Raw L dominance is 49.345320%, reported as 49.35% (49.4% here).
    """
    hundredths = Decimal(str(float(value))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{hundredths.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


# ---------------------------------------------------------------------------
# Panel a: pooled, river, and lake/reservoir ternary densities.


def verify_ternary(pop):
    """Check vertex identities, inverse coordinates, and all three mean markers."""
    np.testing.assert_allclose(ternary_xy(np.eye(3)),
                               [[0.5, 0.93], [0, 0.07], [1, 0.07]])
    values = pop[["u_share_pos", "l_share_pos", "r_share_pos"]].to_numpy(float)
    xy = ternary_xy(values)
    recovered_u = (xy[:, 1] - TRI_BASE) / TRI_HEIGHT
    recovered_r = xy[:, 0] - 0.5 * recovered_u
    recovered_l = 1 - recovered_u - recovered_r
    np.testing.assert_allclose(np.column_stack([recovered_u, recovered_l, recovered_r]),
                               values, atol=1e-9)
    zero_r = np.isclose(values[:, 2], 0, atol=1e-10)
    np.testing.assert_allclose(xy[zero_r, 0], 0.5 * recovered_u[zero_r], atol=1e-9)
    means = {"All": old.shares(pop)}
    means.update({group: old.shares(sub) for group, sub in pop.groupby("station_group")})
    for group, mean in means.items():
        marker = ternary_xy(mean)
        np.testing.assert_allclose((marker[1] - TRI_BASE) / TRI_HEIGHT, mean[0])
        print(f"a    {group} exact U/L/R={mean}; marker x/y={marker}")
    lake, river = (ternary_xy(means[g]) for g in ("Lake/Reservoir", "River"))
    assert lake[1] > river[1]
    assert np.linalg.norm(lake - TRI_VERTICES[2]) > np.linalg.norm(river - TRI_VERTICES[2])
    assert [manuscript_percent(v * 100) for v in means["All"]] == ["30.8%", "46.5%", "22.8%"]
    assert [manuscript_percent(v) for v in old.dominance(pop)] == ["28.2%", "49.4%", "22.5%"]
    print(f"a    verified all {len(pop):,} inverse coordinates; "
          f"{zero_r.sum():,} R=0 onsets lie on the left L-U edge")


def panel_b_hexbin(ax, sub, norm, cmap):
    """Draw one U-apex/L-left/R-right simplex and its exact population mean."""
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.07, 1.05)
    ax.set_aspect("equal", adjustable="datalim")

    base_y, h = TRI_BASE, TRI_HEIGHT
    verts = TRI_VERTICES
    ax.plot([0.0, 1.0, 0.5, 0.0], [base_y, base_y, base_y + h, base_y],
            color=old.NEUTRAL_DARK, lw=0.7, zorder=2)

    u = sub["u_share_pos"].to_numpy(float)
    l = sub["l_share_pos"].to_numpy(float)
    r = sub["r_share_pos"].to_numpy(float)
    pts = ternary_xy(np.stack([u, l, r], axis=1))
    hb = ax.hexbin(pts[:, 0], pts[:, 1], gridsize=20, cmap=cmap, mincnt=1,
                    linewidths=0.0, zorder=3, norm=norm,
                    extent=(0.0, 1.0, base_y, base_y + h))
    # Hexagonal cells don't share the triangle's own straight edges, so
    # cells that are only partly inside it (there is real data in the part
    # that is) still draw their whole hexagon -- a jagged fringe poking
    # past the triangle outline, worst at the apex where it narrows to a
    # point. Clipping the hexbin to the exact triangle polygon cuts that
    # fringe off at the real boundary instead.
    import matplotlib.path as mpath
    tri_path = mpath.Path(verts)
    hb.set_clip_path(matplotlib.patches.PathPatch(tri_path, transform=ax.transData))

    # Constant-share lines for all three components; drawn faintly over density.
    for q in (0.25, 0.50, 0.75):
        for component in range(3):
            ends = np.zeros((2, 3))
            ends[:, component] = q
            other = [j for j in range(3) if j != component]
            ends[0, other[0]] = 1 - q
            ends[1, other[1]] = 1 - q
            xy = ternary_xy(ends)
            ax.plot(xy[:, 0], xy[:, 1], color="#D6DCE1", alpha=0.5,
                    lw=0.35, zorder=4)
    ax.annotate("U", (0.5, base_y + h + 0.035), xytext=(0, 2.5),
                textcoords="offset points", ha="center", va="center",
                fontsize=S.FS_TICK, color=old.NEUTRAL_BLACK, fontweight="bold",
                annotation_clip=False)
    for label, x, y, ha in (("L", -0.035, base_y - 0.025, "right"),
                             ("R", 1.035, base_y - 0.025, "left")):
        ax.text(x, y, label, fontsize=S.FS_TICK, ha=ha, va="center",
                color=old.NEUTRAL_BLACK, fontweight="bold")

    mean_vals = old.shares(sub)
    mean_xy = ternary_xy(mean_vals)
    ax.plot(mean_xy[0], mean_xy[1], marker="o", ms=3.6, mfc="white",
            mec=old.NEUTRAL_BLACK, mew=0.9, zorder=6)

    return hb, mean_vals


def panel_b_density_grid(fig, x0, y0, w, h, pop):
    # Three cells: the pooled population plus the two water-body groups
    # Fig. 4d already compares at population level (the season split is
    # dropped, per instruction). "All" sits alone on its own row, bigger;
    # River and Lake/Reservoir share the row below it.
    groups = {
        "All": pop,
        "River": pop[pop.station_group == "River"],
        "Lake/Reservoir": pop[pop.station_group == "Lake/Reservoir"],
    }
    # A shared logarithmic scale makes the three group densities comparable.
    import matplotlib.colors as mcolors
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "blue_density", ["#FFFFFF", "#B6D3E7", "#216697"])
    # vmax = the real largest hexbin cell count ("All", the biggest group),
    # not a population-derived guess: `len(population)/3` was 12,347, but no
    # single cell -- the population is spread over a 20x20 hexbin grid --
    # ever reaches more than 2,749. Every cell's colour was landing in the
    # bottom third of the scale no matter how dense it actually was, which
    # is what read as "too pale" rather than a cmap or alpha problem.
    # Named _tri_* so as not to shadow this function's own `h` (the whole
    # grid's height in mm) -- that bug produced negative axes dimensions
    # the first time this was written.
    _tri_base_y, _tri_h = TRI_BASE, TRI_HEIGHT
    _probe_fig = plt.figure()
    _probe_ax = _probe_fig.add_subplot(111)
    _pts = ternary_xy(groups["All"][["u_share_pos", "l_share_pos", "r_share_pos"]]
                      .to_numpy(float))
    _hb = _probe_ax.hexbin(_pts[:, 0], _pts[:, 1], gridsize=20,
                           extent=(0.0, 1.0, _tri_base_y, _tri_base_y + _tri_h))
    vmax = float(_hb.get_array().max())
    plt.close(_probe_fig)
    norm = mcolors.LogNorm(vmin=1, vmax=vmax)

    # Vertical colorbar to the right of the triangles, narrower again on
    # request. n= moves back to its own line under each triangle (not one
    # shared caption at the grid's bottom any more), drawn outside the
    # hexbin axes in millimetre space -- like the title above it -- so it
    # costs this cell its own small reserved strip rather than stretching
    # the hexbin's own data range the way stacking it inside did originally.
    cb_w = 3.0
    tri_w = w - cb_w - 3.0
    gap = 2.0
    rows_h = h
    title_h = 3.4
    # Gap between each group title and the labelled triangle.
    key_h = 1.0
    row1_h = (rows_h - gap) * 0.56 - title_h - key_h
    row2_h = (rows_h - gap) * 0.44 - title_h - key_h
    cell_w = (tri_w - gap) / 2.0

    stats = {}
    hb_ref = None

    def _title(x_center_mm, y_mm, text):
        fig.text(x_center_mm / W_MM, 1.0 - y_mm / H_MM, text, fontsize=SUBHEADING_PT,
                 fontweight="bold", ha="center", va="bottom", color=old.NEUTRAL_BLACK)

    all_w = cell_w * 2.0 + gap  # "All" spans the same width row 2's two cells do
    y_row1_title = y0 + title_h
    y_row1_tri = y_row1_title + key_h
    _title(x0 + tri_w / 2.0, y_row1_title - 1.8, "All onsets")
    ax_all = ax_mm(fig, x0 + (tri_w - all_w) / 2.0, y_row1_tri, all_w, row1_h)
    hb, mean_vals = panel_b_hexbin(ax_all, groups["All"], norm, cmap)
    hb_ref = hb
    stats["All"] = (len(groups["All"]), mean_vals)

    y2 = y0 + row1_h + title_h + key_h + gap
    y_row2_title = y2 + title_h
    y_row2_tri = y_row2_title + key_h
    for i, body in enumerate(["River", "Lake/Reservoir"]):
        sub = groups[body]
        cx = x0 + i * (cell_w + gap)
        _title(cx + cell_w / 2.0, y_row2_title - 1.8, body)
        ax = ax_mm(fig, cx, y_row2_tri, cell_w, row2_h)
        hb, mean_vals = panel_b_hexbin(ax, sub, norm, cmap)
        hb_ref = hb
        stats[body] = (len(sub), mean_vals)

    cb_x = x0 + tri_w + 0.5
    cb_title_h = 9.5
    cb_ax = slot_axes(fig, [cb_x / W_MM, 1.0 - (y0 + rows_h) / H_MM,
                          cb_w / W_MM, (rows_h - cb_title_h) / H_MM])
    cb = fig.colorbar(hb_ref, cax=cb_ax, orientation="vertical")
    # By default matplotlib draws a colorbar's own gradient fill as a raster
    # AxesImage internally -- independent of svg.fonttype -- so it would be
    # the one non-editable element in an otherwise fully vector SVG. Forcing
    # it off here makes the bar render as real vector quads instead.
    cb.solids.set_rasterized(False)
    cb.outline.set_linewidth(0.4)
    # A LogNorm colorbar's default minor ticks are one unlabelled tick mark
    # per integer multiple between each major power of ten (2x, 3x, ... 9x)
    # -- a dense, uneven ladder with no text of its own, which is the
    # "ugly" clutter here. The major decade ticks set explicitly below are
    # the only ones this bar needs.
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=S.FS_TICK, length=1.6, width=0.4)
    # Explicit ticks: the default log locator added one below vmin=1
    # ("10^-2"), apparently placed low enough (this axes is short) to reach
    # panel d's own ylabel well below this whole grid. A fixed, sane set
    # within [vmin, vmax] has no reason to do that. Built from the real
    # vmax now (was a hardcoded list reaching to 10,000 -- past the actual
    # ~2,749 ceiling once vmax stopped being a population-derived guess,
    # which left a solid, meaningless block of colour above the true max).
    _tick_vals = [10 ** p for p in range(0, int(np.floor(np.log10(vmax))) + 1)]
    cb.set_ticks(_tick_vals)
    # A short horizontal title above the bar, not `cb.set_label` (a rotated
    # label to the bar's right): that label's own width, stacked on top of
    # its "10^4"-style tick labels already there, reached panel b's own
    # rotated ylabel just past the gutter next to it. Horizontal text needs
    # no extra width to its side at all, and its own reserved height above
    # the bar (not the 2 mm sliver before) keeps it clear of the "a" letter
    # and the "All onsets" title in the row above.
    fig.text((cb_x + cb_w / 2.0) / W_MM, 1.0 - y0 / H_MM,
             "Onsets per\ncell (log)", fontsize=S.FS_TICK, ha="center",
             va="top", color=old.NEUTRAL_BLACK, linespacing=1.15)
    return stats


# ---------------------------------------------------------------------------
# c - aggregate summary bars (new, simple)


ORDER = ["U", "L", "R"]


def _panel_c_bar_chart(ax, vals, title):
    """One U/L/R bar chart -- shared by mean support and dominant support,
    now the same chart form rather than a donut next to a bar chart. No
    x-tick labels: the shared U/L/R legend below both sub-panels already
    names these colours."""
    colors = [S.SUPPORT_FILL[k] for k in ORDER]
    edges = [S.SUPPORT_LINE[k] for k in ORDER]
    x = np.arange(3)
    ax.bar(x, vals, width=0.6, color=colors, edgecolor=edges, linewidth=1.0,
           zorder=3)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 2.0, manuscript_percent(v), ha="center", va="bottom",
                fontsize=7.5, color=old.NEUTRAL_BLACK, fontweight="bold")
    ax.set_xlim(-0.76, 2.76)
    ax.set_xticks(x)
    ax.set_xticklabels(["", "", ""])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 64)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("Share (%)", fontsize=S.FS_TICK, labelpad=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(old.NEUTRAL_MID)
    # Spine shortened to the actual tick range (0-60): the data only ever
    # reaches ~49, so the axis line ran well past the highest real tick
    # before this.
    ax.spines["left"].set_bounds(0, 60)
    ax.spines["bottom"].set_color(old.NEUTRAL_MID)
    ax.tick_params(colors=old.NEUTRAL_BLACK)
    ax.tick_params(axis="y", length=2.0)
    ax.set_title(title, pad=2.0, fontsize=SUBHEADING_PT,
                 color=old.NEUTRAL_BLACK, fontweight="bold")


def panel_c_mean_bars(ax, s_sub):
    """Mean support: the continuous average share, as the same bar-chart
    form as dominant support below -- no longer a donut next to a bar
    chart (two different chart types for two different kinds of quantity
    was the original reasoning, but it read as inconsistent at this size;
    one consistent form, with the DIFFERENT quantity stated by the title
    and the number of decimal places, reads more clearly here)."""
    vals = [s_sub[0] * 100.0, s_sub[1] * 100.0, s_sub[2] * 100.0]
    _panel_c_bar_chart(ax, vals, "Mean support")


def panel_c_bars(ax, d_sub):
    """Dominant support: the share of onsets whose single largest class is
    U, L or R."""
    vals = [d_sub[i] for i in range(3)]
    _panel_c_bar_chart(ax, vals, "Dominant support")


def support_legend(fig, x0, x1, y):
    handles = [plt.Line2D([0], [0], marker="s", mfc=S.SUPPORT_FILL[k],
                          mec=S.SUPPORT_LINE[k], ms=8, ls="none") for k in ORDER]
    # "Local" not style.py's own "Local persistence": a local override, not
    # a change to the shared label (other figures still use the full name),
    # just shorter here to match "Upstream"/"Residual"'s own single-word form.
    LABEL = {**S.SUPPORT_LABEL, "L": "Local"}
    labels = [LABEL[k] for k in ORDER]
    leg_ax = slot_axes(fig, [x0, y, x1 - x0, 0.001])
    leg_ax.axis("off")
    leg_ax.legend(handles, labels, loc="center", ncol=3, frameon=False,
                 fontsize=S.FS_TICK, handletextpad=0.5, columnspacing=1.4)
    return leg_ax


def contiguous_intervals(times, mask):
    """Return half-step padded intervals on the complete four-hour grid."""
    mask = np.asarray(mask, dtype=bool)
    changes = np.diff(np.r_[False, mask, False].astype(int))
    half_step = pd.Timedelta(hours=2)
    return [(times.iloc[start] - half_step, times.iloc[stop - 1] + half_step)
            for start, stop in zip(np.flatnonzero(changes == 1),
                                   np.flatnonzero(changes == -1))]


def panel_d_series(ax, ser, ons):
    """Plot measurements, separating missing values from missing status metadata.

    Zero concentrations are retained. A missing station_condition alone cannot
    prove that a finite concentration is missing; shade sustained unknown-status
    periods with an explicitly different legend, without relabelling them Missing.
    """
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    full = ser.set_index("tm").reindex(pd.date_range(ser.tm.min(), ser.tm.max(), freq="4h"))
    full = full.rename_axis("tm").reset_index()
    missing = full.IMN.isna()
    status_spans = [(a, b) for a, b in contiguous_intervals(
        full.tm, full.station_condition.isna() & ~missing)
                    if b - a >= pd.Timedelta(days=7)]
    unknown = np.zeros(len(full), dtype=bool)
    for a, b in status_spans:
        unknown |= full.tm.between(a, b).to_numpy()
        ax.axvspan(a, b, color="#AEB4BB", alpha=0.14, lw=0, zorder=0)
    missing_spans = contiguous_intervals(full.tm, missing)
    for a, b in missing_spans:
        ax.axvspan(a, b, color="#AEB4BB", alpha=0.22, lw=0, zorder=0)
    # Retain finite values in unknown-status periods, but avoid an opaque block
    # from hundreds of lines between repeated zero and positive readings.
    ax.plot(full.tm, full.IMN.where(~unknown), color=old.NEUTRAL_MID, lw=0.35, zorder=2)
    ax.plot(full.tm, full.IMN.where(unknown), color=old.NEUTRAL_MID,
            lw=0.2, alpha=0.28, zorder=2)
    ax.axhline(old.IMN_CLASS_IV, color=old.NEUTRAL_BLACK, lw=0.7,
               ls=(0, (3, 2)), zorder=3)
    ax.plot(ons.t, ons.imn, marker="o", ms=3.4, mfc=old.RED_STRONG,
            mec="white", mew=0.5, ls="none", zorder=5)
    ax.set_ylim(0, 25)
    ax.set_yticks([0, 6, 12, 18, 24])
    ax.set_ylabel(r"COD$_{\mathrm{Mn}}$ (mg L$^{-1}$)", fontsize=S.FS_TICK, labelpad=2)
    ax.set_xlim(full.tm.iloc[0], full.tm.iloc[-1])
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[3, 9]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.get_xticklabels()[-1].set_ha("right")
    ax.tick_params(axis="both", labelsize=S.FS_TICK, length=2, pad=1.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.annotate("class IV", (0.025, old.IMN_CLASS_IV),
                xycoords=ax.get_yaxis_transform(), xytext=(0, 3),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=S.FS_TICK, color=old.NEUTRAL_BLACK, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
    handles = [Line2D([], [], marker="o", color="none", mfc=old.RED_STRONG,
                      mec="white", ms=4, label="Onset")]
    if missing_spans:
        handles.append(Patch(facecolor="#AEB4BB", alpha=0.22, label="Missing"))
    if status_spans:
        handles.append(Patch(facecolor="#AEB4BB", alpha=0.14, label="Status unavailable"))
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.06),
              ncol=len(handles), frameon=False, fontsize=S.FS_TICK,
              handlelength=1.1, handletextpad=0.3, columnspacing=0.7, borderaxespad=0)
    print(f"d    missing measurements {int(missing.sum())}; "
          f"sustained unknown-status intervals {status_spans}")


def panel_d_heatmap(fig, ax, ons, mean_sec):
    """18 dated onsets plus a mean row; column-specific quantitative scales."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle, Patch

    mat = np.vstack([ons[["u_share_pos", "l_share_pos", "r_share_pos"]]
                      .to_numpy(float), mean_sec])
    n = len(ons)
    ax.set_xlim(-0.68, 2.5)
    flood = ons.t.dt.month.between(6, 9).to_numpy()
    season_colors = {True: "#468C9A", False: "#C3AD83"}
    for i, is_flood in enumerate(flood):
        ax.add_patch(Rectangle((-0.68, i - 0.5), 0.13, 1,
                               facecolor=season_colors[bool(is_flood)],
                               edgecolor="white", linewidth=0.25))
    key_bottom = ax.get_position().y0 - 5.6 / H_MM
    key_inset = 1.8 / (fig.get_figwidth() * 25.4)
    for j, component in enumerate(ORDER):
        # True 0 = white, true 100 = the categorical support colour.
        cmap = LinearSegmentedColormap.from_list(f"share_{component}",
                                                 ["white", S.SUPPORT_FILL[component]])
        for i in range(n + 1):
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                                   facecolor=cmap(float(mat[i, j])), edgecolor="white",
                                   linewidth=0.5))
        x0 = ax.transData.transform((j - 0.5, 0))[0] / fig.bbox.width
        x1 = ax.transData.transform((j + 0.5, 0))[0] / fig.bbox.width
        # The three keys are aligned with their support columns; each uses
        # the same linear 0-100% mapping as the cells directly above it.
        cb_ax = slot_axes(fig, [x0 + key_inset, key_bottom,
                                x1 - x0 - 2 * key_inset, 1.4 / H_MM])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
                          cax=cb_ax, orientation="horizontal", ticks=[0, 0.5, 1])
        cb.set_ticklabels(["0", "50", "100"])
        cb.ax.get_xticklabels()[0].set_ha("left")
        cb.ax.get_xticklabels()[-1].set_ha("right")
        if j == 1:
            cb.set_label("Support share (%)")
        cb.ax.tick_params(labelsize=S.FS_TICK, length=1.3, pad=1)
        cb.outline.set_linewidth(0.35)
        cb.solids.set_rasterized(False)
    ax.axhline(n - 0.5, color="#9A9A9A", lw=0.5)
    ax.set_ylim(n + 0.5, -0.5)
    # Sparse, unique full dates; day precision disambiguates May 2024 onsets.
    ticks = list(range(0, n, 3)) + [n]
    ax.set_yticks(ticks, [ons.iloc[i].t.strftime("%Y-%m-%d") for i in ticks[:-1]] + ["Mean"])
    ax.set_xticks(range(3), ORDER)
    ax.tick_params(axis="both", labelsize=S.FS_TICK, length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    counts = {}
    for is_flood, label in ((True, "Flood season"), (False, "Dry season")):
        part = ons[flood == is_flood]
        counts[label] = (int((part.dominant_source == "upstream").sum()), len(part))
    handles = [Patch(facecolor=season_colors[flag],
                     label=f"{name} ({counts[name][0]}/{counts[name][1]} U-led)")
               for flag, name in ((True, "Flood season"), (False, "Dry season"))]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=2, frameon=False, fontsize=7.0, handlelength=0.8,
              handletextpad=0.4, columnspacing=1.8, borderaxespad=0)
    assert counts == {"Flood season": (6, 7), "Dry season": (0, 11)}, counts
    print(f"d    June-September flood season / dry season U dominance: {counts}")


# ---------------------------------------------------------------------------


def main() -> None:
    S.apply_style()
    m = old.load()
    w = m[m["w_positive"] == True].copy()              # noqa: E712
    assert len(w) == 37041, f"population is {len(w):,}, expected 37,041"
    verify_ternary(w)

    s_sub = old.shares(w)
    d_sub = old.dominance(w)
    n_dom_u = int((w["dominant_source"] == "upstream").sum())

    disp = pd.read_csv(DISP)
    disp_all = disp[disp.group == "all"].set_index("quantity")

    # Same Wei River onset population and measurement record as the original.
    (dist, st, var, n_on), top5 = old.pick_section(w)
    sec = w[(w["station"] == st) & (w["variable"] == var)].sort_values("t")
    ser = pd.read_parquet(old.WQ, columns=["tm", "station_id", "IMN", "station_condition"])
    ser = ser[ser["station_id"] == st].sort_values("tm").reset_index(drop=True)
    imn_at = ser.set_index("tm")["IMN"]
    sec = sec.assign(imn=[float(imn_at.get(t, np.nan)) for t in sec["t"]])
    mean_sec = old.shares(sec)
    sec_name = "Site 931 | Wei River"

    fig = plt.figure(figsize=(WIDTH_IN, H_MM / 25.4))
    # Match the upper-row layout and reserve room below for dated case events.
    LEFT_X, LEFT_W = 12.0, 63.0
    RIGHT_X, RIGHT_W = 96.0, 81.0
    ax_c1 = ax_mm(fig, LEFT_X, 73.0, 25.0, 48.0)
    ax_c2 = ax_mm(fig, 50.0, 73.0, 25.0, 48.0)
    ax_d1 = ax_mm(fig, RIGHT_X, 75.0, RIGHT_W, 14.0)
    ax_d2 = ax_mm(fig, RIGHT_X, 97.0, RIGHT_W, 17.5)
    ax_b = ax_mm(fig, RIGHT_X, 15.4, RIGHT_W, 37.6)

    density_start = len(fig.axes)
    first_density_note = len(fig.texts)
    grid_stats = panel_b_density_grid(fig, LEFT_X, 11.0, LEFT_W, 45.0, w)
    density_axes = fig.axes[density_start:]
    density_notes = fig.texts[first_density_note:]
    rank = panel_a(ax_b, w)
    # Forced label position: this axes' own auto-placed ylabel ("Support
    # share (%)", set inside the reused `old._composition_landscape`) was
    # landing far outside this panel's own box -- the same class of bug
    # fixed the same way for panel c's bar charts above. A fixed 4 mm reach
    # (not a fraction of RIGHT_W) keeps it clear of the colorbar's own tick
    # labels on the other side of the gutter regardless of how wide this
    # column ends up being.
    ax_b.yaxis.set_label_coords(-7.8 / RIGHT_W, 0.5)
    panel_c_mean_bars(ax_c1, s_sub)
    panel_c_bars(ax_c2, d_sub)
    panel_d_series(ax_d1, ser, sec)
    ax_d1.yaxis.set_label_coords(-7.8 / RIGHT_W, 0.5)
    first_case_key = len(fig.axes)
    panel_d_heatmap(fig, ax_d2, sec, mean_sec)
    case_keys = fig.axes[first_case_key:]

    # Keep the ribbon's three keys on one line between its heading and plot.
    b_legend = support_legend(fig, RIGHT_X / W_MM, (RIGHT_X + RIGHT_W) / W_MM,
                              1.0 - 11.5 / H_MM)

    groups = {"a": density_axes, "b": [ax_b, b_legend], "c": [ax_c1, ax_c2],
              "d": [ax_d1, ax_d2, *case_keys]}
    rows = ("ab", "cd")
    align_axis_titles(fig, groups, rows)
    # Align the bottom of the two support charts with the three case scales.
    renderer = fig.canvas.get_renderer()
    c_bottom = min(ax.get_tightbbox(renderer).y0 for ax in groups["c"])
    d_bottom = min(ax.get_tightbbox(renderer).y0 for ax in case_keys)
    bottom_shift = (d_bottom - c_bottom) / fig.bbox.height
    for ax in groups["c"]:
        p = ax.get_position(original=True)
        ax.set_position(Bbox.from_extents(p.x0, p.y0 + bottom_shift, p.x1, p.y1))

    add_panel_headings(fig, groups, rows, {
        "a": "Composition by group", "b": "Ordered onset composition",
        "c": "Mean and dominant support", "d": "Wei River case",
    }, ink=S.INK,
        panel_artists={"a": density_notes}, left_panels=("a",), right_panels=("c",),
        equal_columns=False)
    bounds_out = export_box(fig)
    for fmt, dpi in (("pdf", S.DPI_RASTER), ("svg", S.DPI_SVG_RASTER),
                     ("png", S.DPI_RASTER)):
        p = OUT_DIR / f"Fig2.{fmt}"
        fig.savefig(p, format=fmt, dpi=dpi, bbox_inches=bounds_out, pad_inches=PAD_IN,
                   facecolor="white")

    # Simple text/text overlap audit (same technique as Fig3.py/Fig4.py's
    # own `audit`): every pair of non-empty Text boxes on the figure, tested
    # for a positive-area intersection in display pixels.
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = matplotlib.text.Text.get_window_extent(t, rend)
        if bb.width > 0 and bb.height > 0:
            boxes.append((t.get_text(), bb))
    hits, pairs = 0, []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 0.5 and oy > 0.5:
                hits += 1
                pairs.append((boxes[i][0][:30], boxes[j][0][:30],
                              round(ox, 1), round(oy, 1)))
    print(f"smallest declared font: {S.smallest_font_pt(fig):.2f} pt")
    print(f"overlapping text pairs: {hits}")
    for p in pairs[:24]:
        print("   ", str(p).encode("ascii", "replace").decode())

    plt.close(fig)

    print(f"canvas {bounds_out.width * 25.4:.1f} x {bounds_out.height * 25.4:.1f} mm")
    print(f"population: {len(w):,} onsets with a nonzero learned upstream term")
    print(f"b    mean rank of the population mean: {rank:.4f}")
    print(f"a    population mean U/L/R (ternary marker) "
          f"{s_sub[0]:.4f} / {s_sub[1]:.4f} / {s_sub[2]:.4f}")
    for body, (n_cell, mv) in grid_stats.items():
        print(f"a    {body:<15s}  n={n_cell:,}  "
              f"U/L/R {mv[0]:.4f}/{mv[1]:.4f}/{mv[2]:.4f}")
    print(f"c    mean support U/L/R (%)      "
          f"{s_sub[0]*100:.2f} / {s_sub[1]*100:.2f} / {s_sub[2]*100:.2f}  "
          f"(plan: 30.8 / 46.5 / 22.8)")
    print(f"c    dominant support U/L/R (%)  "
          f"{d_sub[0]:.2f} / {d_sub[1]:.2f} / {d_sub[2]:.2f}  "
          f"(plan: 28.2 / 49.4 / 22.5)")
    print(f"c    upstream-dominant onsets: {n_dom_u:,}  (plan: 10,432)")
    print("c    eight-run s.d. on this population, NOT drawn as an error bar "
          "(omitted: imperceptible at this bar height):")
    for q, label in [("U", "mean U share"), ("L", "mean L share"),
                     ("R", "mean R share"), ("U_dom", "U-dominant %"),
                     ("L_dom", "L-dominant %"), ("R_dom", "R-dominant %")]:
        row = disp_all.loc[q]
        print(f"       {label:<14s} baseline {row['baseline']:.4f}  "
              f"sd {row['sd']:.4f}  (n={int(row['runs'])} runs)")
    for fmt in ("pdf", "svg", "png"):
        p = OUT_DIR / f"Fig2.{fmt}"
        print(f"  wrote {p}  {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
