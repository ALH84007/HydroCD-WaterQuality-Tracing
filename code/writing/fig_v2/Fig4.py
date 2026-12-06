"""Fig. 4: variable, stream-order, paired seasonal and regional support.

Panel b uses one positive y axis. Panel c pairs sites with >=5 onsets per
season, using the manuscript's basin-specific definitions and site-equal
means (365 sites overall). Variable panels use eligible paired subsets.
Panel d uses a sequential 0-40 pp scale; its Overall map is standardized to
the national variable mix with the coordinate-adjudicated region labels.

Run with a Python interpreter with geospatial dependencies for the geospatial dependencies.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from publication_layout import (WIDTH_MM, WIDTH_IN, PAD_IN, SUBHEADING_PT,
                                export_box, add_panel_headings,
                                align_axis_titles)
import matplotlib.patches as mpatches
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter


HERE = Path(__file__).resolve().parent
OUTPUT_STEM = "fig4-v3"
import fig4_support as base
S = base.S

# Exact categorical colours used by writing/fig2/Fig5.py through its imported
# Fig4 VAR_FLOW_COL.  These are identity colours, not an effect-size scale.
FIG5A_VAR_COLOR = {
    "NH_N": "#3C93C2",  # BLUE_MAIN
    "TN": "#46AEA0",    # BLUE_SECONDARY / teal
    "TP": "#9BC985",    # green
    "IMN": "#EEB479",   # orange; CODMn
    "DO": "#9F5DA4",    # violet
}

# Sequential light-to-dark magnitude scale for nonnegative L-U estimates.
D_CMAP = plt.get_cmap("YlGnBu")


def force_black_text(fig):
    """Keep all labels, ticks, keys and panel titles in black ink."""
    for artist in fig.findobj(match=Text):
        artist.set_color("#000000")


def set_map_view(ax, geometry, *, left_aligned=False):
    """Fit the full projected map to its slot at equal horizontal and vertical scale."""
    (xmin, xmax), (ymin, ymax) = base.map_limits(geometry, extra_right=0.12)
    size = ax.get_position().transformed(ax.figure.transFigure)
    ratio = size.width / size.height
    extra_x = max(0.0, (ymax - ymin) * ratio - (xmax - xmin))
    extra_y = max(0.0, (xmax - xmin) / ratio - (ymax - ymin))
    dx = 0.0 if left_aligned else extra_x / 2.0
    ax.set_xlim(xmin - dx, xmax + extra_x - dx)
    ax.set_ylim(ymin - extra_y / 2.0, ymax + extra_y / 2.0)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_axis_off()


def add_tenline_inset_vector(ax, g, old_fig5, position):
    """Add the Fig. 1-style inset without rasterizing any geometry."""
    import geopandas as gpd

    ins = ax.inset_axes(position)
    ins.set_facecolor("white")
    g.plot(ax=ins, facecolor="#EDEDED", edgecolor="#BFBFBF",
           linewidth=0.25, aspect=None, zorder=1)
    tl = (gpd.read_file(old_fig5.TENLINE)
          .set_crs("EPSG:4490", allow_override=True)
          .to_crs(old_fig5.ALBERS))
    tl.plot(ax=ins, color=S.INK, linewidth=0.50, zorder=3)
    tb = tl.total_bounds
    ins.set_xlim(tb[0] - 1.4e5, tb[2] + 1.4e5)
    ins.set_ylim(tb[1] - 1.4e5, tb[3] + 2.2e5)
    ins.set_aspect("equal", adjustable="box")
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#BFBFBF")
        sp.set_linewidth(0.45)
    return ins


def draw_order_support(ax):
    """Plot both site-equal support means on one positive 0-65% axis."""
    table = base.read_csv(base.EXPAB / "het_main_strata.csv")
    orders = table[table.dimension == "H3_strahler_order"].copy()
    orders["order"] = orders.stratum.str.extract(r"(\d+)").astype(int)
    orders = orders.sort_values("order")
    x = orders.order.to_numpy()
    ax.axvspan(.5, 3.5, facecolor="#F0F0F0", edgecolor="none", zorder=0)
    for key, name, color in (("L", "Local persistence", S.SUPPORT_FILL["L"]),
                              ("U", "Upstream support", S.SUPPORT_FILL["U"])):
        mean = 100 * orders[f"{key}_mean"].to_numpy()
        lo = 100 * orders[f"{key}_lo"].to_numpy()
        hi = 100 * orders[f"{key}_hi"].to_numpy()
        ax.fill_between(x, lo, hi, color=color, alpha=.13, linewidth=0, zorder=1)
        ax.plot(x, mean, color=color, lw=1.35, marker="o", ms=3.1,
                mec="white", mew=.45, label=name, zorder=3)
    overall = table[table.dimension == "OVERALL"].iloc[0]
    headwater = table[(table.dimension == "H3_strahler_band") &
                      (table.stratum == "order<=3")].iloc[0]
    assert int(headwater.n_sections) == 24
    np.testing.assert_allclose(headwater.U_mean, .353365, atol=1e-6)
    np.testing.assert_allclose(overall.U_mean, .240809, atol=1e-6)
    baseline = 100 * overall.U_mean
    ax.axhline(baseline, color="#777777", lw=.8, ls=(0, (3, 2)), zorder=2)
    ax.text(.02, .96, "Orders 1–3", transform=ax.transAxes,
            fontsize=8., ha="left", va="top")
    ax.text(.02, .85, f"Mean U = {100 * headwater.U_mean:.1f}%", transform=ax.transAxes,
            fontsize=8., ha="left", va="top")
    ax.text(9.3, baseline + 1.5, f"Overall U = {baseline:.1f}%", fontsize=8.,
            ha="right", va="bottom", color=S.INK)
    ax.set_xlim(.5, 9.5)
    ax.set_ylim(0, 65)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xticks(x)
    ax.set_xlabel("Strahler order", fontsize=S.FS_AXIS)
    ax.set_ylabel("Mean support (%)", fontsize=S.FS_AXIS, labelpad=2)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="lower right", ncol=2, frameon=False, fontsize=8.,
              handlelength=1.5, columnspacing=.9, borderpad=.2)
    print(f"b: orders 1-3, {int(headwater.n_sections)} sites; U={100*headwater.U_mean:.4f}%; "
          f"overall U={baseline:.4f}%; y limits={ax.get_ylim()}")


def draw_seasonal_support_bars(ax, paired):
    """Two paired site-equal seasonal means for All and each variable."""
    rows = paired[paired.group_type == "variable"].set_index(["group", "season"])
    groups = ["All"] + list(S.VAR_ORDER)
    x = np.arange(len(groups), dtype=float)
    for i, group in enumerate(groups):
        fill = S.MUTED if group == "All" else FIG5A_VAR_COLOR[group]
        for season, offset in (("dry", -.16), ("flood", .16)):
            row = rows.loc[(group, season)]
            mean, lo, hi = 100 * row[["L_minus_U", "LU_lo", "LU_hi"]].to_numpy(float)
            ax.bar(x[i] + offset, mean, width=.215, color=fill,
                   edgecolor="white" if season == "dry" else fill, linewidth=.75,
                   hatch="///" if season == "dry" else None,
                   yerr=[[mean - lo], [hi - mean]],
                   error_kw=dict(ecolor=fill, elinewidth=.65, capsize=1.6, capthick=.65), zorder=3)
    ax.set_xlim(-.62, len(groups) - .38)
    ax.set_ylim(0, 48)
    ax.set_yticks([0, 20, 40])
    ax.set_ylabel("L − U (pp)", fontsize=S.FS_AXIS, labelpad=2)
    S.run_ticklabels(ax, "x", x, groups, fs=S.FS_TICK, color=S.INK, pad_pt=2.4)
    ax.tick_params(axis="x", length=0, pad=2.4)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=S.MUTED, edgecolor="white", hatch="///", label="Dry season"),
               Patch(facecolor=S.MUTED, edgecolor=S.MUTED, label="Flood season")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01),
              frameon=False, fontsize=8., ncol=2, handlelength=1.,
              columnspacing=.8, handletextpad=.35, borderaxespad=0)
    row = rows.loc[("All", "dry")]
    change_pp = f"{100 * row.flood_minus_dry:.1f}".replace("-", "−")
    ax.text(.98, .97, f"All: flood − dry = {change_pp} pp",
            transform=ax.transAxes, fontsize=8., ha="right", va="top")
    print(f"c: {int(row.n_sites)} paired sites; All flood-dry L-U={100*row.flood_minus_dry:.6f} pp")


def draw_season_map(ax, g, old_fig5, paired):
    """Show regional seasonal L − U with an explicit height key."""
    import geopandas as gpd

    d = paired[paired.group_type == "region"]
    season = {(r["group"], r["season"]): r for _, r in d.iterrows()}

    # White is the geographic baseline; the bars, not the polygon fill, carry
    # the seasonal contrast.  Add the same Strahler-graded river network used
    # by Fig. 1 so the regional map has geographic structure without tinting
    # the water-resource zones.
    g.plot(ax=ax, color="white", edgecolor="#969696", linewidth=0.35,
           aspect=None, zorder=1)
    rivers = gpd.read_file(base.FIG_DIR / "cache" / "rivers_s5_cn.gpkg")
    rivers = rivers.to_crs(g.crs)
    for lo, col, lw in zip(
            (5, 6, 7, 8, 9),
            ("#C8E1E8", "#A9CFDC", "#83B9CC", "#5F9FBB", "#3F82B5"),
            (0.12, 0.20, 0.34, 0.56, 0.88)):
        hi = 99 if lo == 9 else lo
        sub = rivers[(rivers["strahler_order"] >= lo) &
                     (rivers["strahler_order"] <= hi)]
        sub.plot(ax=ax, color=col, linewidth=lw, aspect=None, zorder=2)
    set_map_view(ax, g, left_aligned=True)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()

    # The two bars are L − U contrasts, in fraction units. Their common
    # height scale is decoded below in percentage points; whiskers are the
    # corresponding 95% CIs.
    ov = ax.inset_axes([0.0, 0.0, 1.0, 1.0])
    ov.set_xlim(0, 1)
    ov.set_ylim(0, 1)
    ov.axis("off")
    # Match the upper ``All`` bars exactly: both seasons use the same muted
    # grey, with dry season hatched and flood season solid.
    all_col = S.MUTED
    scale = 0.45
    height_scale = 0.13
    label_offsets = {"Songhua": (0.06, 0.065), "Hai": (-0.026, 0.105),
                     "Yellow": (0, 0.015), "Huai": (0, 0.015),
                     "Yangtze": (0, 0.025)}
    for _, row in g.iterrows():
        tag = row["tag"]
        x, y = base.representative_xy(row, old_fig5, compact=True)
        xn = (x - xlim[0]) / (xlim[1] - xlim[0])
        yn = (y - ylim[0]) / (ylim[1] - ylim[0])
        base_y = float(np.clip(yn - 0.035, 0.08, 0.70))
        for offset, ss in [(-0.014, "dry"), (0.014, "flood")]:
            if (tag, ss) not in season:
                continue
            r = season[(tag, ss)]
            val = float(r["L_minus_U"])
            lo = float(r["LU_lo"])
            hi = float(r["LU_hi"])
            xbar = xn + offset
            ov.bar(xbar, height_scale * val / scale, bottom=base_y,
                   width=0.022,
                   facecolor=all_col,
                   edgecolor="white" if ss == "dry" else all_col,
                   alpha=1.0,
                   linewidth=0.8,
                   hatch="///" if ss == "dry" else None,
                   linestyle="-", zorder=5)
            if bool(r["ci_available"]):
                ylo = base_y + height_scale * lo / scale
                yhi = base_y + height_scale * hi / scale
                ov.plot([xbar, xbar], [ylo, yhi], color=all_col, lw=.65, zorder=6)
                ov.plot([xbar - .007, xbar + .007], [ylo, ylo], color=all_col, lw=.55, zorder=6)
                ov.plot([xbar - .007, xbar + .007], [yhi, yhi], color=all_col, lw=.55, zorder=6)
        # Keep the region code visually separate from the two bars and from
        # the basin outline.  The opaque white backing is important in the
        # dense eastern cluster, where labels otherwise sit on map strokes.
        label_dx, label_drop = label_offsets.get(tag, (0, 0.04))
        ov.text(xn + label_dx, max(base_y - label_drop, 0.025),
                old_fig5.REGION_TAG_SHORT[tag],
                fontsize=7.0, color=S.INK, ha="center", va="top", zorder=8,
                bbox=dict(boxstyle="round,pad=0.035", facecolor="white",
                          edgecolor="none", alpha=0.88))

    # Use the open area immediately right of the northeast map outline.
    sx, sy0 = 0.565, 0.72
    ov.text(sx, sy0 + 0.20, "bar height (pp)", fontsize=7.5,
            color=S.MUTED, ha="left", va="center")
    for val in (0, 20, 40):
        yy = sy0 + height_scale * (val / 100.0) / scale
        ov.plot([sx, sx + 0.035], [yy, yy], color=S.NEUTRALS[2], lw=0.55)
        ov.text(sx + 0.045, yy, str(val), fontsize=7.0, color=S.MUTED,
                ha="left", va="center")
    ov.plot([sx, sx], [sy0, sy0 + height_scale * 0.40 / scale],
            color=S.NEUTRALS[2], lw=0.7)

    add_tenline_inset_vector(ax, g, old_fig5, [0.82, 0.04, 0.16, 0.29])


def draw_region_map(ax, g, values, statuses, cmap, norm, old_fig5,
                    show_inset=True):
    """Encode every available positive estimate by magnitude; hatch missing cells."""
    import geopandas as gpd

    face = []
    for _, row in g.iterrows():
        tag = row["tag"]
        if tag not in values:
            face.append("#F2F2F2")
        else:
            face.append(cmap(norm(values[tag])))
    g.plot(ax=ax, color=face, edgecolor="#9B9B9B", linewidth=0.28,
           aspect=None, zorder=2)

    # Hatching remains reserved for genuinely missing/not-estimable cells.
    for _, row in g.iterrows():
        tag = row["tag"]
        if tag not in values:
            gpd.GeoSeries([row.geometry], crs=g.crs).plot(
                ax=ax, facecolor="none", edgecolor="#707070", linewidth=0.35,
                linestyle=(0, (1.2, 1.0)), hatch="///",
                aspect=None, zorder=3)

    set_map_view(ax, g)

    # Albers coordinates in km, chosen within the corresponding basins.
    label_positions = {
        "Liao": (1378, 4719), "Hai": (856, 4262), "Yellow": (227, 3952),
        "Huai": (1135, 3666), "SE-rivers": (1350, 2890),
        "SW-rivers": (-1148, 3176),
    }
    for _, row in g.iterrows():
        tag = row["tag"]
        if tag in label_positions:
            x, y = (value * 1_000 for value in label_positions[tag])
        else:
            x, y = base.representative_xy(row, old_fig5, compact=True)
        ax.text(x, y, old_fig5.REGION_TAG_SHORT[tag], fontsize=6.5,
                color=S.INK, ha="center", va="center", linespacing=1.0,
                zorder=8,
                bbox=dict(boxstyle="round,pad=0.095", facecolor="white",
                          edgecolor="none", alpha=0.94))

    if show_inset:
        add_tenline_inset_vector(ax, g, old_fig5, [0.79, 0.04, 0.16, 0.28])


def draw_six_maps(fig, axes, g, old_fig5):
    """Draw standardized Overall and within-variable positive regional contrasts."""
    overall, overall_status = base.load_overall(old_fig5)
    byvar, byvar_status = base.load_by_variable(old_fig5)

    # Share one sequential 0-40 pp scale, including valid unresolved estimates.
    vmin, vmax = 0.0, 0.40
    norm = Normalize(vmin=vmin, vmax=vmax)
    specs = [("Overall", overall, overall_status)]
    for var in ("NH_N", "TN", "TP", "IMN", "DO"):
        vals = {r: byvar[(r, var)] for r in old_fig5.REGION_ORDER
                if (r, var) in byvar}
        sts = {r: byvar_status[(r, var)] for r in old_fig5.REGION_ORDER
               if (r, var) in byvar}
        specs.append((var, vals, sts))

    for ax, (title_key, vals, sts) in zip(axes, specs):
        draw_region_map(ax, g, vals, sts, D_CMAP, norm, old_fig5,
                        show_inset=True)
        title = [("NH", False), ("3", True), ("–N", False)] if title_key == "NH_N" else title_key
        S.run_text(ax, 0.5, 1, title, transform=ax.transAxes, ha="center",
                   fs=SUBHEADING_PT, dy_pt=2.0, drop_pt=1.15)

    return vmin, vmax


def draw_shared_colorbar(ax, cmap, vmin, vmax):
    """Draw the sequential scale and the missing-estimate hatch key."""
    ax.set_axis_off()
    label = ax.text(0, 0.59, "Standardized L − U (pp)", transform=ax.transAxes,
                    fontsize=8, ha="left", va="center")
    missing = ax.text(0, 0.59, "No estimate", transform=ax.transAxes,
                      fontsize=8, ha="left", va="center")
    renderer = ax.figure.canvas.get_renderer()
    label_width, missing_width = (text.get_window_extent(renderer).width / ax.bbox.width
                                  for text in (label, missing))
    slot_width = ax.bbox.width / ax.figure.dpi * 25.4
    slot_height = ax.bbox.height / ax.figure.dpi * 25.4
    bar_width, before_bar, after_bar, key_side, after_key = (
        value / slot_width for value in (37.0, 2.4, 4.0, 2.8, 1.4))
    width = label_width + before_bar + bar_width + after_bar + key_side + after_key + missing_width
    start = (1 - width) / 2
    label.set_x(start)
    bar_left = start + label_width + before_bar
    key_left = bar_left + bar_width + after_bar
    key_height = 2.8 / slot_height
    bottom = 0.59 - key_height / 2
    bar_ax = ax.inset_axes([bar_left, bottom, bar_width, key_height])
    ticks = [vmin, (vmin + vmax) / 2, vmax]
    scale = ColorbarBase(bar_ax, cmap=cmap, norm=Normalize(vmin, vmax),
                         ticks=ticks, orientation="horizontal",
                         format=FuncFormatter(lambda value, _: f"{100 * value:.0f}"))
    scale.outline.set_visible(False)
    scale.solids.set_rasterized(False)
    bar_ax.tick_params(axis="x", length=2, pad=0.85, labelsize=7,
                       width=.55, direction="out", bottom=True, top=False)
    ax.add_patch(mpatches.Rectangle(
        (key_left, bottom), key_side, key_height, facecolor="white",
        edgecolor="#707070", linewidth=0.45, hatch="///"))
    missing.set_x(key_left + key_side + after_key)


def main(output_dir=HERE) -> None:
    S.apply_style()
    # Retain the categorical variable palette in a and the upper c display.
    S.VAR_COLOR.update(FIG5A_VAR_COLOR)

    old_fig2 = base.load_module(base.FIG_DIR / "Fig2.py", "fig2_for_4_3")
    old_fig5 = base.load_module(base.FIG_DIR / "Fig5.py", "fig5_for_4_3")
    S.apply_style()

    m = old_fig2.load()
    w = m[m["w_positive"] == True].copy()  # noqa: E712
    ci = old_fig2.read(old_fig2.VARCI).set_index("variable")
    g = base.load_geometry(old_fig5)
    paired, paired_sites = base.paired_season_estimates()
    paired.to_csv(output_dir / "Fig4_paired_seasons.csv", index=False, encoding="utf-8-sig")
    paired_sites.to_csv(output_dir / "Fig4_paired_sites.csv", index=False, encoding="utf-8-sig")

    layout_height = 185.0
    fig = plt.figure(figsize=(WIDTH_IN, layout_height / 25.4))
    fig.patch.set_facecolor("white")

    margin_mm = 3.4
    margin = margin_mm / WIDTH_MM
    gutter = 0.04 * WIDTH_MM
    content_width = WIDTH_MM - 2 * margin_mm
    column_width = (content_width - gutter) / 2
    map_width = (content_width - 2 * 3.2) / 3
    map_rows = (28.75, 3.2, 28.75, 0.4, 6.45)
    row_heights = (27.5, 12.0, 35.1, 12.0, sum(map_rows))
    top = 1.0 - 8.0 / layout_height
    grid = fig.add_gridspec(5, 1, left=margin, right=1 - margin,
                           top=top, bottom=top - sum(row_heights) / layout_height,
                           height_ratios=row_heights, hspace=0)
    top_row = grid[0].subgridspec(1, 5, wspace=0, width_ratios=(
        10, column_width - 10, gutter, 10, column_width - 10))
    ax_a = fig.add_subplot(top_row[0, 1])
    ax_b = fig.add_subplot(top_row[0, 4])
    seasonal = grid[2].subgridspec(1, 4, wspace=0, width_ratios=(
        10, column_width - 10, gutter, column_width))
    ax_c_main = fig.add_subplot(seasonal[0, 1])
    ax_c_map = fig.add_subplot(seasonal[0, 3])
    regional = grid[4].subgridspec(5, 5, wspace=0, hspace=0,
                                   height_ratios=map_rows,
                                   width_ratios=(map_width, 3.2, map_width, 3.2, map_width))
    d_axes = [fig.add_subplot(regional[row, col]) for row in (0, 2) for col in (0, 2, 4)]
    ax_d_cb = fig.add_subplot(regional[4, :])

    base.draw_variable_distribution_swapped(ax_a, w, ci, old_fig2)
    draw_order_support(ax_b)
    draw_seasonal_support_bars(ax_c_main, paired)
    draw_season_map(ax_c_map, g, old_fig5, paired)
    vmin, vmax = draw_six_maps(fig, d_axes, g, old_fig5)
    draw_shared_colorbar(ax_d_cb, D_CMAP, vmin, vmax)

    force_black_text(fig)
    groups = {"a": [ax_a], "b": [ax_b], "c": [ax_c_main, ax_c_map],
              "d": [*d_axes, ax_d_cb]}
    rows = ("ab", "c", "d")
    align_axis_titles(fig, groups, rows)
    column_slots = [top_row[0, :2].get_position(fig), top_row[0, 3:].get_position(fig)]
    add_panel_headings(fig, groups, rows, {
        "a": "Upstream support by variable", "b": "Support by Strahler order",
        "c": "Seasonal support contrasts", "d": "Regional support contrasts",
    }, ink=S.INK, column_slots=column_slots, row_gap_mm=4.35)
    bounds_out = export_box(fig)
    print(f"smallest declared font {S.smallest_font_pt(fig):.2f} pt")
    print("Fig4: positive b axis; 365-site paired c; standardized sequential YlGnBu d")

    for fmt, dpi in (("pdf", 600), ("svg", S.DPI_SVG_RASTER), ("png", 600)):
        p = output_dir / f"{OUTPUT_STEM}.{fmt}"
        fig.savefig(p, format=fmt, dpi=dpi, bbox_inches=bounds_out,
                    pad_inches=PAD_IN, facecolor="white")
        print(f"  {p}  {p.stat().st_size / 1e6:.2f} MB")
    plt.close(fig)


if __name__ == "__main__":
    main()
