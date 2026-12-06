"""Fig. 5 v3: restrained, reference-style layout.

The Sankey is retained. The lower panels use compact interval and line plots,
with interpretation moved into the caption rather than repeated as large text
inside the axes.
"""

from pathlib import Path
import importlib.machinery
import importlib.util
import sys

from publication_layout import (WIDTH_MM, WIDTH_IN, PAD_IN, SUBHEADING_PT, FRAME_COLOR, slot_axes, export_box,
                                add_panel_headings, align_axis_titles)


try:
    import Fig5 as base
    # The compact Fig5-3 layout depends on the Fig5 compatibility module
    # used when this version was rendered.  If a different Fig5 is first on
    # PYTHONPATH, fall through to that local, source-independent module.
    if not hasattr(base, "old_fig4"):
        raise ImportError("incomplete Fig5 compatibility module")
except ImportError:
    _base_pyc = (Path(__file__).resolve().parent / "__pycache__" /
                 "Fig5.cpython-39.pyc")
    _loader = importlib.machinery.SourcelessFileLoader("Fig5", str(_base_pyc))
    _spec = importlib.util.spec_from_loader(_loader.name, _loader)
    base = importlib.util.module_from_spec(_spec)
    sys.modules[_loader.name] = base
    _loader.exec_module(base)


S = base.S
np = base.np
pd = base.pd
plt = base.plt
OUT_DIR = Path(__file__).resolve().parent
W_IN, H_IN = base.W_IN, 5.75

# Match Fig1's publication typography exactly: Arial/Helvetica family,
# 8-pt supporting text and 9-pt axes/panel headings.  The compatibility
# modules retain their own font globals, so synchronize those too; otherwise
# the Sankey and inherited map labels would silently use an older size.
FS_TICK = 8.0
FS_AXIS = 9.0
FS_LETTER = 9.0
base.mpl.rcParams.update({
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
    "legend.fontsize": FS_TICK,
})
for _mod in (base, base.old_fig4):
    for _name, _value in (("FS_TICK", FS_TICK),
                          ("FS_AXIS", FS_AXIS),
                          ("FS_LETTER", FS_LETTER)):
        if hasattr(_mod, _name):
            setattr(_mod, _name, _value)

TOP_Y = 2.10
B_LINE_Y, B_LINE_H = TOP_Y, 1.08
B_MAP_Y, B_MAP_H = TOP_Y + 1.32, 1.48
A_SANK_Y, A_SANK_H = TOP_Y + 1.23, B_MAP_Y + B_MAP_H - (TOP_Y + 1.23)
A_OM_Y, A_OM_H = TOP_Y, 1.17
COL_MARGIN_MM, COL_GAP_MM = 2.50, 7.60
LOWER_Y, LOWER_H = 0.28, 1.33
MAP_ASPECT = 1.0 / np.cos(np.deg2rad(42.3))
A_XLIM = (0.0, 126.0)
A_BODY_X0, A_BODY_X1 = 7.0, 103.0
D_BLUE, D_ORANGE = S.SUPPORT_LINE["U"], S.SUPPORT_LINE["L"]
D_BLUE_FILL, D_ORANGE_FILL = S.SUPPORT_FILL["U"], S.SUPPORT_FILL["L"]
NH_N_RUNS = [("NH", False), ("3", True), ("–N", False)]
# Station IDs link the map markers, records, legend samples and onset markers.
LIAO_STATION_STYLE = {
    1800: ("Sanhetun (upstream)", "#959595", (0, (3.5, 2.0))),
    1795: ("Zhuershan", "#258F82", "-"),
    1783: ("Mahushan", "#303438", "-"),
    1778: ("Juliuhe Bridge", "#247BA6", "-"),
}


def ax_in(fig, x, y, w, h):
    return slot_axes(fig, [x / W_IN, y / H_IN, w / W_IN, h / H_IN])


def panel_title(fig, ch, x, y, note):
    """Place a uniformly bold panel label and title in this figure's frame."""
    fig.text(x / W_IN, y / H_IN, ch, fontsize=FS_LETTER,
             fontweight="bold", ha="left", va="baseline", color=S.INK)
    fig.text((x + 0.20) / W_IN, y / H_IN, note, fontsize=FS_AXIS,
             fontweight="bold", ha="left", va="baseline", color=S.INK)


def bare(ax, keep=("left", "bottom")):
    base.bare(ax, keep=keep)


def make_svg_editable(fig):
    """Force every artist to remain a native vector SVG element."""
    for artist in list(fig.findobj()):
        # The inherited China locator uses a raster relief image.  It cannot
        # be edited as SVG geometry, so remove it and retain the vector
        # administrative, river, locator and ten-dash layers underneath.
        if isinstance(artist, base.mpl.image.AxesImage):
            artist.remove()
            continue
        setter = getattr(artist, "set_rasterized", None)
        if setter is not None:
            setter(False)


def fit_sankey(ax):
    """Align the ribbon body with the lollipop axes and label the wider nodes."""
    def fit_x(x):
        return np.interp(x, [7, 20, 78, 103], [0, 14, 65, 110])

    for collection in ax.collections:
        if hasattr(collection, "get_paths"):
            for path in collection.get_paths():
                path.vertices[:, 0] = fit_x(path.vertices[:, 0])

    for patch in ax.patches:
        if hasattr(patch, "get_x") and hasattr(patch, "get_width"):
            left, right = fit_x([patch.get_x(), patch.get_x() + patch.get_width()])
            patch.set_x(left)
            patch.set_width(right - left)

    names = {"NH3-N": NH_N_RUNS, "TN": "TN", "TP": "TP", "COD": "IMN", "DO": "DO"}
    for txt in list(ax.texts):
        label = txt.get_text()
        x, y = txt.get_position()
        if label in {"shared onsets", "additional crossings", "Event sets", "Mn"}:
            txt.remove()
        elif label.startswith("Variable-specific"):
            txt.set(text="Onset counts (×10³)", x=55, fontsize=SUBHEADING_PT, fontweight="bold")
        elif label in {"Composite", "Added"}:
            txt.set(x=-5, rotation=90, rotation_mode="anchor", va="center", ha="center", fontsize=7)
        elif label in names:
            S.run_text(ax, 70, y, names[label], fs=7, color=txt.get_color(),
                       ha="left", va="center", drop_pt=1.2)
            txt.remove()
        elif x > 78:
            txt.set(x=107, ha="right", fontsize=7)
        else:
            txt.set(x=7, fontsize=6.5 if label == "6.7" else 7)
    ax.set_xlim(0, 110)


def panel_a_sankey_horizontal(ax):
    """Sankey with Composite and Added source columns arranged side by side."""
    ev = base.old_fig4.read(
        base.old_fig4.PVE / "01_event_set_by_variable.csv")
    ev = ev[ev["arm"] == "PV"].set_index("variable")

    rows = base.A_ROWS
    colors = base.VAR_FLOW_COL
    y0, y1, row_gap = 2.0, 106.0, 1.5
    x_comp, x_add, w_src = 5.0, 27.0, 13.0
    x_dst, w_dst = 92.0, 25.0

    def pale(color, amount=0.72):
        rgb = np.asarray(base.old_fig4.mpl.colors.to_rgb(color))
        return tuple(rgb * (1.0 - amount) + amount)

    def source_segments(value_col):
        total = float(ev[value_col].sum()) / 1e3
        scale = ((y1 - y0) - (len(rows) - 1) * row_gap) / total
        seg, top = {}, y1
        for v in rows:
            value = float(ev.loc[v, value_col]) / 1e3
            bottom = top - value * scale
            seg[v] = (bottom, top)
            top = bottom - row_gap
        return seg

    src_comp = source_segments("n_composite")
    added = ev["n_pv"] - ev["n_composite"]
    ev = ev.copy()
    ev["n_added"] = added.clip(lower=0)
    src_add = source_segments("n_added")

    # Equal-height destination rows make the five variables easy to compare;
    # the within-row split still preserves the composite:added proportion.
    band_h = (y1 - y0 - (len(rows) - 1) * row_gap) / len(rows)
    dst_seg, row_mid, top = {}, {}, y1
    for v in rows:
        total = float(ev.loc[v, "n_pv"])
        composite = float(ev.loc[v, "n_composite"])
        bottom = top - band_h
        hc = band_h * composite / total if total else 0.0
        dst_seg[v] = ((bottom, bottom + hc), (bottom + hc, top))
        row_mid[v] = (bottom + top) / 2.0
        top = bottom - row_gap

    def ribbon(x0, w0, lo0, hi0, x1, lo1, hi1, color, alpha):
        tt = np.linspace(0.0, 1.0, 80)
        smooth = tt * tt * (3.0 - 2.0 * tt)
        xx = x0 + w0 + (x1 - x0 - w0) * tt
        lo = lo0 + (lo1 - lo0) * smooth
        hi = hi0 + (hi1 - hi0) * smooth
        ax.fill_between(xx, lo, hi, color=color, alpha=alpha,
                        linewidth=0, zorder=1)

    for v in rows:
        c0, c1 = src_comp[v]
        a0, a1 = src_add[v]
        (d0, d1), (e0, e1) = dst_seg[v]
        col = colors[v]
        ribbon(x_comp, w_src, c0, c1, x_dst, d0, d1,
               pale(col), 0.62)
        ribbon(x_add, w_src, a0, a1, x_dst, e0, e1, col, 0.68)

    for v in rows:
        c0, c1 = src_comp[v]
        a0, a1 = src_add[v]
        (d0, d1), (e0, e1) = dst_seg[v]
        col = colors[v]
        for x, lo, hi, fc in (
                (x_comp, c0, c1, pale(col)),
                (x_add, a0, a1, col),
                (x_dst, d0, d1, pale(col)),
                (x_dst, e0, e1, col)):
            ax.add_patch(base.FancyBboxPatch(
                (x, lo), w_src if x != x_dst else w_dst, hi - lo,
                boxstyle="round,pad=0,rounding_size=0.65",
                facecolor=fc, edgecolor="white", linewidth=0.7, zorder=3))

    for v in rows:
        base.old_fig4.draw_var_label(
            ax, x_dst + w_dst + 2.0, row_mid[v], v,
            fontsize=base.old_fig4.FS_TICK,
            color=base.old_fig4.NEUTRAL_BLACK,
            fontweight="bold" if v == "NH_N" else "normal",
            ha="left", va="center", clip_on=False, zorder=4)
        c0, c1 = src_comp[v]
        ax.text(x_comp + w_src / 2.0, (c0 + c1) / 2.0,
                f"{float(ev.loc[v, 'n_composite']) / 1e3:.1f}",
                fontsize=base.old_fig4.FS_TICK,
                color=base.old_fig4.NEUTRAL_BLACK, ha="center",
                va="center", zorder=4)
        ax.text(x_dst + w_dst / 2.0, row_mid[v],
                f"{float(ev.loc[v, 'n_pv']) / 1e3:.1f}",
                fontsize=base.old_fig4.FS_TICK,
                color=base.old_fig4.NEUTRAL_BLACK, ha="center",
                va="center", zorder=4)

    ax.text(x_comp + w_src / 2.0, y1 + 3.0, "Composite",
            fontsize=base.old_fig4.FS_TICK, fontweight="bold",
            color=base.old_fig4.NEUTRAL_BLACK, ha="center", va="bottom")
    ax.text(x_add + w_src / 2.0, y1 + 3.0, "Added",
            fontsize=base.old_fig4.FS_TICK, fontweight="bold",
            color=base.old_fig4.NEUTRAL_BLACK, ha="center", va="bottom")
    ax.text(x_dst + w_dst / 2.0, y1 + 3.0,
            "Variable-specific events (n × 10³)",
            fontsize=base.old_fig4.FS_TICK, fontweight="bold",
            color=base.old_fig4.NEUTRAL_BLACK, ha="center", va="bottom")

    ax.set_xlim(*A_XLIM)
    ax.set_ylim(0, 112)
    ax.set_xticks([])
    ax.set_yticks([])
    bare(ax, keep=())
    return row_mid


def panel_a_omission_vertical(ax):
    """Share of each variable's onsets concealed by the composite measure."""
    ev = base.old_fig4.read(base.old_fig4.PVE / "01_event_set_by_variable.csv")
    pv = (ev[ev["arm"].eq("PV")]
          .set_index("variable")
          .reindex(base.old_fig4.A_ROWS))
    vals = pv["pct_pv_swallowed"].to_numpy(dtype=float)
    labels = [NH_N_RUNS if key == "NH_N" else key for key in base.old_fig4.A_ROWS]
    colors = [base.old_fig4.VAR_FLOW_COL[k] for k in base.old_fig4.A_ROWS]
    x = np.arange(len(labels))

    # A lollipop encoding keeps the five exact values while removing the
    # heavy filled rectangles that compete with the Sankey above.
    for xi, value, color in zip(x, vals, colors):
        ax.vlines(xi, 0, value, color=color, linewidth=1.35, zorder=2)
    ax.scatter(x, vals, s=30, color=colors, edgecolor="white",
               linewidth=0.55, zorder=4)
    for xi, value in zip(x, vals):
        ax.text(xi, value + 1.7, f"{value:.1f}", ha="center",
                va="bottom", fontsize=FS_TICK * 0.82,
                color=S.INK, zorder=5)

    S.run_ticklabels(ax, "x", x, labels, fs=FS_TICK, pad_pt=4.0, drop_pt=1.2)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(0, 60)
    ax.set_yticks([0, 25, 50])
    ax.set_ylabel("Concealed by\ncomposite (%)", labelpad=2)
    ax.tick_params(axis="x", pad=2)
    ax.grid(axis="y", color=S.GRID, linewidth=0.45, zorder=0)
    bare(ax)
    return vals


def panel_c_cloud(ax):
    """Null-model distributions with the two observed reference values."""
    d = pd.read_csv(base.NULL_REPL)
    rows = [
        ("Uniform random", d.loc[d.scheme.eq("R1_uniform"),
                                 "attributable_frac"].to_numpy() * 100.0),
        ("Strahler-preserving", d.loc[d.scheme.eq("R2_strahler"),
                                      "attributable_frac"].to_numpy() * 100.0),
    ]
    y = np.array([1.0, 0.0])
    rng = np.random.default_rng(202604)
    for yi, (label, vals) in zip(y, rows):
        jitter = rng.normal(0, 0.075, size=len(vals))
        ax.scatter(vals, yi + jitter, s=2.7, color=S.INK, alpha=0.16,
                   linewidths=0, zorder=1)
        q025, q50, q975 = np.percentile(vals, [2.5, 50, 97.5])
        ax.plot([q025, q975], [yi, yi], color=S.NEUTRALS[1], lw=3.0,
                solid_capstyle="round", zorder=3)
        ax.scatter([q50], [yi], s=28, facecolors="white", edgecolors=S.INK,
                   linewidths=0.9, zorder=4)
        ax.text(-0.02, yi, label, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=FS_TICK * 0.84,
                color=S.INK, clip_on=False)

    observed_matched = 33.54
    observed_published = 34.62
    ax.axvline(observed_matched, color=S.ANNOT, lw=1.05, zorder=2)
    ax.axvline(observed_published, color=S.ANNOT, lw=0.9,
               ls=(0, (3, 2)), zorder=2)
    handles = [
        base.mpl.lines.Line2D([], [], color=S.ANNOT, lw=1.05,
                              label=f"matched {observed_matched:.2f}%"),
        base.mpl.lines.Line2D([], [], color=S.ANNOT, lw=0.9,
                              ls=(0, (3, 2)),
                              label=f"published {observed_published:.2f}%"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False,
              fontsize=FS_TICK * 0.86, handlelength=1.5,
              borderaxespad=0.1, labelspacing=0.15)
    ax.set_xlim(0, 40.5)
    ax.set_ylim(-0.42, 1.42)
    ax.set_yticks([])
    ax.set_xlabel("Attributable onsets (%)", fontsize=FS_AXIS, labelpad=2.0)
    ax.grid(axis="x", color=S.GRID, linewidth=0.45)
    bare(ax)
    ax.tick_params(axis="both", colors=S.INK, pad=2.0)
    return {"observed_matched": observed_matched,
            "observed_published": observed_published}


def panel_d_old(ax):
    """Two aligned views of temporal coarsening on the same x scale."""
    d = pd.read_csv(base.TEMPORAL).sort_values("delta_t_h")
    x = np.log10(d["delta_t_h"].to_numpy())
    resolvable = d["mean_resolvable_frac_event"].to_numpy() * 100.0
    collapsed = d["pct_fully_collapsed_event"].to_numpy()

    ax.set_axis_off()
    top = ax.inset_axes([0.18, 0.54, 0.78, 0.34])
    bottom = ax.inset_axes([0.18, 0.13, 0.78, 0.34])
    xticks = np.log10([4, 24, 168, 720])
    xlabels = ["4 h", "1 d", "1 wk", "1 mo"]

    top.plot(x, resolvable, color=S.BLUES[2], lw=1.45, marker="o", ms=3.0,
             mec="white", mew=0.45)
    bottom.plot(x, collapsed, color=S.ANNOT, lw=1.45, marker="o", ms=3.0,
                mec="white", mew=0.45)
    for mini in (top, bottom):
        mini.set_xlim(x.min(), x.max())
        mini.set_ylim(0, 105)
        mini.set_yticks([0, 50, 100])
        mini.set_xticks(xticks)
        mini.grid(axis="y", color=S.GRID, linewidth=0.45)
        mini.tick_params(axis="both", labelsize=FS_TICK * 0.86,
                         length=2.2, pad=1.5)
        mini.spines["top"].set_visible(False)
        mini.spines["right"].set_visible(False)
        mini.spines["left"].set_color(S.INK)
        mini.spines["bottom"].set_color(S.INK)
        mini.spines["left"].set_linewidth(0.6)
        mini.spines["bottom"].set_linewidth(0.6)
    top.set_xticklabels([])
    bottom.set_xticklabels(xlabels)
    top.set_ylabel("Resolvable\n(%)", labelpad=2, fontsize=FS_TICK * 0.88)
    bottom.set_ylabel("Collapsed\n(%)", labelpad=2, fontsize=FS_TICK * 0.88)
    bottom.set_xlabel("Sampling resolution", labelpad=2,
                      fontsize=FS_TICK * 0.88)
    top.text(0.02, 0.89, "candidate events", transform=top.transAxes,
             color=S.BLUES[2], fontsize=FS_TICK * 0.84, va="top")
    bottom.text(0.02, 0.89, "fully merged events", transform=bottom.transAxes,
                color=S.ANNOT, fontsize=FS_TICK * 0.84, va="top")
    return {"resolvable": dict(zip(d["delta_t_h"].astype(int),
                                    np.round(resolvable / 100.0, 4))),
            "collapsed": dict(zip(d["delta_t_h"].astype(int),
                                   np.round(collapsed, 4)))}


def panel_c(ax):
    """Reference-style c: two equal small multiples, without point clouds."""
    d = pd.read_csv(base.NULL_REPL)
    specs = [
        ("R1_uniform", "Uniform random", "P < 0.004", S.BLUES[2]),
        ("R2_strahler", "Strahler-preserving", "P = 0.948", S.NEUTRALS[2]),
    ]
    matched, published = 33.54, 34.62
    ax.set_axis_off()
    children = [ax.inset_axes([0.10, 0.15, 0.39, 0.62]),
                ax.inset_axes([0.57, 0.15, 0.39, 0.62])]
    bins = np.arange(0, 42, 2)
    for i, (mini, (key, title, p_text, color)) in enumerate(zip(children, specs)):
        vals = d.loc[d.scheme.eq(key), "attributable_frac"].to_numpy() * 100.0
        weights = np.full(vals.size, 100.0 / vals.size)
        mini.hist(vals, bins=bins, weights=weights, color=color, alpha=0.28,
                  edgecolor=color, linewidth=0.65, zorder=2)
        med = float(np.median(vals))
        mini.axvline(matched, color=S.ANNOT, lw=0.85, zorder=3)
        mini.axvline(published, color=S.ANNOT, lw=0.75,
                     ls=(0, (3, 2)), zorder=3)
        mini.axvline(med, color=S.INK, lw=1.0, zorder=4)
        mini.text(0.97, 0.93, f"median {med:.1f}%\n{p_text}",
                  transform=mini.transAxes, ha="right", va="top",
                  fontsize=FS_TICK * 0.84, color=S.INK, linespacing=1.05)
        mini.set_title(title, loc="left", fontsize=FS_TICK * 0.90, pad=2)
        mini.set_xlim(0, 40.5)
        mini.set_ylim(0, 28)
        mini.set_xticks([0, 20, 40])
        mini.set_yticks([0, 10, 20] if i == 0 else [])
        if i == 0:
            mini.set_ylabel("Replicates (%)", labelpad=2,
                            fontsize=FS_TICK * 0.86)
        else:
            mini.set_yticklabels([])
        mini.grid(axis="y", color=S.GRID, linewidth=0.45)
        bare(mini)
        mini.tick_params(axis="both", labelsize=FS_TICK * 0.86,
                         length=2.0, pad=1.2)
    ax.text(0.50, -0.08, "Attributable onsets (%)", transform=ax.transAxes,
            ha="center", va="top", fontsize=FS_AXIS, clip_on=False)
    ax.text(0.50, 0.96,
            "solid = matched frame   ·   dashed = published frame",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=FS_TICK * 0.84, color=S.ANNOT)
    return {"observed_matched": matched, "observed_published": published}


def panel_d_lines(ax):
    """Reference-style d: two equal small-multiple resolution curves."""
    d = pd.read_csv(base.TEMPORAL).sort_values("delta_t_h")
    x = np.log10(d["delta_t_h"].to_numpy())
    curves = [
        (d["mean_resolvable_frac_event"].to_numpy() * 100.0,
         D_BLUE, "Resolvable candidates"),
        (d["pct_fully_collapsed_event"].to_numpy(),
         D_ORANGE, "Fully collapsed events"),
    ]
    ax.set_axis_off()
    children = [ax.inset_axes([0.10, 0.22, 0.39, 0.66]),
                ax.inset_axes([0.57, 0.22, 0.39, 0.66])]
    xt = np.log10([4, 24, 168, 720])
    xlabels = ["4 h", "1 d", "1 wk", "1 mo"]
    for i, (mini, (y, color, title)) in enumerate(zip(children, curves)):
        mini.plot(x, y, color=color, lw=1.35, marker="o", ms=3.0,
                  mfc="white", mec=color, mew=0.75, zorder=3)
        mini.set_title(title, loc="left", color=color,
                        fontsize=FS_TICK * 0.92, pad=2)
        mini.set_xlim(x.min() - 0.06, x.max() + 0.06)
        mini.set_ylim(0, 105)
        mini.set_xticks(xt, xlabels)
        mini.set_yticks([0, 50, 100] if i == 0 else [])
        if i == 0:
            mini.set_ylabel("Events (%)", labelpad=2,
                            fontsize=FS_TICK * 0.88)
        else:
            mini.set_yticklabels([])
        mini.grid(axis="y", color=S.GRID, linewidth=0.45)
        bare(mini)
        mini.tick_params(axis="both", labelsize=FS_TICK * 0.88,
                         length=2.0, pad=1.2)
    ax.text(0.50, -0.08, "Sampling resolution", transform=ax.transAxes,
            ha="center", va="top", fontsize=FS_AXIS, clip_on=False)
    return {"resolvable": dict(zip(d["delta_t_h"].astype(int),
                                    np.round(curves[0][0] / 100.0, 4))),
            "collapsed": dict(zip(d["delta_t_h"].astype(int),
                                   np.round(curves[1][0], 4)))}


def panel_d(ax):
    """Reference-style 2x2 binning schematic beside the result bars."""
    d = pd.read_csv(base.TEMPORAL).sort_values("delta_t_h")
    collapsed = d["pct_fully_collapsed_event"].to_numpy(dtype=float)

    ax.set_axis_off()
    schem = ax.inset_axes([0.00, 0.00, 0.45, 1.00])
    schem.set_xlim(0, 1)
    schem.set_ylim(0, 1)
    schem.set_axis_off()
    schem.add_patch(base.mpl.patches.Rectangle(
        (0, 0), 1, 1, facecolor="#F8FAFC", edgecolor=FRAME_COLOR,
        linewidth=0.6, zorder=0, clip_on=False))
    schem.text(0.50, 0.98, "Lag binning", ha="center", va="top",
               fontsize=SUBHEADING_PT, color=S.INK, fontweight="bold")

    stage_labels = ["4 h", "1 d", "1 wk", "1 mo"]
    units = ["h", "d", "wk", "mo"]
    max_lag = [16, 2, 1, 1]
    n_bins = [4, 2, 1, 1]
    node_colors = [D_BLUE_FILL, D_BLUE, "#F2B35E", D_ORANGE]
    positions = [(0.070, 0.47), (0.530, 0.47),
                 (0.070, 0.020), (0.530, 0.020)]
    for (x0, y0), title, unit, maximum, nb in zip(
            positions, stage_labels, units, max_lag, n_bins):
        # Slightly narrower/taller cards give the arrows a longer vertical
        # run and keep the source nodes from reading as one crowded row.
        w, h = 0.40, 0.43
        schem.add_patch(base.mpl.patches.FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle="round,pad=0.006,rounding_size=0.018",
            facecolor="white", edgecolor="none",
            zorder=1))
        schem.text(x0 + w / 2, y0 + h - 0.075, title,
                   ha="center", va="center", fontsize=SUBHEADING_PT,
                   color=S.INK, fontweight="bold", zorder=5)

        centers = np.linspace(x0 + 0.07, x0 + w - 0.07, 4)
        schem.scatter(centers, np.full(len(centers), y0 + .285), s=16,
                      color=node_colors, edgecolors=D_BLUE, linewidths=.42, zorder=4)

        bar_x, bar_w = x0 + 0.080, w - 0.16
        # Keep the outer cards tall, but lower the bin and make it slimmer so
        # the arrows have a visibly open landing space above it.
        bar_y, bar_h = y0 + 0.060, 0.105
        seg_w = bar_w / nb
        for j in range(nb):
            schem.add_patch(base.mpl.patches.Rectangle(
                (bar_x + j * seg_w, bar_y), seg_w, bar_h,
                facecolor=D_BLUE_FILL if nb > 1 else D_BLUE,
                alpha=0.42 + 0.16 * (n_bins.index(nb) / 3),
                edgecolor=S.INK, linewidth=0.42, zorder=2))
        for j, cx in enumerate(centers):
            target = bar_x + ((j + 0.5) / nb if nb == 4
                              else ((j % nb) + 0.5) / nb) * bar_w
            schem.annotate("", xy=(target, bar_y + bar_h + 0.008),
                           xytext=(cx, y0 + 0.265),
                           arrowprops=dict(arrowstyle="-|>",
                                            mutation_scale=5.4,
                                            color=S.INK, lw=0.40), zorder=3)
        schem.text(bar_x, y0 + 0.035, "0", ha="left", va="center",
                   fontsize=FS_TICK * 0.82, color=S.INK)
        schem.text(bar_x + bar_w, y0 + 0.035,
                   f"{maximum:g} {unit}", ha="right", va="center",
                   fontsize=FS_TICK * 0.82, color=S.INK)

    # Match the vertical footprint of panel c; the schematic and bars remain
    # side-by-side while the result panel uses nearly the full available height.
    bars = ax.inset_axes([0.55, 0.00, 0.45, 1.00])
    xbar = np.arange(4)
    bar_colors = [D_BLUE_FILL, "#78A9D0", "#E7B267", D_ORANGE]
    result = collapsed[[0, 3, 5, 6]]
    bars.bar(xbar, result, width=0.68, color=bar_colors,
             edgecolor="white", linewidth=0.45, zorder=3)
    for xi, value in zip(xbar, result):
        bars.text(xi, value + 2.0,
                  f"{value:.1f}" if value < 99.95 else "100",
                  ha="center", va="bottom", fontsize=FS_TICK * 0.90,
                  color="#173A66", fontweight="bold")
    bars.set_ylim(0, 110)
    bars.set_xlim(-0.55, 3.55)
    bars.set_xticks(xbar, ["4 h", "1 d", "1 wk", "1 mo"])
    bars.set_yticks([0, 50, 100])
    bars.set_ylabel("Collapsed (%)", labelpad=1,
                    fontsize=FS_TICK * 0.86)
    bars.grid(axis="y", color=S.GRID, linewidth=0.42)
    bars.tick_params(axis="both", labelsize=FS_TICK * 0.86, pad=1.0)
    bare(bars)
    return {"resolvable": dict(zip(d["delta_t_h"].astype(int),
                                    np.round(d["mean_resolvable_frac_event"].to_numpy() * 1.0, 4))),
            "collapsed": dict(zip(d["delta_t_h"].astype(int),
                                   np.round(collapsed, 4)))}


def panel_c_box(ax):
    """Alternative c: compact horizontal boxplots with common observations."""
    d = pd.read_csv(base.NULL_REPL)
    vals = [
        d.loc[d.scheme.eq("R1_uniform"), "attributable_frac"].to_numpy() * 100.0,
        d.loc[d.scheme.eq("R2_strahler"), "attributable_frac"].to_numpy() * 100.0,
    ]
    bp = ax.boxplot(vals, positions=[1, 0], vert=False, widths=0.40,
                    showfliers=False, patch_artist=True,
                    medianprops=dict(color=S.INK, linewidth=1.0),
                    whiskerprops=dict(color=S.NEUTRALS[2], linewidth=0.8),
                    capprops=dict(color=S.NEUTRALS[2], linewidth=0.8),
                    boxprops=dict(edgecolor=S.NEUTRALS[2], linewidth=0.7))
    for patch, color in zip(bp["boxes"], [S.BLUES[0], "#DCE9E4"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.95)
    matched, published = 33.54, 34.62
    ax.axvline(matched, color=S.ANNOT, lw=1.0)
    ax.axvline(published, color=S.ANNOT, lw=0.9, ls=(0, (3, 2)))
    handles = [
        base.mpl.lines.Line2D([], [], color=S.ANNOT, lw=1.0,
                              label="matched"),
        base.mpl.lines.Line2D([], [], color=S.ANNOT, lw=0.9,
                              ls=(0, (3, 2)), label="published"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False,
              fontsize=FS_TICK * 0.86, handlelength=1.3,
              borderaxespad=0.1, labelspacing=0.1)
    ax.set_xlim(0, 40.5)
    ax.set_ylim(-0.45, 1.45)
    ax.set_yticks([1, 0], ["Uniform random", "Strahler-preserving"])
    ax.set_xlabel("Attributable onsets (%)", labelpad=2)
    ax.grid(axis="x", color=S.GRID, linewidth=0.45)
    bare(ax)
    return {"observed_matched": 33.54, "observed_published": 34.62}


def panel_d_dumbbell(ax):
    """Alternative d: one horizontal dumbbell per sampling resolution."""
    d = pd.read_csv(base.TEMPORAL).sort_values("delta_t_h")
    res = d["mean_resolvable_frac_event"].to_numpy() * 100.0
    col = d["pct_fully_collapsed_event"].to_numpy()
    y = np.arange(len(d))[::-1]
    for yi, x0, x1 in zip(y, res, col):
        ax.plot([x0, x1], [yi, yi], color=S.NEUTRALS[0], lw=2.0,
                solid_capstyle="round", zorder=1)
    ax.scatter(res, y, s=24, color=S.BLUES[2], edgecolors="white",
               linewidths=0.45, zorder=3, label="resolvable")
    ax.scatter(col, y, s=24, color=S.ANNOT, edgecolors="white",
               linewidths=0.45, zorder=3, label="fully collapsed")
    labels = {4: "4 h", 8: "8 h", 12: "12 h", 24: "1 d",
              48: "2 d", 168: "1 wk", 720: "1 mo"}
    ax.set_yticks(y, [labels[int(h)] for h in d["delta_t_h"]])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Event fraction (%)", labelpad=2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.18),
            ncol=2, frameon=False, fontsize=FS_TICK * 0.86,
              handletextpad=0.25, columnspacing=0.7)
    ax.grid(axis="x", color=S.GRID, linewidth=0.45)
    bare(ax)


def panel_c_ecdf(ax):
    """Alternative c: cumulative distributions emphasize separation."""
    d = pd.read_csv(base.NULL_REPL)
    specs = [("R1_uniform", "Uniform random", S.BLUES[2]),
             ("R2_strahler", "Strahler-preserving", S.NEUTRALS[2])]
    for key, label, color in specs:
        vals = np.sort(d.loc[d.scheme.eq(key), "attributable_frac"].to_numpy() * 100.0)
        p = np.arange(1, len(vals) + 1) / len(vals) * 100.0
        ax.step(vals, p, where="post", color=color, lw=1.2, label=label)
    matched, published = 33.54, 34.62
    ax.axvline(matched, color=S.ANNOT, lw=0.95)
    ax.axvline(published, color=S.ANNOT, lw=0.85, ls=(0, (3, 2)))
    ax.text(0.02, 0.95, "matched / published", transform=ax.transAxes,
            color=S.ANNOT, fontsize=FS_TICK * 0.84, va="top")
    ax.legend(loc="lower right", frameon=False, fontsize=FS_TICK * 0.86,
              handlelength=1.3, borderaxespad=0.1, labelspacing=0.1)
    ax.set_xlim(0, 40.5)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Replicates (%)", labelpad=2)
    ax.set_xlabel("Attributable onsets (%)", labelpad=2)
    ax.grid(axis="both", color=S.GRID, linewidth=0.45)
    bare(ax)


def panel_d_tiles(ax):
    """Alternative d: a compact value matrix for direct cross-resolution reading."""
    d = pd.read_csv(base.TEMPORAL).sort_values("delta_t_h")
    res = d["mean_resolvable_frac_event"].to_numpy() * 100.0
    col = d["pct_fully_collapsed_event"].to_numpy()
    labels = {4: "4 h", 8: "8 h", 12: "12 h", 24: "1 d",
              48: "2 d", 168: "1 wk", 720: "1 mo"}

    def blend(pale, full, frac):
        a = np.array(base.mpl.colors.to_rgb(pale))
        b = np.array(base.mpl.colors.to_rgb(full))
        return a + (b - a) * np.clip(frac / 100.0, 0.0, 1.0)

    from matplotlib.patches import Rectangle
    for i, value in enumerate(res):
        ax.add_patch(Rectangle((i - 0.46, 0.56), 0.92, 0.70,
                               facecolor=blend("#EAF3F8", S.BLUES[2], value),
                               edgecolor="white", linewidth=0.8))
        ax.text(i, 0.91, f"{value:.0f}", ha="center", va="center",
                fontsize=FS_TICK * 0.84, color=S.INK)
    for i, value in enumerate(col):
        ax.add_patch(Rectangle((i - 0.46, -0.34), 0.92, 0.70,
                               facecolor=blend("#FBEAE7", S.ANNOT, value),
                               edgecolor="white", linewidth=0.8))
        ax.text(i, 0.01, f"{value:.0f}", ha="center", va="center",
                fontsize=FS_TICK * 0.84, color=S.INK)
    ax.set_xlim(-0.5, len(res) - 0.5)
    ax.set_ylim(-0.55, 1.32)
    ax.set_xticks(np.arange(len(res)), [labels[int(h)] for h in d["delta_t_h"]])
    ax.set_yticks([0.91, 0.01], ["Resolvable (%)", "Collapsed (%)"])
    ax.set_xlabel("Sampling resolution", labelpad=2)
    ax.grid(False)
    bare(ax)


def panel_c_range(ax):
    """Reference-style vertical distributions and observed placement value."""
    d = pd.read_csv(base.NULL_REPL)
    vals = [
        d.loc[d.scheme.eq("R1_uniform"), "attributable_frac"].to_numpy() * 100.0,
        d.loc[d.scheme.eq("R2_strahler"), "attributable_frac"].to_numpy() * 100.0,
    ]
    positions = [1, 2]
    violin = ax.violinplot(
        vals, positions=positions, vert=True, widths=0.62,
        showmeans=False, showmedians=False, showextrema=False, points=160)
    for body, color in zip(violin["bodies"], ["#B9D0E2", "#D4DDE5"]):
        body.set_facecolor(color)
        body.set_edgecolor("none")
        body.set_alpha(0.90)

    medians = []
    for x, v in zip(positions, vals):
        q025, med, q975 = np.percentile(v, [2.5, 50, 97.5])
        medians.append(med)
        ax.errorbar(x, med, yerr=[[med - q025], [q975 - med]],
                    fmt="o", ms=5.4, mfc="white", mec=D_BLUE,
                    ecolor=D_BLUE, elinewidth=0.85, capsize=2.2,
                    capthick=0.85, zorder=5)
        ax.text(x, min(q975 + 3.0, 57.0), f"{med:.1f}%",
                ha="center", va="bottom", fontsize=FS_TICK * 0.90,
                color="#173A66", fontweight="bold", zorder=6)

    observed = 34.62
    ax.axhline(observed, color=S.NEUTRALS[2], lw=0.75,
               ls=(0, (3, 2)), zorder=1)
    ax.scatter([3], [observed], marker="D", s=34, color=D_BLUE,
               edgecolor="white", linewidth=0.55, zorder=6)
    ax.text(3, observed + 2.5, f"{observed:.1f}%", ha="center",
            va="bottom", fontsize=FS_TICK * 0.90,
            color="#173A66", fontweight="bold", zorder=6)
    ax.text(0.54, observed + 0.7, "observed", ha="left", va="bottom",
            fontsize=FS_TICK * 0.82, color=S.NEUTRALS[2])
    ax.set_xlim(0.50, 3.50)
    ax.set_ylim(0, 60)
    ax.set_xticks(positions + [3],
                  ["Uniform\nrandom", "Strahler-\npreserving", "Observed"])
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("Admissible upstream\ncontext (%)", labelpad=2,
                  fontsize=FS_AXIS * 0.90)
    ax.grid(axis="y", color=S.GRID, linewidth=0.45)
    ax.tick_params(axis="both", labelsize=FS_TICK * 0.90, pad=1.5)
    bare(ax)

    return {"observed_matched": 33.54, "observed_published": 34.62}


def panel_d_direct(ax):
    """Alternative d: one uncluttered direct-labelled temporal plot."""
    d = pd.read_csv(base.TEMPORAL).sort_values("delta_t_h")
    x = np.log10(d["delta_t_h"].to_numpy())
    res = d["mean_resolvable_frac_event"].to_numpy() * 100.0
    col = d["pct_fully_collapsed_event"].to_numpy()
    ax.plot(x, res, color=D_BLUE, lw=1.35, marker="o", ms=3.2,
            mfc="white", mec=D_BLUE, mew=0.8)
    ax.plot(x, col, color=D_ORANGE, lw=1.35, marker="o", ms=3.2,
            mfc="white", mec=D_ORANGE, mew=0.8)
    ax.annotate("Resolvable candidates", (x[-1], res[-1]),
                xytext=(-5, 0), textcoords="offset points", color=D_BLUE,
                fontsize=FS_TICK * 0.75, va="center", ha="right")
    ax.annotate("Fully collapsed events", (x[-1], col[-1]),
                xytext=(-5, 0), textcoords="offset points", color=D_ORANGE,
                fontsize=FS_TICK * 0.75, va="center", ha="right")
    ax.set_xlim(x.min() - 0.06, x.max() + 0.18)
    ax.set_ylim(0, 105)
    ax.set_xticks(np.log10([4, 24, 168, 720]), ["4 h", "1 d", "1 wk", "1 mo"])
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Events (%)", labelpad=2)
    ax.set_xlabel("Sampling resolution", labelpad=2)
    ax.grid(axis="y", color=S.GRID, linewidth=0.45)
    bare(ax)


def render_cd_options():
    """Save reference-style c/d combinations for visual selection."""
    fig, axes = plt.subplots(3, 2, figsize=(W_IN, 6.15))
    fig.subplots_adjust(left=0.16, right=0.985, top=0.92, bottom=0.09,
                        wspace=0.52, hspace=0.95)
    variants = [
        (panel_c_range, panel_d,
         "Option 1 · raincloud distributions + filled resolution curve"),
        (panel_c, panel_d_lines,
         "Option 2 · histogram small multiples + paired curves"),
        (panel_c_range, panel_d_direct,
         "Option 3 · raincloud distributions + direct-labelled curve"),
    ]
    for row, (c_fun, d_fun, title) in enumerate(variants):
        c_ax, d_ax = axes[row]
        c_fun(c_ax)
        d_fun(d_ax)
        c_ax.set_title("c", loc="left", fontsize=FS_AXIS, pad=2)
        d_ax.set_title("d", loc="left", fontsize=FS_AXIS, pad=3)
        fig.text(0.16, [0.94, 0.64, 0.34][row], title,
                 fontsize=FS_TICK * 0.85, color=S.INK, va="center")
    fig.suptitle("Reference-style alternatives for panels c and d",
                 fontsize=FS_AXIS, x=0.16, ha="left")
    for ext, kw in ((".png", dict(dpi=500)), (".pdf", {})):
        fig.savefig(OUT_DIR / f"Fig5-3-CD-options{ext}", **kw)
    plt.close(fig)


def frame_map(ax):
    """Use the thin cartographic frame seen in the reference map figure."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(FRAME_COLOR)
        sp.set_linewidth(0.6)
    ax.set_facecolor("white")


def add_north_arrow(ax):
    """Add a compact north arrow in unused space of the corridor map."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx, dy = x1 - x0, y1 - y0
    nx = x0 + 0.93 * dx
    ny = y0 + 0.77 * dy
    ax.annotate("", xy=(nx, ny + 0.095 * dy), xytext=(nx, ny),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=10,
                                color=S.INK, lw=0.65), zorder=12)
    ax.text(nx, ny + 0.105 * dy, "N", fontsize=FS_TICK,
            color=S.INK, ha="center", va="bottom", zorder=12)


def degree_label(value, hemi):
    """Format decimal degrees in the compact cartographic style of the reference."""
    value = float(value)
    deg = int(abs(value))
    minutes = int(round((abs(value) - deg) * 60.0))
    if minutes == 60:
        deg += 1
        minutes = 0
    return f"{deg}\N{DEGREE SIGN}{minutes:02d}\N{PRIME}{hemi}"


def reference_map_ticks(ax):
    """Apply the four-sided degree ticks used by the supplied map reference."""
    lons = [123.0, 123.5, 124.0]
    lats = [42.0, 42.3, 42.6]
    ax.set_xticks(lons)
    ax.set_xticklabels([degree_label(x, "E") for x in lons],
                fontsize=FS_TICK * 0.88)
    ax.set_yticks(lats)
    ax.set_yticklabels([degree_label(y, "N") for y in lats],
                       fontsize=FS_TICK * 0.88)
    ax.tick_params(axis="x", which="both", top=True, bottom=True,
                   labeltop=True, labelbottom=True, direction="out",
                   length=2.2, pad=2.0, colors="#596265")
    ax.tick_params(axis="y", which="both", left=True, right=True,
                   labelleft=True, labelright=False, direction="out",
                   length=2.2, pad=2.0, colors="#596265")


def style_reference_map(ax):
    """Add the pale geographic scaffold used by the supplied map reference."""
    import geopandas as gpd

    # Administrative outlines act as a very light geographic scaffold, akin
    # to the pale roads/boundaries in the supplied reference map.  They remain
    # subordinate to the monitored river corridor.
    try:
        admin2 = gpd.read_file(
            base.ROOT / "data" / "geo" / "admin" / "gadm41_CHN_2.shp",
            bbox=(122.55, 41.80, 124.15, 42.90))
        admin2.plot(ax=ax, facecolor="#FBFCF9", edgecolor="#D7E5E8",
                    linewidth=0.34, alpha=0.92, zorder=0, aspect=None)
        admin3 = gpd.read_file(
            base.ROOT / "data" / "geo" / "admin" / "gadm41_CHN_3.shp",
            bbox=(122.55, 41.80, 124.15, 42.90))
        admin3.boundary.plot(ax=ax, color="#E2EEF1", linewidth=0.20,
                             alpha=0.88, zorder=0.2, aspect=None)
    except Exception:
        pass
    ax.set_facecolor("#F7FBFC")


def add_inset_scale_bar(ax, length_m=1_000_000.0, label="1000 km"):
    """Add a small regional scale bar to the nested locator map."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx, dy = x1 - x0, y1 - y0
    sx = x0 + 0.08 * dx
    sy = y0 + 0.085 * dy
    ax.plot([sx, sx + length_m], [sy, sy], color=S.INK, lw=0.8,
            solid_capstyle="butt", zorder=10)
    ax.text(sx + length_m / 2.0, sy + 0.018 * dy, label,
            fontsize=FS_TICK * 0.84, color=S.INK,
            ha="center", va="bottom", zorder=10)


def panel_b_maps_old(fig, b_y, b_h, x0=0.25, width=3.05):
    """Draw panel b's locator and corridor as one nested cartographic unit."""
    # The corridor is the visual anchor.  Its width is now large enough to
    # read the station labels and the 25-km scale bar at print size.
    b_map = ax_in(fig, x0, b_y, width, b_h)
    style_reference_map(b_map)
    base.old_fig4.panel_b_map(b_map)
    # Tighten the geographic extent so the monitored reach, rather than the
    # unused eastern margin, controls the visual weight of the panel.
    # Use the full b-column width.  The source map function enforces a
    # geographic aspect ratio that leaves a conspicuous right-hand gutter in
    # this wide, short panel; the reference figure instead lets the main map
    # occupy its complete frame.  The extent remains a close zoom on the
    # monitored reach, with only the outer margins trimmed.
    b_map.set_xlim(122.72, 124.10)
    b_map.set_ylim(41.97, 42.66)
    b_map.set_aspect("auto")
    reference_map_ticks(b_map)
    for txt in b_map.texts:
        if txt.get_text().strip() in {"45 km", "50 km", "56 km"}:
            txt.set_visible(False)
        elif txt.get_text() == "Zhuershan":
            txt.set_visible(False)
        elif txt.get_text().strip() == "Sanhetun":
            # The enlarged top-row locators cover the original label point;
            # redraw the station name after the insets in clear map space.
            txt.set_visible(False)
        elif txt.get_text() == "Juliuhe Bridge":
            x_txt, y_txt = txt.get_position()
            txt.set_position((x_txt + 0.300, y_txt + 0.020))
            txt.set_va("bottom")
        elif txt.get_text() == "25 km":
            x_txt, y_txt = txt.get_position()
            txt.set_position((x_txt + 0.140, y_txt))
    # Move the corresponding scale-bar segment with its label.  The corridor
    # function draws this as the only unmarked, two-point horizontal line.
    for line in b_map.lines:
        xs = np.asarray(line.get_xdata(), dtype=float)
        ys = np.asarray(line.get_ydata(), dtype=float)
        if (xs.size == 2 and ys.size == 2 and np.allclose(ys[0], ys[1])
                and line.get_marker() in (None, "None", "")):
            line.set_xdata(xs + 0.140)
    frame_map(b_map)
    b_map.set_facecolor("#F7FBFC")
    b_map.xaxis.get_offset_text().set_visible(False)
    b_map.yaxis.get_offset_text().set_visible(False)
    add_north_arrow(b_map)

    # The China/Liaoning locator is a true nested axes inside the corridor
    # map, rather than a second side-by-side panel.  Its position and scale
    # follow the map hierarchy in the supplied reference figure.
    b_locator = b_map.inset_axes([0.025, 0.52, 0.30, 0.45])
    base.old_fig4.panel_b_locator(b_locator)
    # The original locator includes a tiny ten-dash-line child inset.  At this
    # reduced size it becomes visual noise; the parent map already provides
    # the required regional context.
    for child in list(getattr(b_locator, "child_axes", [])):
        child.set_visible(False)
        child.xaxis.get_offset_text().set_visible(False)
        child.yaxis.get_offset_text().set_visible(False)
    for txt in b_locator.texts:
        if txt.get_text() == "Liaoning":
            txt.set_transform(b_locator.transAxes)
            txt.set_position((0.54, 0.68))
            txt.set_ha("left")
            txt.set_va("center")
            txt.set_fontsize(FS_TICK * 0.78)
    frame_map(b_locator)
    b_locator.xaxis.get_offset_text().set_visible(False)
    b_locator.yaxis.get_offset_text().set_visible(False)
    add_north_arrow(b_locator)
    add_inset_scale_bar(b_locator)
    return b_map, b_locator


def panel_b_liaoning_locator(ax, bounds):
    """Draw the provincial locator that sits inside the corridor map."""
    import geopandas as gpd

    # A small geographic-context map, deliberately simpler than the national
    # locator.  Its red rectangle is the extent of the large hydrological map.
    admin1 = gpd.read_file(base.ROOT / "data" / "geo" / "admin"
                           / "gadm41_CHN_1.shp")
    if admin1.crs is None:
        admin1 = admin1.set_crs("EPSG:4326", allow_override=True)
    admin1 = admin1.to_crs("EPSG:4326")
    admin1 = admin1.cx[118.6:127.2, 38.4:45.0]
    admin1.plot(ax=ax, facecolor="#F8FAF8", edgecolor="#C7D3D4",
                linewidth=0.34, alpha=0.95, zorder=0, aspect=None)

    liaoning = admin1[admin1["NAME_1"].eq("Liaoning")]
    if len(liaoning):
        liaoning.plot(ax=ax, facecolor="#E8F0D9", edgecolor="#7A9B57",
                      linewidth=0.75, alpha=0.98, zorder=1, aspect=None)

    try:
        riv = gpd.read_file(base.old_fig4.CACHE / "rivers_s5_cn.gpkg",
                            bbox=(118.6, 38.4, 127.2, 45.0))
        riv["strahler_order"] = pd.to_numeric(
            riv["strahler_order"], errors="coerce").fillna(0).astype(int)
        for order, color, lw, alpha in (
                (5, "#C8E2EC", 0.35, 0.70),
                (6, "#94C7DC", 0.58, 0.80),
                (7, "#3E97C7", 1.05, 0.92)):
            part = riv[riv["strahler_order"].eq(order)]
            if len(part):
                part.plot(ax=ax, color=color, linewidth=lw, alpha=alpha,
                          zorder=2, aspect=None)
    except Exception:
        pass

    # The red frame links this context map to the large map below/behind it.
    west, south, east, north = bounds
    ax.add_patch(base.mpl.patches.Rectangle(
        (west, south), east - west, north - south,
        fill=False, edgecolor=S.ANNOT, linewidth=0.65, zorder=5))
    ax.set_xlim(119.2, 126.6)
    ax.set_ylim(39.0, 44.6)
    ax.set_aspect(1 / np.cos(np.deg2rad(41.8)), adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    frame_map(ax)
    ax.text(0.08, 0.94, "Liaoning", transform=ax.transAxes,
            ha="left", va="top", fontsize=FS_TICK * 0.84,
            color=S.INK, fontweight="bold", zorder=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=.4, alpha=.92))


def panel_b_china_locator(ax, bounds):
    """Fig1-style China locator using only the ten water-function regions."""
    import geopandas as gpd
    from shapely.geometry import box, LineString, MultiPolygon, Polygon
    from shapely.ops import unary_union

    locator_crs = ("+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 "
                   "+datum=WGS84 +units=m +no_defs")
    basin_path = base.ROOT / "data" / "geo" / "basin_shp" / \
        "china_10_river_basins.shp"
    tenline_path = base.ROOT / "data" / "geo" / "tenline" / "tenline.shp"

    basins = gpd.read_file(basin_path)
    if basins.crs is None:
        basins = basins.set_crs("EPSG:4326", allow_override=True)
    basins = basins.to_crs(locator_crs)
    # Match Fig1: strip polygon holes, then draw one dissolved outline made
    # only from the ten basin exteriors.  No provincial or river geometry is
    # introduced at this stage.
    def exterior_only(geom):
        if geom.geom_type == "Polygon":
            return Polygon(geom.exterior)
        if geom.geom_type == "MultiPolygon":
            return MultiPolygon([Polygon(part.exterior) for part in geom.geoms])
        return geom

    basins["geometry"] = basins.geometry.simplify(1500).apply(exterior_only)
    rings = [LineString(part.exterior.coords)
             for geom in basins.geometry
             for part in (geom.geoms if geom.geom_type == "MultiPolygon"
                          else [geom])]
    basin_outline = gpd.GeoSeries([unary_union(rings)], crs=basins.crs)
    basin_tints = ["#F4F8F7", "#F5F7FA", "#FAF8F2", "#F3F7F5"]
    basins.plot(ax=ax,
                facecolor=[basin_tints[i % len(basin_tints)]
                           for i in range(len(basins))],
                edgecolor="none", alpha=0.18, zorder=1, aspect=None)
    basin_outline.plot(ax=ax, color="#8A8A8A", linewidth=0.58,
                       zorder=3, aspect=None)

    # The locator rectangle identifies the extent of the detailed Liao map.
    extent = gpd.GeoSeries([box(*bounds)],
                           crs="EPSG:4326").to_crs(locator_crs)
    extent.boundary.plot(ax=ax, color="#D9433E", linewidth=0.9, zorder=5)

    tx = gpd.read_file(tenline_path)
    if tx.crs is None:
        tx = tx.set_crs("EPSG:4490", allow_override=True)
    tx = tx.to_crs(locator_crs)

    x0, y0, x1, y1 = basins.total_bounds
    dx, dy = x1 - x0, y1 - y0
    ax.set_xlim(x0 - 0.015 * dx, x1 + 0.16 * dx)
    ax.set_ylim(y0 - 0.01 * dy, y1 + 0.01 * dy)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    frame_map(ax)
    centre = extent.geometry.iloc[0].centroid
    ax.annotate("Liaoning", (centre.x, centre.y), xytext=(.685, .90),
                textcoords="axes fraction", ha="center", va="top",
                fontsize=6.3, fontweight="bold", color=S.INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=.4),
                arrowprops=dict(arrowstyle="-", color=S.MUTED, lw=.5), zorder=7)

    # Match Fig1's lower-right ten-dash-line mini-map, using the same ten
    # water-function boundary layer rather than provincial or relief layers.
    ten = ax.inset_axes([0.825, 0.025, 0.16, 0.28])
    ten.set_facecolor("white")
    basins.plot(ax=ten,
                facecolor=[basin_tints[i % len(basin_tints)]
                           for i in range(len(basins))],
                edgecolor="none", alpha=0.18, zorder=1, aspect=None)
    basin_outline.plot(ax=ten, color="#A0A0A0", linewidth=0.22,
                       zorder=2, aspect=None)
    tx.plot(ax=ten, color=S.INK, linewidth=0.44, zorder=3)
    tx0, ty0, tx1, ty1 = tx.total_bounds
    ten.set_xlim(tx0 - 0.12 * (tx1 - tx0), tx1 + 0.12 * (tx1 - tx0))
    ten.set_ylim(ty0 - 0.10 * (ty1 - ty0), ty1 + 0.10 * (ty1 - ty0))
    ten.set_aspect("equal", adjustable="box")
    ten.set_xticks([])
    ten.set_yticks([])
    frame_map(ten)


def panel_b_maps(fig, b_y, b_h, x0, width, stations):
    """Main hydrological map with China and Liaoning insets inside it."""
    # The corridor is now one uninterrupted geographic frame.  The two
    # locators are nested on top of it, following the supplied reference map.
    b_map = ax_in(fig, x0, b_y, width, b_h)
    style_reference_map(b_map)
    base.old_fig4.panel_b_map(
        b_map, station_colors={sid: style[1] for sid, style in LIAO_STATION_STYLE.items()}
    )
    # Expand the visible extent to fill the wider frame at true map aspect.
    b_map.set_xlim(122.70, 124.12)
    b_map.set_ylim(41.95, 42.68)
    b_map.set_aspect(MAP_ASPECT, adjustable="datalim")
    reference_map_ticks(b_map)
    # The widened map now reaches the left edge of the b column.  Keep the
    # latitude tick marks on both sides but move their labels to the outside
    # right, so they cannot collide with panel a's destination labels.
    b_map.tick_params(axis="both", labelsize=7)
    b_map.tick_params(axis="y", left=True, right=True, pad=4,
                      labelleft=False, labelright=True)
    b_map.tick_params(axis="x", top=True, bottom=True,
                      labeltop=False, labelbottom=True)
    for tick in b_map.get_yticklabels():
        tick.set_rotation(90)
        tick.set_ha("center")
        tick.set_va("center")
    b_map.apply_aspect()
    xmin, xmax = b_map.get_xlim()
    ymin, ymax = b_map.get_ylim()
    dx, dy = xmax - xmin, ymax - ymin
    bounds = (xmin, ymin, xmax, ymax)
    scale_x, scale_y = xmin + .79 * dx, ymin + .24 * dy
    scale_label = None
    old_names = set(base.old_fig4.SEC_NAME.values())
    for txt in list(b_map.texts):
        if txt.get_text() in old_names or txt.get_text().strip() in {"45 km", "50 km", "56 km"}:
            txt.remove()
        elif txt.get_text() == "25 km":
            scale_label = txt
    positions = {1800: (7, 4), 1795: (8, -3), 1783: (-8, 7), 1778: (-8, 4)}
    for sid, (name, _, _) in LIAO_STATION_STYLE.items():
        offset = positions[sid]
        xy = stations.loc[sid, ["longitude", "latitude"]]
        b_map.annotate(name.removesuffix(" (upstream)"), xy, xytext=offset,
                       textcoords="offset points", ha="left" if offset[0] > 0 else "right",
                       va="center", fontsize=FS_TICK, color=S.INK, zorder=8)

    release, = [line for line in b_map.lines if line.get_marker() == "v"]
    release.set(marker="D", markersize=5.8, markerfacecolor=S.ANNOT, label="Release site")
    b_map.legend(handles=[release], loc="lower right", bbox_to_anchor=(.98, .045),
                 frameon=False, fontsize=7, handletextpad=.25, borderpad=.1)
    for line in b_map.lines:
        xs = np.asarray(line.get_xdata(), dtype=float)
        ys = np.asarray(line.get_ydata(), dtype=float)
        if (xs.size == 2 and ys.size == 2 and np.allclose(ys[0], ys[1])
                and line.get_marker() in (None, "None", "")):
            line.set_xdata(scale_x + xs - xs[0])
            line.set_ydata([scale_y, scale_y])
            if scale_label is not None:
                scale_label.set_position((scale_x + (xs[1] - xs[0]) / 2, scale_y + .04 * dy))
    frame_map(b_map)
    b_map.set_facecolor("#F7FBFC")
    b_map.xaxis.get_offset_text().set_visible(False)
    b_map.yaxis.get_offset_text().set_visible(False)
    add_north_arrow(b_map)
    # Upper-left national context: only the ten water-function regions and
    # the Fig1-style ten-dash-line inset are retained.
    china = b_map.inset_axes([.015, .54, .28, .42])
    china.patch.set_facecolor("white")
    china.set_zorder(30)
    panel_b_china_locator(china, bounds)
    china.patch.set_alpha(0.94)
    frame_map(china)
    china.xaxis.get_offset_text().set_visible(False)
    china.yaxis.get_offset_text().set_visible(False)
    for child in list(getattr(china, "child_axes", [])):
        child.xaxis.get_offset_text().set_visible(False)
        child.yaxis.get_offset_text().set_visible(False)
    add_inset_scale_bar(china)
    china.text(0.04, 0.96, "China", transform=china.transAxes,
               ha="left", va="top", fontsize=FS_TICK * 0.86,
               color=S.INK, fontweight="bold", zorder=20)

    liao = b_map.inset_axes([.30, .56, .24, .40])
    liao.patch.set_facecolor("white")
    liao.set_zorder(30)
    panel_b_liaoning_locator(liao, bounds)
    liao.patch.set_alpha(0.94)
    return b_map, (china, liao)


def panel_b_series_small(ax):
    """Plot the four station records, using the same colours as the map."""
    ser = base.old_fig4.read(base.old_fig4.CACHE / "liao_apr2021.csv")
    ser["tm"] = pd.to_datetime(ser["tm"])
    ser = ser[(ser["tm"] >= base.old_fig4.WIN[0]) &
              (ser["tm"] < base.old_fig4.WIN[1])]
    ons = base.old_fig4.read(base.old_fig4.PVE / "04_liao_case_onsets.csv")
    ons["event_ts"] = pd.to_datetime(ons["event_timestamp"])
    ons = ons[ons["event_ts"] >= pd.Timestamp("2021-04-19")]

    ax.axvspan(base.old_fig4.RELEASE[0], base.old_fig4.RELEASE[1],
               color=S.ANNOT, alpha=0.08, zorder=0, lw=0)
    for t in base.old_fig4.RELEASE:
        ax.axvline(t, color=S.ANNOT, lw=0.6, ls=(0, (2, 2)),
                   zorder=1, alpha=0.75)
    ax.axhline(base.old_fig4.CLASS_IV, color=S.ANNOT, lw=0.7,
               ls=(0, (2, 2)), zorder=1, alpha=0.9)

    station_handles = []
    for sid, (name, color, linestyle) in LIAO_STATION_STYLE.items():
        g = ser[ser["station_id"].eq(sid)].sort_values("tm")
        line, = ax.plot(g["tm"], g["NH_N"].astype(float), lw=1.1,
                        color=color, ls=linestyle, label=name,
                        zorder=3, solid_capstyle="round")
        station_handles.append(line)
        for _, r in ons[ons["target_station_id"].eq(sid)].iterrows():
            q = g[g["tm"].eq(r["event_ts"])]
            if not q.empty:
                ax.plot([r["event_ts"]], [float(q["NH_N"].iloc[0])],
                        marker="v", ms=4.2, mfc="white",
                        mec=color, mew=0.85,
                        ls="none", zorder=5)

    station_key = ax.legend(handles=station_handles, loc="upper left",
                            bbox_to_anchor=(.02, .98), ncol=4, frameon=False,
                            fontsize=6.6, handlelength=1.25, handletextpad=.35,
                            columnspacing=1.6, borderaxespad=0, borderpad=0)
    ax.add_artist(station_key)
    onset_symbol = base.mpl.lines.Line2D([], [], marker="v", color=S.INK,
                                          markerfacecolor="white", linestyle="none",
                                          markersize=4.1, label="Onset")
    ax.legend(handles=[onset_symbol], loc="upper right", bbox_to_anchor=(.98, .83),
              frameon=False, fontsize=7, handletextpad=.25, borderaxespad=0,
              borderpad=0)
    start, end = base.old_fig4.RELEASE
    ax.text(start + (end - start) / 2, .78, "Reported release",
            transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=6.7, color=S.ANNOT)
    ax.annotate("Class IV", (.99, base.old_fig4.CLASS_IV), xycoords=ax.get_yaxis_transform(),
                xytext=(0, 2), textcoords="offset points", ha="right", va="bottom",
                fontsize=7, color=S.ANNOT)

    ax.set_yscale("log")
    ax.set_ylim(0.018, 72)
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.yaxis.set_minor_locator(base.mpl.ticker.NullLocator())
    ax.yaxis.set_minor_formatter(base.mpl.ticker.NullFormatter())
    ax.set_ylabel(r"NH$_3$–N (mg L$^{-1}$)", labelpad=2)
    ax.set_xlim(base.old_fig4.WIN[0],
                base.old_fig4.WIN[1] - pd.Timedelta(hours=4))
    ticks = pd.to_datetime(["2021-04-14", "2021-04-18",
                            "2021-04-22", "2021-04-26"])
    ax.set_xticks(ticks, ["04.14", "04.18", "04.22", "04.26"])
    ax.set_xlabel("April 2021", labelpad=2)
    ax.grid(axis="y", which="major", color=S.GRID, linewidth=0.45)
    bare(ax)
    ax.tick_params(axis="y", which="minor", left=False, right=False)
    ax.tick_params(axis="both", colors=S.INK, pad=1.5)


def main():
    fig = plt.figure(figsize=(WIDTH_IN, H_IN))
    margin = COL_MARGIN_MM / WIDTH_MM
    mean_column = (WIDTH_MM - 2 * COL_MARGIN_MM - COL_GAP_MM) / 2
    grid = fig.add_gridspec(1, 2, left=margin, right=1 - margin,
                           width_ratios=[0.38, 0.62], wspace=COL_GAP_MM / mean_column)
    columns = tuple(grid[0, i].get_position(fig) for i in range(2))
    left, right = columns
    mm = W_IN / WIDTH_MM
    x_ac = left.x0 * W_IN + 9.6 * mm
    w_ac = left.x1 * W_IN - x_ac - .3 * mm
    x_b = right.x0 * W_IN + 10.2 * mm
    w_b = right.x1 * W_IN - x_b - 3.6 * mm

    # First row, left: a is now a vertical evidence stack.  The omission
    # summary sits below the retained Sankey instead of occupying a separate
    # right-hand slot.
    a = ax_in(fig, x_ac, A_SANK_Y, w_ac, A_SANK_H)
    base.panel_a_aligned(a)
    fit_sankey(a)
    a_om = ax_in(fig, x_ac, A_OM_Y, w_ac, A_OM_H)
    panel_a_omission_vertical(a_om)

    b_series = ax_in(fig, x_b, B_LINE_Y, w_b, B_LINE_H)
    panel_b_series_small(b_series)

    # Second row: c and d share one row, each with enough width for its
    # comparison labels and direct-reading x-axis.
    c = ax_in(fig, x_ac, LOWER_Y, w_ac, LOWER_H)
    c_stats = panel_c_range(c)
    d = ax_in(fig, right.x0 * W_IN, LOWER_Y, right.width * W_IN, LOWER_H)
    d_stats = panel_d(d)

    groups = {"a": [a, a_om], "b": [b_series], "c": [c], "d": [d]}
    rows = ("ab", "cd")
    align_axis_titles(fig, groups, rows)

    # Use the final axis-label metrics before setting the map extent and insets.
    label = b_series.yaxis.label.get_window_extent(fig.canvas.get_renderer())
    map_left = label.transformed(fig.transFigure.inverted()).x0 * W_IN
    map_right = right.x1 * W_IN - 5.0 * mm
    stations = base.old_fig4.read(base.ROOT / "data" / "real" / "stations_info.csv").set_index("station_id")
    stations = stations.loc[list(LIAO_STATION_STYLE)]
    if list(LIAO_STATION_STYLE) != base.old_fig4.LIAO or not (np.diff(stations.longitude) < 0).all():
        raise ValueError("The Liao station order does not match the archived channel sequence.")
    b_map, _ = panel_b_maps(fig, B_MAP_Y, B_MAP_H, map_left, map_right - map_left, stations)
    groups["b"].insert(0, b_map)

    make_svg_editable(fig)
    add_panel_headings(fig, groups, rows, {
        "a": "Event definition", "b": "Liao River case",
        "c": "Monitoring-site placement", "d": "Sampling interval",
    }, ink=S.INK, column_slots=columns)
    bounds_out = export_box(fig)
    for ext, kw in ((".png", dict(dpi=600)), (".pdf", {}),
                    (".svg", dict(dpi=600))):
        fig.savefig(OUT_DIR / f"Fig5-3{ext}", bbox_inches=bounds_out, pad_inches=PAD_IN, **kw)

    print(f"Fig5-3  canvas {bounds_out.width * 25.4:.1f} x {bounds_out.height * 25.4:.1f} mm")
    print(f"c     observed matched {c_stats['observed_matched']:.2f}%  "
          f"published {c_stats['observed_published']:.2f}%")
    print(f"d     {d_stats}")
    smallest, sizes, hits, pairs = base.old_fig4.audit(
        fig, OUT_DIR / "Fig5-3.svg")
    print(f"Fig5-3  smallest type in SVG: {smallest} pt")
    print(f"        overlapping text pairs: {hits}")
    for pair in pairs[:12]:
        print("         ", str(pair).encode("ascii", "replace").decode())
    plt.close(fig)
    render_cd_options()


if __name__ == "__main__":
    main()
