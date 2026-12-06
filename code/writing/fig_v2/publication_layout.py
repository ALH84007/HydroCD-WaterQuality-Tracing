"""Shared layout and export geometry for the 180 mm publication figures."""
from __future__ import annotations

from matplotlib.axes import Axes
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.transforms import Bbox


WIDTH_MM = 180.0
WIDTH_IN = WIDTH_MM / 25.4
PAD_IN = .05
HEADING_PT = 8.0
SUBHEADING_PT = 7.0
GUTTER_MM = 7.2
HEADING_GUTTER_MM = 6.0
ROW_GAP_MM = 5.0
TITLE_GAP_MM = 2.5
XLABEL_PAD_PT = 3.5
FRAME_COLOR = "#D5D5D5"


def slot_axes(fig, bounds, **kwargs):
    """Make an axes in a nested slot with exact figure-coordinate boundaries.

    Composite panels use explicit gutter ratios, so equal geographic aspect
    and reserved legend/colorbar space do not depend on automatic layout.
    """
    left, bottom, width, height = bounds
    right, top = left + width, bottom + height
    root = getattr(fig, "_publication_grid", None)
    if root is None:
        root = fig.add_gridspec(1, 1, left=0, right=1, bottom=0, top=1)
        fig._publication_grid = root
    grid = GridSpecFromSubplotSpec(
        3, 3, subplot_spec=root[0, 0], wspace=0, hspace=0,
        width_ratios=[left, width, 1 - right],
        height_ratios=[1 - top, height, bottom],
    )
    return fig.add_subplot(grid[1, 1], **kwargs)


def _ink_box(fig, axes, artists):
    renderer = fig.canvas.get_renderer()
    boxes = [artist.get_tightbbox(renderer) for artist in [*axes, *artists]]
    return Bbox.union([box for box in boxes if box is not None]).transformed(
        fig.transFigure.inverted())


def _shift_panel(fig, axes, artists, dx=0.0, dy=0.0):
    for ax in axes:
        position = ax.get_position(original=True)
        ax.set_position(position.translated(dx, dy))
        for axis in (ax.xaxis, ax.yaxis):
            if axis.label.get_transform() is fig.transFigure:
                x, y = axis.label.get_position()
                axis.set_label_coords(x + dx, y + dy, transform=fig.transFigure)
    for artist in artists:
        if hasattr(artist, "get_bbox_to_anchor"):
            anchor = artist.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
            artist.set_bbox_to_anchor(anchor.translated(dx, dy), transform=fig.transFigure)
        else:
            x, y = artist.get_position()
            artist.set_position((x + dx, y + dy))


def add_panel_headings(fig, groups, rows, titles, *, ink="#272727",
                       panel_artists=None, center_panels=(), left_panels=(),
                       right_panels=(), equal_columns=True, row_bottoms=None,
                       column_slots=None, row_gap_mm=ROW_GAP_MM):
    """Set column slots and pack rows using physical gaps between the ink boxes."""
    panel_artists = panel_artists or {}
    fig.canvas.draw()
    boxes = {key: _ink_box(fig, axes, panel_artists.get(key, ()))
             for key, axes in groups.items()}
    paired = [row for row in rows if len(row) == 2]
    slots = {}
    if column_slots is not None:
        for row in paired:
            slots.update(zip(row, column_slots))
        grid_left, grid_right = column_slots[0].x0, column_slots[-1].x1
    elif paired:
        columns = list(zip(*paired))
        extents = [Bbox.union([boxes[key] for key in column]) for column in columns]
        widths = [box.width for box in extents]
        slot_widths = [max(widths)] * 2 if equal_columns else widths
        left_inset, right_inset = [(slot - content) / 2
                                  for slot, content in zip(slot_widths, widths)]
        # A right panel's letter sits at its slot edge, ahead of any inset
        # in the right artwork. Budget the channel at both heights.
        gutter = max(0.0, GUTTER_MM / WIDTH_MM - left_inset - right_inset,
                     HEADING_GUTTER_MM / WIDTH_MM - left_inset)
        outer = (sum(slot_widths) + gutter) / 2
        mean_width = sum(slot_widths) / 2
        grid = fig.add_gridspec(1, 2, left=.5 - outer, right=.5 + outer,
                               width_ratios=slot_widths, wspace=gutter / mean_width)
        for i, (column, bounds) in enumerate(zip(columns, extents)):
            pos = grid[0, i].get_position(fig)
            for key in column:
                body = boxes[key] if key in center_panels else bounds
                dx = (pos.x0 + pos.x1 - body.x0 - body.x1) / 2
                if key in left_panels:
                    dx = pos.x0 - boxes[key].x0
                elif key in right_panels:
                    dx = pos.x1 - boxes[key].x1
                _shift_panel(fig, groups[key], panel_artists.get(key, ()), dx)
                slots[key] = pos
        grid_left = slots[paired[0][0]].x0
        grid_right = slots[paired[0][1]].x1
    else:
        grid_left = min(box.x0 for box in boxes.values())
        grid_right = max(box.x1 for box in boxes.values())

    for row in rows:
        if len(row) == 1:
            slots[row[0]] = Bbox.from_extents(grid_left, 0, grid_right, 1)
        if len(row) > 2:
            for i, key in enumerate(row):
                box = boxes[key]
                left = grid_left if i == 0 else box.x0
                slots[key] = Bbox.from_extents(left, 0, box.x1, 1)

    fig.canvas.draw()
    row_bottoms = row_bottoms or {}
    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()
    mm_to_fig = 1 / (fig.get_figheight() * 25.4)
    last_bottom = None
    for row in rows:
        body = Bbox.union([_ink_box(fig, groups[key], panel_artists.get(key, ()))
                           for key in row])
        bottom = row_bottoms.get(row, body.y0)
        headings = []
        for key in row:
            left, right = slots[key].x0, slots[key].x1
            style = dict(transform=fig.transFigure, va="baseline", fontsize=HEADING_PT,
                         fontfamily="Arial", fontweight="bold", color=ink)
            headings.append(fig.text(left, 0, key, ha="left", **style))
            headings.append(fig.text((left + right) / 2, 0, titles[key], ha="center", **style))
        text_box = Bbox.union([t.get_window_extent(renderer) for t in headings]).transformed(inverse)
        y = body.y1 + TITLE_GAP_MM * mm_to_fig - text_box.y0
        dy = 0.0 if last_bottom is None else last_bottom - row_gap_mm * mm_to_fig - (y + text_box.y1)
        for key in row:
            _shift_panel(fig, groups[key], panel_artists.get(key, ()), dy=dy)
            slots[key] = Bbox.from_extents(slots[key].x0, bottom + dy,
                                           slots[key].x1, body.y1 + dy)
        for heading in headings:
            heading.set_y(y + dy)
        last_bottom = bottom + dy
    fig._publication_slots = slots


def align_axis_titles(fig, groups, rows):
    """Align conventional axis titles within their own row or column."""
    for ax in fig.findobj(Axes):
        ax.tick_params(axis="both", which="both", labelsize=7)
        ax.xaxis.labelpad = XLABEL_PAD_PT
        if ax.axison and ax.get_aspect() == "auto" and ax.has_data() and not hasattr(ax, "_colorbar"):
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set_fontsize(8)
            axis.label.set_fontfamily("Arial")

    def label_axes(axes, dimension):
        return [ax for ax in axes if getattr(ax, "get_subplotspec", lambda: None)()
                and getattr(ax, dimension + "axis").label.get_visible()
                and getattr(ax, "get_" + dimension + "label")()]

    alignments = []
    n_columns = max(map(len, rows))
    grid_rows = [row for row in rows if len(row) == n_columns]
    for column in zip(*grid_rows):
        targets = [axes[0] for key in column if (axes := label_axes(groups[key], "y"))]
        if len(targets) > 1:
            fig.align_ylabels(targets)
            alignments.append(targets)

    # GridSpec alignment accounts for native ticks. Some figures use editable
    # run-based tick labels with their own padding. Match their final baselines
    # after Matplotlib has positioned the standard labels.
    fig.canvas.draw()
    figure_coords = fig.transFigure.inverted()
    renderer = fig.canvas.get_renderer()
    for ax in fig.findobj(Axes):
        if not ax.get_xlabel() or not ax.xaxis.label.get_visible():
            continue
        ticks = [t for t in ax.texts if getattr(t, "_is_tick", False)
                 and t.get_visible() and t.get_text()]
        ticks = [t.get_window_extent(renderer) for t in ticks]
        ticks = [b for b in ticks if b.y1 <= ax.bbox.y0 + 1]
        if ticks:
            baseline = min(b.y0 for b in ticks) - XLABEL_PAD_PT * fig.dpi / 72
            x = ax.bbox.x0 + ax.bbox.width / 2
            ax.xaxis.label.set_verticalalignment("top")
            ax.xaxis.set_label_coords(*figure_coords.transform((x, baseline)),
                                      transform=fig.transFigure)
    for axes in alignments:
        axis = [ax.yaxis for ax in axes]
        positions = [figure_coords.transform(a.label.get_transform().transform(
            a.label.get_position())) for a in axis]
        baseline = min(x for x, _ in positions)
        for a, (_, y) in zip(axis, positions):
            a.set_label_coords(baseline, y, transform=fig.transFigure)


def export_box(fig):
    """Fit the rendered content with 0.05 in padding and an exact 180 mm width."""
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    left = (tight.x0 + tight.x1 - WIDTH_IN) / 2
    required = tight.width + 2 * PAD_IN
    if required > WIDTH_IN + .001:
        raise ValueError(f"Layout needs {required * 25.4:.2f} mm with padding; target is 180 mm.")
    return Bbox.from_extents(left, tight.y0 - PAD_IN,
                            left + WIDTH_IN, tight.y1 + PAD_IN)
