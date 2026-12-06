"""Supplementary Fig. 2 | HydroCD architecture and two-stage training.

The schematic follows Supplementary Texts 29–33 and the stepwise tracing
methods. The frozen Stage 1 module supplies the structure to both downstream
branches. Only the event branch computes L/U/R support shares.
"""
from __future__ import annotations

from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.path import Path

from sf_common import BLUE, GRAY, INK, ORANGE, S, W_MM, add_heading, finish, new_fig
from publication_layout import slot_axes


HEIGHT_MM = 166
PANEL_WIDTH = 80
LEFT, RIGHT = 7, 96
TOP, BOTTOM = 86, 7
TOP_HEIGHT, BOTTOM_HEIGHT = 72, 69

SUBTLE = "#52616B"
RULE = "#CBD5DB"
FRAME = "#A7B4BC"
LIGHT = "#F5F7F8"
BLUE_LIGHT = "#EDF5FA"
ORANGE_LIGHT = "#FCF3E9"


def label(ax, x, y, content, *, align="left", size=S.FS_ANNOT, color=INK,
          bold=False):
    ax.text(x, y, content, ha=align, va="center", fontsize=size, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.15, zorder=5)


def box(ax, x, y, width, height, *, fill=LIGHT, edge=RULE, dashed=False):
    ax.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor=edge,
                           linewidth=0.65, linestyle=(0, (4, 3)) if dashed else "-",
                           zorder=0))


def arrow(ax, start, end, *, color=SUBTLE, bend=0, trim=0, lw=0.8):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8,
                                 connectionstyle=f"arc3,rad={bend}", shrinkA=trim,
                                 shrinkB=trim, color=color, linewidth=lw, zorder=3))


def route(ax, points, *, color=SUBTLE):
    ax.add_patch(FancyArrowPatch(path=Path(points), arrowstyle="-|>", mutation_scale=8,
                                 color=color, linewidth=0.8, zorder=3))


def station(ax, xy, symbol, *, missing=False, radius=3.35, color=BLUE):
    edge = FRAME if missing else color
    ax.add_patch(Circle(xy, radius, facecolor=LIGHT if missing else "white",
                        edgecolor=edge, linewidth=0.95, zorder=4,
                        linestyle=(0, (2, 1.6)) if missing else "-"))
    label(ax, *xy, symbol, align="center", size=S.FS_AXIS, color=SUBTLE if missing else color)


def hydrological_admissibility(ax):
    label(ax, 0, 69.2, "Directed river network", bold=True)
    arrow(ax, (57, 69.2), (62, 69.2), color=BLUE)
    label(ax, 64, 69.2, "Water flow", size=7.5, color=SUBTLE)

    physical = [(8, 61), (8, 50), (36, 55.5), (69, 55.5)]
    effective = [(8, 31), (8, 20), (36, 25.5), (69, 25.5)]
    links = [(0, 2), (1, 2), (2, 3)]
    symbols = [r"$u_1$", r"$u_2$", r"$v$", r"$w$"]

    for src, dst in links:
        a, b = physical[src], physical[dst]
        ax.plot(*zip(a, b), color=BLUE_LIGHT, lw=5, solid_capstyle="round", zorder=1)
        arrow(ax, a, b, color=BLUE, trim=9.7, lw=1.15)
    for xy, symbol in zip(physical, symbols):
        station(ax, xy, symbol)

    ax.hlines(44.3, 0, PANEL_WIDTH, colors=RULE, lw=0.65)
    label(ax, 0, 41, r"Effective graph $E_t$", bold=True)
    label(ax, PANEL_WIDTH, 41, r"Observation missing at $v$", align="right", color=SUBTLE)
    label(ax, 0, 37.2, "Dynamic bridge uses summed travel time", size=7.6, color=SUBTLE)
    for src, dst in links:
        ax.plot(*zip(effective[src], effective[dst]), color=FRAME, lw=0.85,
                linestyle=(0, (2.2, 2.2)), zorder=1)
    for src, bend in [(0, -0.21), (1, 0.21)]:
        arrow(ax, effective[src], effective[3], color=BLUE, bend=bend, trim=9.7, lw=1.15)
    for idx, (xy, symbol) in enumerate(zip(effective, symbols)):
        station(ax, xy, symbol, missing=idx == 2)

    label(ax, 0, 13.5, r"Feasible lag $[k_{\min},\,42]$", bold=True)
    label(ax, PANEL_WIDTH, 13.5, r"Feasibility mask $F$", align="right", color=SUBTLE)
    x_start, x_min, x_max = 6, 27, 74
    y = 8.7
    ax.hlines(y, x_start, x_max, colors=RULE, lw=1.0)
    ax.hlines(y, x_min, x_max, colors=BLUE, lw=3.0)
    ax.vlines([x_start, x_min, x_max], y - 1.1, y + 1.1, colors=[FRAME, BLUE, BLUE],
              lw=0.85)
    for x, tick in [(x_start, "0"), (x_min, r"$k_{\min}$"), (x_max, "42")]:
        label(ax, x, 5.45, tick, align="center", size=7.6)
    label(ax, 40, 1.5, "4 h bins · 168 h maximum per edge", align="center", color=SUBTLE)


def dynamic_structure(ax):
    box(ax, 0, 62, 80, 10)
    label(ax, 40, 68.4, "9 water-quality variables on a 4 h grid", align="center", bold=True)
    label(ax, 40, 64.8, r"Historical sequences + missingness mask $m$",
          align="center", color=SUBTLE)
    arrow(ax, (40, 62), (40, 59))

    box(ax, 15, 52, 50, 7, fill=BLUE_LIGHT)
    label(ax, 40, 55.5, "RNN temporal encoding (GRU)", align="center", bold=True)
    arrow(ax, (40, 52), (40, 49))

    box(ax, 0, 36, 80, 13, fill=BLUE_LIGHT)
    label(ax, 40, 46.6, r"Dual-path sparse GCN on $E_t$", align="center", bold=True)
    ax.plot([22, 22, 58, 58], [42.2, 44.1, 44.1, 42.2], color=BLUE, lw=0.7)
    for x, name in [(22, "Path 1"), (58, "Path 2")]:
        box(ax, x - 14, 37.6, 28, 4.6, fill="white")
        label(ax, x, 39.9, name, align="center", color=BLUE, size=7.6)
    ax.plot([22, 22, 58, 58], [37.6, 35, 35, 37.6], color=BLUE, lw=0.7)
    arrow(ax, (51.5, 35), (51.5, 33))

    box(ax, 0, 24, 41, 9)
    label(ax, 20.5, 28.5, "Masked spatiotemporal\nattention prior", align="center", bold=True)
    arrow(ax, (41, 28.5), (45, 28.5))
    box(ax, 45, 24, 13, 9)
    label(ax, 51.5, 28.5, "MLP", align="center", bold=True)
    arrow(ax, (58, 28.5), (62, 28.5))
    box(ax, 62, 24, 18, 9)
    label(ax, 71, 30.9, "Logit", align="center", size=7.2, color=SUBTLE)
    label(ax, 71, 26.6, r"$\ell_{ijk}(t)$", align="center")
    route(ax, [(71, 24), (71, 21.8), (20, 21.8), (20, 19.7)])
    route(ax, [(63, 21.8), (63, 19.7)])

    box(ax, 0, 8, 41, 11.7)
    label(ax, 20.5, 17.1, "Training", align="center", bold=True)
    label(ax, 20.5, 13.5, "Gumbel-sigmoid relaxation", align="center")
    label(ax, 20.5, 10, r"$\times$ feasibility mask $F$", align="center", size=7.6)
    box(ax, 45, 7, 35, 12.7, fill=BLUE_LIGHT)
    label(ax, 62.5, 17.1, "Inference", align="center", bold=True)
    label(ax, 62.5, 12.4, r"$B_{ijk}(t)=\mathbf{1}\{\ell_{ijk}(t)>0\}\times F$",
          align="center", size=7.6)

    label(ax, 0, 6.1, "Stage 1 loss", size=7.3, bold=True)
    label(ax, 0, 3.3, "Reconstruction + 0.1 Sparsity", size=7.3, color=SUBTLE)
    label(ax, 0, 0.5, "+ Acyclicity (zero lag)", size=7.3, color=SUBTLE)
    arrow(ax, (63, 7), (63, 5.15), color=BLUE)
    box(ax, 45, 0.2, 35, 4.95, fill=BLUE_LIGHT)
    label(ax, 62.5, 2.69, "Freeze Stage 1 module", align="center", size=7.5, color=BLUE, bold=True)


def support_decomposition(ax):
    box(ax, 0, 58, 40, 11)
    label(ax, 20, 63.5, "Measured standardized\nwater-quality sequences",
          align="center", bold=True)
    label(ax, 42.5, 63.5, "+", align="center", color=SUBTLE)
    box(ax, 45, 58, 35, 11, fill=BLUE_LIGHT)
    label(ax, 62.5, 63.5, "Frozen discrete structure\n" + r"$B_{ijk}(t)$",
          align="center", bold=True)

    for x, title, equation, edge, fill in [
        (0, "Local persistence", r"$L=X_j(t-1)$", ORANGE, ORANGE_LIGHT),
        (27.5, "Upstream support", r"$U=M/(W+\varepsilon)$", BLUE, BLUE_LIGHT),
        (55, "Residual support", r"$R=Y-L-U$", GRAY, LIGHT),
    ]:
        box(ax, x, 42.5, 25, 11.5, fill=fill, edge=edge)
        label(ax, x + 12.5, 50.4, title, align="center", bold=True, size=7.7)
        label(ax, x + 12.5, 45.8, equation, align="center")
    ax.plot([12.5, 67.5], [56, 56], color=SUBTLE, lw=0.8)
    ax.vlines([20, 62.5], 56, 58, colors=SUBTLE, lw=0.8)
    for center in (12.5, 40, 67.5):
        arrow(ax, (center, 56), (center, 54))
    label(ax, 40, 38.3, "Sign-align, clamp at zero and normalize", align="center", color=SUBTLE)
    label(ax, 40, 34.5, r"$L$, $U$ and $R$ support shares", align="center", bold=True)
    arrow(ax, (40, 32.5), (40, 30))

    box(ax, 0, 20.5, 80, 9.5, fill=BLUE_LIGHT)
    label(ax, 40, 27.2, "Select receiving onsets", align="center", bold=True)
    label(ax, 40, 23.6, r"Upstream-dominant or upstream share $U\geq 0.30$", align="center")
    label(ax, 40, 16.6, "River link · same variable · feasible onset lag",
          align="center", color=SUBTLE)

    xs = [10, 40, 70]
    for start, end in zip(xs, xs[1:]):
        arrow(ax, (start, 9.2), (end, 9.2), color=BLUE, trim=9, lw=1.05)
    for x, symbol in zip(xs, [r"$u_1$", r"$v$", r"$w$"]):
        station(ax, (x, 9.2), symbol, radius=3.05)
    label(ax, 40, 2.4, "Recursively link onsets across stations", align="center", bold=True)


def separate_forecasting(ax):
    box(ax, 0, 0, 80, 69, fill="#FCFCFD", edge=FRAME, dashed=True)
    inputs = [(4, "7 Pangu-Weather\nfields"), (28, "5 static\nsite attributes"),
              (52, "Frozen structure\nmodule")]
    for x, description in inputs:
        box(ax, x, 54, 23, 11, fill="white")
        label(ax, x + 11.5, 59.5, description, align="center", size=7.5, bold=True)
        ax.plot([x + 11.5, x + 11.5, 40], [54, 50, 50], color=SUBTLE, lw=0.75)
    arrow(ax, (40, 50), (40, 47))

    box(ax, 12, 36, 56, 11)
    label(ax, 40, 43.3, "Monotonic quantile forecasting head", align="center", bold=True)
    label(ax, 40, 39.4, "Pinball loss", align="center", color=SUBTLE)
    arrow(ax, (40, 36), (40, 32))

    x = [16, 24, 33, 44, 54]
    low = [21.5, 20.0, 18.5, 17.4, 16.2]
    mid = [21.5, 22.0, 22.8, 23.0, 23.6]
    high = [21.5, 24.0, 26.0, 28.1, 29.7]
    ax.fill_between(x, low, high, color=BLUE_LIGHT, linewidth=0)
    ax.plot(x, low, x, high, color=FRAME, lw=0.9)
    ax.plot(x, mid, color=SUBTLE, lw=1.05)
    for y, q in [(low[-1], "10th"), (mid[-1], "50th"), (high[-1], "90th")]:
        label(ax, 57, y, q, size=7.7, color=SUBTLE)
    label(ax, 40, 12.1, "6 × 4 h forecast steps", align="center", color=SUBTLE)
    label(ax, 40, 5.5, "Trained separately; does not define L, U or R support shares",
          align="center", size=6.5, color="#7D858A")



def build_figure():
    fig = new_fig(HEIGHT_MM)
    panels = []
    for x, y, height in [(LEFT, TOP, TOP_HEIGHT), (RIGHT, TOP, TOP_HEIGHT),
                         (LEFT, BOTTOM, BOTTOM_HEIGHT), (RIGHT, BOTTOM, BOTTOM_HEIGHT)]:
        ax = slot_axes(fig, [x / W_MM, y / HEIGHT_MM,
                             PANEL_WIDTH / W_MM, height / HEIGHT_MM])
        ax.set(xlim=(0, PANEL_WIDTH), ylim=(0, height))
        ax.axis("off")
        panels.append(ax)
    a, b, c, d = panels
    hydrological_admissibility(a)
    dynamic_structure(b)
    support_decomposition(c)
    separate_forecasting(d)

    for ax, letter, title in zip(panels, "abcd", [
        "Hydrological admissibility",
        "Stage 1 structure learning",
        "Event support and tracing",
        "Stage 2 forecasting head",
    ]):
        add_heading(fig, ax, letter, title)
    return fig


def main():
    finish(build_figure(), "SF2")


if __name__ == "__main__":
    main()
