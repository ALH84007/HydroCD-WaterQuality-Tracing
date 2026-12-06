"""Shared export helpers for the rebuilt supplementary figures."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FormatStrFormatter
import numpy as np
import pandas as pd

from publication_layout import WIDTH_MM, PAD_IN, add_panel_headings, align_axis_titles, export_box

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
FIG_STYLE = ROOT / "writing" / "fig"
if str(FIG_STYLE) not in sys.path:
    sys.path.insert(0, str(FIG_STYLE))
import style as S  # noqa: E402

MM = 1.0 / 25.4
W_MM = WIDTH_MM

INK = S.INK
MUTED = S.MUTED
BLUE = S.SUPPORT_LINE["U"]
ORANGE = S.SUPPORT_LINE["L"]
GRAY = S.SUPPORT_LINE["R"]
PALE_BLUE = S.SUPPORT_FILL["U"]
PALE_ORANGE = S.SUPPORT_FILL["L"]
PALE_GRAY = S.SUPPORT_FILL["R"]
PURPLE = "#7A4EAB"
GREEN = "#4F8A5B"


def read(path: Path, **kwargs) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    d.columns = [c.lstrip("\ufeff") for c in d.columns]
    return d


def new_fig(height_mm: float):
    S.apply_style()
    # Keep the supplementary SVG/PDF text family explicit and identical to
    # the manuscript figures.  The shared style lists Arial first as the
    # sans-serif fallback, but an explicit family prevents vector editors
    # from reopening these files as a generic sans-serif.
    matplotlib.rcParams["font.family"] = ["Arial"]
    fig = plt.figure(figsize=(W_MM * MM, height_mm * MM), facecolor="white")
    return fig


def add_heading(fig, ax, letter: str, title: str):
    if not hasattr(fig, "_publication_headings"):
        fig._publication_headings = {}
    fig._publication_headings[letter] = (ax, title)


def clean_axes(ax, keep=("left", "bottom")):
    for name, spine in ax.spines.items():
        spine.set_visible(name in keep)
        spine.set_color(INK)
        spine.set_linewidth(0.6)
    ax.tick_params(colors=INK, width=0.6, length=2.4, pad=2)
    return ax


def forest(ax, rows, colors=None, xlim=None, xlabel="", zero=True,
           value_scale=1.0, value_format="{:.2f}"):
    """Draw editable horizontal estimates and confidence intervals."""
    y = np.arange(len(rows))[::-1]
    if colors is None:
        colors = [BLUE] * len(rows)
    for yy, row, col in zip(y, rows, colors):
        est = float(row["est"]) * value_scale
        lo = float(row["lo"]) * value_scale
        hi = float(row["hi"]) * value_scale
        ax.plot([lo, hi], [yy, yy], color=col, lw=1.4,
                solid_capstyle="butt", zorder=3)
        ax.plot(est, yy, "o", ms=5.2, mfc=col, mec="white", mew=0.8,
                zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=S.FS_TICK)
    ax.set_xlabel(xlabel, fontsize=S.FS_AXIS)
    if zero:
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    if value_format:
        if callable(value_format):
            ax.xaxis.set_major_formatter(FuncFormatter(value_format))
        else:
            ax.xaxis.set_major_formatter(FormatStrFormatter(value_format))
    clean_axes(ax, keep=("bottom",))
    return ax


def finish(fig, stem: str):
    """Write the editable SVG, vector PDF, and high-resolution preview."""
    headings = fig._publication_headings
    figure_id = "SF" + stem[1:] if stem.startswith("S") and stem[1:].isdigit() else stem
    rows = {"SF2": ("ab", "cd"), "SF4": ("ab", "c"),
            "SF5": ("ab", "cd"), "SF7": ("ab", "cd")}.get(figure_id, ("ab",))
    groups = {key: [ax] for key, (ax, _) in headings.items()}
    titles = {key: title for key, (_, title) in headings.items()}
    align_axis_titles(fig, groups, rows)
    add_panel_headings(fig, groups, rows, titles, ink=INK)
    bounds = export_box(fig)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", format=ext, dpi=600,
                    facecolor="white", bbox_inches=bounds, pad_inches=PAD_IN)
    plt.close(fig)


def pct(x):
    return 100.0 * np.asarray(x, dtype=float)
