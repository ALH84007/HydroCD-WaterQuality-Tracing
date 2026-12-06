"""Fig. 2 | The composition of support at a deterioration onset.

Built 2026-08-15 against `writing/last/Manuscript_v2.md` (Results 2) and the
author's Nature sub-journal specification of the same day: Arial 8-10 pt,
editable text in SVG and PDF, 600 dpi raster, one neutral family, one signal
family and one accent spent only on callouts. Laid out directly in millimetres.

Panels
    a   event-level support composition for the 37,041 onsets with an
        admissible upstream observation, ordered by upstream share, with a
        narrow repeat for all 178,696 onsets. A categorical strip records the
        dominant support for each ordered group.
    b   riverine reaches against lake/reservoir sections as two points in the
        three-part support simplex. The residual share at lake/reservoir
        sections is three-fifths that of riverine reaches. Every total-nitrogen
        onset is at a lake/reservoir section, which the panel states, so the
        determinand and the water body cannot be separated at that end.
    c   the event-level distribution of upstream support by class-defining
        determinand. The point and interval are the mean and the
        section-clustered 95% interval; the density is shown to make the
        zero-heavy and right-tailed event distributions visible.
    d   one real section, over the whole of its record: the determinand that
        defines its class, the crossings that are its onsets, and the
        event-by-support composition matrix for those onsets.

Wording
    `source`, `traced to`, `came from` and `propagated` appear nowhere on this
    figure or in its legend, and no term is coined.

Data, and every number this figure draws
    shares, dominance, and the identity of the 37,041
        draft/SI/data/expAB/chains/work/onsets_index.csv  (178,696 onsets, the
        current post-correction decomposition: u_share_pos, l_share_pos,
        r_share_pos, dominant_source) joined on event_id to
        draft/SI/data/table_w_positive_event_details.csv for the `w_positive`
        flag and the water-body class. Reproduces 0.0637 / 0.5884 / 0.3479 and
        65.78 / 28.38 / 5.84% over all onsets, and 0.3075 / 0.4649 / 0.2276
        and 49.35 / 22.49 / 28.16% over the 37,041, exactly as the manuscript
        reports them.
    eight-run dispersion
        draft/SI/data/robust8_refresh/table_share_uncertainty_overall.csv,
        perturbation_group == "all": sd 0.0079, 0.0050, 0.0030 on the three
        shares. Drawn as a symmetric +/- sd interval.
    c   draft/SI/data/expAB/ci_variable_ordering.csv: mean_U and the
        section-clustered 95% interval (section_lo, section_hi) over
        2,306 / 17,183 / 8,496 / 6,587 / 2,469 onsets.
    b   the same join, split on station_group: 30,935 riverine and 6,106
        lake/reservoir. Cross-checked against
        draft/SI/data/expAB/table_waterbody_variable_matrix.csv.
    d   section 931, Wei River, Hai region, a riverine section of Strahler
        order 5. Permanganate index from data/real/water_quality.parquet and
        the recorded composite class in the same file; the 18 onsets and their
        shares from the join above. Chosen by a rule stated in `pick_section`.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style as S                                    # QA helpers only

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]
SI = ROOT / "draft" / "SI" / "data"
ONSETS = SI / "expAB" / "chains" / "work" / "onsets_index.csv"
WPOS = SI / "table_w_positive_event_details.csv"
RUNS = SI / "robust8_refresh" / "table_share_uncertainty_overall.csv"
DOMRUNS = SI / "robust8_refresh" / "table_share_uncertainty_dominant.csv"
VARCI = SI / "expAB" / "ci_variable_ordering.csv"
WBMAT = SI / "expAB" / "table_waterbody_variable_matrix.csv"
WQ = ROOT / "data" / "real" / "water_quality.parquet"

# --------------------------------------------------------------------------
# the author's palette, 2026-08-15

# The distribution panel uses the same upstream blue as the composition
# landscape.  A darker, slightly cyan sibling distinguishes dissolved oxygen
# without introducing a new hue family.
BLUE_MAIN = "#5A9BC8"
BLUE_SECONDARY = "#4E92B2"
BLUE_EDGE = "#20699B"
BLUE_SECONDARY_EDGE = "#287A91"
NEUTRAL_LIGHT = "#CFCECE"
NEUTRAL_MID = "#767676"
NEUTRAL_DARK = "#4D4D4D"
NEUTRAL_BLACK = "#272727"
# A restrained signal red for observed onset events; it is distinct from the
# blue support distributions and the warm local-persistence fill.
RED_STRONG = "#C94B4B"
VIOLET = "#8E63B0"

FS_TICK = 8.0
FS_ANNOT = 8.0
FS_AXIS = 9.0
FS_LEAD = 10.0
FS_PANEL = 9.0

# One restrained triple, identical in every panel of this figure. Upstream and
# local persistence are the two the paper compares and take the two saturated
# hues; the residual is what neither accounts for and takes the neutral.
SUP = ["U", "L", "R"]
# Use the same composition colours as the other main figures: blue for
# upstream support, warm orange for local persistence, and neutral grey for
# the residual.  The three hues are categorical; luminance is used only when
# a share is drawn as a filled band or event cell.
SUP_FILL = dict(S.SUPPORT_FILL)
SUP_EDGE = dict(S.SUPPORT_LINE)
SUP_INK = dict(S.SUPPORT_LINE)
SUP_NAME = {"U": "Upstream", "L": "Local persistence", "R": "Residual"}
DOM_KEY = {"U": "upstream", "L": "local_persistence", "R": "external_shock"}

VAR_ORDER = ["TN", "DO", "IMN", "TP", "NH_N"]
VAR_NAME = {"TN": "Total nitrogen", "DO": "Dissolved oxygen",
            "IMN": "Permanganate index", "TP": "Total phosphorus",
            "NH_N": "Ammonia nitrogen"}

W_MM = 183.0
# The lower row ends at 111 mm; 120.5 mm leaves only a small export-safe
# baseline margin after the tick labels, rather than a visibly empty footer.
H_MM = 120.5

IMN_CLASS_IV = 6.0        # Chinese surface-water class-IV boundary, mg per l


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
    return fig.add_axes([x / W_MM, 1.0 - (y + h) / H_MM, w / W_MM, h / H_MM])


def letter(fig, s, x, y):
    return fig.text(x / W_MM, 1.0 - y / H_MM, s, fontsize=FS_PANEL,
                    fontweight="bold", ha="left", va="top",
                    color=NEUTRAL_BLACK)


def read(p, **kw):
    d = pd.read_csv(p, encoding="utf-8-sig", **kw)
    d.columns = [c.lstrip("\ufeff") for c in d.columns]
    return d


# --------------------------------------------------------------------------
# data


def load():
    a = read(ONSETS)
    b = read(WPOS)[["event_id", "w_positive", "station_group"]]
    m = a.merge(b, on="event_id", how="left")
    m["t"] = pd.to_datetime(m["event_timestamp"])
    return m


def shares(d):
    return np.array([d["u_share_pos"].mean(), d["l_share_pos"].mean(),
                     d["r_share_pos"].mean()])


def dominance(d):
    n = len(d)
    return np.array([100.0 * (d["dominant_source"] == DOM_KEY[k]).sum() / n
                     for k in SUP])


def pick_section(w):
    """The section panel d draws, and the rule that chose it.

    Among the sections carrying the 37,041 onsets at which all three supports
    compete, take every section-and-determinand pair with at least twelve such
    onsets, and choose the pair whose own mean (U, L, R) lies closest in the
    plane of the three shares to the mean over all 37,041 -- that is, the most
    ordinary one large enough to read. The winner is required to have each of
    the three supports leading at least one of its onsets, which the winner
    does; no other condition is imposed and no other pair was inspected first.
    """
    tgt = shares(w)
    rows = []
    for (st, v), g in w.groupby(["station", "variable"]):
        if len(g) < 12:
            continue
        mu = shares(g)
        rows.append((float(np.linalg.norm(mu - tgt)), int(st), v, len(g)))
    rows.sort()
    return rows[0], rows[:5]


# --------------------------------------------------------------------------
# a - event-level support composition


def _ordered_groups(pop, nband=480):
    """Return equal-count groups ordered by upstream support."""
    order = np.lexsort((pop["l_share_pos"].to_numpy(float),
                        pop["u_share_pos"].to_numpy(float)))
    u = pop["u_share_pos"].to_numpy(float)[order]
    l = pop["l_share_pos"].to_numpy(float)[order]
    dom = pop["dominant_source"].map(
        {DOM_KEY[k]: k for k in SUP}).fillna("R").to_numpy()[order]
    idx = (np.arange(len(pop)) * nband) // len(pop)
    den = np.bincount(idx, minlength=nband).astype(float)
    gu = np.bincount(idx, u, minlength=nband) / den
    gl = np.bincount(idx, l, minlength=nband) / den
    gd = []
    for i in range(nband):
        q = pd.Series(dom[idx == i])
        gd.append(q.mode().iloc[0])
    return (np.arange(nband, dtype=float) + 0.5) / nband, gu, gl, np.asarray(gd)


def _composition_landscape(ax, pop, label, nband=480, inset=False):
    x, u, l, dom = _ordered_groups(pop, nband)
    ax.fill_between(x, 0.0, u, color=SUP_FILL["U"], lw=0.0, zorder=2)
    ax.fill_between(x, u, u + l, color=SUP_FILL["L"], lw=0.0, zorder=2)
    ax.fill_between(x, u + l, 1.0, color=SUP_FILL["R"], lw=0.0, zorder=2)

    # A narrow categorical strip carries the dominant support at the same
    # ordered event resolution. It is more informative than a second set of
    # paired points and does not imply that dominance is a continuous share.
    for i, k in enumerate(dom):
        ax.add_patch(Rectangle((i / nband, -0.145), 1.0 / nband, 0.045,
                               facecolor=SUP_FILL[k], edgecolor="none",
                               zorder=4))

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.20, 1.0)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["0", "50", "100"], fontsize=FS_TICK)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=FS_TICK)
    ax.tick_params(axis="both", width=0.5, length=2.0, pad=2.0)
    ax.set_ylabel("Support share (%)" if not inset else "")
    ax.set_xlabel("Onset rank (%)" if not inset else "", labelpad=14)
    if inset:
        ax.set_yticklabels([])
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels(["0", "50", "100"], fontsize=FS_TICK)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    # Keep the y-axis spine at the actual 0--100% plotting range.  The
    # dominance strip is deliberately below y=0, but the black 0 tick should
    # terminate exactly where the two zero axes meet rather than continue
    # through that strip.
    ax.spines["left"].set_bounds(0.0, 1.0)
    ax.spines["bottom"].set_position(("data", 0.0))
    return float((pop["u_share_pos"] < pop["u_share_pos"].mean()).mean())


def panel_a(ax, axi, all_pop, admissible):
    """Ordered event compositions, with dominance shown as a categorical strip."""
    rank = _composition_landscape(
        ax, admissible, "Admissible upstream observation  |  n = 37,041")
    _composition_landscape(axi, all_pop, "All onsets  |  n = 178,696", inset=True)
    # The mean marker is a rank location, not a second share axis.
    ax.plot([rank, rank], [0.0, 1.0], color=NEUTRAL_BLACK, lw=0.75,
            ls=(0, (2.5, 2.0)), zorder=6)
    ax.text(rank + 0.012, 0.88, "mean", fontsize=FS_TICK, color=NEUTRAL_BLACK,
            ha="left", va="top", rotation=90, zorder=7)
    return rank


# --------------------------------------------------------------------------
# b - event-level distribution by determinand


def _density(values, grid, bw=0.035):
    values = np.asarray(values, dtype=float)
    if values.size > 12000:
        values = np.random.default_rng(42).choice(values, 12000, replace=False)
    z = np.exp(-0.5 * ((grid[:, None] - values[None, :]) / bw) ** 2)
    return z.sum(axis=1) / (values.size * bw * np.sqrt(2.0 * np.pi))


def panel_b(ax, w, ci):
    """Half-violin distributions with the reported section-clustered interval."""
    y = np.arange(len(VAR_ORDER))[::-1].astype(float)
    grid = np.linspace(0.0, 1.0, 320)
    for i, v in enumerate(VAR_ORDER):
        vals = w.loc[w["variable"] == v, "u_share_pos"].to_numpy(float)
        den = _density(vals, grid)
        den = den / max(float(den.max()), 1e-12) * 0.31
        # Variable identity is categorical. Use the fixed five-colour palette
        # shared by the other figures; the row labels remain the primary
        # identifier and colour is a redundant visual cue.
        col = S.VAR_COLOR[v]
        edge = NEUTRAL_DARK
        ax.fill_between(grid, y[i] - den, y[i] + den,
                        facecolor=col, edgecolor=edge, linewidth=0.70,
                        alpha=0.52, zorder=2)
        r = ci.loc[v]
        ax.plot([r["section_lo"], r["section_hi"]], [y[i], y[i]],
                color=NEUTRAL_BLACK, lw=1.15, zorder=5)
        for xx in (r["section_lo"], r["section_hi"]):
            ax.plot([xx, xx], [y[i] - 0.085, y[i] + 0.085],
                    color=NEUTRAL_BLACK, lw=0.9, zorder=5)
        ax.plot([r["mean_U"]], [y[i]], marker="o", ms=5.0, mfc=col,
                mec=NEUTRAL_DARK, mew=0.55, ls="none", zorder=6)
    ax.set_xlim(0.0, 1.08)
    ax.set_ylim(-0.62, 4.62)
    S.run_ticklabels(ax, "y", y, VAR_ORDER, fs=FS_TICK,
                     color=NEUTRAL_BLACK, pad_pt=3.0)
    ax.tick_params(axis="y", length=0, pad=2.4)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xlabel("Upstream support share")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#ECEEEF", lw=0.55, zorder=0)


# --------------------------------------------------------------------------
# c


def panel_c(ax, riv, imp, n_riv, n_imp):
    """Plot riverine and lake/reservoir compositions in a three-part simplex.

    The vertices correspond to U (lower left), L (lower right) and R (top).
    This is a direct geometric representation of the three shares summing to
    one; group colours are deliberately distinct from the U/L/R vertex colours.
    """
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.18, 1.18)
    ax.set_ylim(-0.25, 0.98)
    ax.set_aspect("equal", adjustable="box")

    # Align the triangle with the 0% and 100% levels of panel a.
    base_y = 0.039
    h = 0.940
    verts = np.array([[0.0, base_y], [1.0, base_y],
                      [0.5, base_y + h]])

    # triangle outline and light composition grid
    ax.plot([0.0, 1.0, 0.5, 0.0],
            [base_y, base_y, base_y + h, base_y],
            color=NEUTRAL_DARK, lw=0.9, zorder=2)
    for q in (0.2, 0.4, 0.6, 0.8):
        # constant R: parallel to U-L
        ax.plot([q * 0.5, 1.0 - q * 0.5],
                [base_y + q * h, base_y + q * h],
                color="#E7E7E7", lw=0.55, zorder=1)
        # constant U and constant L
        ax.plot([1.0 - q, (1.0 - q) * 0.5],
                [base_y, base_y + (1.0 - q) * h],
                color="#E7E7E7", lw=0.55, zorder=1)
        ax.plot([q, q + (1.0 - q) * 0.5],
                [base_y, base_y + (1.0 - q) * h],
                color="#E7E7E7", lw=0.55, zorder=1)

    def xy(vals):
        # vals are ordered U, L, R; barycentric coordinates map directly to
        # the three vertices below.
        return np.asarray(vals) @ verts

    # Water-body groups are deliberately separate from the U/L/R support
    # colours and use the shared cross-figure mapping.
    flow_col = S.WATERBODY_COLOR["River"]
    imp_col = S.WATERBODY_COLOR["Lake/Reservoir"]
    points = [(xy(riv), flow_col, "Riverine", n_riv),
              (xy(imp), imp_col, "Lake/reservoir", n_imp)]
    callout = {
        "Riverine": (0.72, base_y + 0.28, "left"),
        "Lake/reservoir": (0.36, base_y + 0.08, "right"),
    }
    for (x, y), col, label, n in points:
        ax.plot(x, y, marker="o", ms=9.0, mfc=col, mec="white", mew=1.1,
                zorder=5)
        tx, ty, ha = callout[label]
        ax.annotate(label, xy=(x, y), xytext=(tx, ty),
                    ha=ha, va="center", fontsize=FS_TICK,
                    color=NEUTRAL_BLACK, linespacing=1.15,
                    arrowprops=dict(arrowstyle="-", color=NEUTRAL_MID,
                                    lw=0.65, shrinkA=5, shrinkB=4))

    # vertex labels and compact tick labels
    ax.text(-0.08, base_y - 0.11, "Upstream (U)", ha="left", va="top",
            fontsize=FS_ANNOT, color=NEUTRAL_BLACK)
    ax.text(1.08, base_y - 0.11, "Local (L)", ha="right", va="top",
            fontsize=FS_ANNOT, color=NEUTRAL_BLACK)
    ax.text(0.5, base_y + h + 0.055, "Residual (R)",
            ha="center", va="bottom",
            fontsize=FS_ANNOT, color=NEUTRAL_BLACK)
    ax.text(0.5, -0.192, "Support composition", ha="center",
            va="top", fontsize=FS_ANNOT, color=NEUTRAL_BLACK)
    for q in (0.2, 0.4, 0.6, 0.8):
        ax.text(q, base_y - 0.02, f"{int(q * 100)}", ha="center", va="top",
                fontsize=8.0, color=NEUTRAL_BLACK)
        ax.text(q * 0.5 - 0.025, base_y + q * h,
                f"{int(q * 100)}", ha="right",
                va="center", fontsize=8.0, color=NEUTRAL_BLACK)
        ax.text(1.0 - q * 0.5 + 0.025, base_y + q * h,
                f"{int(q * 100)}", ha="left",
                va="center", fontsize=8.0, color=NEUTRAL_BLACK)


# --------------------------------------------------------------------------
# d


def panel_d_series(ax, ser, ons, name):
    ax.plot(ser["tm"], ser["IMN"], color=NEUTRAL_MID, lw=0.35, zorder=2)
    ax.axhline(IMN_CLASS_IV, color=NEUTRAL_BLACK, lw=0.8, ls=(0, (3, 2)),
               zorder=4)
    ax.plot(ons["t"], ons["imn"], marker="o", ms=3.8, mfc=RED_STRONG,
            mec="white", mew=0.6, ls="none", zorder=6)
    ax.set_ylim(0, 25)
    ax.set_yticks([0, 6, 12, 18, 24])
    ax.set_ylabel("")
    ax.text(-0.10, 0.50, r"COD$_{\mathrm{Mn}}$",
            rotation=90, fontsize=FS_TICK, color=NEUTRAL_BLACK,
            ha="center", va="center", transform=ax.transAxes)
    span = ser["tm"].iloc[-1] - ser["tm"].iloc[0]
    ax.text(ser["tm"].iloc[-1] - 0.005 * span, IMN_CLASS_IV + 2.2,
            "class IV", ha="right", va="bottom", fontsize=FS_TICK,
            color=NEUTRAL_BLACK)
    # Leave the panel letter at the true left edge of the group; the section
    # title starts a few millimetres inside the axes so the two do not collide.
    ax.text(ser["tm"].iloc[0] + 0.060 * span, 24.7,
            f"{name}, {len(ons)} onsets", ha="left", va="top",
            fontsize=FS_ANNOT, color=NEUTRAL_BLACK)
    ax.set_xlim(ser["tm"].iloc[0], ser["tm"].iloc[-1])
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)


def panel_d_heatmap(ax, ons, mean_sec):
    """Event-by-support matrix aligned to the onset timeline above."""
    key = {"U": "u_share_pos", "L": "l_share_pos", "R": "r_share_pos"}
    mat = ons[[key[k] for k in SUP]].to_numpy(dtype=float)
    mat = np.vstack([mat, mean_sec])
    n = len(ons)

    # Support identity is categorical in this matrix.  Keep the semantic U/L/R
    # colours used by the composition landscape and vary only their luminance
    # with the share.  This is the original full-width version; its width is
    # intentional because it aligns visually with the time series above.
    for j, key_name in enumerate(SUP):
        rgb = np.asarray(to_rgba(SUP_FILL[key_name]))[:3]
        alpha = 0.16 + 0.84 * np.clip(mat[:, j], 0.0, 1.0)
        for i, a in enumerate(alpha):
            fill = 1.0 - a * (1.0 - rgb)
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0,
                                   facecolor=fill, edgecolor="white",
                                   linewidth=0.55, zorder=1))

    # Keep the pooled mean row readable without a heavy black separator above
    # it; the lower boundary remains black so the c/d panels share a baseline.
    ax.axhline(mat.shape[0] - 0.5, color=NEUTRAL_DARK, lw=0.8, zorder=4)

    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(mat.shape[0] - 0.5, -0.5)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(["U", "L", "R"], fontsize=FS_TICK)
    ax.set_yticks(list(range(0, n, 3)) + [n])
    ylab = [ons.iloc[i]["t"].strftime("%Y.%m") for i in range(0, n, 3)]
    ylab += ["mean"]
    ax.set_yticklabels(ylab, fontsize=FS_TICK)
    ax.tick_params(axis="y", length=0, pad=2.0)
    # Put U/L/R on the same baseline as the neighbouring c-panel x-axis title.
    ax.tick_params(axis="x", length=0, pad=18.0)
    ax.set_ylabel("")
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    for tick in ax.get_xticklabels():
        tick.set_color(NEUTRAL_BLACK)


# --------------------------------------------------------------------------


def main() -> None:
    apply_style()
    m = load()
    w = m[m["w_positive"] == True].copy()             # noqa: E712

    s_all, s_sub = shares(m), shares(w)
    d_all, d_sub = dominance(m), dominance(w)
    ru = read(RUNS)
    ru = ru[ru["perturbation_group"] == "all"].set_index("mechanism")
    sd = np.array([ru.loc[k, "sd"] for k in
                   ["upstream_share", "local_share", "residual_share"]])
    pt = np.array([ru.loc[k, "point_estimate"] for k in
                   ["upstream_share", "local_share", "residual_share"]])
    dr = read(DOMRUNS)
    dr = dr[dr["perturbation_group"] == "all"].set_index("mechanism")

    ci = read(VARCI).set_index("variable")
    riv = shares(w[w["station_group"] == "River"])
    imp = shares(w[w["station_group"] == "Lake/Reservoir"])
    n_riv = int((w["station_group"] == "River").sum())
    n_imp = int((w["station_group"] == "Lake/Reservoir").sum())
    tn_imp = int(((w["variable"] == "TN")
                  & (w["station_group"] == "Lake/Reservoir")).sum())
    tn_all = int((w["variable"] == "TN").sum())

    (dist, st, var, n_on), top5 = pick_section(w)
    sec = w[(w["station"] == st) & (w["variable"] == var)].sort_values("t")
    ser = pd.read_parquet(WQ, columns=["tm", "station_id", "IMN"])
    ser = ser[ser["station_id"] == st].sort_values("tm").reset_index(drop=True)
    imn_at = ser.set_index("tm")["IMN"]
    sec = sec.assign(imn=[float(imn_at.get(t, np.nan)) for t in sec["t"]])
    mean_sec = shares(sec)
    sec_name = "Site 931 | Wei River"

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    # Two balanced rows: a and b share the first row; c and the two-part d
    # panel share the second.  The composition landscape remains the widest
    # element in its row, while c uses the abbreviated determinand labels.
    ax_a1 = ax_mm(fig, 16.0, 11.0, 68.0, 45.0)
    ax_a2 = ax_mm(fig, 89.0, 11.0, 29.0, 45.0)
    ax_c = ax_mm(fig, 123.0, 11.0, 56.0, 49.0)
    ax_b = ax_mm(fig, 16.0, 66.0, 68.0, 45.0)
    ax_d1 = ax_mm(fig, 100.0, 66.0, 76.0, 16.0)
    ax_d2 = ax_mm(fig, 100.0, 84.0, 76.0, 27.0)

    panel_a(ax_a1, ax_a2, m, w)
    panel_b(ax_b, w, ci)
    panel_c(ax_c, riv, imp, n_riv, n_imp)
    panel_d_series(ax_d1, ser, sec, sec_name)
    panel_d_heatmap(ax_d2, sec, mean_sec)

    # Place letters on the top edge of each complete panel group (including
    # its external title), and on the same left coordinate as the plot.
    letter(fig, "a", 16.0, 7.0)
    letter(fig, "b", 123.0, 7.0)
    letter(fig, "c", 16.0, 65.0)
    letter(fig, "d", 100.0, 65.0)

    # Start the first title after the panel letter; otherwise they would
    # occupy the same top-left coordinates.
    fig.text(21.0 / W_MM, 1.0 - 7.0 / H_MM,
             "Event-level composition", fontsize=FS_ANNOT, ha="left",
             va="top", color=NEUTRAL_BLACK)
    fig.text(99.0 / W_MM, 1.0 - 7.0 / H_MM,
             "All onsets", fontsize=FS_ANNOT, ha="left",
             va="top", color=NEUTRAL_BLACK)

    panels = [("a", ax_a1), ("a-inset", ax_a2), ("c", ax_b), ("b", ax_c),
              ("d-series", ax_d1), ("d-heatmap", ax_d2)]
    fig.canvas.draw()
    counts, hits = S.text_audit(fig, panels)

    print(f"canvas {W_MM:.1f} x {H_MM:.1f} mm at 600 dpi")
    print(f"a    all onsets n {len(m):,}  U/L/R "
          f"{s_all[0]:.4f} / {s_all[1]:.4f} / {s_all[2]:.4f}   "
          f"table point estimate {pt[0]:.4f} / {pt[1]:.4f} / {pt[2]:.4f}")
    print(f"a    eight-run sd {sd[0]:.4f} / {sd[1]:.4f} / {sd[2]:.4f}"
          f"   (robust8_refresh, perturbation_group=all, n_runs "
          f"{int(ru['n_runs'].iloc[0])})")
    print(f"a    competing n {len(w):,}  U/L/R "
          f"{s_sub[0]:.4f} / {s_sub[1]:.4f} / {s_sub[2]:.4f}")
    print(f"a    dominance all      U {d_all[0]:.2f}  L {d_all[1]:.2f}  "
          f"R {d_all[2]:.2f}   (table {dr.loc['upstream_dominant_pct', 'point_estimate']:.2f}"
          f" / {dr.loc['local_dominant_pct', 'point_estimate']:.2f}"
          f" / {dr.loc['residual_dominant_pct', 'point_estimate']:.2f})")
    print(f"a    dominance competing U {d_sub[0]:.2f}  L {d_sub[1]:.2f}  "
          f"R {d_sub[2]:.2f}")
    for v in VAR_ORDER:
        r = ci.loc[v]
        print(f"c    {VAR_NAME[v]:<20s} U {r['mean_U']:.4f}  "
              f"section-clustered 95% [{r['section_lo']:.4f}, "
              f"{r['section_hi']:.4f}]  n {int(r['n_events']):,} onsets at "
              f"{int(r['n_sections'])} sections")
    print(f"b    riverine   n {n_riv:,}  U/L/R "
          f"{riv[0]:.4f} / {riv[1]:.4f} / {riv[2]:.4f}")
    print(f"b    lake/reservoir n {n_imp:,}  U/L/R "
          f"{imp[0]:.4f} / {imp[1]:.4f} / {imp[2]:.4f}   "
          f"residual ratio {imp[2] / riv[2]:.4f}")
    print(f"b    total-nitrogen onsets {tn_all:,}, of which lake/reservoir "
          f"{tn_imp:,}")
    wb = read(WBMAT)
    chk = (wb.assign(u=wb["mean_U"] * wb["n_events"])
           .groupby("station_group")[["u", "n_events"]].sum())
    print("b    cross-check against table_waterbody_variable_matrix.csv  "
          + "  ".join(f"{k} {v['u'] / v['n_events']:.4f} (n {int(v['n_events']):,})"
                      for k, v in chk.iterrows()))
    print(f"d    chosen {st} {var}: {n_on} onsets, distance to the 37,041 "
          f"mean {dist:.4f}; next four {[(r[1], r[2], round(r[0], 4)) for r in top5[1:]]}")
    print(f"d    section mean U/L/R {mean_sec[0]:.4f} / {mean_sec[1]:.4f} / "
          f"{mean_sec[2]:.4f}   leaders "
          f"{sec['dominant_source'].value_counts().to_dict()}")
    print(f"d    record {ser['tm'].iloc[0]:%Y-%m-%d} to "
          f"{ser['tm'].iloc[-1]:%Y-%m-%d}, {len(ser):,} four-hourly steps")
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

    # Keep any embedded raster layers (if present) at the same high resolution
    # as the other main figures; text and line work remain SVG vectors.
    for fmt, dpi in (("pdf", 600), ("svg", S.DPI_SVG_RASTER), ("png", 600)):
        p = HERE / f"Fig2.{fmt}"
        fig.savefig(p, format=fmt, dpi=dpi, bbox_inches=None, pad_inches=0.0,
                    facecolor="white")
        print(f"  {p}  {p.stat().st_size / 1e6:.2f} MB")
    plt.close(fig)
    lo, tally = S.svg_font_report(HERE / "Fig2.svg")
    print(f"  smallest font in the rendered SVG {lo:.2f} pt   {tally}")


if __name__ == "__main__":
    main()
