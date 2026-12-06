"""Regenerate the paper's shareable data panels with a portable layout."""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd

from case_curves import CURVES, DRAW, read_panel, verify_curves

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("HYDROCD_DATA_ROOT", ROOT.parent / "zenodo")).resolve()
SOURCE = DATA_ROOT / "source_data"
DERIVED = DATA_ROOT / "derived"
PARTS = ["u_share_pos", "l_share_pos", "r_share_pos"]
COLORS = ["#246788", "#c07940", "#98979b"]
GROUPS = ["All", "River", "Lake/Reservoir"]


def sketch_links(ax, edges, positions, selected):
    for (source, dest), active in zip(edges, selected):
        ax.annotate("", xy=positions[dest], xytext=positions[source],
                    arrowprops={"arrowstyle": "->", "color": COLORS[0] if active else ".65",
                                "linestyle": "-" if active else "--", "shrinkA": 6, "shrinkB": 6})
    for site, (x, y) in positions.items():
        ax.scatter(x, y, color=COLORS[0], s=20, zorder=3)
        ax.text(x, y - .12, str(site), ha="center", fontsize=8)
    ax.set(xlim=(-.3, 3.3), ylim=(-.35, 1.25))
    ax.set_axis_off()


def interval(ax, x, value, lo, hi, **kwargs):
    y = np.asarray(value)
    ax.errorbar(x, y, yerr=np.maximum(0, [y - np.asarray(lo), np.asarray(hi) - y]),
                fmt="o", capsize=2, **kwargs)


def ecdf(ax, values, label=None, reverse=False):
    ordered = np.sort(np.asarray(values, dtype=float))
    ranks = np.arange(1, len(ordered) + 1) / len(ordered)
    ax.step(ordered, 1 - ranks + 1 / len(ordered) if reverse else ranks, where="pre" if reverse else "post",
            label=label)


def main1(fig, axes, p):
    axes[0].imshow(plt.imread(SOURCE / p["a"].asset.iloc[0]))
    axes[0].set_axis_off()
    sites = p["b"].query("series == 'site'").set_index("station_id")
    edges = p["b"].query("series == 'direct_link'")
    segments = [[sites.loc[e.upstream_id, ["longitude", "latitude"]],
                 sites.loc[e.downstream_id, ["longitude", "latitude"]]] for e in edges.itertuples()]
    axes[1].add_collection(LineCollection(segments, colors=".55", linewidths=.32, alpha=.5))
    for kind, sub in sites.groupby("waterbody"):
        axes[1].scatter(sub.longitude, sub.latitude, s=4, marker="o" if kind == "River" else "^", label=kind)
    axes[1].autoscale()
    axes[1].set(xlabel="Longitude", ylabel="Latitude")
    axes[1].legend(fontsize=7)
    axes[2].step(p["c"].hours, p["c"]["class"], where="post")
    axes[2].axvspan(20, 40, alpha=.15, color=COLORS[1])
    axes[2].set(xlabel="Hours", ylabel="Illustrative water-quality class")
    d = p["d"].k_for_log_plot.to_numpy()
    bins = np.geomspace(1, max(84., d.max()), 17)
    axes[3].hist([d[d <= 42], d[d > 42]], bins=bins, stacked=True, color=COLORS[:2])
    axes[3].axvline(42, linestyle="--", color=".25")
    axes[3].set(xscale="log", xlabel="Minimum lag (4 h steps, zero shown at 1)", ylabel="Direct links")
    e = p["e"]
    axes[4].hist(e.duration_hours, bins=np.geomspace(8, max(e.duration_hours), 33), weights=e["count"])
    for marker in [16, 168]:
        axes[4].axvline(marker, ls="--", color=".35")
    axes[4].set(xscale="log", xlabel="Episode duration (h)", ylabel="Onsets")
    axes[5].bar(p["f"].iloc[:, 0], p["f"].sites)
    axes[5].set(xticks=range(5), xticklabels=["0", "1", "2", "3", "4+"],
                xlabel="Admissible directly connected upstream sites", ylabel="Sites")


def main2(fig, axes, p):
    a = axes[0]
    a.set_axis_off()
    coords = np.array([[.5,.93], [0,.07], [1,.07]])
    all_bins = p["a"].query("series == 'hexbin'")
    for index, group in enumerate(GROUPS):
        ax = a.inset_axes([index / 3, 0, .32, 1])
        g = all_bins[all_bins.population.eq(group)]
        border = Polygon(coords, fill=False, color=".25", lw=.7)
        ax.add_patch(border)
        points = ax.scatter(g.x, g.y, c=g["count"], s=26, marker="h", cmap="Blues",
                            norm=LogNorm(1, all_bins["count"].max()))
        points.set_clip_path(border)
        mean = p["a"].query("population == @group and series == 'mean'")
        ax.scatter(mean.x, mean.y, facecolors="white", edgecolors=".15", s=18)
        ax.set(xlim=(-.1, 1.1), ylim=(-.02, 1.02), title=group)
        for label, (x, y) in zip("ULR", coords):
            ax.text(x, y, label, ha="center", va="bottom", fontsize=8)
        ax.set_axis_off()
    b = p["b"]
    axes[1].stackplot(b.band.to_numpy(), *(b[q].to_numpy() * 100 for q in PARTS),
                      colors=COLORS, labels=list("ULR"))
    axes[1].legend()
    axes[1].set(xlabel="Equal-count band ordered by U", ylabel="Support share (%)", ylim=(0,100))
    c = p["c"]
    ref = c[c.run.eq("baseline")].iloc[0]
    x = np.arange(3)
    for shift, columns, label in [(-.18, PARTS, "Mean"),
                                   (.18, ["u_dominant_fraction", "l_dominant_fraction", "r_dominant_fraction"], "Dominant")]:
        axes[2].bar(x+shift, ref[columns].to_numpy(float)*100, yerr=c[columns].std().to_numpy()*100,
                    width=.32, color=COLORS, alpha=1 if shift < 0 else .55, label=label)
    axes[2].set(xticks=x, xticklabels=list("ULR"), ylabel="Percent")
    axes[2].legend()
    axes[3].set_axis_off()
    axes[3].set_title("d | Site 931, Wei River", loc="left")
    draw = axes[3].inset_axes([0, .57, 1, .38])
    draw_fig2d = DRAW["Fig2d"]
    draw_fig2d(draw, p["d"])
    heatmap = axes[3].inset_axes([0, .04, 1, .36])
    d = p["d"].query("row_type == 'onset'")
    matrix = np.vstack([d[PARTS].to_numpy(), d[PARTS].mean().to_numpy()])
    scales = ["Blues", "Oranges", "Greys"]
    for column, scale in enumerate(scales):
        heatmap.imshow(matrix[:, column:column+1], extent=(column-.5, column+.5, len(matrix)-.5, -.5),
                       cmap=scale, vmin=0, vmax=1, aspect="auto")
    heatmap.set(xlim=(-.5,2.5), ylim=(len(matrix)-.5,-.5), xticks=range(3), xticklabels=list("ULR"),
                yticks=[0, 5, 10, 15, len(d)], yticklabels=["1","6","11","16","Mean"],
                ylabel="Wei River CODMn onset")


def main3(fig, axes, p):
    a = p["a"].query("series == 'observed' and depth > 0")
    null = a[a.null_mean.notna()]
    axes[0].bar(a.depth, a.n_observed_at_least, color=COLORS[1], label="Observed")
    axes[0].plot(null.depth, null.null_mean, ls="--", color=".25", label="N1 permutation")
    axes[0].fill_between(null.depth.to_numpy(), null.null_q025.to_numpy().clip(.1),
                         null.null_q975.to_numpy(), alpha=.2, color=".3")
    axes[0].set(yscale="log", ylim=(1, 10000), xlabel="Chain depth (at least)", ylabel="Ending onsets")
    axes[0].legend(loc="upper right")
    rows = ["Different river", "Prefecture (city)", "Province (province-or-region, as published)",
            "First-level water-resource region"]
    b = p["b"].set_index("row").loc[rows]
    axes[1].barh(["River", "Prefecture", "Province or above", "Level 1 region"][::-1], b.pct.iloc[::-1])
    axes[1].set(xlabel="Onsets meeting support criterion (%)")
    c = p["c"]
    positions = {677:(0,1),684:(1,1),689:(2,1),715:(3,1),664:(1.5,.5),639:(1.5,0)}
    sketch_links(axes[2], zip(c.upstream, c.receiver), positions, c.selected)
    for r in c[c.selected].itertuples():
        x, y = (.10, .54) if r.receiver == 664 else (1.75, .18)
        axes[2].text(x, y,
                     f"{r.distance_km:g} km · {r.onset_spacing_hours:g}/{r.selected_lag_hours:g} h\n"
                     f"{r.selected_upstream_support_pct:.1f}% of U", fontsize=8)
    DRAW["Fig3d"](axes[3], p["d"])
    axes[3].set_title("d | Shanxi case", loc="left")


def main4(fig, axes, p):
    a = p["a"].query("series == 'onset'")
    estimates = p["a"].query("series == 'site_clustered_summary'").set_index("variable")
    names = list(estimates.index)
    x = np.arange(len(names))
    axes[0].violinplot([a[a.variable.eq(k)].u_share_pos.to_numpy() for k in names], positions=x, showextrema=False)
    interval(axes[0], x, estimates.mean_U, estimates.section_lo, estimates.section_hi, color=COLORS[0])
    axes[0].set(xticks=x, xticklabels=names, ylabel="U share")
    b = p["b"].copy()
    b["order"] = b.stratum.str.extract(r"(\d+)$").astype(int)
    for name, col, color in [("U", "U_mean", COLORS[0]), ("L", "L_mean", COLORS[1])]:
        axes[1].plot(b.order, b[col], marker="o", label=name, color=color)
    axes[1].axvspan(1,3, alpha=.12, color=".4")
    axes[1].axhline(np.average(b.U_mean, weights=b.n_sections), ls="--", color=".4")
    axes[1].legend()
    axes[1].set(xlabel="Strahler order", ylabel="Equal-site support share")
    c = p["c"].query("group_type == 'variable'")
    order = list(c.group.drop_duplicates())
    for idx, (season, g) in enumerate(c.groupby("season")):
        g = g.set_index("group").loc[order]
        shift = -.17 if idx == 0 else .17
        xx = np.arange(len(order)) + shift
        axes[2].bar(xx, g.L_minus_U, width=.32, alpha=.6, label=season)
        interval(axes[2], xx, g.L_minus_U, g.LU_lo, g.LU_hi, color=".2")
    axes[2].set_title("c | Overall and by variable", loc="left", fontweight="bold")
    axes[2].set(xticks=range(len(order)), xticklabels=order, ylabel="Paired L − U")
    axes[2].legend()
    d = p["d"].pivot(index="region", columns="variable", values="L_minus_U")
    im = axes[3].imshow(d, aspect="auto", cmap="YlGnBu", vmin=0, vmax=.4)
    axes[3].set(xticks=range(len(d.columns)), xticklabels=d.columns, yticks=range(len(d)), yticklabels=d.index)
    fig.colorbar(im, ax=axes[3], label="L − U")


def main5(fig, axes, p):
    a = p["a"]
    x = np.arange(len(a))
    axes[0].bar(x-.18, a.n_composite, width=.36, label="Composite")
    axes[0].bar(x+.18, a.n_pv, width=.36, label="Variable-specific")
    other = axes[0].twinx()
    other.scatter(x, a.pct_pv_swallowed, color=COLORS[1], zorder=4)
    other.set_ylabel("Concealed onsets (%)")
    axes[0].set(xticks=x, xticklabels=a.variable, ylabel="Onsets")
    axes[0].legend()
    DRAW["Fig5b"](axes[1], p["b"])
    axes[1].set_title("b | Liao River case", loc="left")
    c = p["c"]
    randomized = [c[c.scheme.eq(name)].attributable_frac.to_numpy()*100 for name in ("R1_uniform","R2_strahler")]
    axes[2].violinplot(randomized, showextrema=False)
    lo, median, hi = np.quantile(randomized, [.025,.5,.975], axis=1)
    interval(axes[2], [1,2], median, lo, hi)
    real = c[c.scheme.eq("observed")].attributable_frac.iloc[0]*100
    axes[2].axhline(real, ls="--", color=".4")
    axes[2].scatter(3, real, marker="D", color=COLORS[0])
    axes[2].set(xticks=[1,2,3], xticklabels=["Uniform", "Strahler", "Observed"], ylabel="Upstream geometry (%)")
    d = p["d"]
    axes[3].bar(range(len(d)), d.pct_fully_collapsed_event)
    axes[3].set(xticks=range(len(d)), xticklabels=["4 h","1 day","1 week","1 month"], ylabel="Single lag bin (%)")


def supp1(fig, axes, p):
    a = p["a"]
    names = ["AAFT", "AR1", "ARp"]
    arrays = [a[a.generator.eq(k)].L_minus_U.to_numpy()*100 for k in names]
    axes[0].violinplot(arrays, showmedians=True)
    axes[0].axhline(a[a.generator.eq("Observed")].L_minus_U.iloc[0]*100, ls="--")
    axes[0].set(xticks=[1,2,3], xticklabels=names, ylabel="Equal-site L − U (pp)")
    b = p["b"]
    control = b[b.series.eq("N1")].p2.dropna()*100
    obs = b[b.series.eq("observed_and_backward")].iloc[0]
    axes[1].violinplot(control, positions=[2], showmeans=True, showextrema=False)
    axes[1].scatter([1,3], [obs.p_admissible*100, obs.p_placebo*100])
    axes[1].set(xticks=[1,2,3], xticklabels=["Forward","N1","Backward"], ylabel="Depth ≥2 (%)")


def supp3(fig, axes, p):
    for name, sub in p["a"].groupby("waterbody"):
        axes[0].step(sub.excess_steps, sub.fraction*100, where="mid", label=name)
    for name, sub in p["b"].groupby("waterbody"):
        axes[1].step(sub.excess_steps, sub.ecdf*100, where="post", label=name)
    for ax, yl in zip(axes, ["Frequency (%)", "Cumulative frequency (%)"]):
        ax.legend()
        ax.set(xlabel="Selected lag minus minimum (steps)", ylabel=yl)


def supp4(fig, axes, p):
    a = p["a"]
    labels = ["Nearest admissible", "Minimum distance", "Prewhitened correlation"]
    axes[0].errorbar(a.mean_paired_difference, range(3),
                     xerr=[a.mean_paired_difference-a.ci_low, a.ci_high-a.mean_paired_difference], fmt="o", capsize=2)
    axes[0].set(yticks=range(3), yticklabels=labels, xlabel="Fixed minus learned normalized rank")
    axes[0].axvline(0, color=".5", ls="--", linewidth=.8)
    axes[0].invert_yaxis()
    b = p["b"]
    left = np.zeros(len(b))
    for column, color, label in zip(["learned_better","tie","learned_worse"], COLORS, ["Better","Tie","Worse"]):
        values = b[column]/b.n*100
        axes[1].barh(range(3), values, left=left, label=label, color=color)
        left += values
    axes[1].set(yticks=range(3), yticklabels=labels, xlabel="Onsets (%)")
    axes[1].invert_yaxis()
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3)
    c = p["c"]
    diffs = c[c.series.eq("discordant_event")].delta_rank
    axes[2].hist(diffs, bins=np.linspace(-1., 1., 41))
    axes[2].axvline(diffs.mean(), ls="--")
    band = c[c.series.eq("site_clustered_interval")].iloc[0]
    axes[2].axvspan(band.ci_low, band.ci_high, alpha=.2)
    axes[2].set(xlabel="Nearest admissible minus learned", ylabel="Discordant onsets")


def supp5(fig, axes, p):
    for name, label in [("single_link_lead_h","Single link"),("cum_lead_max_h","Cumulative chain")]:
        ecdf(axes[0], p["a"][name], label)
    axes[0].legend()
    axes[0].set(xlabel="Onset interval (h)", ylabel="Cumulative fraction")
    b = p["b"][["single_link_lead_h","cum_lead_max_h"]].to_numpy()
    axes[1].add_collection(LineCollection([[(0,row[0]),(1,row[1])] for row in b], alpha=.09))
    axes[1].plot([0,1], np.median(b, axis=0), color=COLORS[1], marker="o")
    axes[1].autoscale()
    axes[1].set(xticks=[0,1], xticklabels=["Single link","Cumulative"], ylabel="Onset interval (h)")
    ecdf(axes[2], p["c"].top1_u_share, reverse=True)
    axes[2].axvline(.6, ls="--")
    axes[2].set(xlabel="Maximum corridor support fraction", ylabel="Survival fraction")
    axes[3].hist(p["d"].top1_u_share, bins=np.linspace(0,1,31))
    axes[3].axvline(.6, ls="--")
    axes[3].set(yscale="log", xlabel="Maximum corridor support fraction", ylabel="Onsets")


def supp6(fig, axes, p):
    a = p["a"]
    for name, color in [("random", COLORS[0]), ("stratified", COLORS[1])]:
        g = a[a.scheme.eq(name)].groupby("p").attributable_frac_all
        mean = g.mean()*100
        axes[0].plot(mean.index.to_numpy()*100, mean.to_numpy(), label=name, color=color)
        axes[0].fill_between(mean.index.to_numpy()*100, g.quantile(.05).to_numpy()*100,
                             g.quantile(.95).to_numpy()*100, color=color, alpha=.15)
    axes[0].axhline(a[a.scheme.eq("baseline")].attributable_frac_all.iloc[0]*100, ls="--")
    axes[0].legend()
    axes[0].set(xlabel="Sites withdrawn (%)",
                ylabel="Retained-site onsets with an\nadmissible upstream site (%)")
    b = p["b"]
    axes[1].plot(b["rank"], b.cumulative_share*100)
    axes[1].set(xlabel="Sole-witness site rank", ylabel="Cumulative affected onsets (%)")


def supp7(fig, axes, p):
    a = p["a"]
    palette = dict(zip(PARTS, COLORS))
    for part, shade in palette.items():
        axes[0].plot(range(len(a)), a[part]*100, marker="o", color=shade, label=part[0].upper())
    axes[0].legend()
    axes[0].set(ylabel="Own-population mean share (%)")
    metrics = [("b", "excess", "Excess vs N1 (pp)"),
               ("c", "fwd_minus_bwd", "Forward − backward (pp)"), ("d", "dU", "Flood − dry U (pp)")]
    for ax, (key, column, label) in zip(axes[1:], metrics):
        d = p[key].set_index("run").loc[a.run]
        interval(ax, range(len(d)), d[column]*100, d[column+"_lo"]*100, d[column+"_hi"]*100)
        ax.axhline(0, ls="--", color=".5")
        ax.set(ylabel=label)
    for ax in axes:
        ax.set(xticks=range(len(a)), xticklabels=a.run)
        ax.tick_params(axis="x", rotation=35)


RENDER = {
    "Fig1": (6, main1), "Fig2": (4, main2), "Fig3": (4, main3), "Fig4": (4, main4), "Fig5": (4, main5),
    "Supplementary_Fig1": (2, supp1), "Supplementary_Fig3": (2, supp3), "Supplementary_Fig4": (3, supp4),
    "Supplementary_Fig5": (4, supp5), "Supplementary_Fig6": (2, supp6), "Supplementary_Fig7": (4, supp7),
}


def render(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    verified = verify_curves(SOURCE)
    curves = {name: read_panel(SOURCE, name) for name in CURVES}
    for name, (count, draw) in RENDER.items():
        letters = [chr(ord("a") + i) for i in range(count)]
        ordinary = [letter for letter in letters if name + letter not in curves]
        data = pd.read_excel(SOURCE / f"{name}.xlsx", sheet_name=ordinary, engine="openpyxl")
        data.update({letter: curves[name + letter] for letter in letters if name + letter in curves})
        fig, axes = plt.subplots((count + 1)//2, 2, figsize=(10, 3.8*((count + 1)//2)), squeeze=False)
        for letter, ax in zip(letters, axes.flat):
            ax.set_title(letter, loc="left", fontweight="bold")
        for ax in list(axes.flat)[count:]:
            ax.set_visible(False)
        draw(fig, list(axes.flat), data)
        fig.suptitle(name.replace("_", " ") + " | shareable Source Data")
        fig.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(output_dir / f"{name}.{fmt}", dpi=160)
        plt.close(fig)
        print(f"PASS {name} ({count} sheets)")
    for name, frame in curves.items():
        fig, ax = plt.subplots(figsize=(9, 3))
        DRAW[name](ax, frame)
        ax.set_title(f"{name} | observed series", loc="left")
        fig.tight_layout()
        fig.savefig(output_dir / f"{name}_curve.png", dpi=180)
        plt.close(fig)
        print(f"PASS {name} ({sum(verified[name]['points_by_station'].values())} observations)")
    supplement = plt.imread(SOURCE / "Supplementary_Fig2.png")
    print(f"PASS Supplementary_Fig2 frozen schematic asset ({supplement.shape[1]} x {supplement.shape[0]})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    render(parser.parse_args().output)
