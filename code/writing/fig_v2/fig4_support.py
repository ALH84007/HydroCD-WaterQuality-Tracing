"""Source helpers for Fig. 4; replaces the missing historical Fig4-2.py.

Panel-a geometry and rendering retain the archived implementation. Seasonal
estimates use the frozen baseline event table, basin-specific season windows,
at least five onsets in each season, and equal weights for paired sites.
Bootstrap: 4,000 resamples of sites, seed 20260806, matching het_analysis.py.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "writing" / "fig"
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"
sys.path.insert(0, str(FIG_DIR))
import style as S
from publication_layout import slot_axes

W_MM, H_MM = 183.0, 188.0
BASIN_FLOOD = {
    "\u73e0\u6c5f\u6d41\u57df": (4, 9), "\u4e1c\u5357\u8bf8\u6cb3": (4, 9), "\u957f\u6c5f\u6d41\u57df": (5, 10),
    "\u897f\u5357\u8bf8\u6cb3": (6, 10), "\u6dee\u6cb3\u6d41\u57df": (6, 9), "\u6d77\u6cb3\u6d41\u57df": (6, 9),
    "\u8fbd\u6cb3\u6d41\u57df": (6, 9), "\u677e\u82b1\u6c5f\u6d41\u57df": (6, 9), "\u897f\u5317\u8bf8\u6cb3": (6, 9),
    "\u9ec4\u6cb3\u6d41\u57df": (7, 10),
}
BASIN_TAG = {
    "\u957f\u6c5f\u6d41\u57df": "Yangtze", "\u73e0\u6c5f\u6d41\u57df": "Pearl", "\u6dee\u6cb3\u6d41\u57df": "Huai",
    "\u6d77\u6cb3\u6d41\u57df": "Hai", "\u9ec4\u6cb3\u6d41\u57df": "Yellow", "\u4e1c\u5357\u8bf8\u6cb3": "SE-rivers",
    "\u8fbd\u6cb3\u6d41\u57df": "Liao", "\u677e\u82b1\u6c5f\u6d41\u57df": "Songhua", "\u897f\u5357\u8bf8\u6cb3": "SW-rivers",
    "\u897f\u5317\u8bf8\u6cb3": "NW-rivers",
}


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def ax_mm(fig, x, y, width, height):
    return slot_axes(fig, [x / W_MM, 1 - (y + height) / H_MM, width / W_MM, height / H_MM])


def load_geometry(old_fig5):
    import geopandas as gpd
    from shapely.geometry import Polygon, MultiPolygon

    g = gpd.read_file(old_fig5.BASINS).to_crs(old_fig5.ALBERS)
    g["tag"] = g.basin_na_1.str.strip().map(old_fig5.SHP_TO_TAG)

    def exterior_only(geom):
        if geom.geom_type == "Polygon":
            return Polygon(geom.exterior)
        if geom.geom_type == "MultiPolygon":
            return MultiPolygon([Polygon(p.exterior) for p in geom.geoms])
        return geom

    g["geometry"] = g.geometry.map(exterior_only)
    return g


def map_limits(g, extra_right=0.0):
    b = g.total_bounds
    dx, dy = b[2] - b[0], b[3] - b[1]
    return ((b[0] - .018 * dx, b[2] + (.018 + extra_right) * dx),
            (b[1] - .018 * dy, b[3] + .018 * dy))


def representative_xy(row, old_fig5, compact=False):
    geom = row.geometry
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda p: p.area)
    p = geom.representative_point()
    dx, dy = old_fig5.NUDGE.get(row["tag"], (0., 0.))
    scale = .42 if compact else 1.
    return p.x + scale * dx, p.y + scale * dy


def load_overall(old_fig5):
    # National-variable-mix standardization with coordinate-adjudicated regions.
    table = read_csv(ROOT / "writing" / "audit41" / "h1_recomputed.csv")
    table = table[table.labels == "shapefile"]
    assert len(table) == 10 and table["std"].between(0, .4).all()
    return dict(zip(table.region, table["std"])), dict(zip(table.region, table.std_verdict))


def load_by_variable(old_fig5):
    table = read_csv(EXPAB / "table_het_corrected_h1_region_by_variable.csv")
    table = table[table.arm == "C"].copy()
    parts = table.stratum.str.split("|", n=1, expand=True)
    table["tag"], table["variable"] = parts[0].str.strip(), parts[1].str.strip()
    assert table.L_minus_U.between(0, .4).all()
    values = {(r.tag, r.variable): float(r.L_minus_U) for r in table.itertuples()}
    statuses = {(r.tag, r.variable): r.LU_verdict for r in table.itertuples()}
    return values, statuses


def draw_variable_distribution_swapped(ax, w, ci, old_fig2):
    """Retain panel a's densities, site-clustered CIs and categorical colours."""
    x = np.arange(len(old_fig2.VAR_ORDER), dtype=float)
    grid = np.linspace(0., 1., 320)
    for i, variable in enumerate(old_fig2.VAR_ORDER):
        values = w.loc[w.variable == variable, "u_share_pos"].to_numpy(float)
        density = old_fig2._density(values, grid)
        density = density / max(float(density.max()), 1e-12) * .31
        color = S.VAR_COLOR[variable]
        ax.fill_betweenx(grid, x[i] - density, x[i] + density,
                         facecolor=color, edgecolor=S.NEUTRALS[2], linewidth=.7,
                         alpha=.52, zorder=2)
        row = ci.loc[variable]
        ax.plot([x[i], x[i]], [row.section_lo, row.section_hi], color=S.INK, lw=1.15, zorder=5)
        for value in (row.section_lo, row.section_hi):
            ax.plot([x[i] - .085, x[i] + .085], [value, value], color=S.INK, lw=.9, zorder=5)
        ax.plot([x[i]], [row.mean_U], marker="o", ms=5., mfc=color,
                mec=S.NEUTRALS[2], mew=.55, ls="none", zorder=6)
    ax.set_xlim(-.62, len(x) - .38)
    ax.set_ylim(0., 1.08)
    S.run_ticklabels(ax, "x", x, old_fig2.VAR_ORDER, fs=S.FS_TICK, color=S.INK, pad_pt=3.)
    ax.tick_params(axis="x", length=0, pad=2.4)
    ax.set_yticks([0., .5, 1.])
    ax.set_ylabel("Upstream support share", fontsize=S.FS_AXIS)
    ax.set_xlabel("Water-quality variable", fontsize=S.FS_AXIS)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="y", color="#ECEEEF", lw=.55, zorder=0)


def paired_season_estimates():
    """Return paired, site-equal seasonal means and matched confidence intervals.

    The All and regional displays partition the same 365 sites. Variable panels
    use eligible paired subsets of those sites (>=5 onsets/season/variable),
    matching the manuscript's archived per-variable pairing rules.
    A region with fewer than five eligible sites retains its descriptive means
    but does not receive a confidence interval (NW-rivers has three sites).
    """
    source = EXPAB.parent / "robust8_refresh" / "per_run_events" / "events_baseline.parquet"
    events = pd.read_parquet(source, columns=["event_id", "target_station_id", "variable",
                              "event_timestamp", "u_norm", "u_share_pos", "l_share_pos"])
    events["target_station_id"] = events.target_station_id.astype(int)
    all_ids = np.sort(events.target_station_id.unique())
    events = events[events.u_norm != 0].copy()
    assert len(events) == 37041
    hydro = read_csv(EXPAB / "het_station_hydro.csv")
    events = events.merge(hydro[["station_id", "basin"]], left_on="target_station_id",
                          right_on="station_id", how="left", validate="many_to_one")
    assert events.basin.isin(BASIN_FLOOD).all()
    month = pd.to_datetime(events.event_timestamp).dt.month
    lo = events.basin.map(lambda b: BASIN_FLOOD[b][0])
    hi = events.basin.map(lambda b: BASIN_FLOOD[b][1])
    events["season"] = np.where(month.between(lo, hi), "flood", "dry")

    def paired_frame(sub):
        grouped = sub.groupby(["target_station_id", "season"]).agg(
            n=("event_id", "size"), u=("u_share_pos", "mean"), l=("l_share_pos", "mean"))
        paired = grouped.unstack("season").dropna()
        return paired[(paired[("n", "dry")] >= 5) & (paired[("n", "flood")] >= 5)]

    all_pairs = paired_frame(events)
    assert len(all_pairs) == 365
    events = events[events.target_station_id.isin(all_pairs.index)]
    rng = np.random.default_rng(20260806)
    draws = rng.integers(0, len(all_ids), size=(4000, len(all_ids)))
    counts = np.stack([np.bincount(row, minlength=len(all_ids)) for row in draws])
    positions = {site: i for i, site in enumerate(all_ids)}
    rows, site_rows = [], []

    def add(group_type, group, paired):
        if not len(paired):
            raise ValueError(f"No paired sites for {group}")
        dry = (paired[("l", "dry")] - paired[("u", "dry")]).to_numpy(float)
        flood = (paired[("l", "flood")] - paired[("u", "flood")]).to_numpy(float)
        weights = counts[:, [positions[s] for s in paired.index]]
        den = weights.sum(axis=1).astype(float)
        den[den == 0] = np.nan
        difference = flood - dry
        ci_available = len(paired) >= 5
        delta_lo, delta_hi = (np.nanpercentile((weights @ difference) / den, [2.5, 97.5])
                             if ci_available else (np.nan, np.nan))
        for season, values in (("dry", dry), ("flood", flood)):
            ci_lo, ci_hi = (np.nanpercentile((weights @ values) / den, [2.5, 97.5])
                           if ci_available else (np.nan, np.nan))
            rows.append(dict(group_type=group_type, group=group, season=season,
                             n_sites=len(paired), n_events=int(paired[("n", season)].sum()),
                             L_minus_U=values.mean(), LU_lo=ci_lo, LU_hi=ci_hi,
                             flood_minus_dry=difference.mean(), delta_lo=delta_lo, delta_hi=delta_hi,
                             ci_available=ci_available))
        for i, site in enumerate(paired.index):
            site_rows.append(dict(group_type=group_type, group=group, station_id=int(site),
                                  dry_LU=dry[i], flood_LU=flood[i],
                                  n_dry=int(paired.loc[site, ("n", "dry")]),
                                  n_flood=int(paired.loc[site, ("n", "flood")])))

    add("variable", "All", all_pairs)
    archive = read_csv(EXPAB / "het_h2_paired_seasonal.csv")
    archive = archive[(archive.definition == "basin-specific") & (archive.min_events_per_season == 5)]
    for variable, sub in events.groupby("variable"):
        paired = paired_frame(sub)
        add("variable", variable, paired)
    for basin, sub in events.groupby("basin"):
        add("region", BASIN_TAG[basin], paired_frame(sub))
    table = pd.DataFrame(rows)
    for row in table[(table.group_type == "variable") & (table.season == "dry")].itertuples():
        archived = archive[archive.group == ("ALL" if row.group == "All" else row.group)].iloc[0]
        assert row.n_sites == archived.n_sections
        np.testing.assert_allclose(row.flood_minus_dry, archived.d_LminusU_flood_minus_dry, atol=1e-9)
        np.testing.assert_allclose([row.delta_lo, row.delta_hi],
                                   [archived.d_LminusU_flood_minus_dry_lo,
                                    archived.d_LminusU_flood_minus_dry_hi], atol=1e-9)
    assert table[(table.group_type == "region") & (table.season == "dry")].n_sites.sum() == 365
    return table, pd.DataFrame(site_rows)
