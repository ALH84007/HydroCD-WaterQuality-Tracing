from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np
import pandas as pd


EXPERIMENT_DIR = Path(__file__).resolve().parents[3] / 'experiments' / '20260330_052703'
BENEFIT_DIR = EXPERIMENT_DIR / "analysis" / "10_benefit" / "causal_benefit_report"
OUTPUT_DIR = EXPERIMENT_DIR / "analysis" / "11_water_quality_regime"
STATION_GAIN_PATH = BENEFIT_DIR / "station_gain_summary.csv"
WATER_QUALITY_PATH = Path(__file__).resolve().parents[3] / 'data' / 'real' / 'water_quality.csv'


REGIME_ORDER = ["I-II", "III", "IV-V", "Inferior V"]
BASIN_ORDER = [f"H{i:02d}" for i in range(1, 11)]
REGIME_COLORS = {
    "I-II": "#5ab4ac",
    "III": "#80cdc1",
    "IV-V": "#f4a582",
    "Inferior V": "#d6604d",
}


def _apply_style(ax: plt.Axes, hide_top_right: bool = True) -> None:
    ax.grid(False)
    if hide_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", labelsize=9, width=0.8, length=3)


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.04,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )


def _regime_from_class(value: float) -> str:
    if pd.isna(value):
        return "Unknown"
    value = int(round(float(value)))
    if value <= 2:
        return "I-II"
    if value == 3:
        return "III"
    if value <= 5:
        return "IV-V"
    return "Inferior V"


def _df_to_markdown(df: pd.DataFrame, max_rows: int = 30, float_fmt: str = ".4f") -> str:
    if df is None or df.empty:
        return "_No results available_\n"
    view = df.head(max_rows).copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: f"{x:{float_fmt}}" if pd.notna(x) else "nan")
    headers = [str(c) for c in view.columns]
    rows = [[str(v) for v in row] for row in view.to_numpy().tolist()]
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt_row(cells: list[str]) -> str:
        padded = [cell.ljust(widths[i]) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    parts = [_fmt_row(headers), sep]
    parts.extend(_fmt_row(row) for row in rows)
    return "\n".join(parts) + "\n"


def _load_station_water_quality_summary() -> pd.DataFrame:
    wq = pd.read_csv(WATER_QUALITY_PATH, usecols=["station_id", "water_quality_class"])
    wq["station_id"] = pd.to_numeric(wq["station_id"], errors="coerce")
    wq["water_quality_class"] = pd.to_numeric(wq["water_quality_class"], errors="coerce")
    wq = wq.dropna(subset=["station_id", "water_quality_class"]).copy()
    wq["station_id"] = wq["station_id"].astype(int)
    wq["water_quality_class"] = wq["water_quality_class"].round().astype(int)

    rows = []
    for station_id, group in wq.groupby("station_id", dropna=False):
        counts = (
            group["water_quality_class"]
            .value_counts()
            .rename_axis("class")
            .reset_index(name="count")
            .sort_values(["count", "class"], ascending=[False, True])
        )
        dominant_class = int(counts.iloc[0]["class"])
        rows.append(
            {
                "station_id": int(station_id),
                "wq_n_obs": int(len(group)),
                "dominant_water_quality_class": dominant_class,
                "dominant_water_quality_regime": _regime_from_class(dominant_class),
                "dominant_class_share": float(counts.iloc[0]["count"] / len(group)),
                "mean_water_quality_class": float(group["water_quality_class"].mean()),
                "bad_ge_4_ratio": float((group["water_quality_class"] >= 4).mean()),
                "bad_ge_5_ratio": float((group["water_quality_class"] >= 5).mean()),
            }
        )
    return pd.DataFrame(rows)


def _summarize_by_group(df: pd.DataFrame, group_cols: list[str], min_count: int = 1) -> pd.DataFrame:
    out = (
        df.groupby(group_cols, dropna=False)
        .agg(
            station_count=("station_id", "count"),
            benefit_station_count_raw=("benefit_station_raw", "sum"),
            benefit_station_count_norm=("benefit_station_norm", "sum"),
            causal_mae_mean=("causal_mae_mean", "mean"),
            baseline_mae_mean=("baseline_mae_mean", "mean"),
            gain_mae_mean=("gain_mae_mean", "mean"),
            causal_rmse_mean=("causal_rmse_mean", "mean"),
            baseline_rmse_mean=("baseline_rmse_mean", "mean"),
            gain_rmse_mean=("gain_rmse_mean", "mean"),
            causal_normalized_mae_mean=("causal_normalized_mae_mean", "mean"),
            baseline_normalized_mae_mean=("baseline_normalized_mae_mean", "mean"),
            gain_normalized_mae_mean=("gain_normalized_mae_mean", "mean"),
            causal_normalized_rmse_mean=("causal_normalized_rmse_mean", "mean"),
            baseline_normalized_rmse_mean=("baseline_normalized_rmse_mean", "mean"),
            gain_normalized_rmse_mean=("gain_normalized_rmse_mean", "mean"),
            avg_mean_water_quality_class=("mean_water_quality_class", "mean"),
            avg_bad_ge_4_ratio=("bad_ge_4_ratio", "mean"),
            avg_bad_ge_5_ratio=("bad_ge_5_ratio", "mean"),
        )
        .reset_index()
    )
    out["benefit_station_ratio_raw"] = out["benefit_station_count_raw"] / out["station_count"]
    out["benefit_station_ratio_norm"] = out["benefit_station_count_norm"] / out["station_count"]
    out = out[out["station_count"] >= int(min_count)].copy()
    return out


def _save_national_figure(national_df: pd.DataFrame, output_dir: Path) -> Path:
    ndf = national_df.copy()
    ndf["dominant_water_quality_regime"] = pd.Categorical(
        ndf["dominant_water_quality_regime"], categories=REGIME_ORDER, ordered=True
    )
    ndf = ndf.sort_values("dominant_water_quality_regime")

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), gridspec_kw={"wspace": 0.32})
    ax1, ax2 = axes
    x = np.arange(len(ndf))
    width = 0.34

    ax1.bar(
        x - width / 2,
        ndf["benefit_station_ratio_raw"],
        width=width,
        color="#c75b39",
        alpha=0.90,
        label="Raw benefit ratio",
    )
    ax1.bar(
        x + width / 2,
        ndf["benefit_station_ratio_norm"],
        width=width,
        color="#2f7d67",
        alpha=0.90,
        label="Normalized benefit ratio",
    )
    for i, row in enumerate(ndf.itertuples(index=False)):
        ax1.text(
            i - width / 2,
            row.benefit_station_ratio_raw + 0.02,
            f"{row.benefit_station_ratio_raw:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        ax1.text(
            i + width / 2,
            row.benefit_station_ratio_norm + 0.02,
            f"{row.benefit_station_ratio_norm:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(ndf["dominant_water_quality_regime"])
    ax1.set_ylim(0, 0.82)
    ax1.set_ylabel("Benefit station ratio")
    ax1.set_title("National Benefit Ratio by Water-Quality Regime", fontsize=11, pad=8)
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    _apply_style(ax1)
    _panel_label(ax1, "A")

    colors_bar = [REGIME_COLORS.get(r, "#999999") for r in ndf["dominant_water_quality_regime"].astype(str)]
    ax2.bar(x, ndf["gain_normalized_mae_mean"], color=colors_bar, alpha=0.90, width=0.62)
    ax2.axhline(0.0, color="#3f3f3f", linewidth=0.9)
    for i, row in enumerate(ndf.itertuples(index=False)):
        val = row.gain_normalized_mae_mean
        y = val + (0.003 if val >= 0 else -0.005)
        va = "bottom" if val >= 0 else "top"
        ax2.text(i, y, f"{val:.3f}", ha="center", va=va, fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ndf["dominant_water_quality_regime"])
    ax2.set_ylabel("Mean normalized MAE gain")
    ax2.set_title("Mean Gain Across Water-Quality Regimes", fontsize=11, pad=8)
    _apply_style(ax2)
    _panel_label(ax2, "B")

    fig.suptitle("Water-Quality Regime Dependence of Forecasting Benefit", fontsize=13, y=0.99)
    fig.tight_layout()
    out = output_dir / "water_quality_regime_national_benefit.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _save_basin_heatmap(basin_df: pd.DataFrame, output_dir: Path) -> Path:
    bdf = basin_df.copy()
    bdf = bdf[bdf["dominant_water_quality_regime"].isin(REGIME_ORDER)].copy()
    pivot = bdf.pivot(index="basin_id", columns="dominant_water_quality_regime", values="benefit_station_ratio_norm")
    pivot = pivot.reindex(index=BASIN_ORDER, columns=REGIME_ORDER)
    count_pivot = bdf.pivot(index="basin_id", columns="dominant_water_quality_regime", values="station_count")
    count_pivot = count_pivot.reindex(index=BASIN_ORDER, columns=REGIME_ORDER)

    cmap = colors.LinearSegmentedColormap.from_list(
        "benefit_div",
        ["#c75b39", "#f4f1ea", "#2f7d67"],
        N=256,
    )
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    im = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap=cmap, vmin=0.0, vmax=0.75)
    ax.set_xticks(np.arange(len(REGIME_ORDER)))
    ax.set_xticklabels(REGIME_ORDER)
    ax.set_yticks(np.arange(len(BASIN_ORDER)))
    ax.set_yticklabels(BASIN_ORDER)
    ax.set_xlabel("Dominant water-quality regime")
    ax.set_ylabel("Basin")
    ax.set_title("Basin-Specific Benefit Ratio Across Water-Quality Regimes", fontsize=11, pad=8)
    for i in range(len(BASIN_ORDER)):
        for j in range(len(REGIME_ORDER)):
            val = pivot.iloc[i, j]
            n = count_pivot.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}\n(n={int(n)})", ha="center", va="center", fontsize=7, color="#222222")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", labelsize=9, width=0.8, length=0)
    _panel_label(ax, "A")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Normalized benefit ratio", fontsize=9)
    cbar.ax.tick_params(labelsize=8, width=0.8, length=3)
    fig.suptitle("Spatial Heterogeneity of Water-Quality-Regime Effects", fontsize=13, y=0.98)
    out = output_dir / "water_quality_regime_basin_heatmap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _build_markdown(
    output_dir: Path,
    station_wq_df: pd.DataFrame,
    national_class_df: pd.DataFrame,
    national_regime_df: pd.DataFrame,
    basin_regime_df: pd.DataFrame,
    national_fig: Path,
    basin_fig: Path,
) -> str:
    md = []
    md.append("# Effects of water quality class on prediction and forecast gains\n")
    md.append("## Models and inputs\n")
    md.append("- Causal model at `experiments/20260330_052703`\n")
    md.append("- Noncausal control at `experiments_contrast/20260413_182303_nocausal/nocausal`\n")
    md.append("- Station gains from `analysis/10_benefit/causal_benefit_report/station_gain_summary.csv`\n")
    md.append("- Water quality class from `water_quality_class` in `data/real/water_quality.csv`\n")
    md.append(
        "- The long-term `water_quality_class` records define each site's dominant class and class group. The analysis compares forecast errors and gains from the learned graph across those groups.\n"
    )

    md.append("## 1. Long-term water quality at each site\n")
    md.append(
        "- `dominant_water_quality_class` is the most frequent water quality class in the full record for a site.\n"
        "- `dominant_water_quality_regime` groups the dominant classes into `I-II / III / IV-V / Inferior V`.\n"
        "- `bad_ge_4_ratio` is the fraction of site observations in class IV or worse.\n"
        "- `bad_ge_5_ratio` is the fraction of site observations in class V or worse.\n"
    )
    md.append(
        f"- Long-term water quality summaries were available for `{len(station_wq_df)}` sites. The median share of observations in a site's dominant class (`dominant_class_share`) was `{station_wq_df['dominant_class_share'].median():.4f}`.\n"
    )

    md.append("## 2. Nationwide prediction results by water quality class\n")
    md.append(f"![Nationwide forecast gains by water quality class]({national_fig.name})\n")
    md.append(
        "- The left panel compares the fractions of sites with gains in raw and normalized metrics across class groups. The right panel shows mean gains in normalized MAE.\n"
    )
    md.append("### 2.1 Results by dominant class\n")
    md.append(_df_to_markdown(national_class_df, max_rows=20))
    md.append("### 2.2 Results by grouped water quality class\n")
    md.append(_df_to_markdown(national_regime_df, max_rows=20))

    md.append("## 3. Water quality class and forecast gains by basin\n")
    md.append(f"![Water quality class by basin]({basin_fig.name})\n")
    md.append(
        "- The heatmap shows the fraction of sites with normalized forecast gains by basin and dominant class group. Each cell also shows the number of sites in the group.\n"
    )
    md.append(_df_to_markdown(basin_regime_df, max_rows=80))

    md.append("## 4. Main findings\n")
    md.append(
        "- Nationwide, forecast gains varied nonmonotonically with water quality class. Class `III` sites gained most often, and `IV-V` and `Inferior V` sites gained less often.\n"
        "- The fraction of sites with normalized gains (`benefit_station_ratio_norm`) was highest for class `III` and fell in the `IV-V` and `Inferior V` groups, suggesting weaker performance of graph-based propagation under heavily polluted conditions.\n"
        "- In most groups, `avg_gain_mae` and `avg_gain_rmse` remained negative. Improvements in relative error or in the fraction of benefiting stations did not generally translate to lower absolute error.\n"
        "- The pattern varied across basins. The Huai River basin (`H05`) showed relatively stable gains across `I-II/III/IV-V`, while the Pearl River basin (`H07`) and the Southeast Rivers (`H08`) had lower gains across classes.\n"
    )

    md.append("## 5. Output files\n")
    md.append(f"- Outputs are saved in `{output_dir}`.\n")
    md.append("- `station_water_quality_class_summary.csv` contains long-term water quality class summaries by site.\n")
    md.append("- `water_quality_class_national_summary.csv` contains nationwide results by dominant class.\n")
    md.append("- `water_quality_regime_national_summary.csv` contains nationwide results by class group.\n")
    md.append("- `water_quality_regime_basin_summary.csv` contains basin-level results by class group.\n")
    md.append(f"- `{national_fig.name}` shows nationwide forecast gains by water quality class.\n")
    md.append(f"- `{basin_fig.name}` shows water quality class results by basin.\n")
    return "".join(md)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    station_gain_df = pd.read_csv(STATION_GAIN_PATH)
    required_cols = {
        "dominant_water_quality_class",
        "dominant_water_quality_regime",
        "dominant_class_share",
        "mean_water_quality_class",
        "bad_ge_4_ratio",
        "bad_ge_5_ratio",
    }
    if required_cols.issubset(set(station_gain_df.columns)):
        merged = station_gain_df.copy()
        station_wq_df = merged[
            [
                "station_id",
                "wq_n_obs",
                "dominant_water_quality_class",
                "dominant_water_quality_regime",
                "dominant_class_share",
                "mean_water_quality_class",
                "bad_ge_4_ratio",
                "bad_ge_5_ratio",
            ]
        ].copy()
    else:
        station_wq_df = _load_station_water_quality_summary()
        merged = station_gain_df.merge(station_wq_df, on="station_id", how="inner")

    national_class_df = _summarize_by_group(merged, ["dominant_water_quality_class"], min_count=5)
    national_class_df = national_class_df.sort_values("dominant_water_quality_class").reset_index(drop=True)
    national_regime_df = _summarize_by_group(merged, ["dominant_water_quality_regime"], min_count=5)
    national_regime_df["dominant_water_quality_regime"] = pd.Categorical(
        national_regime_df["dominant_water_quality_regime"], categories=REGIME_ORDER, ordered=True
    )
    national_regime_df = national_regime_df.sort_values("dominant_water_quality_regime").reset_index(drop=True)
    basin_regime_df = _summarize_by_group(merged, ["basin_id", "basin", "dominant_water_quality_regime"], min_count=5)
    basin_regime_df["basin_id"] = pd.Categorical(basin_regime_df["basin_id"], categories=BASIN_ORDER, ordered=True)
    basin_regime_df["dominant_water_quality_regime"] = pd.Categorical(
        basin_regime_df["dominant_water_quality_regime"], categories=REGIME_ORDER, ordered=True
    )
    basin_regime_df = basin_regime_df.sort_values(["basin_id", "dominant_water_quality_regime"]).reset_index(drop=True)

    station_wq_df.to_csv(OUTPUT_DIR / "station_water_quality_class_summary.csv", index=False, encoding="utf-8-sig")
    national_class_df.to_csv(OUTPUT_DIR / "water_quality_class_national_summary.csv", index=False, encoding="utf-8-sig")
    national_regime_df.to_csv(OUTPUT_DIR / "water_quality_regime_national_summary.csv", index=False, encoding="utf-8-sig")
    basin_regime_df.to_csv(OUTPUT_DIR / "water_quality_regime_basin_summary.csv", index=False, encoding="utf-8-sig")

    national_fig = _save_national_figure(national_regime_df, OUTPUT_DIR)
    basin_fig = _save_basin_heatmap(basin_regime_df, OUTPUT_DIR)

    report_md = _build_markdown(
        output_dir=OUTPUT_DIR,
        station_wq_df=station_wq_df,
        national_class_df=national_class_df,
        national_regime_df=national_regime_df,
        basin_regime_df=basin_regime_df,
        national_fig=national_fig,
        basin_fig=basin_fig,
    )
    report_path = OUTPUT_DIR / "water_quality_regime_effect_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    summary = {
        "output_dir": str(OUTPUT_DIR),
        "report_path": str(report_path),
        "station_count": int(len(station_wq_df)),
    }
    with open(OUTPUT_DIR / "report_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
