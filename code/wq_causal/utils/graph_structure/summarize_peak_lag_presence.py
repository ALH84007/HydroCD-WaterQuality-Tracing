"""Summarize lag-resolved peak-lag presence from full-timeline sample edge events."""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


DEFAULT_EVENTS = (
    r"experiments\20260330_052703\experiment_history\20260427_before_full_refresh"
    r"\analysis\30_timeline\causal_full_timeline\full_timeline_sample_edge_events.csv"
)
DEFAULT_SUMMARY = (
    r"experiments\20260330_052703\experiment_history\20260427_before_full_refresh"
    r"\analysis\30_timeline\causal_full_timeline\full_timeline_extraction_summary.json"
)
DEFAULT_EDGE_SUMMARY = (
    r"experiments\20260330_052703\experiment_history\20260427_before_full_refresh"
    r"\analysis\30_timeline\causal_full_timeline\full_timeline_edges_enriched.csv"
)
DEFAULT_OUTPUT = r"experiments\20260330_052703\analysis\30_timeline\peak_lag_presence_exploration"


def _safe_float(value: object) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    if not math.isfinite(out):
        return None
    return out


def _normalize_entropy(values: np.ndarray) -> float:
    total = values.sum()
    if total <= 0:
        return 0.0
    probs = values / total
    entropy = -(probs * np.log(probs + 1e-12)).sum()
    if len(values) <= 1:
        return 0.0
    return float(entropy / np.log(len(values)))


def _effective_count(values: np.ndarray) -> float:
    total = values.sum()
    if total <= 0:
        return 0.0
    probs = values / total
    entropy = -(probs * np.log(probs + 1e-12)).sum()
    return float(np.exp(entropy))


def _edge_display_labels(edge_summary: pd.DataFrame) -> Dict[str, str]:
    labels: Dict[str, str] = {}
    for _, row in edge_summary.iterrows():
        edge_key = str(row["edge_key"])
        src = str(row.get("src_river_context") or row.get("src_id"))
        dst = str(row.get("dst_river_context") or row.get("dst_id"))
        labels[edge_key] = f"{edge_key} | {src}->{dst}"
    return labels


def _select_exploratory_edges(edge_summary: pd.DataFrame, top_n: int) -> List[str]:
    multi = edge_summary[edge_summary["observed_peak_lag_count"] >= 2].copy()
    if multi.empty:
        multi = edge_summary.copy()
    multi = multi.sort_values(
        ["peak_lag_entropy", "edge_active_sample_count", "dominant_peak_ratio_cond"],
        ascending=[False, False, True],
    )
    return multi.head(int(top_n))["edge_key"].tolist()


def compute_peak_lag_presence(
    events_path: str,
    summary_path: str,
    edge_summary_path: str | None = None,
    chunksize: int = 500_000,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object], Dict[str, str]]:
    with open(summary_path, "r", encoding="utf-8") as f:
        timeline_summary = json.load(f)
    total_samples = int(timeline_summary["total_samples_full_timeline"])

    usecols = ["edge_key", "src_id", "dst_id", "peak_lag", "activation_strength"]
    grouped_frames: List[pd.DataFrame] = []
    for chunk in pd.read_csv(
        events_path,
        usecols=usecols,
        dtype={"edge_key": str, "src_id": str, "dst_id": str},
        chunksize=chunksize,
    ):
        chunk["peak_lag"] = pd.to_numeric(chunk["peak_lag"], errors="coerce")
        chunk["activation_strength"] = pd.to_numeric(chunk["activation_strength"], errors="coerce")
        chunk = chunk.dropna(subset=["edge_key", "peak_lag"])
        chunk["peak_lag"] = chunk["peak_lag"].astype(int)
        grouped = (
            chunk.groupby(["edge_key", "src_id", "dst_id", "peak_lag"], as_index=False)
            .agg(
                sample_count_at_peak_lag=("peak_lag", "size"),
                mean_activation_strength_at_peak_lag=("activation_strength", "mean"),
                median_activation_strength_at_peak_lag=("activation_strength", "median"),
                max_activation_strength_at_peak_lag=("activation_strength", "max"),
            )
        )
        grouped_frames.append(grouped)

    presence = pd.concat(grouped_frames, ignore_index=True)
    presence = (
        presence.groupby(["edge_key", "src_id", "dst_id", "peak_lag"], as_index=False)
        .agg(
            sample_count_at_peak_lag=("sample_count_at_peak_lag", "sum"),
            mean_activation_strength_at_peak_lag=("mean_activation_strength_at_peak_lag", "mean"),
            median_activation_strength_at_peak_lag=("median_activation_strength_at_peak_lag", "median"),
            max_activation_strength_at_peak_lag=("max_activation_strength_at_peak_lag", "max"),
        )
    )

    edge_totals = (
        presence.groupby(["edge_key", "src_id", "dst_id"], as_index=False)["sample_count_at_peak_lag"]
        .sum()
        .rename(columns={"sample_count_at_peak_lag": "edge_active_sample_count"})
    )
    presence = presence.merge(edge_totals, on=["edge_key", "src_id", "dst_id"], how="left")
    presence["presence_ratio_peak_total"] = presence["sample_count_at_peak_lag"] / float(total_samples)
    presence["presence_ratio_peak_cond"] = (
        presence["sample_count_at_peak_lag"] / presence["edge_active_sample_count"].clip(lower=1)
    )

    summary_rows: List[Dict[str, object]] = []
    for edge_key, sub in presence.groupby("edge_key", sort=False):
        sub = sub.sort_values("peak_lag").reset_index(drop=True)
        counts = sub["sample_count_at_peak_lag"].to_numpy(dtype=np.float64)
        dominant_idx = int(np.argmax(counts))
        dominant_peak_lag = int(sub.loc[dominant_idx, "peak_lag"])
        dominant_peak_count = int(sub.loc[dominant_idx, "sample_count_at_peak_lag"])
        total_active = int(sub["edge_active_sample_count"].iloc[0])
        ratio_cond = dominant_peak_count / float(max(total_active, 1))
        ratio_total = dominant_peak_count / float(total_samples)
        summary_rows.append(
            {
                "edge_key": edge_key,
                "src_id": str(sub["src_id"].iloc[0]),
                "dst_id": str(sub["dst_id"].iloc[0]),
                "edge_active_sample_count": total_active,
                "edge_presence_ratio_total": total_active / float(total_samples),
                "observed_peak_lag_count": int(len(sub)),
                "dominant_peak_lag": dominant_peak_lag,
                "dominant_peak_count": dominant_peak_count,
                "dominant_peak_ratio_cond": ratio_cond,
                "dominant_peak_ratio_total": ratio_total,
                "peak_lag_entropy": _normalize_entropy(counts),
                "effective_peak_lag_count": _effective_count(counts),
                "peak_lag_min": int(sub["peak_lag"].min()),
                "peak_lag_max": int(sub["peak_lag"].max()),
                "short_lag_ratio_cond": float(
                    sub.loc[sub["peak_lag"].between(0, 2), "sample_count_at_peak_lag"].sum() / max(total_active, 1)
                ),
                "mid_lag_ratio_cond": float(
                    sub.loc[sub["peak_lag"].between(3, 5), "sample_count_at_peak_lag"].sum() / max(total_active, 1)
                ),
                "long_lag_ratio_cond": float(
                    sub.loc[sub["peak_lag"] >= 6, "sample_count_at_peak_lag"].sum() / max(total_active, 1)
                ),
            }
        )

    edge_summary = pd.DataFrame(summary_rows).sort_values(
        ["edge_active_sample_count", "dominant_peak_ratio_cond"],
        ascending=[False, False],
    )

    display_labels: Dict[str, str] = {}
    if edge_summary_path and os.path.exists(edge_summary_path):
        enriched = pd.read_csv(edge_summary_path, dtype={"edge_key": str, "src_id": str, "dst_id": str})
        display_labels = _edge_display_labels(enriched)
        keep_cols = [
            "edge_key",
            "sample_activation_count",
            "mean_activation_strength",
            "presence_ratio_full_timeline",
            "same_basin_context",
            "same_river_context",
            "same_type_context",
            "temporal_class_context",
            "structure_role_context",
            "weight_context",
        ]
        keep_cols = [c for c in keep_cols if c in enriched.columns]
        edge_summary = edge_summary.merge(enriched[keep_cols], on="edge_key", how="left")

    report = {
        "events_path": events_path,
        "summary_path": summary_path,
        "total_samples_full_timeline": total_samples,
        "unique_edges": int(edge_summary["edge_key"].nunique()),
        "peak_lag_min": int(presence["peak_lag"].min()) if len(presence) else None,
        "peak_lag_max": int(presence["peak_lag"].max()) if len(presence) else None,
    }
    return presence, edge_summary, report, display_labels


def plot_peak_lag_heatmap(
    presence: pd.DataFrame,
    edge_summary: pd.DataFrame,
    display_labels: Dict[str, str],
    output_path: str,
    top_n: int = 40,
    use_conditional_ratio: bool = True,
) -> None:
    top_edges = _select_exploratory_edges(edge_summary, int(top_n))
    if not top_edges:
        return
    work = presence[presence["edge_key"].isin(top_edges)].copy()
    value_col = "presence_ratio_peak_cond" if use_conditional_ratio else "presence_ratio_peak_total"
    mat = (
        work.pivot_table(index="edge_key", columns="peak_lag", values=value_col, fill_value=0.0)
        .reindex(top_edges)
        .fillna(0.0)
    )
    fig_h = max(8, 0.28 * len(mat))
    fig, ax = plt.subplots(figsize=(14, fig_h))
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap="magma")
    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_xticklabels(mat.columns.tolist())
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels([display_labels.get(k, k) for k in mat.index.tolist()], fontsize=8)
    ax.set_xlabel("Peak lag")
    ax.set_ylabel("Edge")
    ax.set_title("Peak-lag conditional presence ratio heatmap (multi-lag edges first)")
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label(value_col)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_dominant_lag_distribution(edge_summary: pd.DataFrame, output_path: str) -> None:
    if edge_summary.empty:
        return
    dist = edge_summary["dominant_peak_lag"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(dist.index.astype(str), dist.values, color="#3b6fb6")
    ax.set_xlabel("Dominant peak lag")
    ax.set_ylabel("Edge count")
    ax.set_title("Distribution of dominant peak lag across edges")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_representative_edges(
    presence: pd.DataFrame,
    edge_summary: pd.DataFrame,
    display_labels: Dict[str, str],
    output_path: str,
    n_edges: int = 12,
) -> None:
    top_edges = _select_exploratory_edges(edge_summary, int(n_edges))
    if not top_edges:
        return
    fig, axes = plt.subplots(len(top_edges), 1, figsize=(12, max(10, 2.0 * len(top_edges))), sharex=True)
    if len(top_edges) == 1:
        axes = [axes]
    for ax, edge_key in zip(axes, top_edges):
        sub = presence[presence["edge_key"] == edge_key].sort_values("peak_lag")
        ax.bar(sub["peak_lag"].astype(str), sub["presence_ratio_peak_cond"], color="#d95f02")
        title = display_labels.get(edge_key, edge_key)
        dominant_peak = edge_summary.loc[edge_summary["edge_key"] == edge_key, "dominant_peak_lag"].iloc[0]
        dominant_ratio = edge_summary.loc[edge_summary["edge_key"] == edge_key, "dominant_peak_ratio_cond"].iloc[0]
        ax.set_title(f"{title} | dominant={dominant_peak}, cond_ratio={dominant_ratio:.3f}", fontsize=9)
        ax.set_ylabel("Cond. ratio")
    axes[-1].set_xlabel("Peak lag")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_entropy_vs_presence(edge_summary: pd.DataFrame, output_path: str) -> None:
    if edge_summary.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        edge_summary["edge_presence_ratio_total"],
        edge_summary["peak_lag_entropy"],
        c=edge_summary["dominant_peak_ratio_cond"],
        cmap="viridis_r",
        s=24,
        alpha=0.8,
    )
    ax.set_xlabel("Edge presence ratio over all samples")
    ax.set_ylabel("Peak-lag entropy")
    ax.set_title("Concentration vs prevalence of edge peak-lag profiles")
    cbar = fig.colorbar(ax.collections[0], ax=ax)
    cbar.set_label("Dominant peak ratio (conditional)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize peak-lag presence ratios from full-timeline events.")
    parser.add_argument("--events_path", type=str, default=DEFAULT_EVENTS)
    parser.add_argument("--summary_path", type=str, default=DEFAULT_SUMMARY)
    parser.add_argument("--edge_summary_path", type=str, default=DEFAULT_EDGE_SUMMARY)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--top_n_heatmap", type=int, default=40)
    parser.add_argument("--top_n_examples", type=int, default=12)
    parser.add_argument("--chunksize", type=int, default=500000)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    presence, edge_summary, report, display_labels = compute_peak_lag_presence(
        events_path=args.events_path,
        summary_path=args.summary_path,
        edge_summary_path=args.edge_summary_path,
        chunksize=int(args.chunksize),
    )

    presence_path = os.path.join(args.output_dir, "edge_peak_lag_presence.csv")
    summary_path = os.path.join(args.output_dir, "edge_peak_lag_summary.csv")
    report_path = os.path.join(args.output_dir, "peak_lag_presence_report.json")
    heatmap_path = os.path.join(args.output_dir, "peak_lag_presence_heatmap_top_edges.png")
    dist_path = os.path.join(args.output_dir, "dominant_peak_lag_distribution.png")
    examples_path = os.path.join(args.output_dir, "representative_edge_peak_lag_profiles.png")
    scatter_path = os.path.join(args.output_dir, "peak_lag_entropy_vs_presence_ratio.png")

    presence.to_csv(presence_path, index=False, encoding="utf-8-sig")
    edge_summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    plot_peak_lag_heatmap(
        presence=presence,
        edge_summary=edge_summary,
        display_labels=display_labels,
        output_path=heatmap_path,
        top_n=int(args.top_n_heatmap),
    )
    plot_dominant_lag_distribution(edge_summary=edge_summary, output_path=dist_path)
    plot_representative_edges(
        presence=presence,
        edge_summary=edge_summary,
        display_labels=display_labels,
        output_path=examples_path,
        n_edges=int(args.top_n_examples),
    )
    plot_entropy_vs_presence(edge_summary=edge_summary, output_path=scatter_path)

    print(f"[ok] presence table: {presence_path}")
    print(f"[ok] summary table: {summary_path}")
    print(f"[ok] report: {report_path}")
    print(f"[ok] heatmap: {heatmap_path}")
    print(f"[ok] dominant lag distribution: {dist_path}")
    print(f"[ok] representative profiles: {examples_path}")
    print(f"[ok] entropy vs presence scatter: {scatter_path}")


if __name__ == "__main__":
    main()
