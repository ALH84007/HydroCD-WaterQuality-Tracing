import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../../"))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from wq_causal.utils.analysis_paths import causal_full_timeline_dir, timeline_root
except Exception:
    from wq_causal.utils.analysis_paths import causal_full_timeline_dir, timeline_root


def _resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(CURRENT_DIR, path))


def _find_existing_dir(candidates: Sequence[str]) -> str:
    for path in candidates:
        if os.path.isdir(path):
            return path
    return candidates[0]


def _find_existing_file(candidates: Sequence[str]) -> str:
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def _timeline_dir(experiment_dir: str) -> str:
    return _find_existing_dir(
        [
            causal_full_timeline_dir(experiment_dir),
            os.path.join(experiment_dir, "analysis", "report", "causal_full_timeline"),
        ]
    )


def _graph_robustness_dir(experiment_dir: str) -> str:
    return _find_existing_dir(
        [
            os.path.join(experiment_dir, "analysis", "20_structure", "graph_robustness"),
            os.path.join(experiment_dir, "analysis", "report", "graph_robustness"),
        ]
    )


def _load_common_edges(anchor_experiment_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    graph_dir = _graph_robustness_dir(anchor_experiment_dir)
    base_path = _find_existing_file([os.path.join(graph_dir, "base_common_edges.csv")])
    bypass_path = _find_existing_file([os.path.join(graph_dir, "bypass_common_edges.csv")])
    if not os.path.exists(base_path) or not os.path.exists(bypass_path):
        raise FileNotFoundError(
            "Missing common-edge files. Run analyze_graph_robustness.py first to create "
            "`base_common_edges.csv` and `bypass_common_edges.csv`."
        )
    base_df = pd.read_csv(base_path, dtype={"src_id": str, "dst_id": str})
    bypass_df = pd.read_csv(bypass_path, dtype={"src_id": str, "dst_id": str})
    return base_df, bypass_df


def _load_edge_timeline_tables(experiment_dir: str) -> Dict[str, pd.DataFrame]:
    timeline_dir = _timeline_dir(experiment_dir)
    summary_path = os.path.join(timeline_dir, "full_timeline_extraction_summary.json")
    edge_summary_path = os.path.join(timeline_dir, "full_timeline_edge_event_summary.csv")
    edge_season_path = os.path.join(timeline_dir, "full_timeline_edge_season_summary.csv")
    month_path = os.path.join(timeline_dir, "full_timeline_month_summary.csv")

    missing = [p for p in [summary_path, edge_summary_path, edge_season_path, month_path] if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"Full timeline outputs are incomplete for {experiment_dir}. Missing: {missing}"
        )

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    edge_summary = pd.read_csv(edge_summary_path, dtype={"src_id": str, "dst_id": str, "edge_key": str})
    edge_season = pd.read_csv(edge_season_path, dtype={"src_id": str, "dst_id": str, "edge_key": str})
    month_df = pd.read_csv(month_path)
    return {
        "summary": summary,
        "edge_summary": edge_summary,
        "edge_season": edge_season,
        "month_summary": month_df,
        "timeline_dir": timeline_dir,
    }


def _dominant_season_map(edge_season_df: pd.DataFrame) -> pd.DataFrame:
    df = edge_season_df.copy()
    df["sample_activation_count"] = pd.to_numeric(df["sample_activation_count"], errors="coerce").fillna(0.0)
    df["mean_peak_lag"] = pd.to_numeric(df["mean_peak_lag"], errors="coerce")
    df = df.sort_values(
        ["edge_key", "sample_activation_count", "mean_activation_strength"],
        ascending=[True, False, False],
    )
    dominant = df.groupby("edge_key", as_index=False).first()
    keep = ["edge_key", "season", "sample_activation_count", "mean_activation_strength", "mean_peak_lag"]
    keep = [c for c in keep if c in dominant.columns]
    dominant = dominant[keep].rename(
        columns={
            "season": "dominant_season",
            "sample_activation_count": "dominant_season_event_count",
            "mean_activation_strength": "dominant_season_mean_activation_strength",
            "mean_peak_lag": "dominant_season_mean_peak_lag",
        }
    )
    return dominant


def _presence_bucket(ratio: float) -> str:
    if pd.isna(ratio):
        return "unknown"
    ratio = float(ratio)
    if ratio >= 0.95:
        return "persistent"
    if ratio >= 0.5:
        return "frequent"
    if ratio >= 0.1:
        return "intermittent"
    return "rare"


def _prepare_common_edge_long(
    common_edges: pd.DataFrame,
    edge_summary: pd.DataFrame,
    edge_season: pd.DataFrame,
    label: str,
    edge_type: str,
) -> pd.DataFrame:
    common = common_edges.copy()
    common["src_id"] = common["src_id"].astype(str)
    common["dst_id"] = common["dst_id"].astype(str)
    common["edge_key"] = common["src_id"].astype(str) + "->" + common["dst_id"].astype(str)

    summary_df = edge_summary.copy()
    summary_df["edge_key"] = summary_df["edge_key"].astype(str)
    season_df = _dominant_season_map(edge_season)

    df = common.merge(summary_df, on="edge_key", how="left")
    df = df.merge(season_df, on="edge_key", how="left")
    df["experiment_label"] = label
    df["edge_type"] = edge_type
    df["sample_activation_count"] = pd.to_numeric(df.get("sample_activation_count"), errors="coerce").fillna(0.0)
    df["mean_activation_strength"] = pd.to_numeric(df.get("mean_activation_strength"), errors="coerce")
    df["mean_peak_lag"] = pd.to_numeric(df.get("mean_peak_lag"), errors="coerce")
    df["presence_ratio_full_timeline"] = pd.to_numeric(df.get("presence_ratio_full_timeline"), errors="coerce")
    df["presence_bucket_full_timeline"] = df["presence_ratio_full_timeline"].apply(_presence_bucket)
    df["edge_found_in_full_timeline"] = df["sample_activation_count"] > 0
    return df


def _overall_summary(long_df: pd.DataFrame, edge_type: str) -> Dict[str, object]:
    present = long_df[long_df["edge_found_in_full_timeline"]].copy()
    out: Dict[str, object] = {
        "edge_type": edge_type,
        "common_edge_count": int(long_df["edge_key"].nunique()),
        "experiment_count": int(long_df["experiment_label"].nunique()),
        "experiment_edge_rows": int(len(long_df)),
        "found_edge_rows": int(present["edge_found_in_full_timeline"].sum()),
        "found_edge_ratio": float(long_df["edge_found_in_full_timeline"].mean()) if len(long_df) else None,
    }
    if len(present):
        for col in [
            "sample_activation_count",
            "mean_activation_strength",
            "mean_peak_lag",
            "presence_ratio_full_timeline",
            "same_basin_context",
            "same_river_context",
            "same_type_context",
        ]:
            if col in present.columns:
                vals = pd.to_numeric(present[col], errors="coerce")
                vals = vals.dropna()
                if len(vals):
                    out[f"{col}_mean"] = float(vals.mean())
                    out[f"{col}_median"] = float(vals.median())
        for col in [
            "temporal_class_context",
            "structure_role_context",
            "dominant_season",
            "order_transition_context",
            "presence_bucket_full_timeline",
        ]:
            if col in present.columns:
                vc = present[col].fillna("NA").value_counts().head(10)
                out[f"{col}_top"] = {str(k): int(v) for k, v in vc.items()}
    return out


def _experiment_level_summary(long_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (edge_type, label), g in long_df.groupby(["edge_type", "experiment_label"], dropna=False):
        present = g[g["edge_found_in_full_timeline"]].copy()
        rec: Dict[str, object] = {
            "edge_type": edge_type,
            "experiment_label": label,
            "common_edge_count": int(g["edge_key"].nunique()),
            "found_common_edge_count": int(present["edge_key"].nunique()),
            "found_common_edge_ratio": float(present["edge_key"].nunique() / max(g["edge_key"].nunique(), 1)),
            "total_sample_activation_count": float(pd.to_numeric(present.get("sample_activation_count"), errors="coerce").fillna(0).sum()),
        }
        for col in [
            "mean_activation_strength",
            "mean_peak_lag",
            "presence_ratio_full_timeline",
            "same_basin_context",
            "same_river_context",
            "same_type_context",
        ]:
            if col in present.columns:
                vals = pd.to_numeric(present[col], errors="coerce").dropna()
                if len(vals):
                    rec[f"{col}_mean"] = float(vals.mean())
                    rec[f"{col}_median"] = float(vals.median())
        if "dominant_season" in present.columns:
            vc = present["dominant_season"].fillna("NA").value_counts()
            if len(vc):
                rec["top_dominant_season"] = str(vc.index[0])
                rec["top_dominant_season_count"] = int(vc.iloc[0])
        rows.append(rec)
    return pd.DataFrame(rows)


def _cross_experiment_edge_consistency(long_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (edge_type, edge_key), g in long_df.groupby(["edge_type", "edge_key"], dropna=False):
        rec: Dict[str, object] = {
            "edge_type": edge_type,
            "edge_key": edge_key,
            "experiment_count": int(g["experiment_label"].nunique()),
            "found_in_all_experiments": bool(g["edge_found_in_full_timeline"].all()),
        }
        if "dominant_season" in g.columns:
            seasons = g["dominant_season"].fillna("NA")
            vc = seasons.value_counts()
            if len(vc):
                rec["dominant_season_mode"] = str(vc.index[0])
                rec["dominant_season_mode_count"] = int(vc.iloc[0])
                rec["dominant_season_consistent_all"] = bool(len(vc) == 1)
        for col in ["sample_activation_count", "mean_activation_strength", "mean_peak_lag", "presence_ratio_full_timeline"]:
            vals = pd.to_numeric(g.get(col), errors="coerce").dropna()
            if len(vals):
                rec[f"{col}_mean"] = float(vals.mean())
                rec[f"{col}_std"] = float(vals.std(ddof=0))
                rec[f"{col}_cv"] = float(vals.std(ddof=0) / vals.mean()) if float(vals.mean()) != 0 else None
        rows.append(rec)
    return pd.DataFrame(rows)


def _season_distribution(long_df: pd.DataFrame, edge_season_tables: Dict[str, pd.DataFrame], edge_type: str) -> pd.DataFrame:
    edge_keys = set(long_df.loc[long_df["edge_type"] == edge_type, "edge_key"].astype(str).unique().tolist())
    rows: List[Dict[str, object]] = []
    for label, df in edge_season_tables.items():
        use = df[df["edge_key"].astype(str).isin(edge_keys)].copy()
        if use.empty:
            continue
        grp = (
            use.groupby("season", dropna=False)
            .agg(
                sample_activation_count=("sample_activation_count", "sum"),
                unique_edges=("edge_key", "nunique"),
                mean_activation_strength=("mean_activation_strength", "mean"),
                mean_peak_lag=("mean_peak_lag", "mean"),
            )
            .reset_index()
        )
        total = float(grp["sample_activation_count"].sum())
        grp["season_event_ratio"] = grp["sample_activation_count"] / total if total > 0 else np.nan
        grp["edge_type"] = edge_type
        grp["experiment_label"] = label
        rows.append(grp)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def analyze_common_edge_timeline_robustness(
    experiment_dirs: Sequence[str],
    labels: Optional[Sequence[str]] = None,
    output_dir: Optional[str] = None,
) -> Dict[str, object]:
    resolved_dirs = [_resolve_path(p) for p in experiment_dirs]
    if len(resolved_dirs) < 2:
        raise ValueError("Need at least two experiment directories.")
    if labels is None:
        labels = [os.path.basename(p) for p in resolved_dirs]
    if len(labels) != len(resolved_dirs):
        raise ValueError("labels must have the same length as experiment_dirs")

    anchor_experiment_dir = resolved_dirs[0]
    if output_dir is None:
        output_dir = os.path.join(timeline_root(anchor_experiment_dir), "common_edge_timeline_robustness")
    output_dir = _resolve_path(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    base_common, bypass_common = _load_common_edges(anchor_experiment_dir)

    timeline_tables: Dict[str, Dict[str, pd.DataFrame]] = {}
    missing_experiments: List[Dict[str, str]] = []
    for label, exp_dir in zip(labels, resolved_dirs):
        try:
            timeline_tables[label] = _load_edge_timeline_tables(exp_dir)
        except FileNotFoundError as e:
            missing_experiments.append({"label": label, "experiment_dir": exp_dir, "error": str(e)})

    if missing_experiments:
        summary = {
            "status": "missing_full_timeline_outputs",
            "labels": list(labels),
            "experiment_dirs": list(resolved_dirs),
            "missing_experiments": missing_experiments,
            "required_files": [
                "full_timeline_extraction_summary.json",
                "full_timeline_edge_event_summary.csv",
                "full_timeline_edge_season_summary.csv",
                "full_timeline_month_summary.csv",
            ],
            "next_step": "Run analyze_causal_full_timeline.py with full data for the missing experiments, then rerun this script.",
        }
        with open(os.path.join(output_dir, "common_edge_timeline_robustness_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary

    long_parts: List[pd.DataFrame] = []
    season_tables: Dict[str, pd.DataFrame] = {}
    for label in labels:
        tables = timeline_tables[label]
        season_tables[label] = tables["edge_season"]
        long_parts.append(_prepare_common_edge_long(base_common, tables["edge_summary"], tables["edge_season"], label, "base"))
        long_parts.append(_prepare_common_edge_long(bypass_common, tables["edge_summary"], tables["edge_season"], label, "bypass"))

    long_df = pd.concat(long_parts, ignore_index=True)
    base_long = long_df[long_df["edge_type"] == "base"].copy()
    bypass_long = long_df[long_df["edge_type"] == "bypass"].copy()

    experiment_summary = _experiment_level_summary(long_df)
    edge_consistency = _cross_experiment_edge_consistency(long_df)
    base_season_dist = _season_distribution(base_long, season_tables, "base")
    bypass_season_dist = _season_distribution(bypass_long, season_tables, "bypass")

    base_long.to_csv(os.path.join(output_dir, "common_base_edges_timeline_long.csv"), index=False, encoding="utf-8-sig")
    bypass_long.to_csv(os.path.join(output_dir, "common_bypass_edges_timeline_long.csv"), index=False, encoding="utf-8-sig")
    experiment_summary.to_csv(os.path.join(output_dir, "common_edge_timeline_experiment_summary.csv"), index=False, encoding="utf-8-sig")
    edge_consistency.to_csv(os.path.join(output_dir, "common_edge_timeline_edge_consistency.csv"), index=False, encoding="utf-8-sig")
    if not base_season_dist.empty:
        base_season_dist.to_csv(os.path.join(output_dir, "common_base_edges_season_distribution.csv"), index=False, encoding="utf-8-sig")
    if not bypass_season_dist.empty:
        bypass_season_dist.to_csv(os.path.join(output_dir, "common_bypass_edges_season_distribution.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "status": "ok",
        "labels": list(labels),
        "experiment_dirs": list(resolved_dirs),
        "base": _overall_summary(base_long, "base"),
        "bypass": _overall_summary(bypass_long, "bypass"),
        "dominant_season_consistency": {
            "base_all_consistent_count": int(
                edge_consistency.loc[
                    (edge_consistency["edge_type"] == "base")
                    & (edge_consistency["dominant_season_consistent_all"] == True),
                    "edge_key",
                ].nunique()
            ) if "dominant_season_consistent_all" in edge_consistency.columns else 0,
            "bypass_all_consistent_count": int(
                edge_consistency.loc[
                    (edge_consistency["edge_type"] == "bypass")
                    & (edge_consistency["dominant_season_consistent_all"] == True),
                    "edge_key",
                ].nunique()
            ) if "dominant_season_consistent_all" in edge_consistency.columns else 0,
        },
        "output_dir": output_dir,
    }
    with open(os.path.join(output_dir, "common_edge_timeline_robustness_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze full-timeline robustness of common stable edges across multiple experiments."
    )
    parser.add_argument("--experiment_dirs", nargs="+", required=True)
    parser.add_argument("--labels", nargs="*")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    labels = args.labels if args.labels else None
    summary = analyze_common_edge_timeline_robustness(
        experiment_dirs=args.experiment_dirs,
        labels=labels,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
