import argparse
import json
import os
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../../"))


def _resolve_experiment_dir(path: str) -> str:
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(PROJECT_ROOT, path))


def _candidate_paths(experiment_dir: str, file_name: str) -> List[str]:
    return [
        os.path.join(experiment_dir, "analysis_full", "20_structure", "topology", file_name),
        os.path.join(experiment_dir, "analysis", "20_structure", "topology", file_name),
        os.path.join(experiment_dir, "analysis", "report", file_name),
        os.path.join(experiment_dir, "analysis", file_name),
    ]


def _find_existing_path(experiment_dir: str, file_name: str) -> str:
    for path in _candidate_paths(experiment_dir, file_name):
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Cannot find {file_name} under {experiment_dir}")


def _safe_float(value: object) -> Optional[float]:
    try:
        out = float(value)
    except Exception:
        return None
    if not np.isfinite(out):
        return None
    return out


def _load_edge_df(experiment_dir: str, edge_type: str) -> pd.DataFrame:
    if edge_type not in {"base", "bypass"}:
        raise ValueError(f"Unsupported edge type: {edge_type}")
    path = _find_existing_path(experiment_dir, f"{edge_type}_edges.csv")
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {"src_id", "dst_id"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} missing required columns: {required}")
    df = df.copy()
    df["src_id"] = df["src_id"].astype(str)
    df["dst_id"] = df["dst_id"].astype(str)
    if "weight" in df.columns:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    else:
        df["weight"] = np.nan
    df["edge_key"] = df["src_id"] + "->" + df["dst_id"]
    return df


def _load_topology_summary(experiment_dir: str) -> Optional[Dict]:
    try:
        path = _find_existing_path(experiment_dir, "topology_compare_summary.json")
    except FileNotFoundError:
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _jaccard(a: set, b: set) -> Optional[float]:
    union = a | b
    if not union:
        return None
    return len(a & b) / len(union)


def _overlap_coefficient(a: set, b: set) -> Optional[float]:
    denom = min(len(a), len(b))
    if denom == 0:
        return None
    return len(a & b) / denom


def _topk_edge_keys(df: pd.DataFrame, top_k: int) -> List[str]:
    work = df.dropna(subset=["weight"]).copy()
    if work.empty:
        return []
    work["abs_weight"] = work["weight"].abs()
    work = work.sort_values(["abs_weight", "edge_key"], ascending=[False, True])
    return work["edge_key"].head(int(top_k)).tolist()


def _pairwise_overlap_rows(edge_sets: Dict[str, set]) -> List[Dict]:
    rows = []
    labels = list(edge_sets.keys())
    for left, right in combinations(labels, 2):
        a = edge_sets[left]
        b = edge_sets[right]
        inter = a & b
        rows.append(
            {
                "left": left,
                "right": right,
                "left_count": len(a),
                "right_count": len(b),
                "intersection_count": len(inter),
                "union_count": len(a | b),
                "jaccard": _jaccard(a, b),
                "overlap_coefficient": _overlap_coefficient(a, b),
            }
        )
    return rows


def _presence_table(edge_dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    labels = list(edge_dfs.keys())
    merged = None
    for label, df in edge_dfs.items():
        part = df[["edge_key", "src_id", "dst_id", "weight"]].copy()
        part = part.rename(columns={"weight": f"weight_{label}"})
        part[f"present_{label}"] = 1
        if merged is None:
            merged = part
        else:
            merged = merged.merge(part, on=["edge_key", "src_id", "dst_id"], how="outer")
    assert merged is not None
    for label in labels:
        present_col = f"present_{label}"
        weight_col = f"weight_{label}"
        if present_col not in merged.columns:
            merged[present_col] = 0
        merged[present_col] = merged[present_col].fillna(0).astype(int)
        if weight_col not in merged.columns:
            merged[weight_col] = np.nan
    merged["present_count"] = merged[[f"present_{x}" for x in labels]].sum(axis=1)
    merged["presence_ratio"] = merged["present_count"] / float(len(labels))
    weight_cols = [f"weight_{x}" for x in labels]
    merged["mean_weight"] = merged[weight_cols].mean(axis=1, skipna=True)
    merged["mean_abs_weight"] = merged[weight_cols].abs().mean(axis=1, skipna=True)
    merged = merged.sort_values(
        ["present_count", "mean_abs_weight", "edge_key"],
        ascending=[False, False, True],
    )
    return merged


def _summary_from_presence(presence_df: pd.DataFrame, labels: Sequence[str]) -> Dict:
    common_df = presence_df[presence_df["present_count"] == len(labels)]
    stable_df = presence_df[presence_df["presence_ratio"] >= 0.75]
    return {
        "run_count": int(len(labels)),
        "union_edge_count": int(len(presence_df)),
        "common_edge_count": int(len(common_df)),
        "stable_edge_count_at_0_75": int(len(stable_df)),
        "common_edge_ratio_within_union": float(len(common_df) / len(presence_df)) if len(presence_df) else None,
        "stable_edge_ratio_within_union": float(len(stable_df) / len(presence_df)) if len(presence_df) else None,
    }


def _topk_overlap_rows(edge_dfs: Dict[str, pd.DataFrame], top_k: int) -> List[Dict]:
    edge_sets = {label: set(_topk_edge_keys(df, top_k)) for label, df in edge_dfs.items()}
    rows = _pairwise_overlap_rows(edge_sets)
    for row in rows:
        row["top_k"] = int(top_k)
    return rows


def _default_output_dir(experiment_dirs: Sequence[str]) -> str:
    first = os.path.abspath(experiment_dirs[0])
    return os.path.join(first, "analysis", "20_structure", "graph_robustness")


def _experiment_label(path: str) -> str:
    return os.path.basename(os.path.abspath(path))


def run_graph_robustness(
    experiment_dirs: Sequence[str],
    labels: Optional[Sequence[str]] = None,
    output_dir: Optional[str] = None,
    top_k_base: int = 100,
) -> str:
    if len(experiment_dirs) < 2:
        raise ValueError("At least two experiment directories are required")

    resolved_dirs = [_resolve_experiment_dir(p) for p in experiment_dirs]
    if labels is None:
        labels = [_experiment_label(p) for p in resolved_dirs]
    if len(labels) != len(resolved_dirs):
        raise ValueError("labels length must match experiment_dirs length")

    out_dir = os.path.abspath(output_dir or _default_output_dir(resolved_dirs))
    os.makedirs(out_dir, exist_ok=True)

    base_dfs: Dict[str, pd.DataFrame] = {}
    bypass_dfs: Dict[str, pd.DataFrame] = {}
    topology_summaries: Dict[str, Optional[Dict]] = {}
    experiment_rows: List[Dict] = []

    for label, exp_dir in zip(labels, resolved_dirs):
        base_df = _load_edge_df(exp_dir, "base")
        bypass_df = _load_edge_df(exp_dir, "bypass")
        topo_summary = _load_topology_summary(exp_dir)
        base_dfs[label] = base_df
        bypass_dfs[label] = bypass_df
        topology_summaries[label] = topo_summary
        experiment_rows.append(
            {
                "label": label,
                "experiment_dir": exp_dir,
                "base_edge_count": int(len(base_df)),
                "bypass_edge_count": int(len(bypass_df)),
                "base_weight_sum": _safe_float(base_df["weight"].abs().sum()) if "weight" in base_df.columns else None,
                "bypass_weight_sum": _safe_float(bypass_df["weight"].abs().sum()) if "weight" in bypass_df.columns else None,
                "topology_compare_valid": None if topo_summary is None else topo_summary.get("topology_compare_valid"),
                "base_not_in_topology_count": None if topo_summary is None else topo_summary.get("base_not_in_topology_count"),
                "bypass_no_path_count": None if topo_summary is None else topo_summary.get("bypass_no_path_count"),
            }
        )

    base_sets = {label: set(df["edge_key"]) for label, df in base_dfs.items()}
    bypass_sets = {label: set(df["edge_key"]) for label, df in bypass_dfs.items()}
    base_pairwise = pd.DataFrame(_pairwise_overlap_rows(base_sets))
    bypass_pairwise = pd.DataFrame(_pairwise_overlap_rows(bypass_sets))
    topk_base_pairwise = pd.DataFrame(_topk_overlap_rows(base_dfs, top_k_base))

    base_presence = _presence_table(base_dfs)
    bypass_presence = _presence_table(bypass_dfs)

    experiment_df = pd.DataFrame(experiment_rows)
    experiment_df.to_csv(os.path.join(out_dir, "graph_robustness_experiment_summary.csv"), index=False, encoding="utf-8-sig")
    base_pairwise.to_csv(os.path.join(out_dir, "base_pairwise_overlap.csv"), index=False, encoding="utf-8-sig")
    bypass_pairwise.to_csv(os.path.join(out_dir, "bypass_pairwise_overlap.csv"), index=False, encoding="utf-8-sig")
    topk_base_pairwise.to_csv(os.path.join(out_dir, f"base_top{int(top_k_base)}_pairwise_overlap.csv"), index=False, encoding="utf-8-sig")
    base_presence.to_csv(os.path.join(out_dir, "base_edge_presence.csv"), index=False, encoding="utf-8-sig")
    bypass_presence.to_csv(os.path.join(out_dir, "bypass_edge_presence.csv"), index=False, encoding="utf-8-sig")

    common_base = base_presence[base_presence["present_count"] == len(labels)].copy()
    common_bypass = bypass_presence[bypass_presence["present_count"] == len(labels)].copy()
    common_base.to_csv(os.path.join(out_dir, "base_common_edges.csv"), index=False, encoding="utf-8-sig")
    common_bypass.to_csv(os.path.join(out_dir, "bypass_common_edges.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "labels": list(labels),
        "experiment_dirs": resolved_dirs,
        "base": _summary_from_presence(base_presence, labels),
        "bypass": _summary_from_presence(bypass_presence, labels),
        "top_k_base": int(top_k_base),
        "base_top_k_common_count": int(
            len(
                set.intersection(
                    *[set(_topk_edge_keys(df, top_k_base)) for df in base_dfs.values()]
                )
            )
        ) if base_dfs else 0,
        "topology_summaries": topology_summaries,
    }

    with open(os.path.join(out_dir, "graph_robustness_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze graph structure robustness across multiple experiments")
    parser.add_argument(
        "--experiment_dirs",
        nargs="+",
        required=True,
        help="Experiment directories to compare, e.g. baseline and multiple seeds/parameter runs",
    )
    parser.add_argument(
        "--labels",
        nargs="*",
        default=None,
        help="Optional labels corresponding to experiment_dirs",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional output directory; defaults to the first experiment under analysis/20_structure/graph_robustness",
    )
    parser.add_argument(
        "--top_k_base",
        type=int,
        default=100,
        help="Top-K strongest base edges used for strong-edge overlap analysis",
    )
    args = parser.parse_args()

    out_dir = run_graph_robustness(
        experiment_dirs=args.experiment_dirs,
        labels=args.labels,
        output_dir=args.output_dir,
        top_k_base=args.top_k_base,
    )
    print(f"Graph robustness analysis saved to: {out_dir}")


if __name__ == "__main__":
    main()
