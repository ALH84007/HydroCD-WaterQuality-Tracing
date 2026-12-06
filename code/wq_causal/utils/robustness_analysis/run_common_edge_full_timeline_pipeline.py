import argparse
import os
import subprocess
import sys
from typing import Dict, List, Sequence, Tuple

import pandas as pd


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../../"))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from wq_causal.utils.analysis_paths import causal_full_timeline_dir, full_causal_structure_dir, full_topology_dir


DEFAULT_BASELINE_DIR = os.path.join(PROJECT_ROOT, "experiments", "20260330_052703")
DEFAULT_SEED_DIRS = [
    os.path.join(PROJECT_ROOT, "experiments_robust", "20260330_052703__seed52"),
    os.path.join(PROJECT_ROOT, "experiments_robust", "20260330_052703__seed62"),
    os.path.join(PROJECT_ROOT, "experiments_robust", "20260330_052703__seed72"),
]
DEFAULT_LABELS = ["baseline", "seed52", "seed62", "seed72"]
DEFAULT_STATIONS_INFO = os.path.join(PROJECT_ROOT, "data", "real", "stations_info_1.csv")


def _resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(CURRENT_DIR, path))


def _timeline_dir(experiment_dir: str) -> str:
    return causal_full_timeline_dir(experiment_dir)


def _structure_dir(experiment_dir: str) -> str:
    return full_causal_structure_dir(experiment_dir)


def _checkpoint_path(experiment_dir: str) -> str:
    return os.path.join(experiment_dir, "checkpoints", "best_model.pth")


def _required_timeline_files(output_dir: str) -> List[str]:
    return [
        os.path.join(output_dir, "full_timeline_extraction_summary.json"),
        os.path.join(output_dir, "full_timeline_edge_event_summary.csv"),
        os.path.join(output_dir, "full_timeline_edge_season_summary.csv"),
        os.path.join(output_dir, "full_timeline_month_summary.csv"),
    ]


def _has_complete_timeline_output(output_dir: str) -> bool:
    return all(os.path.exists(path) for path in _required_timeline_files(output_dir))


def _ensure_enriched_edge_table(experiment_dir: str, stations_info: str, force: bool = False) -> str:
    output_dir = _structure_dir(experiment_dir)
    output_path = os.path.join(output_dir, "causal_edges_enriched.csv")
    if os.path.exists(output_path) and not force:
        print(f"[skip] enriched edge table exists: {output_path}", flush=True)
        return output_path

    report_dir = full_topology_dir(experiment_dir)
    base_edges_path = os.path.join(report_dir, "base_edges.csv")
    base_profile_path = os.path.join(report_dir, "base_edge_lag_profile.csv")
    bypass_edges_path = os.path.join(report_dir, "bypass_edges.csv")
    bypass_profile_path = os.path.join(report_dir, "bypass_edge_lag_profile.csv")

    if not os.path.exists(base_edges_path) or not os.path.exists(base_profile_path):
        raise FileNotFoundError(
            "Missing base edge inputs for enriched table generation: "
            f"{base_edges_path}, {base_profile_path}"
        )

    from wq_causal.utils.graph_structure import build_structure_context as structure

    os.makedirs(output_dir, exist_ok=True)
    stations = structure._load_station_metadata(stations_info)
    edge_tables = [
        structure._load_edges(base_edges_path, base_profile_path, "base"),
    ]
    if os.path.exists(bypass_edges_path) and os.path.exists(bypass_profile_path):
        edge_tables.append(structure._load_edges(bypass_edges_path, bypass_profile_path, "bypass"))

    edges = pd.concat(edge_tables, ignore_index=True)
    edges = structure._enrich_edges(edges, stations)
    edges = structure._backbone_opportunistic_labels(edges)
    edges = edges.sort_values(["weight", "presence_ratio"], ascending=[False, False]).reset_index(drop=True)
    edges.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[ok] generated enriched edge table: {output_path} rows={len(edges)}", flush=True)
    return output_path


def _run_subprocess(cmd: Sequence[str], cwd: str) -> None:
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print("[run] " + " ".join(f'"{x}"' if " " in x else x for x in cmd), flush=True)
    subprocess.run(list(cmd), cwd=cwd, env=env, check=True)


def _run_full_timeline(
    python_exe: str,
    experiment_dir: str,
    device: str,
    batch_size: int,
    force: bool,
) -> str:
    output_dir = _timeline_dir(experiment_dir)
    if _has_complete_timeline_output(output_dir) and not force:
        print(f"[skip] full timeline outputs exist: {output_dir}", flush=True)
        return output_dir

    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        python_exe,
        os.path.join(PROJECT_ROOT, "wq_causal", "utils", "graph_structure", "analyze_causal_full_timeline.py"),
        "--experiment_dir",
        experiment_dir,
        "--checkpoint",
        _checkpoint_path(experiment_dir),
        "--output_dir",
        output_dir,
        "--device",
        device,
        "--batch_size",
        str(int(batch_size)),
    ]
    _run_subprocess(cmd, cwd=PROJECT_ROOT)
    return output_dir


def _run_common_robustness(
    python_exe: str,
    experiment_dirs: Sequence[str],
    labels: Sequence[str],
    output_dir: str,
) -> None:
    cmd = [
        python_exe,
        os.path.join(CURRENT_DIR, "analyze_common_edge_timeline_robustness.py"),
        "--experiment_dirs",
        *experiment_dirs,
        "--labels",
        *labels,
        "--output_dir",
        output_dir,
    ]
    _run_subprocess(cmd, cwd=PROJECT_ROOT)


def _normalize_inputs(
    baseline_dir: str,
    seed_dirs: Sequence[str],
    labels: Sequence[str] | None,
) -> Tuple[List[str], List[str]]:
    experiment_dirs = [_resolve_path(baseline_dir)] + [_resolve_path(p) for p in seed_dirs]
    if labels is None or len(labels) == 0:
        labels = DEFAULT_LABELS[: len(experiment_dirs)]
    if len(labels) != len(experiment_dirs):
        raise ValueError("labels length must match number of experiment directories")
    return experiment_dirs, list(labels)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full-data full-timeline extraction for robust seeds, then summarize common-edge timeline robustness."
    )
    parser.add_argument("--baseline_dir", type=str, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--seed_dirs", nargs="*", default=DEFAULT_SEED_DIRS)
    parser.add_argument("--labels", nargs="*", default=DEFAULT_LABELS)
    parser.add_argument("--stations_info", type=str, default=DEFAULT_STATIONS_INFO)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--python_exe", type=str, default=sys.executable)
    parser.add_argument("--force_enriched", action="store_true")
    parser.add_argument("--force_timeline", action="store_true")
    parser.add_argument("--include_baseline_timeline", action="store_true")
    args = parser.parse_args()

    experiment_dirs, labels = _normalize_inputs(
        baseline_dir=args.baseline_dir,
        seed_dirs=args.seed_dirs,
        labels=args.labels,
    )
    stations_info = _resolve_path(args.stations_info)
    python_exe = _resolve_path(args.python_exe)
    baseline_dir = experiment_dirs[0]
    seed_dirs = experiment_dirs[1:]

    print("[info] Starting common-edge full-timeline pipeline", flush=True)
    print(f"[info] python_exe={python_exe}", flush=True)
    print(f"[info] device={args.device}, batch_size={args.batch_size}", flush=True)

    if args.include_baseline_timeline:
        _ensure_enriched_edge_table(baseline_dir, stations_info=stations_info, force=args.force_enriched)
        _run_full_timeline(
            python_exe=python_exe,
            experiment_dir=baseline_dir,
            device=args.device,
            batch_size=int(args.batch_size),
            force=args.force_timeline,
        )

    for exp_dir in seed_dirs:
        _ensure_enriched_edge_table(exp_dir, stations_info=stations_info, force=args.force_enriched)
        _run_full_timeline(
            python_exe=python_exe,
            experiment_dir=exp_dir,
            device=args.device,
            batch_size=int(args.batch_size),
            force=args.force_timeline,
        )

    output_dir = os.path.join(baseline_dir, "analysis", "30_timeline", "common_edge_timeline_robustness")
    _run_common_robustness(
        python_exe=python_exe,
        experiment_dirs=experiment_dirs,
        labels=labels,
        output_dir=output_dir,
    )
    print("[done] Pipeline completed", flush=True)
    print(f"[done] common robustness output: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
