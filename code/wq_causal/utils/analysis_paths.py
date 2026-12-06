"""Shared output-path helpers for graph-structure, prediction, and robustness scripts."""

from __future__ import annotations

import os


def analysis_root(experiment_dir: str) -> str:
    return os.path.join(experiment_dir, "analysis")


def analysis_full_root(experiment_dir: str) -> str:
    return os.path.join(experiment_dir, "analysis_full")


def benefit_root(experiment_dir: str) -> str:
    return os.path.join(analysis_root(experiment_dir), "10_benefit")


def structure_root(experiment_dir: str) -> str:
    return os.path.join(analysis_root(experiment_dir), "20_structure")


def full_structure_root(experiment_dir: str) -> str:
    return os.path.join(analysis_full_root(experiment_dir), "20_structure")


def timeline_root(experiment_dir: str) -> str:
    return os.path.join(analysis_root(experiment_dir), "30_timeline")


def visuals_root(experiment_dir: str) -> str:
    return os.path.join(analysis_root(experiment_dir), "40_visuals")


def appendix_root(experiment_dir: str) -> str:
    return os.path.join(analysis_root(experiment_dir), "90_appendix")


def benefit_report_dir(experiment_dir: str) -> str:
    return os.path.join(benefit_root(experiment_dir), "causal_benefit_report")


def causal_gain_dir(experiment_dir: str, baseline_label: str) -> str:
    return os.path.join(benefit_root(experiment_dir), f"causal_gain_vs_{baseline_label}")


def causal_structure_dir(experiment_dir: str) -> str:
    return os.path.join(structure_root(experiment_dir), "causal_deep_dive")


def full_causal_structure_dir(experiment_dir: str) -> str:
    return os.path.join(full_structure_root(experiment_dir), "causal_deep_dive")


def topology_dir(experiment_dir: str) -> str:
    return os.path.join(structure_root(experiment_dir), "topology")


def full_topology_dir(experiment_dir: str) -> str:
    return os.path.join(full_structure_root(experiment_dir), "topology")


def causal_full_timeline_dir(experiment_dir: str) -> str:
    return os.path.join(timeline_root(experiment_dir), "causal_full_timeline")
