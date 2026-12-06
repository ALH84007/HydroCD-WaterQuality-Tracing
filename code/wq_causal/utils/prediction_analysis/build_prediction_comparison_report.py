"""Build prediction comparison tables across baseline, seeds, and parameter perturbations."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Sequence


BASELINE_DIR = r"experiments\20260330_052703"
ROBUST_ROOT = r"experiments_robust"
OUTPUT_PATH = os.path.join(ROBUST_ROOT, "prediction_results_comparison.md")

EXPERIMENTS = [
    ("nocausal", r"experiments_contrast\20260413_182303_nocausal\nocausal\evaluation_results.json"),
    ("baseline", os.path.join(BASELINE_DIR, "evaluation_results.json")),
    ("seed52", os.path.join(ROBUST_ROOT, "20260330_052703__seed52", "evaluation_results.json")),
    ("seed62", os.path.join(ROBUST_ROOT, "20260330_052703__seed62", "evaluation_results.json")),
    ("seed72", os.path.join(ROBUST_ROOT, "20260330_052703__seed72", "evaluation_results.json")),
    ("sparse02", os.path.join(ROBUST_ROOT, "20260330_052703__sparse02", "evaluation_results.json")),
    ("sparse005", os.path.join(ROBUST_ROOT, "20260330_052703__sparse005", "evaluation_results.json")),
    ("temp03", os.path.join(ROBUST_ROOT, "20260330_052703__temp03", "evaluation_results.json")),
    ("temp07", os.path.join(ROBUST_ROOT, "20260330_052703__temp07", "evaluation_results.json")),
]

OVERALL_METRICS_NORMALIZED = [
    "normalized_mae",
    "normalized_rmse",
    "normalized_smape",
    "normalized_r2",
    "normalized_nse",
]
OVERALL_METRICS_RAW = ["mae", "rmse", "smape", "r2", "nse"]
VARIABLES = ["TEM", "PH", "DO", "CON", "NTU", "IMN", "NH_N", "TP", "TN"]
BASINS = [f"H{i:02d}" for i in range(1, 11)]


def _load_all_results() -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for label, path in EXPERIMENTS:
        with open(path, "r", encoding="utf-8") as f:
            out[label] = json.load(f)
    return out


def _fmt(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return f"{float(value):.6f}"
    return str(value)


def _best_value(values: Dict[str, float], higher_is_better: bool) -> float | None:
    cleaned = {k: v for k, v in values.items() if isinstance(v, (int, float))}
    if not cleaned:
        return None
    return max(cleaned.values()) if higher_is_better else min(cleaned.values())


def _table_from_rows(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
) -> str:
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def _overall_table(results: Dict[str, Dict], metrics: Sequence[str], title: str) -> str:
    rows: List[List[str]] = []
    labels = [label for label, _ in EXPERIMENTS]
    for label in labels:
        rec = [label]
        for metric in metrics:
            rec.append(_fmt(results[label].get(metric)))
        rows.append(rec)
    return "### " + title + "\n\n" + _table_from_rows(["experiment", *metrics], rows)


def _rowwise_metric_table(
    results: Dict[str, Dict],
    row_keys: Sequence[str],
    value_getter,
    higher_is_better: bool,
    section_title: str,
) -> str:
    labels = [label for label, _ in EXPERIMENTS]
    rows: List[List[str]] = []
    for row_key in row_keys:
        values = {label: value_getter(results[label], row_key) for label in labels}
        best = _best_value(values, higher_is_better=higher_is_better)
        row = [row_key]
        for label in labels:
            value = values[label]
            text = _fmt(value)
            if best is not None and isinstance(value, (int, float)) and abs(float(value) - float(best)) < 1e-12:
                text = f"**{text}**"
            row.append(text)
        rows.append(row)
    return "### " + section_title + "\n\n" + _table_from_rows(["item", *labels], rows)


def _per_variable_table(results: Dict[str, Dict], metric: str) -> str:
    higher = metric.endswith("_r2")
    return _rowwise_metric_table(
        results=results,
        row_keys=VARIABLES,
        value_getter=lambda d, key: d.get(metric, {}).get(key),
        higher_is_better=higher,
        section_title=f"Overall `{metric}` by variable",
    )


def _per_basin_table(results: Dict[str, Dict], metric_suffix: str) -> str:
    higher = metric_suffix == "r2"
    return _rowwise_metric_table(
        results=results,
        row_keys=BASINS,
        value_getter=lambda d, basin: d.get(f"basin_{basin}_{metric_suffix}"),
        higher_is_better=higher,
        section_title=f"`{metric_suffix}` by basin",
    )


def _per_basin_per_variable_section(results: Dict[str, Dict], metric_suffix: str) -> str:
    higher = metric_suffix == "r2"
    sections: List[str] = [f"## `{metric_suffix}` by basin and variable"]
    labels = [label for label, _ in EXPERIMENTS]
    for basin in BASINS:
        rows: List[List[str]] = []
        for var in VARIABLES:
            values = {
                label: results[label].get(f"basin_{basin}_per_variable_{metric_suffix}", {}).get(var)
                for label in labels
            }
            best = _best_value(values, higher_is_better=higher)
            row = [var]
            for label in labels:
                value = values[label]
                text = _fmt(value)
                if best is not None and isinstance(value, (int, float)) and abs(float(value) - float(best)) < 1e-12:
                    text = f"**{text}**"
                row.append(text)
            rows.append(row)
        sections.append(f"### {basin}\n\n" + _table_from_rows(["variable", *labels], rows))
    return "\n\n".join(sections)


def build_report(results: Dict[str, Dict]) -> str:
    parts: List[str] = [
        "# Forecast performance comparison",
        "",
        "Experiments include the noncausal control, the baseline, three runs with alternative seeds and four parameter perturbations.",
        "",
        "How to read the tables",
        "- The overall tables give normalized and raw metrics.",
        "- The tables by variable, by basin and by basin and variable report `rmse` and `r2`.",
        "- Bold values mark the best result in each row, with lower `rmse` and higher `r2` indicating better performance.",
        "",
        "## Overall results",
        "",
        _overall_table(results, OVERALL_METRICS_NORMALIZED, "Overall normalized metrics"),
        "",
        _overall_table(results, OVERALL_METRICS_RAW, "Overall raw metrics"),
        "",
        "## Overall results by variable",
        "",
        _per_variable_table(results, "per_variable_rmse"),
        "",
        _per_variable_table(results, "per_variable_r2"),
        "",
        "## Results by basin",
        "",
        _per_basin_table(results, "rmse"),
        "",
        _per_basin_table(results, "r2"),
        "",
        _per_basin_per_variable_section(results, "rmse"),
        "",
        _per_basin_per_variable_section(results, "r2"),
        "",
    ]
    return "\n".join(parts)


def main() -> None:
    results = _load_all_results()
    report = build_report(results)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[ok] wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
