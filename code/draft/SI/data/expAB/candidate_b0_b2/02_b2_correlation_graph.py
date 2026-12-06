"""02 - recompute the B2 prewhitened cross-correlation graph.

Only the *summary* of B2's correlation graph was persisted
(`table_ablation_b2_correlation_graph_summary.csv`), so the edge-level peak |CCF| that
the B2 assignment rule needs must be recomputed.  This script does not re-derive the
statistic: it loads `run_zero_learning_baseline_b2.py` as a module and calls its own
`compute_correlation_graph` (:296-407), which calls its own `prewhiten_training_tensor`
(:230-267), `prewhiten_series` (:213-227), `estimate_ar1_phi` (:198-210) and
`lagged_abs_corr` (:270-293).  The edge set and admissible lag windows come from the
same `constraints.get_dynamic_sparse_edges` call the B2 run makes, with the same
full-presence mask, delta_t and k_max.

The model checkpoint is NOT loaded.  `run_zero_learning_baseline_b2.py` obtains the
topology / distance / velocity matrices through `06.6:load_model`, which reads them
from `dataset.processor.get_matrices()` (`06.6_extract_ulr_decomposition.py:55`); this
script calls `get_matrices()` directly.  Nothing is retrained and no GPU is used.

Outputs
    table_02_b2_correlation_edges.csv      src_id, dst_id, peak |CCF|, argmax lag
    table_02_b2_graph_summary_recomputed.csv
    table_02_b2_summary_agreement.csv      recomputed vs the persisted summary
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[5]
EXPAB = ROOT / "draft" / "SI" / "data" / "expAB"
OUT = EXPAB / "candidate_b0_b2"
B2_SCRIPT = EXPAB / "run_zero_learning_baseline_b2.py"
CONSTRAINTS_PATH = ROOT / "wq_causal" / "utils" / "constraints.py"
BASELINE_DIR = ROOT / "experiments" / "20260330_052703"
PUBLISHED_SUMMARY = EXPAB / "table_ablation_b2_correlation_graph_summary.csv"

EDGES_OUT = OUT / "table_02_b2_correlation_edges.csv"
SUMMARY_OUT = OUT / "table_02_b2_graph_summary_recomputed.csv"
AGREE_OUT = OUT / "table_02_b2_summary_agreement.csv"

SCORE_VARIABLES = ["DO", "IMN", "NH_N", "TP", "TN"]
CORR_AGG = "max"       # run_zero_learning_baseline_b2.py --corr-agg default
MIN_PERIODS = 50       # run_zero_learning_baseline_b2.py --min-periods default


def log(m: str) -> None:
    print(f"[02] {m}", flush=True)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    log("loading run_zero_learning_baseline_b2.py as a module (functions reused verbatim)")
    b2 = load_module(B2_SCRIPT, "b2_ref")
    constraints = load_module(CONSTRAINTS_PATH, "constraints_ref")
    module_066 = b2.load_066_module()

    log("loading experiment state and building the full dataset (CPU)")
    config, split_manifest, exp_dir = module_066.load_experiment_state(exp_dir=str(BASELINE_DIR))
    dataset = module_066.build_full_dataset(config, split_manifest)
    device = torch.device("cpu")

    topology, distance, velocity = dataset.processor.get_matrices()
    topology = topology.to(device)
    distance = distance.to(device)
    velocity = velocity.to(device)

    train_ts_end_idx = b2.compute_train_ts_end_idx(config, split_manifest,
                                                   len(dataset.processor.timestamps))
    log(f"timestamps: {len(dataset.processor.timestamps)}, train_ts_end_idx: {train_ts_end_idx}")

    full_mask = torch.ones(topology.shape[0], dtype=torch.bool, device=device)
    edge_index_global, lag_mask_global = constraints.get_dynamic_sparse_edges(
        topology=topology, mask=full_mask, distance=distance, v_max=velocity,
        delta_t=float(config.delta_t), k_max=int(config.k_max),
    )
    log(f"admissible edges: {int(edge_index_global.shape[1])}, "
        f"lag columns: {int(lag_mask_global.shape[1])}, "
        f"delta_t={float(config.delta_t)}, k_max={int(config.k_max)}")

    log("computing the prewhitened CCF graph (this is the expensive step)")
    corr_matrix, best_lag_matrix, summary = b2.compute_correlation_graph(
        dataset=dataset,
        edge_index_global=edge_index_global,
        lag_mask_global=lag_mask_global,
        train_ts_end_idx=train_ts_end_idx,
        agg=CORR_AGG,
        min_periods=MIN_PERIODS,
        score_variable_names=SCORE_VARIABLES,
    )

    station_ids = [str(x) for x in dataset.station_ids]
    src = edge_index_global[0].cpu().numpy()
    dst = edge_index_global[1].cpu().numpy()
    cm = corr_matrix.cpu().numpy()
    bl = best_lag_matrix.cpu().numpy()
    edges = pd.DataFrame({
        "src_id": [station_ids[i] for i in src],
        "dst_id": [station_ids[i] for i in dst],
        "src_idx": src,
        "dst_idx": dst,
        "peak_abs_ccf": cm[src, dst],
        "best_lag": bl[src, dst],
        "n_admissible_lags": lag_mask_global.cpu().numpy().astype(bool).sum(axis=1),
    })
    edges.to_csv(EDGES_OUT, index=False, encoding="utf-8-sig")
    log(f"wrote {EDGES_OUT.name}: {len(edges)} edges, "
        f"{int((edges.peak_abs_ccf > 0).sum())} with a finite peak")

    summary["corr_threshold"] = 0.30
    summary["corr_agg"] = CORR_AGG
    summary["score_variables"] = ",".join(SCORE_VARIABLES)
    summary.to_csv(SUMMARY_OUT, index=False, encoding="utf-8-sig")

    # agreement with the persisted summary of the original B2 run
    pub = pd.read_csv(PUBLISHED_SUMMARY, encoding="utf-8-sig")
    new = pd.read_csv(SUMMARY_OUT, encoding="utf-8-sig")
    rows = []
    for _, pr in pub.iterrows():
        m = new[(new.row_type == pr["row_type"]) & (new.variable == pr["variable"])]
        if m.empty:
            rows.append({"row_type": pr["row_type"], "variable": pr["variable"],
                         "field": "(row)", "published": np.nan, "recomputed": np.nan,
                         "match": False})
            continue
        nr = m.iloc[0]
        for f in ["n_stations", "mean_phi", "median_phi", "p95_phi", "mean_n_obs",
                  "mean_n_pairs", "n_station_pairs", "mean_abs_corr", "p95_abs_corr",
                  "max_abs_corr", "mean_best_lag", "p95_best_lag", "mean_best_pairs"]:
            a, b = pr.get(f, np.nan), nr.get(f, np.nan)
            if pd.isna(a) and pd.isna(b):
                continue
            rows.append({"row_type": pr["row_type"], "variable": pr["variable"], "field": f,
                         "published": a, "recomputed": b,
                         "match": bool(np.isclose(float(a), float(b), rtol=1e-6, atol=1e-6))})
    ag = pd.DataFrame(rows)
    ag.to_csv(AGREE_OUT, index=False, encoding="utf-8-sig")
    bad = ag[~ag["match"]]
    log(f"summary agreement: {int(ag['match'].sum())}/{len(ag)} fields identical")
    for _, rr in bad.iterrows():
        log(f"  MISMATCH {rr['row_type']}/{rr['variable']}/{rr['field']}: "
            f"published {rr['published']} vs recomputed {rr['recomputed']}")


if __name__ == "__main__":
    main()
