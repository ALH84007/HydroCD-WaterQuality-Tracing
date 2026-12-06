"""Recompute the corrected U/L/R decomposition for one HydroCD robustness run.

Code path
---------
Everything that produces a number here comes from the *current* project code:

  * `0511_ana/06_causal_attribution/06.6_extract_ulr_decomposition.py`
    - `build_full_dataset`, `load_model`, `compute_ul_components`,
      `prepare_events`, `extract_event_ulr_from_precomputed`
    - `compute_ul_components` line ~165 is the corrected attribution
      denominator: `x_causal_attr_t = x_causal_t / (w_sum + eps)` (no delta_0).
      The gated `u_term / l_term / x_base` are still computed but are NOT used
      for the shares, exactly as in the corrected 06.6.
  * `draft/SI/data/share_uncertainty_robust_runs.py`
    - `discover_runs`, `EVENTS_PATH`, `load_066_module` (which also applies the
      `torch.load(weights_only=False)` patch)

Two performance changes, both provably value-preserving, are applied and are
verified against the unmodified path by `--verify-groups`:

  1. `get_dynamic_sparse_edges` is memoised on the mask vector. It is a pure
     function of (topology, mask_t, distance, velocity_max, delta_t, k_max) and
     the first three are fixed model buffers; the whole dataset contains only
     462 distinct mask vectors.
  2. The stage-2 transformer predictor and `compute_baseline_prediction` are
     skipped. `HydroCDModel.forward` computes them, but the decomposition uses
     only `Z_h`, `B_causal`, `edge_indices` and `delta_0`, none of which depend
     on either. `Y_pred` and `outputs["X_base"]` are never read downstream.

Batching across samples is deliberately NOT used: `SparseCSLModule.forward`
derives the admissible edge set from `mask.any(dim=0)` when B>1, which would
change the graph. Every sample is forwarded with batch size 1, as in 06.6.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
SI_DATA_DIR = HERE.parent
ROOT = SI_DATA_DIR.parents[2]
sys.path.insert(0, str(ROOT))


def load_sur():
    spec = importlib.util.spec_from_file_location(
        "share_uncertainty_robust_runs", SI_DATA_DIR / "share_uncertainty_robust_runs.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["share_uncertainty_robust_runs"] = mod
    spec.loader.exec_module(mod)
    return mod


def install_edge_cache(mode: str = "cpu"):
    """Memoise get_dynamic_sparse_edges on the mask vector (pure function).

    mode="cpu"  keep the cached tensors in host memory and copy to the device
                on each hit. A device-resident cache pins hundreds of small
                blocks inside the CUDA caching allocator's segments, which on
                this 4 GB card fragments the pool badly enough that the large
                transient allocations start falling back to cudaMalloc /
                cudaFree on every step.
    mode="gpu"  keep them on the device.
    mode="none" no memoisation; the original function runs every call.
    """
    import wq_causal.models.csl as csl_mod

    original = csl_mod.get_dynamic_sparse_edges
    cache = {}
    stats = {"calls": 0, "misses": 0, "mode": mode}
    if mode == "none":
        return stats, (lambda: None)

    def cached(topology, mask, distance, velocity_max, delta_t, k_max):
        stats["calls"] += 1
        key = None if mask is None else mask.detach().to("cpu").numpy().tobytes()
        hit = cache.get(key)
        if hit is None:
            stats["misses"] += 1
            ei, lm = original(topology, mask, distance, velocity_max, delta_t, k_max)
            cache[key] = (ei.to("cpu"), lm.to("cpu")) if mode == "cpu" else (ei, lm)
            return ei, lm
        ei, lm = hit
        if mode == "cpu":
            dev = mask.device if mask is not None else ei.device
            return ei.to(dev, non_blocking=True), lm.to(dev, non_blocking=True)
        return ei, lm

    csl_mod.get_dynamic_sparse_edges = cached

    def restore():
        csl_mod.get_dynamic_sparse_edges = original

    return stats, restore


def fast_forward(model, batch, m066):
    """Replicates HydroCDModel.forward(stage='stage2') for the fields the
    decomposition reads, skipping the predictor and the gated baseline."""
    with torch.no_grad():
        Z_h, _Z_f = model._build_features_impl(
            batch["targets_h"],
            batch["history_covars"],
            batch["masks_h"],
            batch["time_features_h"],
            batch["future_covars"],
            batch["masks_f"],
            batch["time_features_f"],
            batch["geo_embeddings"],
        )
        raw_topology = batch.get("topology")
        if raw_topology is None or raw_topology.numel() == 0:
            raw_topology = model.topology_matrix
        elif raw_topology.dim() == 3:
            raw_topology = raw_topology[0]
        raw_distance = batch.get("distance")
        if raw_distance is None or raw_distance.numel() == 0:
            raw_distance = model.distance_matrix
        elif raw_distance.dim() == 3:
            raw_distance = raw_distance[0]
        raw_velocity = batch.get("velocity_max")
        if raw_velocity is None or raw_velocity.numel() == 0:
            raw_velocity = model.velocity_matrix
        elif raw_velocity.dim() == 3:
            raw_velocity = raw_velocity[0]

        B_causal, attn_weights, edge_indices = model.csl(
            Z_h, batch["masks_h"],
            topology=raw_topology, distance=raw_distance, velocity_max=raw_velocity,
        )
        outputs = {
            "Y_pred": None,
            "B_causal": B_causal,
            "attn_weights": attn_weights,
            "edge_indices": edge_indices,
            "Z_h": Z_h,
            "delta_0": model.delta_0,
            "X_base": None,
        }
        pieces = m066.compute_ul_components(
            z_h=Z_h,
            masks_h=batch["masks_h"],
            b_causal=B_causal,
            edge_indices=edge_indices,
            delta_0=model.delta_0,
            target_dim=model.config.o,
        )
    return outputs, pieces


NUMERIC_FIELDS = [
    "delta_0", "y_norm", "u_norm", "l_norm", "r_norm", "u_pred_norm", "l_pred_norm",
    "x_base_norm", "y_raw", "target_mean_raw", "y_centered_raw", "u_raw", "l_raw",
    "r_raw_centered", "u_pred_raw", "l_pred_raw", "x_base_raw_centered",
    "u_directed", "l_directed", "r_directed",
    "u_share_signed", "l_share_signed", "r_share_signed",
    "u_share_pos", "l_share_pos", "r_share_pos",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", default=str(HERE / "per_run_events"))
    ap.add_argument("--verify-groups", type=int, default=0,
                    help="Compare fast path against unmodified 06.6 forward_sample "
                         "on the first N sample groups, then continue.")
    ap.add_argument("--limit-groups", type=int, default=0)
    ap.add_argument("--edge-cache", choices=["cpu", "gpu", "none"], default="cpu")
    ap.add_argument("--progress-every", type=int, default=250)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    sur = load_sur()
    m066 = sur.load_066_module()          # also patches torch.load(weights_only=False)
    stats, _restore = install_edge_cache(args.edge_cache)

    runs = {r.run: r for r in sur.discover_runs()}
    if args.run not in runs:
        raise SystemExit(f"run not found: {args.run}; available={sorted(runs)}")
    meta = runs[args.run]
    print(f"[01] run={meta.run} group={meta.perturbation_group} seed={meta.seed} "
          f"temp={meta.gumbel_temperature} sparse={meta.lambda_sparse}", flush=True)
    print(f"[01] exp_dir={meta.exp_dir}", flush=True)
    ckpt = Path(meta.checkpoint_path)
    print(f"[01] checkpoint exists={ckpt.exists()} bytes={ckpt.stat().st_size if ckpt.exists() else -1}",
          flush=True)

    t_start = time.time()
    config, split_manifest, exp_dir = m066.load_experiment_state(exp_dir=meta.exp_dir)
    dataset = m066.build_full_dataset(config, split_manifest)
    dev = torch.device(args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = m066.load_model(Path(exp_dir), dataset, config, dev)
    print(f"[01] dataset samples={len(dataset)} stations={len(dataset.station_ids)} "
          f"device={dev} delta_0={float(model.delta_0):.10f} "
          f"({time.time()-t_start:.1f}s)", flush=True)

    station_ids = [str(x) for x in dataset.station_ids]
    station_to_idx = {s: i for i, s in enumerate(station_ids)}
    var_to_idx = {str(v): i for i, v in enumerate(config.target_variables)}
    ts_to_idx = {pd.Timestamp(ts): i for i, ts in enumerate(dataset.processor.timestamps)}

    events = pd.read_csv(sur.EVENTS_PATH)
    n_input = len(events)
    events = m066.prepare_events(events, ts_to_idx, station_to_idx, var_to_idx,
                                 int(dataset.config.t_in))
    elig = events[events["eligible"] & (events["sample_idx"] < len(dataset))].copy()
    n_groups = int(elig["sample_idx"].nunique())
    print(f"[01] input_rows={n_input} eligible={len(elig)} ineligible={n_input-len(elig)} "
          f"sample_groups={n_groups}", flush=True)

    # ---- equivalence check against the unmodified 06.6 forward path ----
    verify_report = None
    if args.verify_groups > 0:
        max_abs = 0.0
        n_cmp = 0
        mism = 0
        tensor_exact = True
        selfdiff = 0.0
        for gi, (sample_idx, gdf) in enumerate(elig.groupby("sample_idx", sort=True)):
            if gi >= args.verify_groups:
                break
            ref = m066.forward_sample(dataset=dataset, sample_idx=int(sample_idx),
                                      model=model, device=dev)
            sample = dataset[int(sample_idx)]
            batch = m066.move_batch_to_device(m066.unsqueeze_batch(sample), dev)
            fo, fp = fast_forward(model, batch, m066)
            # (a) the model-level quantities the decomposition reads must be EXACT
            ro = ref[2]["outputs"]
            if not torch.equal(ro["Z_h"], fo["Z_h"]):
                tensor_exact = False
            if not all(torch.equal(a, b) for a, b in zip(ro["B_causal"], fo["B_causal"])):
                tensor_exact = False
            if not all(torch.equal(a, b) for a, b in zip(ro["edge_indices"], fo["edge_indices"])):
                tensor_exact = False
            if float(ro["delta_0"]) != float(fo["delta_0"]):
                tensor_exact = False
            # (b) calibrate the intrinsic CUDA scatter_add jitter of the *reference*
            #     path against itself, so the tolerance is not an excuse
            ref2 = m066.forward_sample(dataset=dataset, sample_idx=int(sample_idx),
                                       model=model, device=dev)
            selfdiff = max(selfdiff, float(
                (ref[2]["pieces"]["x_causal_raw"] - ref2[2]["pieces"]["x_causal_raw"]).abs().max()))
            for _, row in gdf.iterrows():
                a = m066.extract_event_ulr_from_precomputed(
                    row=row, dataset=dataset, batch=ref[1], outputs=ref[2]["outputs"],
                    pieces=ref[2]["pieces"], station_to_idx=station_to_idx,
                    var_to_idx=var_to_idx, device=dev)
                b = m066.extract_event_ulr_from_precomputed(
                    row=row, dataset=dataset, batch=batch, outputs=fo, pieces=fp,
                    station_to_idx=station_to_idx, var_to_idx=var_to_idx, device=dev)
                if (a is None) != (b is None):
                    mism += 1
                    continue
                if a is None:
                    continue
                n_cmp += 1
                if a["dominant_source"] != b["dominant_source"]:
                    mism += 1
                for f in NUMERIC_FIELDS:
                    d = abs(float(a[f]) - float(b[f]))
                    max_abs = max(max_abs, d)
        verify_report = {
            "groups": args.verify_groups,
            "rows_compared": n_cmp,
            "model_tensors_bit_identical": tensor_exact,
            "max_abs_diff_fast_vs_066": max_abs,
            "max_abs_diff_066_vs_itself": selfdiff,
            "dominance_mismatches": mism,
        }
        print(f"[01] VERIFY fast-vs-06.6: {verify_report}", flush=True)
        if mism > 0 or not tensor_exact or max_abs > 1e-5:
            raise SystemExit(f"[01] FATAL: fast path diverges from 06.6: {verify_report}")

    # ---- full extraction ----
    rows = []
    t0 = time.time()
    done = 0
    for sample_idx, gdf in elig.groupby("sample_idx", sort=True):
        sample = dataset[int(sample_idx)]
        batch = m066.move_batch_to_device(m066.unsqueeze_batch(sample), dev)
        outputs, pieces = fast_forward(model, batch, m066)
        for _, row in gdf.iterrows():
            rec = m066.extract_event_ulr_from_precomputed(
                row=row, dataset=dataset, batch=batch, outputs=outputs, pieces=pieces,
                station_to_idx=station_to_idx, var_to_idx=var_to_idx, device=dev)
            if rec is not None:
                rows.append(rec)
        done += 1
        if done % args.progress_every == 0 or done == n_groups:
            el = time.time() - t0
            mem = (f"resv={torch.cuda.memory_reserved()/2**20:.0f}MiB "
                   f"alloc={torch.cuda.memory_allocated()/2**20:.0f}MiB"
                   if dev.type == "cuda" else "")
            print(f"[01] {meta.run}: group {done}/{n_groups} rows={len(rows)} "
                  f"elapsed={el/60:.2f}min per_group={el/done:.3f}s "
                  f"eta={el/done*(n_groups-done)/60:.1f}min "
                  f"cache[{stats['mode']}] hit={1-stats['misses']/max(stats['calls'],1):.4f} "
                  f"({stats['misses']} misses) {mem}", flush=True)
        if args.limit_groups and done >= args.limit_groups:
            break

    df = pd.DataFrame(rows)
    df["run"] = meta.run
    df["perturbation_group"] = meta.perturbation_group
    df["seed"] = meta.seed
    df["gumbel_temperature"] = meta.gumbel_temperature
    df["lambda_sparse"] = meta.lambda_sparse

    out_path = outdir / f"events_{meta.run}.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[01] saved {out_path} rows={len(df)}", flush=True)

    summary = {
        "run": meta.run,
        "perturbation_group": meta.perturbation_group,
        "seed": meta.seed,
        "gumbel_temperature": meta.gumbel_temperature,
        "lambda_sparse": meta.lambda_sparse,
        "checkpoint_path": meta.checkpoint_path,
        "checkpoint_bytes": ckpt.stat().st_size,
        "delta_0": float(model.delta_0),
        "n_input_event_rows": int(n_input),
        "n_eligible_event_rows": int(len(elig)),
        "n_sample_groups": int(n_groups),
        "n_extracted_rows": int(len(df)),
        "n_dataset_samples": int(len(dataset)),
        "n_stations": int(len(station_ids)),
        "target_variables": [str(v) for v in config.target_variables],
        "mean_u_share": float(df["u_share_pos"].mean()),
        "mean_l_share": float(df["l_share_pos"].mean()),
        "mean_r_share": float(df["r_share_pos"].mean()),
        "local_dominant_pct": float(df["dominant_source"].eq("local_persistence").mean() * 100),
        "residual_dominant_pct": float(df["dominant_source"].eq("external_shock").mean() * 100),
        "upstream_dominant_pct": float(df["dominant_source"].eq("upstream").mean() * 100),
        "uncertain_dominant_pct": float(df["dominant_source"].eq("uncertain").mean() * 100),
        "edge_cache_calls": stats["calls"],
        "edge_cache_misses": stats["misses"],
        "verify": verify_report,
        "wall_seconds": time.time() - t_start,
    }
    (outdir / f"summary_{meta.run}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[01] " + json.dumps({k: summary[k] for k in
          ["run", "n_extracted_rows", "delta_0", "mean_u_share", "mean_l_share",
           "mean_r_share", "local_dominant_pct", "residual_dominant_pct",
           "upstream_dominant_pct"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
