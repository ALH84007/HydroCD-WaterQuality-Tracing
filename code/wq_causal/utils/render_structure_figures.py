from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
import torch

from wq_causal.utils.visualizer import Visualizer


def render_structure_figures(
    *,
    model: Any,
    config: Any,
    project_root: str,
    station_ids: List[str],
    station_coords: Dict[str, Any],
    station_basin_id: Dict[str, str],
    station_basin_name: Dict[str, str],
    avg_causal_matrix: np.ndarray,
    avg_base_causal_matrix: np.ndarray | None,
    avg_bypass_causal_matrix: np.ndarray | None,
    avg_lag_matrix: Any,
    base_edge_lag_sum: Dict[Any, np.ndarray],
    bypass_edge_lag_sum: Dict[Any, np.ndarray],
    base_edge_count: Dict[Any, float],
    bypass_edge_count: Dict[Any, float],
    specific_lag_base: Dict[str, Dict[Any, np.ndarray]],
    specific_lag_bypass: Dict[str, Dict[Any, np.ndarray]],
    dynamic_graphs_dict: Dict[str, List[np.ndarray]],
    plot_indices: List[int],
    preds_series: np.ndarray,
    targets_series: np.ndarray,
    target_vars: List[str],
    all_timestamps: List[Any],
    top_k_edges: int,
    dynamic_all_frames: bool,
    plot_lag_graphs: bool,
    render_dynamic_graphs: bool,
    render_time_series: bool,
    target_timestamps: List[str] | None,
    device: Any,
    dirs: Dict[str, str],
    style: Dict[str, Any],
    write_gif_stream: Callable[..., None],
) -> None:
    """Render optional figures for graph-structure analysis outputs."""
    print("Generating visualizations...")
    viz_t0 = time.perf_counter()
    viz_h = Visualizer(save_dir=dirs["heatmaps"])
    viz_global = Visualizer(save_dir=dirs["graphs_global"])

    base_edge_color = style["base_edge_color"]
    bypass_edge_color = style["bypass_edge_color"]
    edge_gamma = float(style["edge_gamma"])
    propagation_top_sources = int(style["propagation_top_sources"])
    propagation_h = int(style["propagation_h"])
    propagation_alpha = float(style["propagation_alpha"])

    basins_shp = os.path.join(project_root, "data", "geo", "10basin", "CN_10Basin_regions_Hcode.shp")
    if not os.path.exists(basins_shp):
        basins_shp = os.path.join(project_root, "data", "geo", "basin_shp", "china_10_river_basins.shp")
    if not os.path.exists(basins_shp):
        basins_shp = None

    try:
        print("Generating heatmaps...")
        viz_h.plot_matrix_heatmap(avg_causal_matrix, "Global Causal Matrix", node_names=station_ids, max_nodes=200, file_name="heatmap_global_causal_matrix.png")
        if avg_base_causal_matrix is not None:
            viz_h.plot_matrix_heatmap(avg_base_causal_matrix, "Base Causal Matrix", node_names=station_ids, max_nodes=200, file_name="heatmap_base_causal_matrix.png")
        if avg_bypass_causal_matrix is not None:
            viz_h.plot_matrix_heatmap(avg_bypass_causal_matrix, "Bypass Causal Matrix", node_names=station_ids, max_nodes=200, file_name="heatmap_bypass_causal_matrix.png")
    except Exception as e:
        print(f"Warning: Failed to plot matrix heatmaps: {e}")

    if avg_lag_matrix is not None:
        viz_prop = Visualizer(save_dir=dirs["propagation"])
        viz_prop_paths = Visualizer(save_dir=dirs["propagation_paths"])
        distances = None
        if hasattr(model, "distance_matrix") and model.distance_matrix is not None:
            distances = model.distance_matrix

        if distances is not None:
            viz_prop.plot_lag_distance_heatmap(
                attn_weights=avg_lag_matrix,
                distances=distances,
                delta_t=config.delta_t,
                title="Causal Lag vs Physical Distance",
            )

        target_nodes = [str(s) for s in config.plot_stations] if config.plot_stations else None
        viz_prop_paths.plot_propagation_path(
            attn_weights=avg_lag_matrix,
            node_names=station_ids,
            target_nodes=target_nodes,
            hop_k=2,
            time_steps=6,
            threshold=0.01,
            lag_start=0,
            lag_end=5,
            file_name="propagation_paths_lag0_5.png",
            title="Propagation Paths (Lag 0-5)",
        )
        viz_prop_paths.plot_propagation_path(
            attn_weights=avg_lag_matrix,
            node_names=station_ids,
            target_nodes=target_nodes,
            hop_k=2,
            time_steps=12,
            threshold=0.01,
            lag_start=0,
            lag_end=11,
            file_name="propagation_paths_lag0_11.png",
            title="Propagation Paths (Lag 0-11)",
        )

        try:
            if isinstance(avg_lag_matrix, torch.Tensor):
                avg_lag_np = avg_lag_matrix.detach().cpu().numpy()
            else:
                avg_lag_np = avg_lag_matrix

            if avg_lag_np.ndim == 5:
                avg_lag_np = avg_lag_np.mean(axis=0)
            if avg_lag_np.ndim == 4:
                avg_lag_np = avg_lag_np.mean(axis=0)

            n_nodes, _, k_count = avg_lag_np.shape
            lag_hours = [float(k) * float(config.delta_t) for k in range(int(k_count))]

            src_candidates: List[int] = []
            if config.plot_stations:
                station_ids_str = [str(s) for s in station_ids]
                for station_id in config.plot_stations:
                    station_id = str(station_id)
                    if station_id in station_ids_str:
                        src_candidates.append(station_ids_str.index(station_id))
            if not src_candidates:
                out_strength = avg_lag_np.sum(axis=(1, 2))
                src_candidates = np.argsort(out_strength)[::-1][: max(1, propagation_top_sources)].tolist()

            for src_i in src_candidates:
                src_sid = str(station_ids[src_i])
                src_dir = os.path.join(dirs["propagation_lag_global"], f"src_{src_sid}")
                os.makedirs(src_dir, exist_ok=True)
                src_viz = Visualizer(save_dir=src_dir)

                frames = []
                vmax = 0.0
                all_vals = []

                for k in range(int(k_count)):
                    w_mat = np.maximum(0.0, avg_lag_np[:, :, k]).astype(np.float64)
                    col_sum = w_mat.sum(axis=0)
                    denom = col_sum + 1e-12
                    p_mat = w_mat / denom[np.newaxis, :]

                    vec = np.zeros(n_nodes, dtype=np.float64)
                    vec[src_i] = 1.0
                    acc = np.zeros(n_nodes, dtype=np.float64)
                    for h in range(propagation_h):
                        vec = vec @ p_mat
                        acc += (propagation_alpha ** h) * vec
                    all_vals.append(acc)
                    vmax = max(vmax, float(np.max(acc)))

                vmax = vmax if vmax > 0 else None
                for k, acc in enumerate(all_vals):
                    src_viz.plot_propagation_map(
                        acc,
                        station_ids,
                        station_coords,
                        basins_shp=basins_shp,
                        title=f"Global Propagation Share (in-normalized, src={src_sid}, lag={lag_hours[k]:.0f}h)",
                        file_name=f"frame_{k:03d}.png",
                        norm_max=vmax,
                    )
                    frames.append(os.path.join(src_dir, f"frame_{k:03d}.png"))

                if len(frames) > 1:
                    try:
                        write_gif_stream(frames, os.path.join(src_dir, "propagation_lag.gif"), fps=2)
                    except Exception as e:
                        print(f"Warning: Failed to create propagation GIF for src {src_sid}: {e}")
        except Exception as e:
            print(f"Warning: Failed to generate propagation lag visualization: {e}")

    common_vmax = 0.0
    common_vmax = max(common_vmax, float(np.max(np.abs(avg_causal_matrix))))
    if avg_base_causal_matrix is not None:
        common_vmax = max(common_vmax, float(np.max(np.abs(avg_base_causal_matrix))))
    if avg_bypass_causal_matrix is not None:
        common_vmax = max(common_vmax, float(np.max(np.abs(avg_bypass_causal_matrix))))
    for frames_list in dynamic_graphs_dict.values():
        for arr in frames_list:
            try:
                common_vmax = max(common_vmax, float(np.max(arr)))
            except Exception:
                pass
    if plot_lag_graphs and base_edge_lag_sum:
        for (src_i, dst_i), vals in base_edge_lag_sum.items():
            count = float(base_edge_count.get((src_i, dst_i), 0.0))
            if count > 0:
                common_vmax = max(common_vmax, float(np.max(vals) / count))
        for (src_i, dst_i), vals in bypass_edge_lag_sum.items():
            count = float(bypass_edge_count.get((src_i, dst_i), 0.0))
            if count > 0:
                common_vmax = max(common_vmax, float(np.max(vals) / count))
        for lag_dict in specific_lag_base.values():
            for vals in lag_dict.values():
                common_vmax = max(common_vmax, float(np.max(vals)))
        for lag_dict in specific_lag_bypass.values():
            for vals in lag_dict.values():
                common_vmax = max(common_vmax, float(np.max(vals)))

    common_vmax = common_vmax if common_vmax > 0 else None
    if common_vmax is not None:
        print(f"Using common color scale: vmin=0, vmax={common_vmax:.6g}")

    try:
        meta = {
            "matrix_direction": "row=src,col=dst",
            "edge_strength": "absolute_W_no_normalization",
            "edge_coloring": "hue(base/bypass)+lightness(strength)",
            "edge_gamma": edge_gamma,
            "base_edge_color": base_edge_color,
            "bypass_edge_color": bypass_edge_color,
            "vmin": 0.0,
            "vmax_common": float(common_vmax) if common_vmax is not None else None,
            "share_normalization": "in-degree",
            "propagation_normalization": "in-degree",
            "propagation_alpha": propagation_alpha,
            "propagation_H": propagation_h,
            "propagation_top_sources": propagation_top_sources,
            "top_k_edges": int(top_k_edges),
            "dynamic_all_frames": bool(dynamic_all_frames),
            "target_timestamps": target_timestamps if target_timestamps is not None else [],
            "device": str(device),
            "basins_shp": basins_shp,
            "station_basin_id_available": bool(station_basin_id),
        }
        with open(os.path.join(dirs["topology"], "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Warning: Failed to write metadata.json: {e}")

    viz_global.plot_causal_graph(
        avg_causal_matrix,
        station_ids,
        title="Global Causal Graph",
        threshold=0.0,
        station_coords=station_coords,
        basins_shp=basins_shp,
        top_k_edges=top_k_edges if top_k_edges > 0 else None,
        base_adj_matrix=avg_base_causal_matrix if avg_base_causal_matrix is not None else None,
        bypass_adj_matrix=avg_bypass_causal_matrix if avg_bypass_causal_matrix is not None else None,
        norm_max=1.0,
        colorbar_unit_interval=True,
        base_edge_color=base_edge_color,
        bypass_edge_color=bypass_edge_color,
        edge_gamma=edge_gamma,
        save_name="graph_global.png",
    )

    basin_arr = np.array(["UNKNOWN"] * len(station_ids), dtype=object)
    if station_basin_id:
        basin_arr = np.array([station_basin_id.get(s, "UNKNOWN") for s in station_ids], dtype=object)
        same_basin = (basin_arr[:, None] == basin_arr[None, :]) & (basin_arr[:, None] != "UNKNOWN") & (basin_arr[None, :] != "UNKNOWN")
        within_mat = avg_causal_matrix * same_basin.astype(avg_causal_matrix.dtype)
        cross_mat = avg_causal_matrix * (~same_basin).astype(avg_causal_matrix.dtype)

        viz_global.plot_causal_graph(
            avg_causal_matrix,
            station_ids,
            title="Global Causal Graph (Within vs Cross Basin)",
            threshold=0.0,
            station_coords=station_coords,
            basins_shp=basins_shp,
            top_k_edges=top_k_edges if top_k_edges > 0 else None,
            base_adj_matrix=within_mat,
            bypass_adj_matrix=cross_mat,
            norm_max=1.0,
            colorbar_unit_interval=True,
            base_edge_color=base_edge_color,
            bypass_edge_color=bypass_edge_color,
            edge_gamma=edge_gamma,
            base_label="Within Basin",
            bypass_label="Cross Basin",
            save_name="graph_global_within_cross_basin.png",
        )

        try:
            within_sum = float(np.sum(within_mat))
            cross_sum = float(np.sum(cross_mat))
            total_sum = within_sum + cross_sum
            summary = {
                "within_strength_sum": within_sum,
                "cross_strength_sum": cross_sum,
                "within_ratio": within_sum / total_sum if total_sum > 0 else None,
                "cross_ratio": cross_sum / total_sum if total_sum > 0 else None,
            }
            with open(os.path.join(dirs["appendix"], "basin_within_cross_summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Warning: Failed to write basin_within_cross_summary.json: {e}")

        try:
            uniq = sorted({b for b in basin_arr.tolist() if b != "UNKNOWN"})
            for bid in uniq:
                idx = np.where(basin_arr == bid)[0]
                if idx.size < 2:
                    continue
                basin_name = None
                for sid in station_ids:
                    if station_basin_id.get(sid) == bid and sid in station_basin_name:
                        basin_name = station_basin_name[sid]
                        break
                if basin_name is not None:
                    try:
                        str(basin_name).encode("ascii")
                    except Exception:
                        basin_name = None
                title = f"Basin {bid}" if basin_name is None else f"Basin {bid} ({basin_name})"
                basin_dir = os.path.join(dirs["graphs_basin"], bid)
                os.makedirs(basin_dir, exist_ok=True)
                basin_viz = Visualizer(save_dir=basin_dir)
                sub_adj = avg_causal_matrix[np.ix_(idx, idx)]
                sub_base = avg_base_causal_matrix[np.ix_(idx, idx)] if avg_base_causal_matrix is not None else None
                sub_bypass = avg_bypass_causal_matrix[np.ix_(idx, idx)] if avg_bypass_causal_matrix is not None else None
                sub_coords = {station_ids[i]: station_coords[station_ids[i]] for i in idx.tolist() if station_ids[i] in station_coords}
                sub_names = [station_ids[i] for i in idx.tolist()]
                basin_viz.plot_causal_graph(
                    sub_adj,
                    sub_names,
                    title=title,
                    threshold=0.0,
                    station_coords=sub_coords,
                    basins_shp=basins_shp,
                    basin_id=str(bid),
                    top_k_edges=top_k_edges if top_k_edges > 0 else None,
                    base_adj_matrix=sub_base,
                    bypass_adj_matrix=sub_bypass,
                    norm_max=1.0,
                    colorbar_unit_interval=True,
                    base_edge_color=base_edge_color,
                    bypass_edge_color=bypass_edge_color,
                    edge_gamma=edge_gamma,
                    save_name=f"graph_basin_{bid}.png",
                )
        except Exception as e:
            print(f"Warning: Failed to generate basin graphs: {e}")
    print(f"Static causal graph saved. elapsed={time.perf_counter() - viz_t0:.1f}s")

    if render_dynamic_graphs:
        max_frames = 0 if dynamic_all_frames else config.dynamic_graph_frames
        for ts_key, frames_list in dynamic_graphs_dict.items():
            if not frames_list:
                continue
            print(f"Generating dynamic graphs for target: {ts_key}")
            safe_ts_key = "default_first_sample" if ts_key == "default_first_sample" else str(ts_key).replace(" ", "_").replace(":", "-").replace("/", "-")
            target_viz_dir = os.path.join(dirs["graphs_dynamic"], safe_ts_key)

            try:
                unique_bids = []
                for bid in list(dict.fromkeys(basin_arr.tolist())):
                    if np.any(basin_arr == bid):
                        unique_bids.append(bid)
            except Exception:
                unique_bids = list(dict.fromkeys(basin_arr.tolist()))

            for bid in unique_bids:
                idx = np.where(basin_arr == bid)[0]
                if idx.size == 0:
                    continue
                safe_bid = str(bid).replace(" ", "_").replace(":", "-").replace("/", "-")
                basin_viz_dir = os.path.join(target_viz_dir, f"basin_{safe_bid}")
                os.makedirs(basin_viz_dir, exist_ok=True)
                basin_viz = Visualizer(save_dir=basin_viz_dir)

                sub_names = [station_ids[i] for i in idx.tolist()]
                sub_coords = {sid: station_coords[sid] for sid in sub_names if sid in station_coords}
                sub_frames = []
                for frame_adj in frames_list:
                    if torch.is_tensor(frame_adj):
                        frame_adj = frame_adj.detach().cpu().numpy()
                    sub_frames.append(frame_adj[np.ix_(idx, idx)])

                sub_base = avg_base_causal_matrix[np.ix_(idx, idx)] if avg_base_causal_matrix is not None else None
                sub_bypass = avg_bypass_causal_matrix[np.ix_(idx, idx)] if avg_bypass_causal_matrix is not None else None

                basin_viz.plot_dynamic_causal_graphs(
                    sub_frames,
                    sub_names,
                    base_title=f"Dynamic Causal Graph Basin {bid}",
                    max_frames=max_frames,
                    threshold=0.0,
                    station_coords=sub_coords,
                    basins_shp=basins_shp,
                    basin_id=str(bid),
                    top_k_edges=top_k_edges if top_k_edges > 0 else None,
                    base_adj_matrix=sub_base,
                    bypass_adj_matrix=sub_bypass,
                    norm_max=1.0,
                    colorbar_unit_interval=True,
                    base_edge_color=base_edge_color,
                    bypass_edge_color=bypass_edge_color,
                    edge_gamma=edge_gamma,
                )
        print(f"Dynamic graphs done. elapsed={time.perf_counter() - viz_t0:.1f}s")

    if plot_lag_graphs and base_edge_lag_sum:
        lag_viz = Visualizer(save_dir=dirs["graphs_lag_global"])
        k_count = len(next(iter(base_edge_lag_sum.values())))
        n_nodes = len(station_ids)

        print(f"Rendering lag-decomposed graphs: K={k_count}, edges_base={len(base_edge_lag_sum)}, edges_bypass={len(bypass_edge_lag_sum)}")
        lag_t0 = time.perf_counter()
        global_lag_frames = []

        for k in range(k_count):
            if k == 0 or (k + 1) % 5 == 0 or (k + 1) == k_count:
                elapsed = time.perf_counter() - lag_t0
                print(f"Lag graphs progress: {k+1}/{k_count}, elapsed={elapsed:.1f}s")
            base_k = np.zeros((n_nodes, n_nodes), dtype=np.float32)
            bypass_k = np.zeros((n_nodes, n_nodes), dtype=np.float32)
            for (src_i, dst_i), vals in base_edge_lag_sum.items():
                count = float(base_edge_count.get((src_i, dst_i), 0.0))
                if count > 0:
                    base_k[src_i, dst_i] = float(vals[k] / count)
            for (src_i, dst_i), vals in bypass_edge_lag_sum.items():
                count = float(bypass_edge_count.get((src_i, dst_i), 0.0))
                if count > 0:
                    bypass_k[src_i, dst_i] = float(vals[k] / count)

            lag_viz.plot_causal_graph(
                base_k + bypass_k,
                station_ids,
                title=f"Global Causal Graph Lag{k}",
                threshold=0.0,
                station_coords=station_coords,
                basins_shp=basins_shp,
                top_k_edges=top_k_edges if top_k_edges > 0 else None,
                base_adj_matrix=base_k,
                bypass_adj_matrix=bypass_k,
                norm_max=1.0,
                colorbar_unit_interval=True,
                base_edge_color=base_edge_color,
                bypass_edge_color=bypass_edge_color,
                edge_gamma=edge_gamma,
                save_name=f"graph_Global_Causal_Graph_Lag{k}.png",
            )
            global_lag_frames.append(os.path.join(dirs["graphs_lag_global"], f"graph_Global_Causal_Graph_Lag{k}.png"))

        if len(global_lag_frames) > 1:
            try:
                write_gif_stream(global_lag_frames, os.path.join(dirs["graphs_lag_global"], "global_lag_evolution.gif"), fps=2)
            except Exception as e:
                print(f"Failed to create GIF for global lag: {e}")

        for ts_key, base_lag_dict in specific_lag_base.items():
            if not base_lag_dict:
                continue
            safe_ts_key = "default_first_sample" if ts_key == "default_first_sample" else str(ts_key).replace(" ", "_").replace(":", "-").replace("/", "-")
            specific_lag_dir = os.path.join(dirs["graphs_lag_samples"], safe_ts_key)
            specific_lag_viz = Visualizer(save_dir=specific_lag_dir)
            bypass_lag_dict = specific_lag_bypass[ts_key]
            print(f"Rendering specific lag graphs for target: {ts_key}")

            sample_lag_frames = []
            for k in range(k_count):
                base_k = np.zeros((n_nodes, n_nodes), dtype=np.float32)
                bypass_k = np.zeros((n_nodes, n_nodes), dtype=np.float32)
                for (src, dst), vals in base_lag_dict.items():
                    base_k[src, dst] = float(vals[k])
                for (src, dst), vals in bypass_lag_dict.items():
                    bypass_k[src, dst] = float(vals[k])

                specific_lag_viz.plot_causal_graph(
                    base_k + bypass_k,
                    station_ids,
                    title=f"Sample Causal Graph Lag{k}",
                    threshold=0.0,
                    station_coords=station_coords,
                    basins_shp=basins_shp,
                    top_k_edges=top_k_edges if top_k_edges > 0 else None,
                    base_adj_matrix=base_k,
                    bypass_adj_matrix=bypass_k,
                    norm_max=1.0,
                    colorbar_unit_interval=True,
                    base_edge_color=base_edge_color,
                    bypass_edge_color=bypass_edge_color,
                    edge_gamma=edge_gamma,
                    save_name=f"graph_Sample_Causal_Graph_Lag{k}.png",
                )
                sample_lag_frames.append(os.path.join(specific_lag_dir, f"graph_Sample_Causal_Graph_Lag{k}.png"))

            if len(sample_lag_frames) > 1:
                try:
                    write_gif_stream(sample_lag_frames, os.path.join(specific_lag_dir, "sample_lag_evolution.gif"), fps=2)
                except Exception as e:
                    print(f"Failed to create GIF for sample lag: {e}")

        print(f"Lag graphs done. elapsed={time.perf_counter() - viz_t0:.1f}s")

        try:
            lag_hours = [float(k) * float(config.delta_t) for k in range(k_count)]
            share_viz = Visualizer(save_dir=dirs["share_global"])

            selected_nodes = plot_indices if isinstance(plot_indices, list) and plot_indices else []
            if not selected_nodes:
                selected_nodes = list(range(min(10, len(station_ids))))

            for dst_i in selected_nodes:
                incoming = {}
                for (src_i, dst_j), vals in base_edge_lag_sum.items():
                    if dst_j != dst_i:
                        continue
                    count = float(base_edge_count.get((src_i, dst_j), 0.0))
                    if count <= 0:
                        continue
                    incoming.setdefault(src_i, np.zeros(k_count, dtype=np.float64))
                    incoming[src_i] += vals / count
                for (src_i, dst_j), vals in bypass_edge_lag_sum.items():
                    if dst_j != dst_i:
                        continue
                    count = float(bypass_edge_count.get((src_i, dst_j), 0.0))
                    if count <= 0:
                        continue
                    incoming.setdefault(src_i, np.zeros(k_count, dtype=np.float64))
                    incoming[src_i] += vals / count

                if not incoming:
                    continue
                total_in = np.zeros(k_count, dtype=np.float64)
                for arr in incoming.values():
                    total_in += arr
                if float(total_in.max()) <= 0:
                    continue

                src_scores = [(s, float(arr.sum())) for s, arr in incoming.items()]
                src_scores.sort(key=lambda x: x[1], reverse=True)
                top_src = [s for s, _ in src_scores[:10]]

                shares = []
                labels = []
                for src_i in top_src:
                    shares.append(incoming[src_i] / (total_in + 1e-12))
                    labels.append(str(station_ids[src_i]))
                others = np.zeros(k_count, dtype=np.float64)
                for src_i, arr in incoming.items():
                    if src_i in top_src:
                        continue
                    others += arr
                shares.append(others / (total_in + 1e-12))
                labels.append("Others")

                share_mat = np.stack(shares, axis=1)
                dst_sid = str(station_ids[dst_i])
                share_viz.plot_share_over_lag(
                    share_mat,
                    lag_hours=lag_hours,
                    labels=labels,
                    title=f"Global In-Share over Lag (dst={dst_sid})",
                    file_name=f"share_global_in_dst_{dst_sid}.png",
                )
                share_viz.plot_strength_over_lag(
                    total_in,
                    lag_hours=lag_hours,
                    title=f"Global Total In-Strength over Lag (dst={dst_sid})",
                    file_name=f"strength_global_in_dst_{dst_sid}.png",
                )

            for ts_key, base_lag_dict in specific_lag_base.items():
                bypass_lag_dict = specific_lag_bypass.get(ts_key, {})
                if not base_lag_dict and not bypass_lag_dict:
                    continue
                safe_ts_key = "default_first_sample" if ts_key == "default_first_sample" else str(ts_key).replace(" ", "_").replace(":", "-").replace("/", "-")
                share_sample_dir = os.path.join(dirs["share_samples"], safe_ts_key)
                os.makedirs(share_sample_dir, exist_ok=True)
                share_sample_viz = Visualizer(save_dir=share_sample_dir)

                for dst_i in selected_nodes:
                    incoming = {}
                    for (src_i, dst_j), vals in base_lag_dict.items():
                        if dst_j != dst_i:
                            continue
                        incoming.setdefault(src_i, np.zeros(k_count, dtype=np.float64))
                        incoming[src_i] += vals
                    for (src_i, dst_j), vals in bypass_lag_dict.items():
                        if dst_j != dst_i:
                            continue
                        incoming.setdefault(src_i, np.zeros(k_count, dtype=np.float64))
                        incoming[src_i] += vals

                    if not incoming:
                        continue
                    total_in = np.zeros(k_count, dtype=np.float64)
                    for arr in incoming.values():
                        total_in += arr
                    if float(total_in.max()) <= 0:
                        continue

                    src_scores = [(s, float(arr.sum())) for s, arr in incoming.items()]
                    src_scores.sort(key=lambda x: x[1], reverse=True)
                    top_src = [s for s, _ in src_scores[:10]]

                    shares = []
                    labels = []
                    for src_i in top_src:
                        shares.append(incoming[src_i] / (total_in + 1e-12))
                        labels.append(str(station_ids[src_i]))
                    others = np.zeros(k_count, dtype=np.float64)
                    for src_i, arr in incoming.items():
                        if src_i in top_src:
                            continue
                        others += arr
                    shares.append(others / (total_in + 1e-12))
                    labels.append("Others")

                    share_mat = np.stack(shares, axis=1)
                    dst_sid = str(station_ids[dst_i])
                    share_sample_viz.plot_share_over_lag(
                        share_mat,
                        lag_hours=lag_hours,
                        labels=labels,
                        title=f"Sample In-Share over Lag (dst={dst_sid})",
                        file_name=f"share_sample_in_dst_{dst_sid}.png",
                    )
                    share_sample_viz.plot_strength_over_lag(
                        total_in,
                        lag_hours=lag_hours,
                        title=f"Sample Total In-Strength over Lag (dst={dst_sid})",
                        file_name=f"strength_sample_in_dst_{dst_sid}.png",
                    )
        except Exception as e:
            print(f"Warning: Failed to generate share visualizations: {e}")

    if render_time_series:
        if preds_series.shape[1] > 20 and preds_series.shape[1] == len(station_ids):
            print(f"Downsampling from {preds_series.shape[1]} to {config.plot_n_random} random stations for plotting.")
            import random

            n_plot = min(len(station_ids), config.plot_n_random)
            sampled_indices = sorted(random.sample(range(len(station_ids)), n_plot))
            preds_series = preds_series[:, sampled_indices, :, :]
            targets_series = targets_series[:, sampled_indices, :]
            plot_indices = sampled_indices

        for i, var in enumerate(target_vars):
            viz_ts_single = Visualizer(save_dir=dirs["time_series_single"])
            for k, n_idx in enumerate(plot_indices):
                sid = station_ids[n_idx]
                pred_input = preds_series[:, k, i, :][:, np.newaxis, :]
                target_input = targets_series[:, k, i][:, np.newaxis]
                q_list = [config.quantiles[0], config.quantiles[len(config.quantiles) // 2], config.quantiles[-1]]
                viz_ts_single.plot_time_series(
                    targets=target_input,
                    preds=pred_input,
                    station_ids=[sid],
                    var_name=var,
                    quantiles=q_list,
                    timestamps=all_timestamps if len(all_timestamps) == target_input.shape[0] else None,
                )

        print("Generating multi-variable plots per station...")
        ts_viz = Visualizer(save_dir=dirs["time_series"])
        for k, n_idx in enumerate(plot_indices):
            sid = station_ids[n_idx]
            pred_station = preds_series[:, k, :, :]
            target_station = targets_series[:, k, :]
            q_list = [config.quantiles[0], config.quantiles[len(config.quantiles) // 2], config.quantiles[-1]]
            ts_viz.plot_station_all_vars(
                targets=target_station,
                preds=pred_station,
                station_id=sid,
                var_names=target_vars,
                quantiles=q_list,
                timestamps=all_timestamps if len(all_timestamps) == target_station.shape[0] else None,
            )
