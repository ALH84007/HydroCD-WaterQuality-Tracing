
"""
Visualization Module - Nature Style Optimized
"""
import matplotlib
# Use Agg backend to avoid GUI issues
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.colors as mcolors
import numpy as np
import os
import pandas as pd
import torch
import networkx as nx
import logging
import time
from datetime import datetime
from typing import List, Dict, Optional, Tuple, Union

# Optional imports for advanced plotting
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.collections import LineCollection
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False

try:
    import geopandas as gpd
    from shapely.geometry import Point, Polygon, MultiPolygon
    from shapely.ops import unary_union
    HAS_GEOPANDAS = True
except ImportError:
    HAS_GEOPANDAS = False

logger = logging.getLogger(__name__)
_VISUALIZER_STYLE_SET = False

class Visualizer:
    """Visualization Class for HydroCD Results (Nature Style)"""
    
    def __init__(self, save_dir: str = 'plots'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self._basins_cache: Dict[str, "gpd.GeoDataFrame"] = {}
        
        # ── Nature Style rcParams ───────────────────────────────────────────
        global _VISUALIZER_STYLE_SET
        if not _VISUALIZER_STYLE_SET:
            plt.style.use('default')
            plt.rcParams.update({
                "font.family": "sans-serif",
                "font.sans-serif": ["Arial", "DejaVu Sans"],
                "font.size": 7,
                "axes.titlesize": 8,
                "axes.labelsize": 7,
                "axes.linewidth": 0.5,
                "xtick.major.width": 0.5,
                "ytick.major.width": 0.5,
                "xtick.major.size": 2.5,
                "ytick.major.size": 2.5,
                "legend.fontsize": 6,
                "legend.framealpha": 0.9,
                "legend.fancybox": False,
                "legend.edgecolor": "#cccccc",
                "figure.dpi": 300,
                "savefig.dpi": 300,
                "savefig.bbox": "tight",
                "savefig.pad_inches": 0.05,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "axes.unicode_minus": False
            })
            _VISUALIZER_STYLE_SET = True
        
        # Color palette (Nature-friendly)
        self.colors = {
            'obs': '#000000',      # Black for observations
            'pred': '#d73027',     # Red for predictions
            'ci': '#d73027',       # Red shading for CI
            'shock': '#4575b4',    # Blue for shocks
            'map_edge': '#666666', # Grey for map boundaries
            'node': '#d73027',     # Red nodes
            'edge_cmap': 'Blues'   # Blue gradient for edges
        }

    def _edge_intensity_color(self, base_rgb: Tuple[float, float, float], strength: float, vmax: float, gamma: float) -> Tuple[float, float, float]:
        s = float(strength) / 10.0
        if not np.isfinite(s):
            s = 0.0
        s = float(np.clip(s, 0.0, 1.0))
        g = float(gamma) if gamma is not None else 1.0
        if not np.isfinite(g) or g <= 0:
            g = 1.0
        s = float(s ** g)
        
        cmap = plt.cm.cool
        rgba = cmap(s)
        return rgba[:3]

    def _setup_map_axes(self, figsize=(4, 3.5), extent: Optional[List[float]] = None):
        """Helper to create a Lambert Conformal map axes."""
        if not HAS_CARTOPY:
            fig, ax = plt.subplots(figsize=figsize)
            return fig, ax, None, None

        # Lambert Conformal for China
        proj = ccrs.LambertConformal(central_longitude=105, central_latitude=35,
                                   standard_parallels=(25, 47))
        geo = ccrs.PlateCarree()
        
        fig = plt.figure(figsize=figsize)
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.9], projection=proj)
        
        if extent is None:
            ax.set_extent([74, 132, 17, 53.5], crs=geo)
        else:
            ax.set_extent(extent, crs=geo)
        
        return fig, ax, proj, geo

    def _load_basins(self, basins_shp: Optional[str]):
        if not HAS_GEOPANDAS or not basins_shp or not os.path.exists(basins_shp):
            return None
        shp_path = os.path.abspath(basins_shp)
        if shp_path in self._basins_cache:
            return self._basins_cache[shp_path]
        try:
            basins = gpd.read_file(shp_path).to_crs(epsg=4326)
        except Exception as e:
            logger.warning(f"Failed to load basins: {e}")
            return None
        self._basins_cache[shp_path] = basins
        return basins

    def _select_basin(self, basins, basin_id: str, basin_id_field: Optional[str] = None):
        if basins is None or basin_id is None:
            return None
        basin_id_str = str(basin_id).strip()
        if basin_id_field and basin_id_field in basins.columns:
            candidates = [basin_id_field]
        else:
            candidates = []
            for c in basins.columns:
                cn = str(c).lower()
                if cn in {"basin_id", "basin", "id", "name"} or cn.endswith("_id") or "basin" in cn:
                    candidates.append(c)
            for c in basins.columns:
                if c not in candidates:
                    candidates.append(c)
        for col in candidates:
            try:
                series = basins[col]
            except Exception:
                continue
            try:
                mask = series.astype(str).str.strip() == basin_id_str
            except Exception:
                continue
            if bool(np.any(mask)):
                try:
                    return basins.loc[mask]
                except Exception:
                    return None
        return None

    def _plot_china_map(
        self,
        ax,
        basins_shp: Optional[str] = None,
        proj=None,
        geo=None,
        basin_id: Optional[str] = None,
        basin_id_field: Optional[str] = None,
        only_basin_boundary: bool = False
    ) -> None:
        """
        Draw China map background with basin boundaries (Clean Style).
        """
        if not HAS_CARTOPY or not HAS_GEOPANDAS:
            return

        # Add features
        ax.add_feature(cfeature.LAND, facecolor='white', edgecolor='none', zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor='white', edgecolor='none', zorder=0)
        
        basins = self._load_basins(basins_shp)
        if basins is None:
            return

        if basin_id is not None:
            sub = self._select_basin(basins, basin_id, basin_id_field=basin_id_field)
            if sub is not None and not sub.empty:
                sub.plot(
                    ax=ax,
                    facecolor='none',
                    edgecolor='#1a1a1a',
                    linewidth=0.8,
                    transform=geo,
                    zorder=2
                )
                if only_basin_boundary:
                    try:
                        geom = unary_union(sub.geometry)
                        minx, miny, maxx, maxy = geom.bounds
                        dx = float(maxx - minx)
                        dy = float(maxy - miny)
                        pad_x = max(dx * 0.12, 0.8)
                        pad_y = max(dy * 0.12, 0.8)
                        ax.set_extent([minx - pad_x, maxx + pad_x, miny - pad_y, maxy + pad_y], crs=geo)
                    except Exception:
                        pass
                    return
            if only_basin_boundary:
                return

        basins.plot(
            ax=ax,
            facecolor='none',
            edgecolor=self.colors['map_edge'],
            linewidth=0.5,
            transform=geo,
            zorder=1
        )

        try:
            china_geom = unary_union(basins.geometry)
            gpd.GeoSeries([china_geom]).plot(
                ax=ax,
                facecolor='none',
                edgecolor='#1a1a1a',
                linewidth=0.8,
                transform=geo,
                zorder=2
            )
        except Exception:
            pass

    def plot_time_series(
        self, 
        targets: np.ndarray, 
        preds: np.ndarray, 
        station_ids: List[str], 
        var_name: str,
        quantiles: List[float] = [0.5],
        timestamps: Optional[List[pd.Timestamp]] = None
    ) -> None:
        """
        Plot Time Series (Nature Style).
        """
        if targets.ndim == 1:
            targets = targets[:, np.newaxis]
            preds = preds[:, np.newaxis, :]
            
        T, N = targets.shape
        Q = preds.shape[2] if preds.ndim > 2 else 1
        
        if timestamps is None:
            x_axis = np.arange(T)
        else:
            x_axis = np.arange(T)

        qs = [float(q) for q in quantiles]
        median_idx = min(range(len(qs)), key=lambda i: abs(qs[i] - 0.5))
        
        for n in range(min(N, 5)):
            sid = station_ids[n]
            # Standard single column width ~89mm (3.5 inch), height adjustable
            # Increased aspect ratio for wider plot: 3.5 inch wide, 2.0 inch high (Ratio 1.75:1)
            fig, ax = plt.subplots(figsize=(3.5, 2.0))
            
            # Ground Truth
            ax.plot(x_axis, targets[:, n], label='Obs.', color=self.colors['obs'], 
                   linewidth=0.8, alpha=0.9, zorder=10)
            
            # Prediction (Median)
            pred_median = preds[:, n, median_idx] if Q > 1 else preds[:, n]
            ax.plot(x_axis, pred_median, label='Pred.', color=self.colors['pred'], 
                   linestyle='-', linewidth=0.8, alpha=0.9, zorder=9)
            
            # Confidence Interval
            if Q >= 3:
                n_intervals = (Q - 1) // 2
                for i in range(n_intervals):
                    idx_lower = i
                    idx_upper = Q - 1 - i
                    lower = preds[:, n, idx_lower]
                    upper = preds[:, n, idx_upper]
                    
                    if np.any(lower > upper):
                        lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)
                    
                    alpha = 0.15 + (i * 0.1)
                    ax.fill_between(x_axis, lower, upper, color=self.colors['ci'], 
                                   alpha=alpha, linewidth=0, zorder=1)
            
            # Title format: Station ID (Variable)
            ax.set_title(f"Station {sid} ({var_name})", pad=6, fontsize=9)
            ax.set_xlim(x_axis[0], x_axis[-1])
            
            # X-Axis Labels
            if timestamps is not None and len(timestamps) == T:
                # Max ~5 ticks
                n_ticks = 4
                step = max(1, T // n_ticks)
                tick_indices = np.arange(0, T, step)
                
                # Ensure last tick is included if space allows
                if T - 1 not in tick_indices:
                    tick_indices = np.append(tick_indices, T - 1)
                
                formatted_labels = []
                for idx in tick_indices:
                    ts = timestamps[idx]
                    if hasattr(ts, 'strftime'):
                        formatted_labels.append(ts.strftime('%Y-%m-%d'))
                    else:
                        formatted_labels.append(str(ts)[:10]) # Truncate long strings
                        
                ax.set_xticks(tick_indices)
                ax.set_xticklabels(formatted_labels, rotation=0, ha='center', fontsize=6)
            else:
                ax.set_xlabel('Time Step')
                
            ax.set_ylabel(var_name)
            
            # Minimal Legend
            ax.legend(loc='upper right', frameon=False, handlelength=1.0, handletextpad=0.4, fontsize=6)
            
            # Clean spines
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            # Ensure tight layout handles labels correctly
            plt.tight_layout()
            
            save_path = os.path.join(self.save_dir, f'ts_{var_name}_{sid}.png')
            plt.savefig(save_path)
            plt.close(fig)

    def plot_station_all_vars(
        self,
        targets: np.ndarray, 
        preds: np.ndarray, 
        station_id: str,
        var_names: List[str],
        quantiles: List[float] = [0.5],
        timestamps: Optional[List[pd.Timestamp]] = None
    ) -> None:
        """
        Plot all variables for a single station in one figure (Grid Layout).
        targets: [T, O]
        preds: [T, O, Q]
        """
        T, O = targets.shape
        Q = preds.shape[2] if preds.ndim > 2 else 1
        
        if timestamps is None:
            x_axis = np.arange(T)
        else:
            x_axis = np.arange(T)

        qs = [float(q) for q in quantiles]
        median_idx = min(range(len(qs)), key=lambda i: abs(qs[i] - 0.5))
            
        # Determine grid size (Default 3 cols)
        n_cols = 3
        n_rows = (O + n_cols - 1) // n_cols
        
        # Figure size
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 2.0 * n_rows), sharex=True)
        # Ensure axes is a flat array even if 1x1
        if isinstance(axes, np.ndarray):
            axes = axes.flatten()
        else:
            axes = np.array([axes])
        
        for i in range(O):
            ax = axes[i]
            var_name = var_names[i]
            
            # Ground Truth
            ax.plot(x_axis, targets[:, i], label='Obs.', color=self.colors['obs'], 
                   linewidth=0.8, alpha=0.9, zorder=10)
            
            # Prediction (Median)
            pred_median = preds[:, i, median_idx] if Q > 1 else preds[:, i]
            ax.plot(x_axis, pred_median, label='Pred.', color=self.colors['pred'], 
                   linestyle='-', linewidth=0.8, alpha=0.9, zorder=9)
            
            # Confidence Interval
            if Q >= 3:
                n_intervals = (Q - 1) // 2
                for k in range(n_intervals):
                    idx_lower = k
                    idx_upper = Q - 1 - k
                    lower = preds[:, i, idx_lower]
                    upper = preds[:, i, idx_upper]
                    
                    if np.any(lower > upper):
                        lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)
                    
                    alpha = 0.15 + (k * 0.1)
                    ax.fill_between(x_axis, lower, upper, color=self.colors['ci'], 
                                   alpha=alpha, linewidth=0, zorder=1)
            
            ax.set_title(f"{var_name}", fontsize=8)
            
            # Only legend on first plot
            if i == 0:
                ax.legend(loc='upper right', frameon=False, fontsize=6)
            
            # Clean spines
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        # Hide empty subplots
        for j in range(O, len(axes)):
            axes[j].axis('off')

        # X-Axis Labels
        if timestamps is not None and len(timestamps) == T:
            n_ticks = 4
            step = max(1, T // n_ticks)
            tick_indices = np.arange(0, T, step)
            if T - 1 not in tick_indices:
                tick_indices = np.append(tick_indices, T - 1)
            
            formatted_labels = []
            for idx in tick_indices:
                ts = timestamps[idx]
                if hasattr(ts, 'strftime'):
                    formatted_labels.append(ts.strftime('%Y-%m-%d'))
                else:
                    formatted_labels.append(str(ts)[:10])
            
            # Set on all axes (sharex will handle hiding)
            for ax in axes:
                if ax.get_visible():
                    ax.set_xticks(tick_indices)
                    ax.set_xticklabels(formatted_labels, rotation=0, ha='center', fontsize=6)
        else:
            for ax in axes:
                if ax.get_visible():
                    ax.set_xlabel('Time Step')
            
        plt.suptitle(f"Station {station_id} - All Variables", fontsize=10, y=0.99)
        plt.tight_layout()
        plt.subplots_adjust(top=0.92) # Leave space for suptitle
        
        save_path = os.path.join(self.save_dir, f'ts_all_{station_id}.png')
        plt.savefig(save_path)
        plt.close(fig)

    def plot_causal_graph(
        self, 
        adj_matrix: Union[np.ndarray, torch.Tensor, List[torch.Tensor]], 
        node_names: List[str], 
        title: str = "Causal Graph",
        threshold: float = 0.01,
        station_coords: Optional[Dict[str, Tuple[float, float]]] = None,
        basins_shp: Optional[str] = None,
        basin_id: Optional[str] = None,
        basin_id_field: Optional[str] = None,
        top_k_edges: Optional[int] = 500,
        base_adj_matrix: Optional[Union[np.ndarray, torch.Tensor]] = None,
        bypass_adj_matrix: Optional[Union[np.ndarray, torch.Tensor]] = None,
        base_edge_color: str = "#2b83ba",
        bypass_edge_color: str = "#fdae61",
        norm_max: Optional[float] = None,
        colorbar_unit_interval: bool = False,
        save_name: Optional[str] = None,
        edge_gamma: float = 1.0,
        base_label: str = "Base",
        bypass_label: str = "Bypass"
    ) -> None:
        """
        Plot Causal Graph (Static) - Nature Style Map.
        """
        # Convert to numpy
        if isinstance(adj_matrix, torch.Tensor):
            if adj_matrix.is_sparse: adj_matrix = adj_matrix.to_dense()
            adj_matrix = adj_matrix.cpu().detach().numpy()
        elif isinstance(adj_matrix, list):
            logger.warning("plot_causal_graph received a list adj_matrix; skip plotting.")
            return

        if isinstance(base_adj_matrix, torch.Tensor):
            if base_adj_matrix.is_sparse:
                base_adj_matrix = base_adj_matrix.to_dense()
            base_adj_matrix = base_adj_matrix.cpu().detach().numpy()
        if isinstance(bypass_adj_matrix, torch.Tensor):
            if bypass_adj_matrix.is_sparse:
                bypass_adj_matrix = bypass_adj_matrix.to_dense()
            bypass_adj_matrix = bypass_adj_matrix.cpu().detach().numpy()
             
        N = len(node_names)
        G = nx.DiGraph()
        for name in node_names: G.add_node(name)
        
        edges, valid_weights = [], []
        base_edges, base_weights = [], []
        bypass_edges, bypass_weights = [], []

        if base_adj_matrix is not None or bypass_adj_matrix is not None:
            if base_adj_matrix is None:
                base_adj_matrix = np.zeros_like(adj_matrix)
            if bypass_adj_matrix is None:
                bypass_adj_matrix = np.zeros_like(adj_matrix)

            base_rows, base_cols = np.where(base_adj_matrix > threshold)
            base_w = base_adj_matrix[base_rows, base_cols]
            base_data = list(zip(base_rows, base_cols, base_w))
            base_data.sort(key=lambda x: x[2], reverse=True)

            bypass_rows, bypass_cols = np.where(bypass_adj_matrix > threshold)
            bypass_w = bypass_adj_matrix[bypass_rows, bypass_cols]
            bypass_data = list(zip(bypass_rows, bypass_cols, bypass_w))
            bypass_data.sort(key=lambda x: x[2], reverse=True)

            if top_k_edges is not None and top_k_edges > 0:
                per_group_k = max(1, top_k_edges // 2)
                base_data = base_data[:per_group_k]
                bypass_data = bypass_data[:per_group_k]

            for r, c, w in base_data:
                if r != c:
                    u, v = node_names[r], node_names[c]
                    G.add_edge(u, v, weight=w)
                    base_edges.append((u, v))
                    base_weights.append(w)

            for r, c, w in bypass_data:
                if r != c:
                    u, v = node_names[r], node_names[c]
                    G.add_edge(u, v, weight=w)
                    bypass_edges.append((u, v))
                    bypass_weights.append(w)

            edges = base_edges + bypass_edges
            valid_weights = base_weights + bypass_weights
        else:
            rows, cols = np.where(adj_matrix > threshold)
            weights = adj_matrix[rows, cols]
            edge_data = list(zip(rows, cols, weights))
            edge_data.sort(key=lambda x: x[2], reverse=True)
            if top_k_edges is not None and top_k_edges > 0 and len(edge_data) > top_k_edges:
                edge_data = edge_data[:top_k_edges]
            
            for r, c, w in edge_data:
                if r != c:
                    G.add_edge(node_names[r], node_names[c], weight=w)
                    edges.append((node_names[r], node_names[c]))
                    valid_weights.append(w)

        # Setup Figure
        # Double column width (183mm ~ 7.2 inch)
        figsize = (7.2, 6)
        if station_coords and HAS_CARTOPY:
            fig, ax, proj, geo = self._setup_map_axes(figsize=figsize)
            self._plot_china_map(
                ax, basins_shp, proj, geo,
                basin_id=basin_id,
                basin_id_field=basin_id_field,
                only_basin_boundary=bool(basin_id is not None)
            )
            
            # Coordinates
            pos = {}
            for sid in node_names:
                if sid in station_coords:
                    # Cartopy needs projection coords for nx.draw?
                    # No, nx.draw works in data coords.
                    # BUT, if we use ax.scatter, we can use transform=geo.
                    # nx.draw does not support transform kwarg easily.
                    # So we must project coords manually for nx.draw
                    lon, lat = station_coords[sid]
                    proj_xyz = proj.transform_point(lon, lat, geo)
                    pos[sid] = (proj_xyz[0], proj_xyz[1])
        else:
            fig, ax = plt.subplots(figsize=figsize)
            try: pos = nx.spring_layout(G, k=0.6, seed=42)
            except: pos = nx.circular_layout(G)
            proj, geo = None, None

        # Draw Nodes
        # Use scatter for better control if map
        if proj:
            # Gather coords
            x_vals = [pos[n][0] for n in G.nodes() if n in pos]
            y_vals = [pos[n][1] for n in G.nodes() if n in pos]
            ax.scatter(x_vals, y_vals, s=8, c=self.colors['node'], 
                      edgecolors='white', linewidth=0.3, zorder=10)
        else:
            nx.draw_networkx_nodes(G, pos, node_size=8, node_color=self.colors['node'], 
                                 edgecolors='white', linewidths=0.3, ax=ax)

        # Draw Edges
        # We always want the colorbar if valid_weights exist or even if empty but we want consistency.
        # But if there are no edges at all, plt.colorbar might fail if we don't handle it carefully.
        # We will always draw the colorbar to keep the layout consistent.
        vmax = float(norm_max) if (norm_max is not None and norm_max > 0) else 10.0
        edge_width = 0.6
        edge_alpha = 0.9
        base_rgb = mcolors.to_rgb(base_edge_color)
        bypass_rgb = mcolors.to_rgb(bypass_edge_color)

        if valid_weights:
            weights_arr = np.array(valid_weights)
            if not (norm_max is not None and norm_max > 0):
                vmax = float(weights_arr.max())

            if base_adj_matrix is not None or bypass_adj_matrix is not None:
                if base_edges:
                    base_colors = [self._edge_intensity_color(base_rgb, w, vmax, edge_gamma) for w in base_weights]
                    nx.draw_networkx_edges(
                        G, pos, ax=ax, edgelist=base_edges,
                        width=edge_width, edge_color=base_colors,
                        alpha=edge_alpha, arrowsize=3,
                        connectionstyle='arc3,rad=0.05', node_size=10,
                        style='solid'
                    )
                if bypass_edges:
                    bypass_colors = [self._edge_intensity_color(bypass_rgb, w, vmax, edge_gamma) for w in bypass_weights]
                    nx.draw_networkx_edges(
                        G, pos, ax=ax, edgelist=bypass_edges,
                        width=edge_width, edge_color=bypass_colors,
                        alpha=edge_alpha, arrowsize=3,
                        connectionstyle='arc3,rad=0.05', node_size=10,
                        style='dashed'
                    )

                from matplotlib.lines import Line2D
                handles = []
                if base_edges:
                    handles.append(Line2D([0], [0], color=base_edge_color, lw=1.0, linestyle='solid', label=base_label))
                if bypass_edges:
                    handles.append(Line2D([0], [0], color=bypass_edge_color, lw=1.0, linestyle='dashed', label=bypass_label))
                if handles:
                    ax.legend(handles=handles, loc='lower left', frameon=False, handlelength=1.2, handletextpad=0.4)
            else:
                edge_colors = [self._edge_intensity_color(mcolors.to_rgb("#222222"), w, vmax, edge_gamma) for w in valid_weights]
                nx.draw_networkx_edges(
                    G, pos, ax=ax, edgelist=edges,
                    width=edge_width, edge_color=edge_colors,
                    alpha=edge_alpha, arrowsize=4,
                    connectionstyle='arc3,rad=0.05'
                )

        # Always draw colorbar
        sm_vmax = 10.0 if colorbar_unit_interval else vmax
        sm = plt.cm.ScalarMappable(cmap=plt.cm.cool, norm=plt.Normalize(vmin=0, vmax=sm_vmax))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, shrink=0.7)
        cbar.set_label('Causal Strength (0-10)' if colorbar_unit_interval else 'Causal Strength', rotation=270, labelpad=8)
        if colorbar_unit_interval:
            cbar.set_ticks([0, 2, 4, 6, 8, 10])
        cbar.outline.set_linewidth(0.5)

        # Clean up
        ax.set_title(title, pad=6)
        if not proj:
            ax.axis('off')
        
        # NOTE: Do NOT use plt.tight_layout() here because GeoAxes is not compatible with it.
        # It causes "This figure includes Axes that are not compatible with tight_layout" UserWarning.
        
        if save_name is None:
            save_name = f'graph_{title.replace(" ", "_")}.png'
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path)
        plt.close(fig)

    def plot_dynamic_causal_graphs(
        self,
        adj_matrices: Union[np.ndarray, List[torch.Tensor]],
        node_names: List[str],
        base_title: str = "Dynamic Causal Graph",
        threshold: float = 0.0,
        max_frames: int = 18,
        station_coords: Optional[Dict[str, Tuple[float, float]]] = None,
        basins_shp: Optional[str] = None,
        basin_id: Optional[str] = None,
        basin_id_field: Optional[str] = None,
        top_k_edges: Optional[int] = 500,
        base_adj_matrix: Optional[np.ndarray] = None,
        bypass_adj_matrix: Optional[np.ndarray] = None,
        norm_max: Optional[float] = None,
        colorbar_unit_interval: bool = False,
        edge_gamma: float = 1.0,
        base_edge_color: str = "#2b83ba",
        bypass_edge_color: str = "#fdae61"
    ) -> None:
        """Generate dynamic graph frames (Nature Style)."""
        # Determine T
        if isinstance(adj_matrices, list): T = len(adj_matrices)
        else: T = adj_matrices.shape[0]
        if max_frames is None or max_frames <= 0 or max_frames >= T:
            step = 1
        else:
            step = max(1, T // max_frames)
        
        dynamic_dir = os.path.join(self.save_dir, "frames")
        os.makedirs(dynamic_dir, exist_ok=True)
        
        # Determine global max for consistent scale
        global_max = 1.0
        if norm_max is not None and norm_max > 0:
            global_max = float(norm_max)
        elif isinstance(adj_matrices, list):
            try:
                global_max = float(np.max([np.max(a) for a in adj_matrices if a is not None])) or 1.0
            except Exception:
                global_max = 1.0
        elif adj_matrices.size > 0:
            global_max = adj_matrices.max() or 1.0

        generated_frames = []
        total_frames = len(range(0, T, step))
        t0 = time.perf_counter()
        print(f"Rendering dynamic graphs: T={T}, step={step}, frames={total_frames}")
        
        for i, t in enumerate(range(0, T, step)):
            if i == 0 or (i + 1) % 10 == 0 or (i + 1) == total_frames:
                elapsed = time.perf_counter() - t0
                print(f"Dynamic graphs progress: {i+1}/{total_frames} (t={t}), elapsed={elapsed:.1f}s")
            title = f"{base_title} (t={t})"
            
            # Extract Adjacency
            if isinstance(adj_matrices, list):
                # Check if it's a list of tensors or a list of numpy arrays
                item = adj_matrices[t]
                if torch.is_tensor(item):
                    if item.ndim == 2 and item.shape[0] == 2: # Edge index format
                        edge_index = item.cpu().detach().numpy()
                        curr_adj = np.zeros((len(node_names), len(node_names)))
                        if edge_index.shape[1] > 0:
                            curr_adj[edge_index[0], edge_index[1]] = 1.0
                    else: # Dense tensor format
                        curr_adj = item.cpu().detach().numpy()
                else:
                    # It's already a numpy array (this is what analyze.py actually passes now)
                    curr_adj = item
            else:
                curr_adj = adj_matrices[t]

            # Reuse static plot logic but save to specific frame
            # Setup Map
            figsize = (6, 5)
            if station_coords and HAS_CARTOPY:
                fig, ax, proj, geo = self._setup_map_axes(figsize=figsize)
                self._plot_china_map(
                    ax,
                    basins_shp,
                    proj,
                    geo,
                    basin_id=basin_id,
                    basin_id_field=basin_id_field,
                    only_basin_boundary=bool(basin_id is not None)
                )
                # Calc positions
                pos = {}
                for sid in node_names:
                    if sid in station_coords:
                        lon, lat = station_coords[sid]
                        pt = proj.transform_point(lon, lat, geo)
                        pos[sid] = (pt[0], pt[1])
            else:
                fig, ax = plt.subplots(figsize=figsize)
                G_dummy = nx.DiGraph(); G_dummy.add_nodes_from(node_names)
                pos = nx.circular_layout(G_dummy)
                proj = None

            # Nodes
            x_vals = [pos[n][0] for n in node_names if n in pos]
            y_vals = [pos[n][1] for n in node_names if n in pos]
            if x_vals:
                ax.scatter(x_vals, y_vals, s=5, c=self.colors['node'], 
                          edgecolors='white', linewidth=0.2, zorder=10)

            # Edges (Filtered)
            rows, cols = np.where(curr_adj > threshold)
            weights = curr_adj[rows, cols]
            edge_data = list(zip(rows, cols, weights))
            edge_data.sort(key=lambda x: x[2], reverse=True)
            if top_k_edges is not None and top_k_edges > 0 and len(edge_data) > top_k_edges:
                edge_data = edge_data[:top_k_edges]
            
            if edge_data:
                G_temp = nx.DiGraph()
                base_rgb = mcolors.to_rgb(base_edge_color)
                bypass_rgb = mcolors.to_rgb(bypass_edge_color)

                if base_adj_matrix is not None or bypass_adj_matrix is not None:
                    base_edges = []
                    base_w = []
                    bypass_edges = []
                    bypass_w = []
                    for r, c, w in edge_data:
                        u, v = node_names[r], node_names[c]
                        G_temp.add_edge(u, v)
                        if base_adj_matrix is not None and base_adj_matrix[r, c] > 0:
                            base_edges.append((u, v))
                            base_w.append(w)
                        else:
                            bypass_edges.append((u, v))
                            bypass_w.append(w)

                    if base_edges:
                        base_colors = [self._edge_intensity_color(base_rgb, w, global_max, edge_gamma) for w in base_w]
                        nx.draw_networkx_edges(
                            G_temp, pos, ax=ax, edgelist=base_edges,
                            width=0.6, edge_color=base_colors,
                            alpha=0.9, arrowsize=2, connectionstyle='arc3,rad=0.05', node_size=10,
                            style='solid'
                        )
                    if bypass_edges:
                        bypass_colors = [self._edge_intensity_color(bypass_rgb, w, global_max, edge_gamma) for w in bypass_w]
                        nx.draw_networkx_edges(
                            G_temp, pos, ax=ax, edgelist=bypass_edges,
                            width=0.6, edge_color=bypass_colors,
                            alpha=0.9, arrowsize=2, connectionstyle='arc3,rad=0.05', node_size=10,
                            style='dashed'
                        )

                    from matplotlib.lines import Line2D
                    ax.legend(
                        [Line2D([0], [0], color=base_edge_color, lw=1.0, linestyle='solid'),
                         Line2D([0], [0], color=bypass_edge_color, lw=1.0, linestyle='dashed')],
                        ['Base', 'Bypass'],
                        loc='lower left', prop={'size': 5}, frameon=False, handlelength=1.2, handletextpad=0.4
                    )
                else:
                    edges = []
                    w_vals = []
                    for r, c, w in edge_data:
                        u, v = node_names[r], node_names[c]
                        G_temp.add_edge(u, v)
                        edges.append((u, v))
                        w_vals.append(w)
                    edge_colors = [self._edge_intensity_color(mcolors.to_rgb("#222222"), w, global_max, edge_gamma) for w in w_vals]
                    nx.draw_networkx_edges(
                        G_temp, pos, ax=ax, edgelist=edges,
                        width=0.6, edge_color=edge_colors,
                        alpha=0.9, arrowsize=2, connectionstyle='arc3,rad=0.05', node_size=10
                    )

            # Always draw colorbar
            sm_vmax = 10.0 if colorbar_unit_interval else global_max
            sm = plt.cm.ScalarMappable(cmap=plt.cm.cool, norm=plt.Normalize(vmin=0, vmax=sm_vmax))
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, shrink=0.7)
            cbar.set_label('Causal Strength (0-10)' if colorbar_unit_interval else 'Causal Strength', rotation=270, labelpad=6)
            if colorbar_unit_interval:
                cbar.set_ticks([0, 2, 4, 6, 8, 10])
            cbar.outline.set_linewidth(0.5)

            ax.set_title(title, fontsize=8)
            if not proj: ax.axis('off')
            
            # NOTE: Do NOT use plt.tight_layout() here because GeoAxes is not compatible with it.
            
            save_path = os.path.join(dynamic_dir, f"frame_{t:03d}.png")
            plt.savefig(save_path)
            plt.close(fig)
            generated_frames.append(save_path)

        # GIF
        if len(generated_frames) > 1:
            try:
                import imageio.v2 as imageio
                gif_path = os.path.join(self.save_dir, "dynamic_causal_graph.gif")
                images_raw = [imageio.imread(f) for f in generated_frames]
                images_rgb = []
                max_h, max_w = 0, 0
                for im in images_raw:
                    if im.ndim == 2:
                        im = np.stack([im, im, im], axis=-1)
                    if im.ndim == 3 and im.shape[2] == 4:
                        im = im[:, :, :3]
                    images_rgb.append(im)
                    max_h = max(max_h, im.shape[0])
                    max_w = max(max_w, im.shape[1])
                images = []
                for im in images_rgb:
                    canvas = np.ones((max_h, max_w, 3), dtype=np.uint8) * 255
                    h, w = im.shape[0], im.shape[1]
                    y0 = (max_h - h) // 2
                    x0 = (max_w - w) // 2
                    canvas[y0:y0+h, x0:x0+w, :] = im.astype(np.uint8)
                    images.append(canvas)
                imageio.mimsave(gif_path, images, fps=4, loop=0)
            except: pass

    def plot_matrix_heatmap(
        self,
        matrix: Union[np.ndarray, torch.Tensor],
        title: str,
        node_names: Optional[List[str]] = None,
        max_nodes: int = 200,
        file_name: Optional[str] = None
    ) -> None:
        if isinstance(matrix, torch.Tensor):
            if matrix.is_sparse:
                matrix = matrix.to_dense()
            matrix = matrix.detach().cpu().numpy()

        if matrix.ndim != 2:
            return

        n = matrix.shape[0]
        if node_names is None:
            node_names = [str(i) for i in range(n)]

        if n > max_nodes:
            strength = np.abs(matrix).sum(axis=0) + np.abs(matrix).sum(axis=1)
            idx = np.argsort(strength)[::-1][:max_nodes]
            idx = np.sort(idx)
            matrix = matrix[np.ix_(idx, idx)]
            node_names = [node_names[i] for i in idx.tolist()]

        fig, ax = plt.subplots(figsize=(6.5, 5.8))
        im = ax.imshow(matrix, cmap='coolwarm', vmin=-1, vmax=1, interpolation='nearest')
        ax.set_title(title, pad=6)
        ax.set_xlabel('Target')
        ax.set_ylabel('Source')
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, shrink=0.8)
        cbar.outline.set_linewidth(0.5)
        if file_name is None:
            file_name = f"heatmap_{title.replace(' ', '_')}.png"
        save_path = os.path.join(self.save_dir, file_name)
        plt.savefig(save_path)
        plt.close(fig)

    def plot_shock_analysis(self, residuals, shocks, station_ids, var_name):
        """Plot Shock Analysis (Nature Style)."""
        if residuals.ndim == 1:
            residuals = residuals[:, np.newaxis]
            shocks = shocks[:, np.newaxis]
        T, N = residuals.shape
        x = np.arange(T)
        
        for n in range(min(N, 5)):
            sid = station_ids[n]
            fig, ax1 = plt.subplots(figsize=(3.5, 2.5))
            
            # Residuals (Left)
            ax1.plot(x, residuals[:, n], color='#999999', alpha=0.6, linewidth=0.6, label='Resid.')
            ax1.set_xlabel('Time Step')
            ax1.set_ylabel('Residual', color='#666666')
            ax1.tick_params(axis='y', labelcolor='#666666')
            
            # Shocks (Right)
            ax2 = ax1.twinx()
            ax2.plot(x, shocks[:, n], color=self.colors['shock'], linewidth=0.8, label='Shock')
            ax2.set_ylabel('Shock (S)', color=self.colors['shock'])
            ax2.tick_params(axis='y', labelcolor=self.colors['shock'])
            
            # Threshold marker
            s_idx = np.where(np.abs(shocks[:, n]) > 0.1)[0]
            if len(s_idx) > 0:
                ax2.scatter(s_idx, shocks[s_idx, n], color=self.colors['shock'], s=10, marker='x')
                
            ax1.set_title(f"{sid} Shock Analysis", pad=4)
            
            # Combined Legend
            l1, lab1 = ax1.get_legend_handles_labels()
            l2, lab2 = ax2.get_legend_handles_labels()
            ax1.legend(l1+l2, lab1+lab2, loc='upper left', frameon=False)
            
            plt.tight_layout()
            save_path = os.path.join(self.save_dir, f"shock_{var_name}_{sid}.png")
            plt.savefig(save_path)
            plt.close(fig)

    def save_matrix_csv(self, matrix, row_names, col_names, filename):
        df = pd.DataFrame(matrix, index=row_names, columns=col_names)
        df.to_csv(os.path.join(self.save_dir, filename))

    def plot_lag_distance_heatmap(self, attn_weights, distances, delta_t=4.0, n_bins=10, title="Lag vs Distance"):
        """Heatmap (Nature Style)."""
        if isinstance(attn_weights, torch.Tensor): attn_weights = attn_weights.cpu().detach().numpy()
        if isinstance(distances, torch.Tensor): distances = distances.cpu().detach().numpy()
        
        # Averaging logic...
        if attn_weights.ndim == 5: attn_weights = attn_weights.mean(axis=0)
        if attn_weights.ndim == 4: avg_attn = attn_weights.mean(axis=0)
        else: avg_attn = attn_weights
        
        N, _, K = avg_attn.shape
        
        # Flatten and Bin
        pairs_dist = []
        pairs_lag = []
        for i in range(N):
            for j in range(N):
                if i == j: continue
                d = distances[i, j]
                if d > 0 and np.isfinite(d):
                    pairs_dist.append(d)
                    pairs_lag.append(avg_attn[i, j, :])
        
        if not pairs_dist: return
        
        pairs_dist = np.array(pairs_dist)
        pairs_lag = np.array(pairs_lag)
        
        # Binning
        max_dist = np.percentile(pairs_dist, 95)
        bins = np.linspace(0, max_dist, n_bins + 1)
        bin_idx = np.digitize(pairs_dist, bins)
        
        heatmap = np.zeros((n_bins, K))
        counts = np.zeros((n_bins, K))
        
        for m in range(len(pairs_dist)):
            b = bin_idx[m] - 1
            if 0 <= b < n_bins:
                heatmap[b, :] += pairs_lag[m, :]
                counts[b, :] += 1
                
        heatmap = np.divide(heatmap, counts, out=np.zeros_like(heatmap), where=counts!=0)
        
        # Plot
        fig, ax = plt.subplots(figsize=(3.5, 3)) # Compact
        
        im = ax.imshow(heatmap, aspect='auto', cmap='viridis', origin='lower')
        
        lag_hours = [k*delta_t for k in range(K)]
        ax.set_xticks(np.arange(K))
        ax.set_xticklabels([f"{int(h)}h" for h in lag_hours], fontsize=6)
        
        ax.set_yticks(np.arange(n_bins))
        ax.set_yticklabels([f"{int(bins[i])}-{int(bins[i+1])}" for i in range(n_bins)], fontsize=6)
        
        ax.set_xlabel("Lag Time (Hours)")
        ax.set_ylabel("Distance (km)")
        ax.set_title(title)
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Causal Strength")
        
        plt.subplots_adjust(bottom=0.2, left=0.2) # Manually adjust instead of tight_layout to prevent cutoff
        plt.savefig(os.path.join(self.save_dir, "lag_distance_heatmap.png"))
        plt.close(fig)

    def plot_propagation_path(self, attn_weights, node_names, target_nodes=None, hop_k=1, time_steps=4, threshold=0.02, lag_start=0, lag_end=None, file_name="propagation_paths.png", title="Propagation Paths"):
        """Unrolled Graph (Nature Style)."""
        # Logic same as before, style updated
        if isinstance(attn_weights, torch.Tensor): attn_weights = attn_weights.cpu().detach().numpy()
        if attn_weights.ndim > 3: 
             dims = tuple(range(attn_weights.ndim - 3))
             attn_weights = attn_weights.mean(axis=dims)
             
        N, _, K = attn_weights.shape
        lag_start = int(max(0, lag_start))
        if lag_end is None:
            lag_end = K - 1
        lag_end = int(min(K - 1, lag_end))
        attn_weights = attn_weights[:, :, lag_start:lag_end+1]
        K = attn_weights.shape[2]
        
        if target_nodes is None:
             in_s = attn_weights.sum(axis=(0, 2))
             target_nodes = [node_names[i] for i in np.argsort(in_s)[-3:]]
             
        target_indices = [node_names.index(n) for n in target_nodes if n in node_names]
        subset_indices = set(target_indices)
        
        # Hops expansion
        for _ in range(hop_k):
            new_idx = set()
            for i in subset_indices:
                up = np.where(attn_weights[:, i, :].sum(axis=1) > threshold)[0]
                down = np.where(attn_weights[i, :, :].sum(axis=1) > threshold)[0]
                new_idx.update(up); new_idx.update(down)
            subset_indices.update(new_idx)
            
        subset_nodes = [node_names[i] for i in subset_indices]
        
        # Build Graph
        G = nx.DiGraph()
        for t in range(time_steps):
            for name in subset_nodes:
                G.add_node(f"{name}_t{t}", layer=t, name=name, time=t)
                
        for t_curr in range(1, time_steps):
            for u_idx in subset_indices:
                for v_idx in subset_indices:
                    u, v = node_names[u_idx], node_names[v_idx]
                    for k_idx in range(K):
                        lag = lag_start + k_idx
                        t_prev = t_curr - lag
                        if t_prev >= 0:
                            w = attn_weights[u_idx, v_idx, k_idx]
                            if w > threshold:
                                G.add_edge(f"{u}_t{t_prev}", f"{v}_t{t_curr}", weight=w)
                                
        valid = [n for n in G.nodes() if G.degree(n) > 0]
        H = G.subgraph(valid)
        if len(H) == 0: return
        
        # Plot
        # Increase figure size vertically to prevent nodes from overlapping
        num_active_nodes = len(set([d['name'] for n, d in H.nodes(data=True)]))
        fig_height = max(4, num_active_nodes * 0.4) 
        fig, ax = plt.subplots(figsize=(10, fig_height))
        
        active_names = sorted(list(set([d['name'] for n, d in H.nodes(data=True)])))
        y_map = {name: i for i, name in enumerate(active_names)}
        pos = {n: (d['time'], y_map[d['name']]) for n, d in H.nodes(data=True)}
        
        # Labels
        for t in range(time_steps):
            ax.text(t, -1.5, f"t-{time_steps-1-t}", ha='center', fontsize=8, fontweight='bold', color='#333333')
            
        edges = H.edges(data=True)
        weights = [d['weight'] for u, v, d in edges]
        max_w = max(weights) if weights else 1.0
        
        nx.draw_networkx_nodes(H, pos, node_size=100, node_color='#f0f0f0', edgecolors='#666666', linewidths=0.8, ax=ax)
        # Shift label position slightly above the node
        label_pos = {k: (v[0], v[1] + 0.25) for k, v in pos.items()}
        nx.draw_networkx_labels(H, label_pos, labels={n: H.nodes[n]['name'] for n in H.nodes}, font_size=7, ax=ax)
        
        # Use colormap based on weight instead of single color for better distinction
        edge_colors = [plt.cm.cool(min(1.0, w / (max_w + 1e-6))) for w in weights]
        
        nx.draw_networkx_edges(H, pos, ax=ax,
                             width=[max(0.5, (w/max_w) * 3) for w in weights],
                             alpha=0.7, edge_color=edge_colors,
                             connectionstyle="arc3,rad=0.15", arrowsize=8, min_source_margin=8, min_target_margin=8)
                             
        ax.set_title(title, fontsize=10, pad=10)
        # Add y-axis margin so top/bottom nodes and text don't get cut off
        ax.set_ylim(-2, num_active_nodes + 0.5)
        ax.axis('off')
        
        plt.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.1)
        plt.savefig(os.path.join(self.save_dir, file_name), dpi=300)
        plt.close(fig)

    def plot_share_over_lag(
        self,
        shares: np.ndarray,
        lag_hours: Optional[List[float]] = None,
        labels: Optional[List[str]] = None,
        title: str = "In-Share over Lag",
        file_name: str = "share_over_lag.png"
    ) -> None:
        if shares.ndim != 2:
            return

        K, M = shares.shape
        if labels is None:
            labels = [f"c{i}" for i in range(M)]
        if lag_hours is None:
            x = np.arange(K)
            x_labels = [str(i) for i in range(K)]
        else:
            x = np.arange(K)
            x_labels = [f"{int(h)}h" for h in lag_hours]

        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        bottom = np.zeros(K, dtype=np.float64)
        try:
            cmap = matplotlib.colormaps.get_cmap("tab20").resampled(M)
        except Exception:
            cmap = plt.cm.get_cmap("tab20", M)
        for j in range(M):
            ax.bar(
                x,
                shares[:, j],
                bottom=bottom,
                width=0.85,
                color=cmap(j),
                edgecolor="none",
                label=labels[j]
            )
            bottom += shares[:, j]

        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Share")
        ax.set_title(title, pad=6)

        step = max(1, K // 10)
        tick_idx = np.arange(0, K, step)
        if K - 1 not in tick_idx:
            tick_idx = np.append(tick_idx, K - 1)
        ax.set_xticks(tick_idx)
        ax.set_xticklabels([x_labels[i] for i in tick_idx], fontsize=6, rotation=0)

        ax.legend(
            loc="upper right",
            frameon=False,
            fontsize=6,
            ncol=2,
            handlelength=1.0,
            columnspacing=0.8
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, file_name), dpi=300)
        plt.close(fig)

    def plot_strength_over_lag(
        self,
        strengths: np.ndarray,
        lag_hours: Optional[List[float]] = None,
        title: str = "Total In-Strength over Lag",
        file_name: str = "strength_over_lag.png"
    ) -> None:
        if strengths.ndim != 1:
            return
        K = strengths.shape[0]
        if lag_hours is None:
            x = np.arange(K)
            x_labels = [str(i) for i in range(K)]
        else:
            x = np.arange(K)
            x_labels = [f"{int(h)}h" for h in lag_hours]

        fig, ax = plt.subplots(figsize=(7.2, 2.4))
        ax.plot(x, strengths, color="#222222", linewidth=0.9)
        ax.set_title(title, pad=6)
        ax.set_ylabel("Strength")

        step = max(1, K // 10)
        tick_idx = np.arange(0, K, step)
        if K - 1 not in tick_idx:
            tick_idx = np.append(tick_idx, K - 1)
        ax.set_xticks(tick_idx)
        ax.set_xticklabels([x_labels[i] for i in tick_idx], fontsize=6, rotation=0)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, file_name), dpi=300)
        plt.close(fig)

    def plot_propagation_map(
        self,
        values: np.ndarray,
        node_names: List[str],
        station_coords: Dict[str, Tuple[float, float]],
        basins_shp: Optional[str] = None,
        title: str = "Propagation (Share)",
        file_name: str = "propagation_map.png",
        norm_max: Optional[float] = None
    ) -> None:
        if values.ndim != 1:
            return

        if norm_max is None or norm_max <= 0:
            vmax = float(np.nanmax(values)) if np.isfinite(values).any() else 1.0
        else:
            vmax = float(norm_max)
        vmax = vmax if vmax > 0 else 1.0

        figsize = (7.2, 6)
        if station_coords and HAS_CARTOPY:
            fig, ax, proj, geo = self._setup_map_axes(figsize=figsize)
            self._plot_china_map(ax, basins_shp, proj, geo)
            xs, ys, cs = [], [], []
            for i, sid in enumerate(node_names):
                if sid not in station_coords:
                    continue
                lon, lat = station_coords[sid]
                pt = proj.transform_point(lon, lat, geo)
                xs.append(pt[0])
                ys.append(pt[1])
                cs.append(float(values[i]))
            sc = ax.scatter(
                xs, ys,
                c=cs,
                s=10,
                cmap="viridis",
                vmin=0.0,
                vmax=vmax,
                linewidths=0.0,
                alpha=0.95,
                zorder=10
            )
        else:
            fig, ax = plt.subplots(figsize=figsize)
            cs = [float(values[i]) for i in range(len(node_names))]
            sc = ax.scatter(np.arange(len(cs)), np.zeros(len(cs)), c=cs, cmap="viridis", vmin=0.0, vmax=vmax, s=10)

        ax.set_title(title, pad=6)
        cbar = plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.02, shrink=0.75)
        cbar.set_label("Propagation Share", rotation=270, labelpad=8)
        cbar.outline.set_linewidth(0.5)

        if not HAS_CARTOPY:
            ax.set_axis_off()

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, file_name), dpi=300)
        plt.close(fig)
