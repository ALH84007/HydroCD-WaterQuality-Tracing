"""
Physical Constraints Functions (Sparse Mode)
"""
from typing import Tuple, Optional
import torch


def get_dynamic_sparse_edges(
    topology: torch.Tensor,
    mask: Optional[torch.Tensor],
    distance: torch.Tensor,
    v_max: torch.Tensor,
    delta_t: float,
    k_max: int,
    k_limit: int = 5
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Dynamically generate sparse edge list (edge_index) and corresponding physical lag constraints (lag_mask)
    based on physical topology and node presence.
    
    Args:
        topology: [N, N] Static physical topology (dense or sparse).
        mask: [N] Node existence mask (1=present, 0=missing).
        distance: [N, N] Distance matrix between nodes (km).
        v_max: [N, N] Maximum flow velocity matrix (m/s).
        delta_t: Time interval (hours).
        k_max: Maximum lag order.
        k_limit: Maximum allowed consecutive missing nodes to skip.
    
    Returns:
        edge_index: [2, E_dynamic] Dynamic sparse edge list.
        lag_mask: [E_dynamic, K_MAX] Physical lag mask (True=allowed, False=forbidden).
    """
    if topology is None:
        raise ValueError("Topology matrix is None. Ensure physical constraints are correctly loaded from the dataset or checkpoint.")

    device = topology.device
    N = topology.shape[0]
    
    # 1. Calculate Adjacency Matrix and Physical Attributes after Bypass
    if topology.is_sparse:
        adj = topology.to_dense()
    else:
        adj = topology.clone()
        
    # Handle distance and v_max as dense for comparison operations
    if distance is not None and distance.is_sparse:
        distance = distance.to_dense()
        
    if v_max is not None and v_max.is_sparse:
        v_max = v_max.to_dense()
        
    # Missing node mask (1=missing, 0=present)
    # If mask is None, assume all nodes are present
    if mask is None:
        missing_mask = torch.zeros(N, device=device)
    else:
        missing_mask = 1.0 - mask.float()
    
    # Calculate t_min (single-step propagation time)
    # t_min = distance / (v_max * 3.6)
    # v_max unit: m/s -> km/h (* 3.6)
    
    # Avoid division by zero: if v_max <= 0, t_min = inf
    # If distance <= 0 (self-loop or no connection), t_min = 0 or inf
    
    # 1. Build Initial Sparse Graph (u, v, t)
    # Only consider edges where adj > 0 and v_max > 0
    valid_edge_mask = (adj > 0) & (v_max > 0)
    src_idx, dst_idx = valid_edge_mask.nonzero(as_tuple=True)
    
    # Calculate initial t_min
    # Add epsilon to prevent division by zero
    epsilon = 1e-6
    d_vals = distance[src_idx, dst_idx]
    v_vals = v_max[src_idx, dst_idx] * 3.6
    t_vals = d_vals / (v_vals + epsilon)
    
    # Store current edges and attributes
    # edges: tensor [E, 2]
    # times: tensor [E]
    current_edges = torch.stack([src_idx, dst_idx], dim=1)
    current_times = t_vals
    
    # Missing Node Mask
    # mask: [N] (1=present, 0=missing)
    # Re-use missing_mask calculated above but ensure it is boolean
    missing_mask_bool = missing_mask.bool()
        
    num_missing = missing_mask_bool.sum()
    
    if num_missing == 0:
        # No missing nodes, return original edges directly
        final_edges = current_edges
        final_times = current_times
    else:
        # Iterative Bypass Calculation (Fully Vectorized on GPU)
        # Initial State
        active_edges = current_edges # [E, 2]
        active_times = current_times # [E]
        
        # Accumulator: Stack new edges, then deduplicate and take min time later
        
        all_edges_list = [current_edges]
        all_times_list = [current_times]
        
        for _ in range(k_limit):
            # 1. Filter: Find edges ending at missing nodes (u -> m)
            dst_is_missing = missing_mask_bool[active_edges[:, 1]]
            if not dst_is_missing.any():
                break
                
            idx_in = dst_is_missing.nonzero(as_tuple=True)[0] # [E_in]
            edges_in = active_edges[idx_in] # [E_in, 2]
            times_in = active_times[idx_in] # [E_in]
            
            # 2. Filter: Find edges starting from these missing nodes (m -> v)
            # Search in original edges
            # Join condition: edges_in[:, 1] == current_edges[:, 0]
            
            # Comparison matrix: match[i, j] = (m_in[i] == m_out[j])
            # Dimensions [E_in, E_orig]
            # Use chunking to prevent OOM for large matrices
            
            E_in = edges_in.shape[0]
            E_orig = current_edges.shape[0]
            
            if device.type == "cuda" and torch.cuda.is_available():
                free_bytes, _ = torch.cuda.mem_get_info()
                chunk_threshold = int(min(2e7, max(1e6, free_bytes * 0.05)))
            else:
                chunk_threshold = int(2e7)
            
            if E_in * E_orig > chunk_threshold:
                # Chunked processing
                chunk_size = int(chunk_threshold / max(E_orig, 1))
                chunk_size = max(chunk_size, 1000) # Minimum 1000 rows
                
                idx_u_list = []
                idx_v_list = []
                
                m_out = current_edges[:, 0].unsqueeze(0) # [1, E_orig]
                
                for i in range(0, E_in, chunk_size):
                    end = min(i + chunk_size, E_in)
                    m_in_chunk = edges_in[i:end, 1].unsqueeze(1) # [chunk, 1]
                    matches_chunk = (m_in_chunk == m_out)
                    
                    if matches_chunk.any():
                        u_chunk, v_chunk = matches_chunk.nonzero(as_tuple=True)
                        idx_u_list.append(u_chunk + i) # Correct offset
                        idx_v_list.append(v_chunk)
                        
                if not idx_u_list:
                    break
                    
                idx_u = torch.cat(idx_u_list)
                idx_v = torch.cat(idx_v_list)
                
            else:
                # Full matrix processing
                m_in = edges_in[:, 1].unsqueeze(1) # [E_in, 1]
                m_out = current_edges[:, 0].unsqueeze(0) # [1, E_orig]
                
                matches = (m_in == m_out) # [E_in, E_orig] bool
                
                if not matches.any():
                    break
                    
                # Extract matched indices
                idx_u, idx_v = matches.nonzero(as_tuple=True)
            
            # 3. Combine new edges
            # u -> m -> v
            new_src = edges_in[idx_u, 0]
            new_dst = current_edges[idx_v, 1]
            new_time = times_in[idx_u] + current_times[idx_v]
            
            new_edges = torch.stack([new_src, new_dst], dim=1)
            keep = new_src != new_dst
            if not keep.all():
                new_edges = new_edges[keep]
                new_time = new_time[keep]
                if new_edges.numel() == 0:
                    break
            
            # Add to list
            all_edges_list.append(new_edges)
            all_times_list.append(new_time)
            
            # Update active_edges for next iteration
            active_edges = new_edges
            active_times = new_time
            
        # Merge all edges
        total_edges = torch.cat(all_edges_list, dim=0) # [E_total, 2]
        total_times = torch.cat(all_times_list, dim=0) # [E_total]
        
        # Deduplicate and keep minimum time
        
        # 1. Encode edges as single integer for sorting
        edge_ids = total_edges[:, 0] * N + total_edges[:, 1]
        
        # 2. Sort by ID
        # Note: We need stable sort or careful logic to keep min time.
        # Strategy: Sort by time first, then by ID (stable).
        
        time_sort_idx = torch.argsort(total_times)
        ids_by_time = edge_ids[time_sort_idx]
        edges_by_time = total_edges[time_sort_idx]
        times_by_time = total_times[time_sort_idx]
        
        final_sort_idx = torch.argsort(ids_by_time, stable=True)
        
        final_ids = ids_by_time[final_sort_idx]
        final_edges = edges_by_time[final_sort_idx]
        final_times = times_by_time[final_sort_idx]
        
        # 3. Extract unique edges (first occurrence is minimum time due to sort order)
        unique_mask = torch.ones_like(final_ids, dtype=torch.bool)
        unique_mask[1:] = final_ids[1:] != final_ids[:-1]
        
        final_edges = final_edges[unique_mask]
        final_times = final_times[unique_mask]
        
    # 5. Filter invalid edges (source or destination missing)
    if mask is not None:
        valid_u = mask[final_edges[:, 0]].bool()
        valid_v = mask[final_edges[:, 1]].bool()
        valid_edge_mask = valid_u & valid_v
        
        final_edges = final_edges[valid_edge_mask]
        final_times = final_times[valid_edge_mask]

    # Prepare output
    edge_index = final_edges.t() # [2, E]
    t_min_edges = final_times # [E]
    
    # Calculate k_min (Floor)
    k_min_raw = torch.floor(t_min_edges / delta_t).long()
    reachable = k_min_raw <= k_max
    if not reachable.all():
        edge_index = edge_index[:, reachable]
        t_min_edges = t_min_edges[reachable]
        k_min_raw = k_min_raw[reachable]
    k_min_edges = torch.clamp(k_min_raw, min=0)
    
    # Generate Lag Mask [E, K_MAX + 1] (including k=0)
    lag_indices = torch.arange(0, k_max + 1, device=device).unsqueeze(0) # [1, K+1]
    k_min_expanded = k_min_edges.unsqueeze(1) # [E, 1]
    
    lag_mask = (lag_indices >= k_min_expanded)
        
    return edge_index, lag_mask
