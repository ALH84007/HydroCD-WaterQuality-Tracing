"""
Dataset Module
Lightweight PyTorch Dataset wrapper.
"""
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Tuple
from .data_processor import DataProcessor

class WaterQualityDataset(Dataset):
    """
    PyTorch Dataset for Water Quality Forecasting.
    Wraps DataProcessor to provide __getitem__.
    """
    def __init__(self, processor: DataProcessor):
        self.processor = processor
        self.config = processor.config
        
        # Pre-calculate valid samples
        self.valid_samples = self._get_valid_samples()
        if len(self.valid_samples) == 0:
            raise ValueError("No valid samples: check timestamps length, t_in, and t_out.")
        
        # Expose station_ids for analysis
        self.station_ids = processor.station_ids
        self.norm_params = processor.norm_params
        
    def _get_valid_samples(self) -> List[Tuple[int, int]]:
        """
        Calculate valid start indices.
        Returns [(t_start_idx, t_pred_start_idx), ...]
        """
        valid_indices = []
        n_timestamps = len(self.processor.timestamps)
        t_in = self.config.t_in
        t_out = self.config.t_out
        
        # Range: [t_in, n_timestamps - t_out]
        for i in range(t_in, n_timestamps - t_out + 1):
            t_pred_start_idx = i
            t_start_idx = i - t_in
            valid_indices.append((t_start_idx, t_pred_start_idx))
            
        return valid_indices

    def __len__(self):
        return len(self.valid_samples)

    def __getitem__(self, idx: int) -> Dict:
        t_start_idx, t_pred_start_idx = self.valid_samples[idx]
        t_in = self.config.t_in
        t_out = self.config.t_out
        n_max = self.config.n_max
        
        # 1. History [t_start, t_pred_start)
        wq_h = self.processor.wq_tensor[t_start_idx:t_pred_start_idx]
        if self.processor.weather_tensor is None:
            weather_h = torch.empty(t_in, n_max, 0, dtype=wq_h.dtype)
        else:
            weather_h = self.processor.weather_tensor[t_start_idx:t_pred_start_idx]
        mask_h = self.processor.wq_mask[t_start_idx:t_pred_start_idx]
        avail_h = self.processor.avail_tensor[t_start_idx:t_pred_start_idx]
        final_mask_h = mask_h & avail_h
        
        time_feats_h = self.processor.time_feat_tensor[t_start_idx:t_pred_start_idx]
        
        # 2. Future [t_pred_start, t_future_end)
        t_future_end_idx = t_pred_start_idx + t_out
        
        wq_f = self.processor.wq_tensor[t_pred_start_idx:t_future_end_idx]
        mask_f = self.processor.wq_mask[t_pred_start_idx:t_future_end_idx]
        avail_f = self.processor.avail_tensor[t_pred_start_idx:t_future_end_idx]
        final_mask_f = mask_f & avail_f
        
        if self.processor.future_covar_tensor is None:
            future_covars_seq = torch.empty(t_out, n_max, 0, dtype=wq_h.dtype)
        else:
            if self.processor.t_to_init_idx is None or self.processor.t_to_init_offset is None:
                raise ValueError("future covariates mapping not initialized")
            init_idx = int(self.processor.t_to_init_idx[t_pred_start_idx].item())
            offset = int(self.processor.t_to_init_offset[t_pred_start_idx].item())
            future_covars_seq = self.processor.future_covar_tensor[init_idx, offset:offset + t_out]
        
        time_feats_f = self.processor.time_feat_tensor[t_pred_start_idx:t_future_end_idx]
        
        target_time = self.processor.timestamps[t_pred_start_idx]
        
        return {
            'masks_h': final_mask_h,
            'future_covars': future_covars_seq.float(), # Raw future covariates for model
            'targets_f': wq_f.float(),
            'masks_f': final_mask_f,
            'targets_h': wq_h.float(),
            'history_covars': weather_h.float(),
            'time_features_h': time_feats_h.float(),
            'time_features_f': time_feats_f.float(),
            'geo_embeddings': self.processor.geo_embeddings.float(),
            'timestamp': target_time.isoformat()
        }
