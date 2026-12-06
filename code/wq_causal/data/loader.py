"""
Data Loader Module (Refactored)
Orchestrates DataProcessor and Dataset to create DataLoaders.
"""
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
import logging
from typing import Optional, Tuple
import sys

from ..config import AppConfig
from .data_processor import DataProcessor
from .dataset import WaterQualityDataset

logger = logging.getLogger(__name__)

def create_dataloaders(
    config: AppConfig,
    train_ratio: Optional[float] = None,
    val_ratio: Optional[float] = None,
    split_spec: Optional[dict] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders using the new DataProcessor and Dataset.
    """
    # 1. Initialize and Process Data
    processor = DataProcessor(config)
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        if rank == 0:
            dims = processor.process()  # Tensorize and Cache (rank0 writes cache)
        dist.barrier()
        if rank != 0:
            dims = processor.process()  # Load from cache only (avoid duplicated parquet processing)
    else:
        dims = processor.process()  # Tensorize and Cache
        
    # Explicitly update config with returned dimensions to avoid implicit side effects
    config.update_dims(**dims)
    
    if train_ratio is None:
        train_ratio = float(config.train_ratio)
    if val_ratio is None:
        val_ratio = float(config.val_ratio)

    full_dataset = WaterQualityDataset(processor)
    
    total_len = len(full_dataset)
    if split_spec is None:
        train_len = int(total_len * train_ratio)
        val_len = int(total_len * val_ratio)
        train_indices = list(range(train_len))
        val_indices = list(range(train_len, train_len + val_len))
        test_indices = list(range(train_len + val_len, total_len))
    else:
        expected_len = int(split_spec.get("full_length", total_len))
        if expected_len != total_len:
            raise ValueError(f"Split manifest length mismatch: expected {expected_len}, got {total_len}")
        train_indices = [int(i) for i in split_spec.get("train_indices", [])]
        val_indices = [int(i) for i in split_spec.get("val_indices", [])]
        test_indices = [int(i) for i in split_spec.get("test_indices", [])]
        train_len = len(train_indices)
    
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    test_dataset = Subset(full_dataset, test_indices)

    if train_len > 0:
        last_train_sample_idx = int(train_indices[-1])
        t_pred_start_idx_last = config.t_in + last_train_sample_idx
        train_ts_end_idx = t_pred_start_idx_last + config.t_out
    else:
        train_ts_end_idx = None
    processor.apply_normalization(train_ratio=train_ratio, train_ts_end_idx=train_ts_end_idx)
    
    train_sampler = None
    if dist.is_available() and dist.is_initialized():
        train_sampler = DistributedSampler(train_dataset, shuffle=False, drop_last=False)
        logger.info("Using DistributedSampler for training")
        
    num_workers = int(getattr(config, "num_workers", 0) or 0)
    if sys.platform == "win32" and num_workers > 0:
        logger.warning("Windows + num_workers>0 may duplicate large tensors via spawn; forcing num_workers=0.")
        num_workers = 0

    persistent_workers = bool(getattr(config, "persistent_workers", True)) and (num_workers > 0)
    prefetch_factor = int(getattr(config, "prefetch_factor", 2) or 2) if num_workers > 0 else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=False, # Set to False for strict time-series causal inference with dynamic masks
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=config.pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    
    return train_loader, val_loader, test_loader
