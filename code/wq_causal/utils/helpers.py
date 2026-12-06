"""
General Utility Functions
"""
import numpy as np
import torch
import random
from typing import Tuple, Optional
import logging
import sys
import os

def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_logger(log_path: Optional[str] = None) -> logging.Logger:
    """
    Get configured logger instance.
    
    Args:
        log_path: Path to save the log file. If None, logs only to console.
        
    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger('HydroCD')
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    has_console = any(
        isinstance(h, logging.StreamHandler) and getattr(h, "stream", None) is sys.stdout
        for h in logger.handlers
    )
    if not has_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_path:
        abs_log_path = os.path.abspath(log_path)
        existing_file_handlers = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
        has_target_file = any(
            os.path.abspath(getattr(h, "baseFilename", "")) == abs_log_path
            for h in existing_file_handlers
        )
        if not has_target_file:
            for h in existing_file_handlers:
                try:
                    logger.removeHandler(h)
                    h.close()
                except Exception:
                    pass
            os.makedirs(os.path.dirname(abs_log_path), exist_ok=True)
            file_handler = logging.FileHandler(abs_log_path, mode='w', encoding='utf-8')
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            
    return logger

def soft_threshold(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """
    Soft Thresholding Operator.
    
    Args:
        x: Input tensor.
        threshold: Threshold value.
    
    Returns:
        Tensor after soft thresholding.
    """
    return torch.sign(x) * torch.clamp(torch.abs(x) - threshold, min=0.0)

def hard_threshold(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """
    Hard Thresholding Operator.
    
    Args:
        x: Input tensor.
        threshold: Threshold value.
        
    Returns:
        Tensor after hard thresholding.
    """
    return x * (torch.abs(x) > threshold).float()

def pinball_loss(target: torch.Tensor, pred: torch.Tensor, quantile: float, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Pinball Loss Function (for Quantile Regression).
    
    Args:
        target: True values [..., O].
        pred: Predicted values [..., O].
        quantile: Quantile value (0 to 1).
        mask: Mask tensor [..., 1] or [...] corresponding to valid nodes.
    
    Returns:
        Scalar loss value.
    """
    error = target - pred
    loss = torch.max(quantile * error, (quantile - 1) * error)
    
    if mask is not None:
        # Ensure mask dimensions match loss
        if mask.dim() < loss.dim():
            # [B, T, N] -> [B, T, N, 1]
            mask = mask.unsqueeze(-1)
        
        # Force boolean type to prevent errors with ~ operator on floats
        mask = mask.bool()
        
        # Average only over valid positions
        loss = loss.masked_fill(~mask, 0.0)
        return loss.sum() / (mask.float().sum() + 1e-8)
    
    return loss.mean()

def normalize_features(
    x: torch.Tensor,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
    sample_dim: int = 0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Feature Normalization (Z-Score).
    
    Args:
        x: Input features.
        mean: Mean tensor (if provided).
        std: Standard deviation tensor (if provided).
    
    Returns:
        Tuple of (Normalized features, mean, std).
    """
    if mean is None:
        mean = x.mean(dim=sample_dim, keepdim=True)
    if std is None:
        std = x.std(dim=sample_dim, keepdim=True)
        std = torch.clamp(std, min=1e-8)  # Avoid division by zero
    
    x_norm = (x - mean) / std
    return x_norm, mean, std

def denormalize_features(x_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """
    Reverse Feature Normalization.
    
    Args:
        x_norm: Normalized features.
        mean: Mean tensor.
        std: Standard deviation tensor.
        
    Returns:
        Denormalized features.
    """
    return x_norm * std + mean

def mask_invalid_nodes(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Apply mask to handle invalid nodes.
    
    Args:
        x: Input tensor [..., N, ...].
        mask: Node existence mask [N] or [T, N].
    
    Returns:
        Masked tensor.
    """
    if mask.dim() == 1:
        n = int(mask.shape[0])
        axis = None
        for i, s in enumerate(x.shape):
            if int(s) == n:
                axis = i
        if axis is None:
            raise ValueError("mask length does not match any dimension of x")
        shape = [1] * x.dim()
        shape[axis] = n
        mask = mask.reshape(*shape)
    elif mask.dim() == 2:
        t = int(mask.shape[0])
        n = int(mask.shape[1])
        best_pair = None
        for i in range(x.dim()):
            if int(x.shape[i]) != t:
                continue
            for j in range(i + 1, x.dim()):
                if int(x.shape[j]) != n:
                    continue
                if best_pair is None or (j, i) > (best_pair[1], best_pair[0]):
                    best_pair = (i, j)
        if best_pair is None:
            raise ValueError("mask shape does not match any (T, N) dimensions of x")
        i, j = best_pair
        shape = [1] * x.dim()
        shape[i] = t
        shape[j] = n
        mask = mask.reshape(*shape)
    
    # Apply mask
    return x * mask.float()
