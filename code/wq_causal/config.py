"""
Configuration Module (Refactored)
Implements dependency injection pattern using dataclasses.
"""
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import torch

# Get project root
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@dataclass
class AppConfig:
    """Application Configuration"""
    
    # ========== Data Paths ==========
    data_dir: str = field(default_factory=lambda: os.getenv("DATA_DIR", os.path.join(_PROJECT_ROOT, "data")))
    
    @property
    def raw_data_dir(self) -> str:
        return os.path.join(self.data_dir, "real")
        
    @property
    def processed_data_dir(self) -> str:
        return os.path.join(self.data_dir, "processed")

    @property
    def water_quality_file(self) -> str:
        return os.path.join(self.raw_data_dir, "water_quality.parquet")

    @property
    def weather_file(self) -> str:
        return os.path.join(self.raw_data_dir, "weather_4h.parquet")

    @property
    def station_availability_file(self) -> str:
        return os.path.join(self.raw_data_dir, "station_availability.csv")

    @property
    def stations_info_file(self) -> str:
        return os.path.join(self.raw_data_dir, "stations_info.csv")

    @property
    def topology_file(self) -> str:
        return os.path.join(self.raw_data_dir, "topology.csv")

    @property
    def river_distance_file(self) -> str:
        return os.path.join(self.raw_data_dir, "station_distances.csv")

    @property
    def flow_velocity_file(self) -> str:
        return os.path.join(self.raw_data_dir, "flow_velocity.csv")

    # ========== Variables ==========
    target_variables: List[str] = field(default_factory=lambda: 
        ['TEM', 'PH', 'DO', 'CON', 'NTU', 'IMN', 'NH_N', 'TP', 'TN'])
    
    history_covariates: List[str] = field(default_factory=lambda: 
        ['temp_celsius', 'wind_speed', 'wind_direction', 'msl', 'q_1000', 'q_925', 'q_850'])
        
    future_covariates: List[str] = field(default_factory=lambda: 
        ['temp_celsius', 'wind_speed', 'wind_direction', 'msl', 'q_1000', 'q_925', 'q_850'])

    geographic_attributes: List[str] = field(default_factory=lambda: [
        'longitude', 'latitude', 'strahler_order', 'shreve_order', 'type_id'
    ])

    # ========== Time Parameters ==========
    t_in: int = 70
    t_out: int = 6
    delta_t: int = 4
    start_tm: Optional[str] = '2021-01-01 08:00'
    end_tm: Optional[str] = '2025-03-01 08:00'

    # ========== Structure Parameters ==========
    n_max: int = 0  # Updated dynamically
    o: int = 0      # Updated dynamically
    m: int = 0      # Updated dynamically
    n: int = 0      # Updated dynamically
    k_max: int = 42

    # ========== Network Dimensions ==========
    d_geo: int = 5
    d_id: int = 32
    d_time: int = 8
    time_feature_dim: int = 8

    # CSL
    u: int = 4
    d_h_csl: int = 16 # Renamed from D_H to avoid confusion
    d_g: int = 32
    d_j: int = 32
    d_c: int = 32
    d_f: int = 64

    # Transformer
    d_model: int = 128
    h_m: int = 4
    d_ff: int = 256
    r: int = 2

    # ========== Causal Graph (NOTEARS) Parameters ========== 
    gumbel_temperature: float = 0.5     # Temperature for differentiable binarization in CSL
    lagrangian_rho_init: float = 1e-3   # Initial value for Lagrangian penalty
    lagrangian_eta: float = 10.0        # Growth factor for rho
    lagrangian_gamma: float = 0.5       # Threshold ratio for acyclicity constraint improvement
    lagrangian_h_tol: float = 1e-8      # Tolerance for acyclicity violation 

    # ========== Training Hyperparameters ==========
    learning_rate: float = 1e-3
    train_batch_size: int = 4
    eval_batch_size: int = 4
    analyze_batch_size: int = 1
    weight_decay: float = 1e-5
    dropout: float = 0.1
    use_gradient_checkpointing: bool = True  # Add gradient checkpointing option
    accumulation_steps: int = 16 # 4 * 48 = 192 effective batch size per rank
    train_log_interval: int = 50
    train_ratio: float = 0.7
    val_ratio: float = 0.15

    # Loss Weights
    lambda_recon: float = 1.0
    lambda_sparse: float = 0.1
    lambda_cross: float = 1.0

    quantiles: List[float] = field(default_factory=lambda: [0.1, 0.5, 0.9])
    enforce_quantile_monotonicity: bool = True

    # ========== Training Stages ==========
    # Epochs for server training
    e1: int = 50     # Stage 1: Focus on structure learning
    e2: int = 100     # Stage 2: Refine predictions
    early_stopping_patience: int = 20  # Patience for early stopping
    stage1_stop_on_acyclic: bool = False

    # ========== Physical Constraints ==========
    use_physical_constraints: bool = True  # Enable for real training

    # ========== System ==========
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    num_workers: int = 0
    pin_memory: bool = True
    pin_memory_non_blocking: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2
    profile_data_pipeline: bool = False
    amp_enabled: bool = True
    amp_dtype: str = "auto"
    tf32_enabled: bool = True
    matmul_precision: str = "high"
    ddp_find_unused_parameters: bool = False
    ddp_backend: Optional[str] = None
    ddp_timeout_seconds: int = 600
    strict_checkpoint_loading: bool = True
    
    # ========== Visualization ==========
    plot_stations: List[str] = field(default_factory=list) # Empty list triggers auto-selection of best stations
    plot_n_random: int = 5
    dynamic_graph_frames: int = 24

    def update_dims(self, n_max: int, o: int, m: int, n: int):
        """Update dimensions based on data"""
        self.n_max = n_max
        self.o = o
        self.m = m
        self.n = n
        self.d_geo = len(self.geographic_attributes)

    @property
    def d_zh(self) -> int:
        """Calculate history feature dimension"""
        return self.o + self.m + self.d_geo + self.d_id + self.d_time

    @property
    def d_zf(self) -> int:
        """Calculate future feature dimension"""
        return self.n + self.d_geo + self.d_id + self.d_time

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)
