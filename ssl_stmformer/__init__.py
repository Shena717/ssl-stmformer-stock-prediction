"""
SSL-STMFormer: Self-Supervised Learning Spatio-Temporal Entanglement Transformer
for Traffic Flow Prediction and Stock Prediction
"""

from .model import SSLSTMFormer, SSLSTMFormerConfig
from .data import (
    SlidingDataset,
    TrafficSplits,
    load_raw_series,
    load_stock_yfinance_direct,
    synthetic_flow,
    split_traffic,
    make_loaders,
)
from .trainer import Trainer, TrainConfig
from .utils import (
    StandardScaler,
    set_seed,
    count_parameters,
    laplacian_eigenvectors,
    hop_distance_cached,
    dtw_matrix_cached,
    dtw_topk_mask,
    masked_mae,
    masked_rmse,
    masked_mape,
    metric_dict,
    dwa,
    ensure_dir,
)

__all__ = [
    # Model
    "SSLSTMFormer",
    "SSLSTMFormerConfig",
    # Data
    "SlidingDataset",
    "TrafficSplits",
    "load_raw_series",
    "load_stock_yfinance_direct",
    "synthetic_flow",
    "split_traffic",
    "make_loaders",
    # Trainer
    "Trainer",
    "TrainConfig",
    # Utils
    "StandardScaler",
    "set_seed",
    "count_parameters",
    "laplacian_eigenvectors",
    "hop_distance_cached",
    "dtw_matrix_cached",
    "dtw_topk_mask",
    "masked_mae",
    "masked_rmse",
    "masked_mape",
    "metric_dict",
    "dwa",
    "ensure_dir",
]