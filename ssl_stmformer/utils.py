from __future__ import annotations

import os
import random
from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class StandardScaler:
    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std

    def fit(self, x: Union[np.ndarray, torch.Tensor]):
        """Fit the scaler on data; x 的最后一维是特征维。"""
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        arr = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1])
        self.mean = arr.mean(axis=0)
        self.std = arr.std(axis=0)
        self.std = np.where(self.std < 1e-8, 1.0, self.std)
        return self

    def _stats(self, feature_idx):
        if feature_idx is None:
            return self.mean, self.std
        return self.mean[feature_idx], self.std[feature_idx]

    def transform(self, x: Union[np.ndarray, torch.Tensor], feature_idx=None):
        mean, std = self._stats(feature_idx)
        if isinstance(x, torch.Tensor):
            return (x - torch.as_tensor(mean, dtype=x.dtype, device=x.device)) / \
                   torch.as_tensor(std, dtype=x.dtype, device=x.device)
        return (np.asarray(x) - mean) / std

    def inverse_transform(self, x: Union[np.ndarray, torch.Tensor], feature_idx=None):
        mean, std = self._stats(feature_idx)
        if isinstance(x, torch.Tensor):
            return x * torch.as_tensor(std, dtype=x.dtype, device=x.device) + \
                   torch.as_tensor(mean, dtype=x.dtype, device=x.device)
        return np.asarray(x) * std + mean

def laplacian_eigenvectors(adj: np.ndarray, k: int) -> np.ndarray:
    """
    Return the k smallest non-trivial Laplacian eigenvectors.
    Used for spatial Graph Laplacian PE.
    """
    a = np.asarray(adj, dtype=np.float64).copy()
    a = (a + a.T) / 2.0
    np.fill_diagonal(a, 0.0)

    deg = a.sum(axis=1)
    d_inv_sqrt = np.zeros_like(deg)
    nz = deg > 0
    d_inv_sqrt[nz] = deg[nz] ** -0.5
    d_inv_sqrt = np.diag(d_inv_sqrt)

    n = a.shape[0]
    lap = np.eye(n) - d_inv_sqrt @ a @ d_inv_sqrt

    eig_val, eig_vec = np.linalg.eigh(lap)
    idx = np.argsort(eig_val)
    eig_vec = eig_vec[:, idx]
    eig_vec = eig_vec[:, 1:k + 1]

    if eig_vec.shape[1] < k:
        pad = np.zeros((n, k - eig_vec.shape[1]))
        eig_vec = np.concatenate([eig_vec, pad], axis=1)

    return eig_vec.astype(np.float32)


def hop_distance(adj: np.ndarray, max_hops: int = 511) -> np.ndarray:
    a = (np.asarray(adj) > 0).astype(np.int32)
    np.fill_diagonal(a, 0)
    n = a.shape[0]
    sh = np.full((n, n), max_hops, dtype=np.int32)
    sh[a > 0] = 1
    np.fill_diagonal(sh, 0)

    for k in range(n):
        sh = np.minimum(sh, sh[:, k:k + 1] + sh[k:k + 1, :])

    sh = np.minimum(sh, max_hops)
    return sh.astype(np.int32)


def hop_distance_cached(adj: np.ndarray, cache_path: Optional[str] = None) -> np.ndarray:
    """hop_distance with optional on-disk caching."""
    if cache_path and os.path.exists(cache_path):
        return np.load(cache_path)
    sh = hop_distance(adj)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, sh)
    return sh


def dtw_distance_matrix(
        series: np.ndarray,
        points_per_hour: int,
        radius: int = 6,
        verbose: bool = True,
) -> np.ndarray:
    """
    Pairwise DTW distance using fastdtw on a daily mean profile.
    """
    try:
        from fastdtw import fastdtw
    except ImportError:
        raise RuntimeError(
            "fastdtw is required for the long-range mask. "
            "Install with: pip install fastdtw"
        )

    series = np.asarray(series, dtype=np.float32)
    if series.ndim == 2:
        series = series[..., None]
    t, n, f = series.shape
    day_len = 24 * points_per_hour
    days = max(1, t // day_len)
    used = days * day_len
    profile = series[:used].reshape(days, day_len, n, f).mean(axis=0)

    sim = np.zeros((n, n), dtype=np.float32)
    rng = range(n)
    if verbose:
        try:
            from tqdm import tqdm
            rng = tqdm(rng, desc="DTW")
        except ImportError:
            pass

    for i in rng:
        for j in range(i, n):
            d, _ = fastdtw(profile[:, i, :], profile[:, j, :], radius=radius)
            sim[i, j] = d
            sim[j, i] = d

    return sim


def dtw_topk_mask(dtw_matrix: np.ndarray, k: int,
                  exclude_self: bool = True) -> np.ndarray:
    n = dtw_matrix.shape[0]
    d = np.asarray(dtw_matrix, dtype=np.float64).copy()
    if exclude_self:
        np.fill_diagonal(d, np.inf)
        kk = min(max(1, k), max(1, n - 1))
    else:
        kk = min(max(1, k), n)
    order = np.argsort(d, axis=1)[:, :kk]
    rows = np.arange(n)[:, None].repeat(order.shape[1], axis=1)
    mask = np.zeros((n, n), dtype=np.float32)
    mask[rows, order] = 1.0
    return mask


def stock_dtw_matrix(series: np.ndarray,
                     cache_path: Optional[str] = None,
                     method: str = "returns_corr") -> np.ndarray:
    if cache_path and os.path.exists(cache_path):
        return np.load(cache_path)
    if method != "returns_corr":
        raise ValueError(f"unknown stock similarity method: {method}")

    s = np.asarray(series, dtype=np.float64)
    if s.ndim == 2:
        s = s[..., None]
    t, n, _ = s.shape
    close = s[:, :, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = np.diff(close, axis=0) / np.maximum(np.abs(close[:-1]), 1e-8)
    ret = np.nan_to_num(ret, nan=0.0, posinf=0.0, neginf=0.0)
    ret = ret - ret.mean(axis=0, keepdims=True)
    std = ret.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    z = ret / std
    corr = (z.T @ z) / max(t - 1, 1)
    corr = np.clip(corr, -1.0, 1.0)
    dist = (1.0 - np.abs(corr)).astype(np.float32)
    np.fill_diagonal(dist, 0.0)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, dist)
    return dist


def dtw_matrix_cached(
        series: np.ndarray,
        points_per_hour: int,
        cache_path: Optional[str] = None,
        radius: int = 6,
) -> np.ndarray:
    """dtw_distance_matrix with optional on-disk caching."""
    if cache_path and os.path.exists(cache_path):
        return np.load(cache_path)
    m = dtw_distance_matrix(series, points_per_hour=points_per_hour, radius=radius)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, m)
    return m

def masked_mae(pred: torch.Tensor, true: torch.Tensor,
               mask_value: Optional[float] = None) -> torch.Tensor:
    """Masked Mean Absolute Error."""
    if mask_value is not None:
        mask = true > mask_value
        pred = torch.masked_select(pred, mask)
        true = torch.masked_select(true, mask)
    return torch.mean(torch.abs(pred - true))


def masked_mse(pred: torch.Tensor, true: torch.Tensor,
               mask_value: Optional[float] = None) -> torch.Tensor:
    """Masked Mean Squared Error."""
    if mask_value is not None:
        mask = true > mask_value
        pred = torch.masked_select(pred, mask)
        true = torch.masked_select(true, mask)
    return torch.mean((pred - true) ** 2)


def masked_rmse(pred: torch.Tensor, true: torch.Tensor,
                mask_value: Optional[float] = None) -> torch.Tensor:
    """Masked Root Mean Squared Error."""
    return torch.sqrt(masked_mse(pred, true, mask_value))


def masked_mape(pred: torch.Tensor, true: torch.Tensor,
                mask_value: Optional[float] = None) -> torch.Tensor:
    """Masked Mean Absolute Percentage Error."""
    if mask_value is not None:
        mask = true > mask_value
        pred = torch.masked_select(pred, mask)
        true = torch.masked_select(true, mask)
    # 避免除以零
    safe_true = torch.where(torch.abs(true) < 1e-8,
                            torch.ones_like(true) * 1e-8, true)
    return torch.mean(torch.abs((true - pred) / safe_true))


def metric_dict(pred: torch.Tensor, true: torch.Tensor,
                mask_value: float = 0.0) -> dict:
    """Compute all metrics and return as dict."""
    return {
        "MAE": masked_mae(pred, true, mask_value).item(),
        "RMSE": masked_rmse(pred, true, mask_value).item(),
        "MAPE": masked_mape(pred, true, mask_value).item() * 100.0,
    }

def calculate_sharpe_ratio(returns: torch.Tensor, risk_free_rate: float = 0.0) -> torch.Tensor:
    mean_return = returns.mean(dim=1)
    std_return = returns.std(dim=1) + 1e-8
    return (mean_return - risk_free_rate) / std_return


def calculate_max_drawdown(returns: torch.Tensor) -> torch.Tensor:
    cumulative = (1 + returns).cumprod(dim=1)
    running_max = cumulative.cummax(dim=1)[0]
    drawdown = (cumulative - running_max) / (running_max + 1e-8)
    return drawdown.min(dim=1)[0]


def calculate_information_ratio(pred_returns: torch.Tensor,
                                true_returns: torch.Tensor) -> torch.Tensor:
    errors = pred_returns - true_returns
    mean_error = errors.mean(dim=1)
    std_error = errors.std(dim=1) + 1e-8
    return mean_error / std_error


def stock_metrics(pred: torch.Tensor, true: torch.Tensor) -> dict:
    # 计算收益率（先 squeeze 再取 prepend，保证维度一致）
    p = pred.squeeze(-1)   # (B, T', N)
    t = true.squeeze(-1)
    pred_returns = torch.diff(p, dim=1, prepend=p[:, 0:1])
    true_returns = torch.diff(t, dim=1, prepend=t[:, 0:1])

    metrics = metric_dict(pred, true)

    # 添加金融指标
    metrics["Sharpe_Ratio"] = calculate_sharpe_ratio(true_returns).mean().item()
    metrics["Max_Drawdown"] = calculate_max_drawdown(true_returns).mean().item()
    metrics["Info_Ratio"] = calculate_information_ratio(pred_returns, true_returns).mean().item()

    # 方向准确率
    pred_direction = torch.sign(pred_returns)
    true_direction = torch.sign(true_returns)
    direction_acc = (pred_direction == true_direction).float().mean().item()
    metrics["Direction_Accuracy"] = direction_acc * 100.0

    return metrics

def dwa(loss_old: np.ndarray, loss_older: np.ndarray, T: float = 2.0) -> np.ndarray:
    loss_old = torch.tensor(loss_old, dtype=torch.float32)
    loss_older = torch.tensor(loss_older, dtype=torch.float32)
    n = len(loss_old)
    r = loss_old / (loss_older + 1e-8)
    return (n * F.softmax(r / T, dim=0)).numpy()

def ensure_dir(path: str) -> str:
    """Ensure directory exists."""
    os.makedirs(path, exist_ok=True)
    return path

def count_parameters(model) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)