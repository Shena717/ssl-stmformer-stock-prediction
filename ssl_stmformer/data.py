"""
Data loading utilities for stock prediction.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

class SlidingDataset(Dataset):
    """Wrap pre-built x/y numpy arrays plus optional time features."""

    def __init__(
            self,
            x: np.ndarray,
            y: np.ndarray,
            time_in_day: Optional[np.ndarray] = None,
            day_in_week: Optional[np.ndarray] = None,
    ):
        self.x = x.astype(np.float32)
        self.y = y.astype(np.float32)
        self.tod = time_in_day if time_in_day is not None else None
        self.dow = day_in_week if day_in_week is not None else None

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            "X": torch.from_numpy(self.x[idx]),
            "y": torch.from_numpy(self.y[idx]),
        }
        if self.tod is not None:
            item["time_in_day"] = torch.from_numpy(self.tod[idx]).long()
        if self.dow is not None:
            item["day_in_week"] = torch.from_numpy(self.dow[idx]).long()
        return item

# 技术指标计算
def calculate_technical_indicators(df: pd.DataFrame, indicators: List[str] = None) -> pd.DataFrame:
    if indicators is None:
        indicators = ['rsi', 'macd', 'bbands', 'atr']

    result = df.copy()

    # RSI
    if 'rsi' in indicators:
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        result['RSI'] = 100 - (100 / (1 + rs))

    # MACD
    if 'macd' in indicators:
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        result['MACD'] = exp1 - exp2
        result['MACD_Signal'] = result['MACD'].ewm(span=9, adjust=False).mean()

    # Bollinger Bands
    if 'bbands' in indicators:
        rolling_mean = df['Close'].rolling(window=20).mean()
        rolling_std = df['Close'].rolling(window=20).std()
        result['BB_Upper'] = rolling_mean + (rolling_std * 2)
        result['BB_Lower'] = rolling_mean - (rolling_std * 2)
        result['BB_Position'] = (df['Close'] - rolling_mean) / rolling_std

    # ATR
    if 'atr' in indicators:
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        result['ATR'] = true_range.rolling(14).mean()

    # 收益率
    result['Returns'] = df['Close'].pct_change()
    result['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))

    # 成交量变化
    result['Volume_Change'] = df['Volume'].pct_change()

    return result

# 股票数据加载器
def load_raw_series(path: str) -> Optional[np.ndarray]:
    if not path:
        return None
    if os.path.exists(path):
        arr = np.load(path)
        return arr.astype(np.float32)
    return None

def load_stock_yfinance_direct(
        symbols: List[str],
        start_date: str,
        end_date: str,
        feature_cols: List[str] = None,
        add_indicators: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """直接从yfinance加载股票数据"""
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("yfinance is required. Install with: pip install yfinance")

    if feature_cols is None:
        feature_cols = ['Close', 'Volume']

    print(f"Loading stock data from yfinance: {symbols}")

    data = {}
    for sym in symbols:
        try:
            stock = yf.Ticker(sym)
            df = stock.history(start=start_date, end=end_date)
            if not df.empty:
                data[sym] = df
        except Exception as e:
            print(f"Error fetching {sym}: {e}")

    if not data:
        raise ValueError("No data fetched")

    # 添加技术指标
    if add_indicators:
        for sym, df in data.items():
            data[sym] = calculate_technical_indicators(df)

    # 对齐数据 - 取所有股票日期的交集
    dates = None
    for sym, df in data.items():
        if dates is None:
            dates = set(df.index)
        else:
            dates = dates.intersection(set(df.index))

    dates = sorted(dates)
    n_days = len(dates)
    n_stocks = len(symbols)
    n_features = len(feature_cols)

    flow = np.zeros((n_days, n_stocks, n_features), dtype=np.float32)
    for i, sym in enumerate(symbols):
        df = data.get(sym)
        if df is not None:
            for j, col in enumerate(feature_cols):
                if col in df.columns:
                    flow[:, i, j] = df.loc[dates, col].values

    # 构建邻接矩阵（基于相关性）
    close_prices = flow[:, :, 0]
    corr = np.corrcoef(close_prices.T)
    adj = (np.abs(corr) > 0.5).astype(np.float32)
    np.fill_diagonal(adj, 0)

    timestamps = pd.to_datetime(dates)
    time_interval = 86400  # 日线

    return flow, timestamps, adj, time_interval

# 合成数据（synthetic 数据源测试用）
def synthetic_flow(
        num_nodes: int = 16,
        num_steps: int = 1024,
        num_features: int = 1,
        seed: int = 42
) -> Tuple[np.ndarray, pd.DatetimeIndex, np.ndarray, int]:
    """生成合成数据用于测试"""
    rng = np.random.default_rng(seed)
    t = np.arange(num_steps)
    base = np.sin(2 * np.pi * t / 96.0)[:, None]
    flow = (base + rng.normal(0, 0.2, size=(num_steps, num_nodes))).astype(np.float32)
    flow = flow[..., None] if num_features == 1 else np.repeat(flow[..., None], num_features, axis=-1)
    flow = flow + 5.0

    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for i in range(num_nodes):
        adj[i, (i + 1) % num_nodes] = 1.0
        adj[(i + 1) % num_nodes, i] = 1.0

    timestamps = pd.date_range("2024-01-01", periods=num_steps, freq="15min")
    return flow.astype(np.float32), timestamps, adj.astype(np.float32), 900

# 滑动窗口构建
def build_windows(
        flow: np.ndarray,
        in_window: int,
        out_window: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    构建滑动窗口样本
    flow: (天数, 节点数, 特征数)
    返回: (样本数, in_window, 节点数, 特征数), (样本数, out_window, 节点数, 特征数)
    """
    n_times, n_nodes, n_features = flow.shape
    n_samples = n_times - in_window - out_window + 1

    if n_samples <= 0:
        return np.array([]), np.array([])

    x_list = []
    y_list = []

    for i in range(n_samples):
        x_list.append(flow[i:i + in_window])
        y_list.append(flow[i + in_window:i + in_window + out_window])

    x = np.stack(x_list, axis=0)
    y = np.stack(y_list, axis=0)

    return x, y

# 数据切分与加载器
@dataclass
class TrafficSplits:
    train: SlidingDataset
    val: SlidingDataset
    test: SlidingDataset
    adj: np.ndarray
    scaler: object
    num_nodes: int
    feature_dim: int
    raw_flow: Optional[np.ndarray] = None
    time_interval: int = 86400
    target_feature_idx: int = 0   # 预测目标在特征维的索引（Close=0），用于正确反标准化


def split_traffic(
        flow: np.ndarray,
        timestamps: pd.DatetimeIndex,
        time_interval: int,
        in_window: int,
        out_window: int,
        train_ratio: float,
        val_ratio: float,
        scaler_cls=None,
) -> TrafficSplits:
    """
    切分数据并构建滑动窗口
    """
    from .utils import StandardScaler

    n_times = flow.shape[0]

    # 计算切分点
    n_tr = int(n_times * train_ratio)
    n_va = int(n_times * (train_ratio + val_ratio))

    # 按时间切分原始数据
    train_flow = flow[:n_tr]
    val_flow = flow[n_tr:n_va]
    test_flow = flow[n_va:]

    # 构建滑动窗口
    x_tr, y_tr = build_windows(train_flow, in_window, out_window)
    x_va, y_va = build_windows(val_flow, in_window, out_window)
    x_te, y_te = build_windows(test_flow, in_window, out_window)

    # 标准化
    scaler = StandardScaler()
    if len(x_tr) > 0:
        scaler.fit(x_tr)
    else:
        # 如果训练集为空，用所有数据拟合
        all_x, _ = build_windows(flow, in_window, out_window)
        if len(all_x) > 0:
            scaler.fit(all_x)
        else:
            raise ValueError("Not enough data to build windows")

    def transform_data(x, y):
        if len(x) > 0:
            return scaler.transform(x), scaler.transform(y)
        return x, y

    x_tr_n, y_tr_n = transform_data(x_tr, y_tr)
    x_va_n, y_va_n = transform_data(x_va, y_va)
    x_te_n, y_te_n = transform_data(x_te, y_te)

    return TrafficSplits(
        train=SlidingDataset(x_tr_n, y_tr_n),
        val=SlidingDataset(x_va_n, y_va_n),
        test=SlidingDataset(x_te_n, y_te_n),
        adj=None,
        scaler=scaler,
        num_nodes=flow.shape[1],
        feature_dim=flow.shape[-1],
        raw_flow=flow,
        time_interval=time_interval,
    )


def make_loaders(splits: TrafficSplits, batch_size: int, num_workers: int = 0):
    """创建数据加载器"""
    return {
        "train": DataLoader(splits.train, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, drop_last=True),
        "val": DataLoader(splits.val, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers),
        "test": DataLoader(splits.test, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers),
    }