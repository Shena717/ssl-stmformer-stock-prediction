"""
股票数据准备脚本
从 yfinance 或 akshare 获取数据，保存为 NPZ 格式
"""
import os
import numpy as np
import pandas as pd

# 尝试导入数据源
try:
    import yfinance as yf

    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False
    print("yfinance not installed. Install with: pip install yfinance")

try:
    import akshare as ak

    HAS_AKSHARE = True
except ImportError:
    HAS_AKSHARE = False
    print("akshare not installed. Install with: pip install akshare")


def fetch_yfinance_data(symbols, start_date, end_date):
    """从yfinance获取股票数据"""
    if not HAS_YFINANCE:
        raise ImportError("yfinance is required. Install with: pip install yfinance")

    data = {}
    print(f"Fetching data from yfinance for {len(symbols)} symbols...")

    for i, sym in enumerate(symbols):
        try:
            print(f"  {i + 1}/{len(symbols)}: {sym}")
            stock = yf.Ticker(sym)
            df = stock.history(start=start_date, end=end_date)
            if df.empty:
                print(f"    Warning: No data for {sym}")
                continue
            data[sym] = df
        except Exception as e:
            print(f"    Error fetching {sym}: {e}")

    return data


def _norm_ak_sym(sym):
    """把 6 位 A 股代码转成腾讯/新浪接口需要的带市场前缀形式：sz000001 / sh600036。"""
    code = sym.replace('.SZ', '').replace('.SH', '').strip()
    if code.startswith(('6', '9')):
        return f'sh{code}'
    return f'sz{code}'


def fetch_akshare_data(symbols, start_date, end_date, source='tx', pause=0.5, retries=2):
    """从 akshare 获取 A 股数据。

    source:
      - 'tx'（默认，推荐）：腾讯源 stock_zh_a_hist_tx，限流宽松、返回英文列；
      - 'em'：东方财富源 stock_zh_a_hist_em，列名为中文，24 只连续请求容易触发限流；
      - 'sina'：新浪源 stock_zh_a_hist_sina。
    pause: 每次请求后的间隔秒数，避免触发限流。
    retries: 单只失败后的重试次数。
    """
    if not HAS_AKSHARE:
        raise ImportError("akshare is required. Install with: pip install akshare")
    import time

    start_clean = start_date.replace('-', '')
    end_clean = end_date.replace('-', '')

    def fetch_one(sym):
        if source == 'tx':
            fmt = _norm_ak_sym(sym)
            fn = getattr(ak, 'stock_zh_a_hist_tx')
            return fn(symbol=fmt, start_date=start_clean, end_date=end_clean, adjust='qfq')
        if source == 'sina':
            fmt = _norm_ak_sym(sym)
            fn = getattr(ak, 'stock_zh_a_hist_sina')
            return fn(symbol=fmt)
        # em（东方财富）
        code = sym.replace('.SZ', '').replace('.SH', '')
        fn = getattr(ak, 'stock_zh_a_hist_em', None) or getattr(ak, 'stock_zh_a_hist')
        return fn(symbol=code, period='daily', start_date=start_clean,
                  end_date=end_clean, adjust='qfq')

    data = {}
    print(f"Fetching data from akshare [{source}] for {len(symbols)} symbols...")
    for i, sym in enumerate(symbols):
        ok = False
        for attempt in range(retries + 1):
            try:
                df = fetch_one(sym)
                if df is None or df.empty:
                    print(f"  {i + 1}/{len(symbols)} {sym}: no data")
                    break
                # 统一重命名列（腾讯/新浪是英文列，东财是中文列）
                df = df.rename(columns={
                    '日期': 'Date', '开盘': 'Open', '收盘': 'Close', '最高': 'High',
                    '最低': 'Low', '成交量': 'Volume', '成交额': 'Amount',
                    'date': 'Date', 'open': 'Open', 'close': 'Close', 'high': 'High',
                    'low': 'Low', 'volume': 'Volume', 'amount': 'Amount',
                })
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.set_index('Date').sort_index()
                # 新浪源可能不限制日期范围，这里统一裁剪
                df = df[(df.index >= pd.to_datetime(start_date)) &
                        (df.index <= pd.to_datetime(end_date))]
                if df.empty:
                    print(f"  {i + 1}/{len(symbols)} {sym}: empty after date filter")
                    break
                data[sym] = df
                print(f"  {i + 1}/{len(symbols)} {sym}: {len(df)} rows")
                ok = True
                break
            except Exception as e:
                msg = str(e)[:120]
                if attempt < retries:
                    print(f"  {i + 1}/{len(symbols)} {sym}: retry {attempt + 1}/{retries} ({msg})")
                    time.sleep(3 * (attempt + 1))
                else:
                    print(f"  {i + 1}/{len(symbols)} {sym}: FAILED ({msg})")
        time.sleep(pause)
    return data


def calculate_technical_indicators(df, indicators=None):
    """
    计算技术指标
    df: DataFrame with OHLCV data
    """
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


def align_stock_data(stock_data, feature_cols=None):
    """
    对齐所有股票数据，确保时间轴一致
    """
    if feature_cols is None:
        feature_cols = ['Close', 'Volume']

    # 获取所有日期的并集，然后取交集（确保所有股票都有数据）
    dates = None
    for sym, df in stock_data.items():
        if dates is None:
            dates = set(df.index)
        else:
            dates = dates.intersection(set(df.index))

    dates = sorted(dates)
    print(f"Aligned data: {len(dates)} trading days")

    # 构建对齐的数据
    symbols = list(stock_data.keys())
    n_stocks = len(symbols)
    n_days = len(dates)
    n_features = len(feature_cols)

    # 创建数据数组 (天数, 股票数, 特征数)
    aligned_data = np.zeros((n_days, n_stocks, n_features), dtype=np.float32)

    for i, sym in enumerate(symbols):
        df = stock_data[sym]
        # 确保列存在
        available_cols = [col for col in feature_cols if col in df.columns]
        if len(available_cols) < n_features:
            print(f"Warning: {sym} missing some columns, using available ones")
        for j, col in enumerate(feature_cols):
            if col in df.columns:
                aligned_data[:, i, j] = df.loc[dates, col].values
            else:
                # 如果列不存在，用Close填充
                aligned_data[:, i, j] = df.loc[dates, 'Close'].values

    return aligned_data, symbols, dates


def build_adj_matrix(price_data, method='returns_corr', threshold=0.5):
    """
    构建股票间的邻接矩阵。

    method:
      - 'returns_corr'（推荐）: 基于日收益率的相关性。价格水平相关会把共同趋势
        误当作联动；收益率相关更能反映真实协同波动，也避免非平稳价格带来的伪相关。
      - 'correlation': 兼容旧版，基于收盘价水平的相关性。
      - 'industry': 占位，取收益率 Top-K 边，后续可接入真实行业分类。
    """
    n_stocks = price_data.shape[1]
    adj = np.zeros((n_stocks, n_stocks), dtype=np.float32)

    close = price_data[:, :, 0]  # 第 0 个特征为 Close
    with np.errstate(invalid='ignore', divide='ignore'):
        returns = np.diff(close, axis=0) / np.maximum(np.abs(close[:-1]), 1e-8)
    returns = np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)

    if method in ('returns_corr', 'correlation'):
        source = returns if method == 'returns_corr' else close
        corr = np.corrcoef(source.T)
        corr = np.nan_to_num(corr, nan=0.0)
        adj = (np.abs(corr) > threshold).astype(np.float32)
        np.fill_diagonal(adj, 0)

    elif method == 'industry':
        corr = np.corrcoef(returns.T)
        corr = np.nan_to_num(corr, nan=0.0)
        k = min(5, n_stocks - 1)
        for i in range(n_stocks):
            off_diag = corr[i].copy()
            off_diag[i] = -np.inf
            top_k_idx = np.argsort(np.abs(off_diag))[-k:]
            adj[i, top_k_idx] = 1.0

    return adj


def create_sliding_windows(data, window_size, horizon, feature_idx_for_y=None):
    """
    创建滑动窗口样本
    data: (天数, 股票数, 特征数)
    """
    n_days, n_stocks, n_features = data.shape

    if feature_idx_for_y is None:
        feature_idx_for_y = [0]  # 默认用第一个特征（Close）

    x_list = []
    y_list = []

    for i in range(n_days - window_size - horizon + 1):
        # X: 过去 window_size 天的所有特征
        x_list.append(data[i:i + window_size])

        # Y: 未来 horizon 天的收盘价（或其他指定特征）
        y_seq = data[i + window_size:i + window_size + horizon, :, feature_idx_for_y]
        # 如果y是多个特征，形状为 (horizon, n_stocks, len(feature_idx_for_y))
        y_list.append(y_seq)

    x = np.stack(x_list, axis=0)  # (样本数, window_size, n_stocks, n_features)
    y = np.stack(y_list, axis=0)  # (样本数, horizon, n_stocks, len(feature_idx_for_y))

    return x, y


def split_data(x, y, train_ratio=0.7, val_ratio=0.15):
    """划分训练/验证/测试集"""
    n_samples = x.shape[0]
    train_end = int(n_samples * train_ratio)
    val_end = int(n_samples * (train_ratio + val_ratio))

    return {
        'train': {'x': x[:train_end], 'y': y[:train_end]},
        'val': {'x': x[train_end:val_end], 'y': y[train_end:val_end]},
        'test': {'x': x[val_end:], 'y': y[val_end:]}
    }


def save_to_npz(output_dir, splits, adj, feature_cols, raw=None, symbols=None, sector_labels=None):
    """保存为NPZ格式"""
    os.makedirs(output_dir, exist_ok=True)

    # 保存每个分片
    for split_name, split_data in splits.items():
        npz_path = os.path.join(output_dir, f"{split_name}.npz")
        np.savez(
            npz_path,
            x=split_data['x'],
            y=split_data['y']
        )
        print(f"Saved {split_name}: {split_data['x'].shape}")

    # 保存邻接矩阵
    adj_path = os.path.join(output_dir, "adj_mx.npz")
    np.savez(adj_path, adj_mx=adj)

    # 保存原始对齐序列 (T, N, F)，供长程 DTW/相关性掩码使用
    if raw is not None:
        np.save(os.path.join(output_dir, "raw.npy"), raw.astype(np.float32))
        print(f"Saved raw series: {raw.shape}")

    # 保存元数据
    meta = {
        'feature_cols': feature_cols,
        'n_stocks': adj.shape[0],
        'n_features': len(feature_cols),
        'symbols': symbols or [],
        'sector_labels': sector_labels or [],
        'adj_method': 'returns_corr',
    }
    import json
    with open(os.path.join(output_dir, "metadata.json"), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def prepare_stock_data(
        source='yfinance',
        symbols=None,
        start_date='2020-01-01',
        end_date='2024-01-01',
        window_size=20,
        horizon=5,
        train_ratio=0.7,
        val_ratio=0.15,
        feature_cols=None,
        add_indicators=True,
        indicator_list=None,
        output_dir='./stock_data',
        adj_method='returns_corr',
        adj_threshold=0.5,
        sector_labels=None,
        ak_source='tx'
):
    """
    完整的数据准备流程
    """
    if symbols is None:
        symbols = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA']

    if feature_cols is None:
        feature_cols = ['Close', 'Volume']

    if indicator_list is None:
        indicator_list = ['rsi', 'macd', 'bbands', 'atr']

    print("=" * 60)
    print("Preparing Stock Data")
    print("=" * 60)
    print(f"Source: {source}")
    print(f"Symbols: {symbols}")
    print(f"Period: {start_date} to {end_date}")
    print("=" * 60)

    # 第1步：获取数据
    print("\n[Step 1] Fetching data...")
    if source == 'yfinance':
        raw_data = fetch_yfinance_data(symbols, start_date, end_date)
    elif source == 'akshare':
        raw_data = fetch_akshare_data(symbols, start_date, end_date, source=ak_source)
    else:
        raise ValueError(f"Unknown source: {source}")

    if not raw_data:
        raise ValueError("No data fetched!")

    # 第2步：添加技术指标
    print("\n[Step 2] Adding technical indicators...")
    if add_indicators:
        for sym, df in raw_data.items():
            raw_data[sym] = calculate_technical_indicators(df, indicator_list)

    # 第3步：对齐数据
    print("\n[Step 3] Aligning data...")
    feature_cols_all = feature_cols.copy()
    if add_indicators:
        indicator_cols = ['RSI', 'MACD', 'BB_Position', 'ATR', 'Returns']
        feature_cols_all.extend([col for col in indicator_cols if any(col in df.columns for df in raw_data.values())])

    aligned_data, symbols_aligned, dates = align_stock_data(raw_data, feature_cols_all)
    print(f"  Aligned shape (raw): {aligned_data.shape}")

    # 丢弃技术指标预热期的 NaN 行（RSI/MACD/BB/ATR 在序列开头会产生 NaN）。
    # 从第一个「所有股票、所有特征均无 NaN」的交易日起截取，保证 raw 与滑窗数据干净，
    # 不再依赖外部 clean_data.py。
    nan_rows = np.isnan(aligned_data).any(axis=(1, 2))
    if nan_rows.any():
        # 找第一个「所有股票、所有特征均无 NaN」的交易日索引
        first_clean = int(np.where(~nan_rows)[0][0])
        print(f"  Dropping {first_clean} warm-up rows containing NaN (RSI/MACD/BB/ATR).")
        aligned_data = aligned_data[first_clean:]
        dates = dates[first_clean:]
    print(f"  Aligned shape (clean): {aligned_data.shape}")

    # 第4步：构建邻接矩阵
    print("\n[Step 4] Building adjacency matrix...")
    adj = build_adj_matrix(aligned_data, method=adj_method, threshold=adj_threshold)
    print(f"  Adjacency matrix: {adj.shape}, edges: {adj.sum() / 2:.0f}")

    # 第5步：创建滑动窗口
    print("\n[Step 5] Creating sliding windows...")
    x, y = create_sliding_windows(
        aligned_data,
        window_size=window_size,
        horizon=horizon,
        feature_idx_for_y=[0]  # 只预测收盘价
    )
    print(f"  X shape: {x.shape}")
    print(f"  Y shape: {y.shape}")

    # 第6步：划分数据集
    print("\n[Step 6] Splitting data...")
    splits = split_data(x, y, train_ratio, val_ratio)
    for name in splits:
        print(f"  {name}: {splits[name]['x'].shape[0]} samples")

    # 第7步：保存数据
    print("\n[Step 7] Saving data...")
    save_to_npz(output_dir, splits, adj, feature_cols_all,
                raw=aligned_data, symbols=symbols_aligned, sector_labels=sector_labels)

    print("\n" + "=" * 60)
    print("Data preparation complete!")
    print(f"Data saved to: {output_dir}")
    print("=" * 60)

    return splits, adj, feature_cols_all, symbols_aligned


if __name__ == "__main__":
    # 阶段三：扩到 24 只（6 大板块各 4 只），输出到独立目录 stock_data24，
    # 保留原 5 只数据与 checkpoint 供对比。运行需：pip install akshare
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from stock_pool import SYMBOLS, SECTORS_OF

    # 输出目录相对本脚本所在目录，避免受运行时 cwd 影响
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stock_data24')

    prepare_stock_data(
        source='akshare',
        symbols=SYMBOLS,                       # 24 只 A 股行业龙头
        start_date='2020-01-01',
        end_date='2024-01-01',
        window_size=20,
        horizon=5,
        train_ratio=0.7,
        val_ratio=0.15,
        feature_cols=['Close', 'Volume'],
        add_indicators=True,
        output_dir=out_dir,
        adj_method='returns_corr',   # 收益率相关构图
        adj_threshold=0.5,
        sector_labels=SECTORS_OF,    # 板块分组信息写入 metadata
    )