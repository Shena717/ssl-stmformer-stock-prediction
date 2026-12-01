"""Top-level entry point for stock prediction using SSL-STMFormer.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from datetime import datetime
from pathlib import Path

# 规避部分 Windows 环境下 MKL/OpenMP 重复加载导致的崩溃；用 setdefault 不覆盖已有设置
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import yaml

_PKG_PARENT = os.path.dirname(os.path.abspath(__file__))
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from ssl_stmformer.data import (
    SlidingDataset,
    load_raw_series,
    load_stock_yfinance_direct,
    make_loaders,
    split_traffic,
    synthetic_flow,
    TrafficSplits,
)
from ssl_stmformer.model import SSLSTMFormer, SSLSTMFormerConfig
from ssl_stmformer.trainer import Trainer, TrainConfig
from ssl_stmformer.utils import (
    StandardScaler,
    count_parameters,
    dtw_matrix_cached,
    dtw_topk_mask,
    hop_distance_cached,
    laplacian_eigenvectors,
    set_seed,
    stock_dtw_matrix,
)

def _load_config(path: str):
    p = Path(path).resolve()
    # 指定使用 utf-8 编码读取文件
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg, p.parent


def _resolve(cfg_path_dir: Path, p: str) -> str:
    rel = Path(p)
    if rel.is_absolute():
        return str(rel)
    return str((cfg_path_dir / rel).resolve())

# 实验基础设施：配置覆盖 / 实验命名 / 结果落盘（阶段三系统扫参用）

def _coerce_value(raw: str):
    s = raw.strip()
    low = s.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "null"):
        return None
    # 纯整数
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    # 浮点 / 科学计数法
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", s) and any(c in s for c in ".eE"):
        return float(s)
    return s


def _apply_override(cfg, dotted_key: str, value):
    """按点分路径覆盖嵌套配置，如 model.embed_dim=32。返回被覆盖的 (路径, 旧值, 新值)。"""
    parts = dotted_key.split(".")
    node = cfg
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], dict):
            raise KeyError(f"override path '{dotted_key}' has no dict node '{p}'")
        node = node[p]
    leaf = parts[-1]
    if leaf not in node:
        raise KeyError(f"override key '{dotted_key}' not found in config (leaf '{leaf}' missing)")
    old = node[leaf]
    new = _coerce_value(value) if isinstance(value, str) else value
    # 保持原字段类型语义：原值是 float 时，整数命令行值也转成 float
    if isinstance(old, float) and isinstance(new, int) and not isinstance(new, bool):
        new = float(new)
    node[leaf] = new
    return (dotted_key, old, new)


def _make_exp_name(overrides: dict, explicit: str | None = None) -> str | None:
    """生成实验名：显式指定优先；否则由覆盖项拼签名；无任何覆盖时返回 None（保持默认行为）。"""
    if explicit:
        return explicit
    if not overrides:
        return None
    parts = []
    for k in sorted(overrides):
        leaf = k.split(".")[-1]
        v = overrides[k]
        parts.append(f"{leaf}-{v}")
    return "_".join(parts)


def _flatten_config(cfg, prefix="") -> dict:
    """把嵌套配置拍平成 {'model.embed_dim': 16, ...} 的标量字典。"""
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_config(v, key))
        elif isinstance(v, (int, float, bool, str)) and not isinstance(v, list):
            out[key] = v
    return out


RESULT_CSV = "results/experiments.csv"
RESULT_FIELDS = [
    "timestamp", "exp_name", "config", "source", "n_nodes",
    "best_val", "best_epoch", "status",
]


def _append_result_csv(result: dict, cfg, exp_name: str | None, source: str, n_nodes: int):
    """把单次实验结果追加到 results/experiments.csv；字段动态扩展，兼容历史文件。"""
    csv_path = Path(_PKG_PARENT) / RESULT_CSV
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "exp_name": exp_name or "default",
        "config": str(cfg.get("_config_rel", "")),
        "source": source,
        "n_nodes": n_nodes,
        "status": "ok",
    }
    # 训练汇总（best_val / best_epoch）
    for k in ("best_val", "best_epoch"):
        if k in result:
            row[k] = result[k]
    # 测试指标
    test = result.get("test", {})
    for k, v in test.items():
        row[f"test.{k}"] = v
    # 配置快照（标量）
    for k, v in _flatten_config(cfg).items():
        if not k.startswith("_"):
            row[k] = v

    # 读取已有行，合并字段后整体重写（保证表头包含所有列）
    old_rows = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            old_rows = list(csv.DictReader(f))
    fields = list(RESULT_FIELDS)
    for r in old_rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    for k in row:
        if k not in fields:
            fields.append(k)
    all_rows = old_rows + [row]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in all_rows:
            writer.writerow(r)
    print(f"[result] appended to {csv_path}  exp={row['exp_name']}")
    return csv_path


def _resolve_ckpt_dir(cfg, cfg_dir: Path, exp_name: str | None) -> str:
    """checkpoint 目录：默认保持配置原路径；指定实验名时放入独立子目录，避免互相覆盖。"""
    base = _resolve(cfg_dir, cfg["train"].get("ckpt_dir", "checkpoints"))
    if exp_name:
        return os.path.join(base, exp_name)
    return base


def _build_dataset(cfg, cfg_dir: Path):
    """构建数据集，支持股票数据源"""
    data_cfg = cfg["dataset"]
    src = data_cfg["source"]

    if src == "yfinance":
        symbols = data_cfg.get("symbols", ["AAPL", "GOOGL", "MSFT"])
        start_date = data_cfg.get("start_date", "2020-01-01")
        end_date = data_cfg.get("end_date", "2024-01-01")
        feature_cols = data_cfg.get("feature_cols", ["Close", "Volume"])
        add_indicators = data_cfg.get("add_technical_indicators", False)

        flow, ts, adj, dt = load_stock_yfinance_direct(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            feature_cols=feature_cols,
            add_indicators=add_indicators,
        )

        splits = split_traffic(
            flow, ts, dt,
            in_window=data_cfg["input_window"],
            out_window=data_cfg["output_window"],
            train_ratio=data_cfg.get("train_ratio", 0.7),
            val_ratio=data_cfg.get("val_ratio", 0.15),
        )
        splits.adj = adj
        splits.raw_flow = flow
        splits.time_interval = dt
        splits.num_nodes = adj.shape[0]
        return splits

    if src == "npz":
        root = _resolve(cfg_dir, data_cfg["root"])

        print(f"  数据目录: {root}")

        # 直接加载数据文件
        data = {}
        for split in ("train", "val", "test"):
            npz_path = os.path.join(root, f"{split}.npz")
            if os.path.exists(npz_path):
                npz = np.load(npz_path)
                data[split] = {"x": npz["x"], "y": npz["y"]}
                print(f"  Loaded {split}: x={npz['x'].shape}, y={npz['y'].shape}")
            else:
                raise FileNotFoundError(f"File not found: {npz_path}")

        # 加载邻接矩阵
        adj_path = os.path.join(root, "adj_mx.npz")
        if os.path.exists(adj_path):
            adj = np.load(adj_path)["adj_mx"].astype(np.float32)
            print(f"  Loaded adj_mx: {adj.shape}")
        else:
            raise FileNotFoundError(f"File not found: {adj_path}")

        # 检查数据是否为空
        if data["train"]["x"].shape[0] == 0:
            raise ValueError("训练数据为空！请检查数据文件。")

        # 标准化：仅用训练集拟合，逐特征缩放，避免 Volume 量级主导
        from ssl_stmformer.utils import StandardScaler
        scaler = StandardScaler()
        scaler.fit(data["train"]["x"])
        print(f"  Scaler fitted on train only (per feature): "
              f"mean={np.round(scaler.mean, 3).tolist()}, std={np.round(scaler.std, 3).tolist()}")

        # 目标 y 只有 1 个通道（Close），必须用第 0 个特征的统计量标准化/还原
        target_idx = int(data_cfg.get("target_feature_idx", 0))

        def transform_x(d):
            return scaler.transform(d) if len(d) > 0 else d

        def transform_y(d):
            return scaler.transform(d, feature_idx=target_idx) if len(d) > 0 else d

        # 创建数据集
        train_ds = SlidingDataset(transform_x(data["train"]["x"]), transform_y(data["train"]["y"]))
        val_ds = SlidingDataset(transform_x(data["val"]["x"]), transform_y(data["val"]["y"]))
        test_ds = SlidingDataset(transform_x(data["test"]["x"]), transform_y(data["test"]["y"]))

        print(f"  数据集大小: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

        # 原始对齐序列：长程 DTW/相关性掩码所必需
        raw_flow = load_raw_series(_resolve(cfg_dir, data_cfg.get("raw_path", "")))
        if raw_flow is None:
            print("  [warn] raw series not found; long-range mask will fall back to identity.")
        else:
            print(f"  Loaded raw series: {raw_flow.shape}")

        splits = TrafficSplits(
            train=train_ds,
            val=val_ds,
            test=test_ds,
            adj=adj,
            scaler=scaler,
            num_nodes=adj.shape[0],
            feature_dim=data["train"]["x"].shape[-1],
            raw_flow=raw_flow,
            time_interval=int(data_cfg.get("time_interval", 86400)),
            target_feature_idx=target_idx,
        )
        return splits
    #合成数据
    if src == "synthetic":
        flow, ts, adj, dt = synthetic_flow(
            num_nodes=data_cfg.get("num_nodes", 16),
            num_steps=data_cfg.get("num_steps", 1024),
            num_features=data_cfg.get("feature_dim", 1),
        )
        splits = split_traffic(
            flow, ts, dt,
            in_window=data_cfg["input_window"],
            out_window=data_cfg["output_window"],
            train_ratio=data_cfg.get("train_ratio", 0.7),
            val_ratio=data_cfg.get("val_ratio", 0.15),
        )
        splits.adj = adj
        splits.raw_flow = flow
        splits.time_interval = dt
        splits.num_nodes = adj.shape[0]
        return splits

    raise ValueError(f"Unknown dataset source: {src}")


def _build_model(cfg, splits):
    m_cfg = cfg["model"]
    config = SSLSTMFormerConfig(
        num_nodes=splits.num_nodes,
        feature_dim=splits.feature_dim,
        output_dim=m_cfg.get("output_dim", splits.feature_dim),
        embed_dim=m_cfg.get("embed_dim", 64),
        skip_dim=m_cfg.get("skip_dim", 256),
        lape_dim=m_cfg.get("lape_dim", 8),
        input_window=cfg["dataset"]["input_window"],
        output_window=cfg["dataset"]["output_window"],
        enc_depth=m_cfg.get("enc_depth", 3),
        head_dim=m_cfg.get("head_dim", 8),
        spatial_heads_per_kind=m_cfg.get("spatial_heads_per_kind", 2),
        temporal_heads_per_kind=m_cfg.get("temporal_heads_per_kind", 2),
        mlp_ratio=m_cfg.get("mlp_ratio", 4.0),
        drop=m_cfg.get("drop", 0.15),
        attn_drop=m_cfg.get("attn_drop", 0.05),
        mask_ratio=m_cfg.get("mask_ratio", 0.1),
        short_lambda=m_cfg.get("short_lambda", 3),
        long_topk=m_cfg.get("long_topk", 5),
        add_time_in_day=m_cfg.get("add_time_in_day", False),
        add_day_in_week=m_cfg.get("add_day_in_week", True),
        n_prototypes=m_cfg.get("n_prototypes", 6),
        shm_temp=m_cfg.get("shm_temp", 0.5),
        aug_percent=m_cfg.get("aug_percent", 0.1),
        use_ssl=m_cfg.get("use_ssl", True),
        use_consistency=m_cfg.get("use_consistency", False),
        use_thm=m_cfg.get("use_thm", True),
        use_multiscale=m_cfg.get("use_multiscale", False),
        ms_scales=m_cfg.get("ms_scales", [1, 2, 4]),
        ms_aggregate=m_cfg.get("ms_aggregate", "gate"),
        ms_downsample=m_cfg.get("ms_downsample", "stride"),
        ms_coarse_depth=m_cfg.get("ms_coarse_depth", 1),
        # 阶段五：空间/时间注意力策略透传（默认 = 原始完整策略，现有实验逐位不变）
        use_spatial_strategies=m_cfg.get("use_spatial_strategies",
                                          ("rand", "tube", "block", "short", "long")),
        use_temporal_strategies=m_cfg.get("use_temporal_strategies",
                                           ("rand", "tube", "block", "temp", "plain")),
    )
    return SSLSTMFormer(config), config


def main():
    parser = argparse.ArgumentParser()
    # 直接运行 python main.py 时默认用纯监督 baseline 配置，无需手动传参
    parser.add_argument("--config", default="configs/stock.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--ckpt", type=str, default=None, help="path to checkpoint for --mode test")
    # 阶段三扫参：通用配置覆盖 + 实验命名 + 结果落盘开关
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="覆盖任意配置，点分路径，如 --set model.embed_dim=32 --set train.lr=0.0005（可重复）")
    parser.add_argument("--exp-name", type=str, default=None,
                        help="实验名，用于隔离 checkpoint 目录和结果记录；不填则由覆盖项自动生成")
    parser.add_argument("--no-record", action="store_true",
                        help="不把结果写入 results/experiments.csv（默认会记录）")
    args = parser.parse_args()

    cfg, cfg_dir = _load_config(args.config)
    cfg["_config_rel"] = args.config
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.device is not None:
        cfg["train"]["device"] = args.device

    # 通用覆盖：--set model.embed_dim=32 等，可覆盖任意嵌套标量配置
    applied_overrides = {}
    for item in args.overrides:
        if "=" not in item:
            parser.error(f"--set 需要 KEY=VALUE 形式，收到: {item!r}")
        key, value = item.split("=", 1)
        try:
            _, old, new = _apply_override(cfg, key.strip(), value)
        except KeyError as e:
            parser.error(str(e))
        applied_overrides[key.strip()] = new
        print(f"[override] {key.strip()}: {old} -> {new}")

    exp_name = _make_exp_name(applied_overrides, explicit=args.exp_name)
    if exp_name:
        print(f"[exp] name={exp_name}")

    set_seed(args.seed)

    splits = _build_dataset(cfg, cfg_dir)
    print(
        f"[data] source={cfg['dataset']['source']}  N={splits.num_nodes}  F={splits.feature_dim}  "
        f"train/val/test={len(splits.train)}/{len(splits.val)}/{len(splits.test)}"
    )

    model, m_cfg = _build_model(cfg, splits)

    #预计算静态掩码
    adj = splits.adj
    cache_root = _resolve(cfg_dir, cfg.get("cache_dir", "cache"))
    os.makedirs(cache_root, exist_ok=True)
    name = cfg["dataset"].get("name", cfg["dataset"]["source"])
    print(f"[setup] computing Laplacian PE / hop / DTW (cache={cache_root}/{name}) ...")

    lap = laplacian_eigenvectors(adj, m_cfg.lape_dim)
    hop = hop_distance_cached(adj, cache_path=os.path.join(cache_root, f"{name}_hop.npy"))

    dtw_mask = None
    if "long" in m_cfg.use_spatial_strategies:
        if splits.raw_flow is None:
            print("[setup] no raw flow available; skipping DTW long-range mask")
        else:
            dtw_path = os.path.join(cache_root, f"{name}_dtw.npy")
            if cfg["dataset"]["source"] == "npz" or cfg["dataset"]["source"] == "yfinance":
                # 股票：基于收益率相关性（无需 fastdtw），排除自连接
                dtw_dist = stock_dtw_matrix(splits.raw_flow, cache_path=dtw_path)
            else:
                # 交通：原版 fastdtw 日profile 路径
                points_per_hour = max(1, 3600 // max(1, splits.time_interval))
                dtw_dist = dtw_matrix_cached(splits.raw_flow, points_per_hour=points_per_hour, cache_path=dtw_path)
            dtw_mask = dtw_topk_mask(dtw_dist, k=m_cfg.long_topk, exclude_self=True)
            print(f"[setup] long-range mask built: {int(dtw_mask.sum())} directed edges, "
                  f"avg degree={dtw_mask.sum(axis=1).mean():.2f}")

    model.set_static_masks(hop, dtw_mask=dtw_mask)
    print(f"[model] params={count_parameters(model)/1e6:.2f}M")

    loaders = make_loaders(splits, batch_size=cfg["train"]["batch_size"],
                           num_workers=cfg["train"].get("num_workers", 0))

    train_cfg = TrainConfig(
        epochs=cfg["train"]["epochs"],
        batch_size=cfg["train"]["batch_size"],
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"].get("weight_decay", 0.0)),
        grad_clip=float(cfg["train"].get("grad_clip", 5.0)),
        early_stop_patience=int(cfg["train"].get("early_stop_patience", 15)),
        use_dwa=cfg["train"].get("use_dwa", True),
        dwa_temp=float(cfg["train"].get("dwa_temp", 4.0)),
        ssl_loss_weight=float(cfg["train"].get("ssl_loss_weight", 1.0)),
        log_every=int(cfg["train"].get("log_every", 10)),
        ckpt_dir=_resolve_ckpt_dir(cfg, cfg_dir, exp_name),
        device=cfg["train"].get("device", "cuda"),
        mask_value=float(cfg["train"].get("mask_value", 0.0)),
        monitor=cfg["train"].get("monitor", "pred"),
        target_feature_idx=getattr(splits, "target_feature_idx", 0),
    )

    device = torch.device(train_cfg.device if torch.cuda.is_available() or train_cfg.device == "cpu" else "cpu")
    model.to(device)
    lap_t = torch.from_numpy(lap).float().to(device)
    graph_t = torch.from_numpy(adj).float().to(device)

    trainer = Trainer(model, loaders, splits.scaler, graph_t, lap_t, train_cfg)

    if args.mode == "train":
        result = trainer.fit()
        if not args.no_record:
            _append_result_csv(
                result=result, cfg=cfg, exp_name=exp_name,
                source=cfg["dataset"]["source"], n_nodes=splits.num_nodes,
            )
    else:
        ckpt_path = args.ckpt or trainer.best_path
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint {ckpt_path} not found!")
            return
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        metrics, _, _ = trainer.test()
        print("Test metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()