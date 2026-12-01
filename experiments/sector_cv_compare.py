from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as M
import sector_cv as SC
from ssl_stmformer.utils import (
    laplacian_eigenvectors,
    hop_distance_cached,
    stock_dtw_matrix,
    dtw_topk_mask,
    count_parameters,
)

DEFAULT_BASE = "configs/stock24_best.yaml"
DEFAULT_IND = "configs/stock24_best_ind.yaml"


def build_shared_for(config_rel: str, arg):
    """加载单组配置并构建 run_fold 所需的全部共享对象。"""
    # 相对配置路径基于项目根解析（避免依赖进程 cwd）
    if not os.path.isabs(config_rel):
        config_rel = str(ROOT / config_rel)
    cfg, cfg_dir = M._load_config(config_rel)
    cfg["_config_rel"] = config_rel
    if arg.epochs is not None:
        cfg["train"]["epochs"] = arg.epochs
    splits = M._build_dataset(cfg, cfg_dir)

    data_cfg = cfg["dataset"]
    root = M._resolve(cfg_dir, data_cfg["root"])
    with open(os.path.join(root, "metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    labels = np.array(meta.get("sector_labels", []))
    symbols = meta.get("symbols", [])
    cfg["_symbols"] = symbols
    if len(labels) != splits.num_nodes:
        raise ValueError(f"sector_labels {len(labels)} != N {splits.num_nodes}")
    sectors = sorted(set(labels.tolist()))
    groups = {s: [i for i, l in enumerate(labels) if l == s] for s in sectors}

    model_probe, m_cfg = M._build_model(cfg, splits)
    cache_root = M._resolve(cfg_dir, cfg.get("cache_dir", "cache"))
    name = data_cfg.get("name", data_cfg["source"])
    cached = {
        "lap": laplacian_eigenvectors(splits.adj, m_cfg.lape_dim),
        "hop": hop_distance_cached(splits.adj, cache_path=os.path.join(cache_root, f"{name}_hop.npy")),
        "dtw": None,
    }
    if "long" in m_cfg.use_spatial_strategies and getattr(splits, "raw_flow", None) is not None:
        dd = stock_dtw_matrix(splits.raw_flow, cache_path=os.path.join(cache_root, f"{name}_dtw.npy"))
        cached["dtw"] = dtw_topk_mask(dd, k=m_cfg.long_topk, exclude_self=True)
    n_par = count_parameters(model_probe)
    del model_probe
    return cfg, cfg_dir, splits, m_cfg, cached, groups, sectors, int(splits.adj.sum() // 2), n_par


def run_group(config_rel: str, arg, group_name: str):
    """对单组跑 6 折留一，返回逐板块 row 列表。"""
    cfg, cfg_dir, splits, m_cfg, cached, groups, sectors, edges, n_par = build_shared_for(config_rel, arg)
    SC.log(f"[{group_name}] config={config_rel} edges={edges} params={n_par} "
           f"epochs={arg.epochs} seed={arg.seed} sectors={len(sectors)}")
    fold_arg = SimpleNamespace(seed=arg.seed, epochs=arg.epochs)
    if arg.smoke:
        sectors = sectors[:1]
        SC.log(f"[{group_name}] SMOKE: 只跑首个板块 {sectors[0]}")
    rows = []
    for s in sectors:
        SC.log(f"  === [{group_name}] fold holdout={s} ===")
        row = SC.run_fold(cfg, cfg_dir, splits, m_cfg, cached, groups, s, fold_arg)
        row["group"] = group_name
        rows.append(row)
        SC.log(f"  [{group_name}] {s}: MAE={row['MAE']} MAPE={row['MAPE']} "
               f"Dir={row['Direction_Accuracy']} best_ep={row['best_epoch']}")
    return rows


def write_csv(rows, path: Path):
    fields = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    SC.log(f"[compare] 已写 {path} ({len(rows)} 折)")


def main():
    ap = argparse.ArgumentParser(description="行业先验留一复跑对比（阶段五）")
    ap.add_argument("--base-config", default=DEFAULT_BASE)
    ap.add_argument("--ind-config", default=DEFAULT_IND)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="e80", help="输出文件标签，隔离不同实验")
    ap.add_argument("--smoke", action="store_true", help="只跑首个板块做冒烟")
    arg = ap.parse_args()

    # 日志重定向到独立文件（不改 sector_cv.py，只 monkey-patch 其模块级路径）
    SC.LOG_PATH = ROOT / "results" / "sector_cv_cmp_run.log"
    SC.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if SC.LOG_PATH.exists():
        os.remove(SC.LOG_PATH)

    SC.log("=" * 64)
    SC.log(f"行业先验留一复跑对比  tag={arg.tag} epochs={arg.epochs} seed={arg.seed} smoke={arg.smoke}")
    SC.log("base=收益相关邻接(20边)  ind=行业混合邻接(39边)  唯一变量=邻接图")
    SC.log("=" * 64)
    try:
        base_rows = run_group(arg.base_config, arg, "base")
        ind_rows = run_group(arg.ind_config, arg, "ind")
        write_csv(base_rows, ROOT / "results" / f"sector_cv_cmp_{arg.tag}_base.csv")
        write_csv(ind_rows, ROOT / "results" / f"sector_cv_cmp_{arg.tag}_ind.csv")
        SC.log("[compare] SECTOR_CV_COMPARE_DONE")
    except Exception:
        SC.log("[compare] EXCEPTION:\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
