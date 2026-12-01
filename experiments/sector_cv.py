from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as M  # 复用 _load_config/_resolve/_build_dataset/_build_model
from ssl_stmformer.data import make_loaders
from ssl_stmformer.utils import (
    count_parameters,
    dtw_topk_mask,
    hop_distance_cached,
    laplacian_eigenvectors,
    set_seed,
    stock_dtw_matrix,
    stock_metrics,
)

LOG_PATH = ROOT / "results" / "sector_cv_run.log"


def log(msg: str):
    line = str(msg)
    print(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def masked_l1(pred: torch.Tensor, target: torch.Tensor, node_mask: torch.Tensor, out_dim: int) -> torch.Tensor:
    """pred (B,T',N,1), target (B,T',N,F), node_mask (N,) —— 只在 mask=1 的节点上求 MAE。"""
    err = (pred - target[..., :out_dim]).abs()          # (B,T',N,1)
    w = node_mask.view(1, 1, -1, 1).to(err.dtype)       # (1,1,N,1)
    return (err * w).sum() / w.sum().clamp(min=1.0)


def build_masks(cfg, cfg_dir, splits, m_cfg, cache_root: str, name: str):
    adj = splits.adj
    os.makedirs(cache_root, exist_ok=True)
    lap = laplacian_eigenvectors(adj, m_cfg.lape_dim)
    hop = hop_distance_cached(adj, cache_path=os.path.join(cache_root, f"{name}_hop.npy"))
    dtw_mask = None
    if "long" in m_cfg.use_spatial_strategies and splits.raw_flow is not None:
        dtw_dist = stock_dtw_matrix(splits.raw_flow, cache_path=os.path.join(cache_root, f"{name}_dtw.npy"))
        dtw_mask = dtw_topk_mask(dtw_dist, k=m_cfg.long_topk, exclude_self=True)
    return lap, hop, dtw_mask


def predict_on_loader(model, loader, graph_t, lap_t, device, scaler, target_idx):
    """返回反标准化后的 preds/trues，形状 (B,T',N,1)，原尺度。"""
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["X"].to(device)
            y = batch["y"].to(device)
            tod = batch.get("time_in_day")
            dow = batch.get("day_in_week")
            if tod is not None:
                tod, dow = tod.to(device), dow.to(device)
            _, _, pred = model(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow, augment=False)
            preds.append(pred.cpu())
            trues.append(y.cpu())
    preds, trues = torch.cat(preds, dim=0), torch.cat(trues, dim=0)
    if scaler is not None:
        preds = torch.tensor(scaler.inverse_transform(preds.numpy(), feature_idx=target_idx), dtype=torch.float32)
        trues = torch.tensor(scaler.inverse_transform(trues.numpy(), feature_idx=target_idx), dtype=torch.float32)
    return preds, trues


def run_fold(cfg, cfg_dir, splits, m_cfg, cached, groups, hold_sector, arg):
    """训练一折：屏蔽 hold_sector 节点的损失；测试只评估该板块。"""
    device = torch.device("cpu")
    seed = arg.seed  # 所有折同一 seed，控制变量
    set_seed(seed)

    model, _ = M._build_model(cfg, splits)
    model.set_static_masks(cached["hop"], dtw_mask=cached["dtw"])
    model.to(device)

    lap_t = torch.from_numpy(cached["lap"]).float().to(device)
    graph_t = torch.from_numpy(splits.adj).float().to(device)
    loaders = make_loaders(splits, batch_size=cfg["train"]["batch_size"],
                           num_workers=int(cfg["train"].get("num_workers", 0)))

    n_nodes = splits.num_nodes
    heldout = groups[hold_sector]
    node_mask = torch.ones(n_nodes, dtype=torch.float32)
    node_mask[heldout] = 0.0
    node_mask = node_mask.to(device)

    tcfg = cfg["train"]
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]),
                           weight_decay=float(tcfg.get("weight_decay", 0.0)))
    out_dim = int(m_cfg.output_dim)
    epochs = arg.epochs if arg.epochs is not None else int(tcfg["epochs"])
    patience = int(tcfg.get("early_stop_patience", 20))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    target_idx = int(getattr(splits, "target_feature_idx", 0))

    best_val, best_ep, not_improved = float("inf"), 0, 0
    best_state = None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for step, batch in enumerate(loaders["train"]):
            x, y = batch["X"].to(device), batch["y"].to(device)
            tod = batch.get("time_in_day")
            dow = batch.get("day_in_week")
            if tod is not None:
                tod, dow = tod.to(device), dow.to(device)
            _, _, pred = model(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow, augment=False)
            loss = masked_l1(pred, y, node_mask, out_dim)
            if torch.isnan(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            tot += loss.item()
        # 验证：只看非留出节点，避免用留出板块调参
        model.eval()
        vtot = 0.0
        with torch.no_grad():
            for batch in loaders["val"]:
                x, y = batch["X"].to(device), batch["y"].to(device)
                tod = batch.get("time_in_day")
                dow = batch.get("day_in_week")
                if tod is not None:
                    tod, dow = tod.to(device), dow.to(device)
                _, _, pred = model(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow, augment=False)
                vtot += masked_l1(pred, y, node_mask, out_dim).item()
        val = vtot / max(1, len(loaders["val"]))
        if ep == 1 or ep % 5 == 0 or val < best_val:
            log(f"    [{hold_sector}] ep{ep:02d} train={tot/max(1,len(loaders['train'])):.4f} "
                f"val(mask)={val:.4f} best={best_val:.4f}@{best_ep}")
        if val < best_val:
            best_val, best_ep, not_improved = val, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            not_improved += 1
            if not_improved >= patience:
                log(f"    [{hold_sector}] early stop @ ep{ep}")
                break

    model.load_state_dict(best_state)
    dt = time.time() - t0

    # 测试：只在留出板块的 4 只上评估（原尺度）
    preds, trues = predict_on_loader(model, loaders["test"], graph_t, lap_t, device, splits.scaler, target_idx)
    idx = torch.tensor(heldout, dtype=torch.long)
    p_h = preds[:, :, idx, :]   # (B,T',4,1)
    t_h = trues[:, :, idx, :]
    metrics = stock_metrics(p_h, t_h)
    row = {
        "holdout_sector": hold_sector,
        "holdout_stocks": ",".join(str(cfg["_symbols"][i]) for i in heldout),
        "best_val_masked": f"{best_val:.6f}",
        "best_epoch": best_ep,
        "seconds": f"{dt:.1f}",
        "MAE": f"{metrics['MAE']:.4f}",
        "RMSE": f"{metrics['RMSE']:.4f}",
        "MAPE": f"{metrics['MAPE']:.4f}",
        "Direction_Accuracy": f"{metrics['Direction_Accuracy']:.4f}",
        "Sharpe_Ratio": f"{metrics['Sharpe_Ratio']:.4f}",
    }
    return row


def write_summary(rows, arg, cfg):
    """汇总 6 折结果。跨板块绝对 MAE 受股价量级影响不可比，主口径用 MAPE。"""
    maes = np.array([float(r["MAE"]) for r in rows])
    npes = np.array([float(r["MAPE"]) for r in rows])
    dirs = np.array([float(r["Direction_Accuracy"]) for r in rows])

    def stat(x):
        m, s = x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0
        cv = s / m * 100.0 if m > 0 else 0.0
        return m, s, cv

    m_mae, s_mae, cv_mae = stat(maes)
    m_mape, s_mape, cv_mape = stat(npes)
    summary_path = ROOT / "results" / "sector_cv_summary.txt"
    lines = [
        "阶段三 A · 板块分组留一验证（transductive 损失掩码）",
        f"配置: {arg.config}   epochs={arg.epochs or cfg['train']['epochs']}   seed={arg.seed}",
        "口径: 每折屏蔽 1 个板块 4 只股票的监督损失，验证/测试只用非留出/留出节点；",
        "      保留完整 24 节点图与全部输入特征，只评估留出板块的预测误差。",
        "",
        f"{'板块':<10s} {'MAPE%':>8s} {'MAE':>9s} {'RMSE':>9s} {'DirAcc%':>8s} {'ep':>4s}",
    ]
    for r in rows:
        lines.append(f"{r['holdout_sector']:<10s} {float(r['MAPE']):>8.2f} {float(r['MAE']):>9.3f} "
                     f"{float(r['RMSE']):>9.3f} {float(r['Direction_Accuracy']):>8.2f} "
                     f"{int(r['best_epoch']):>4d}")
    lines += [
        "",
        "【主口径 · MAPE（相对误差，跨板块可比）】",
        f"  均值 = {m_mape:.2f}%   标准差 = {s_mape:.2f} 个百分点   变异系数 CV = {cv_mape:.2f}%",
        f"  极差 = {npes.max()-npes.min():.2f} 个百分点  (max {npes.max():.2f}% / min {npes.min():.2f}%)",
        f"  方向准确率均值 = {dirs.mean():.2f}%",
        "",
        "【绝对 MAE（仅记录，跨板块不可比：股价量级不同，白酒含千元茅台故数值大）】",
        f"  均值 = {m_mae:.3f}   标准差 = {s_mae:.3f}   CV = {cv_mae:.2f}%  ← 此 CV 无统计意义，勿用于稳定性结论",
        "",
        "对照：全量基线（24 只全部参与监督，stock24_best 映射域 MAE≈7.31 / MAPE≈15.8%）；",
        "      留一后留出板块 MAPE 相对升高属预期——该板块 4 只完全无监督信号，只能靠板块间联动推断。",
        "判读：MAPE 的 CV / 极差越小 = 联动建模对板块越不敏感、越稳定；",
        "      某板块 MAPE 明显偏高 = 该板块更依赖自身监督，联动信息不足以替代。",
        f"完整日志: {LOG_PATH}",
    ]
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("\n".join(lines))
    log(f"[sector-cv] 汇总已写入 {summary_path}")


def main():
    ap = argparse.ArgumentParser(description="板块分组留一验证（阶段三 A）")
    ap.add_argument("--config", default="configs/stock24_best.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="只打印板块划分与实验计划")
    ap.add_argument("--summary-only", action="store_true", help="从已有 sector_cv.csv 重新生成汇总，不重训")
    arg = ap.parse_args()

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists():
        os.remove(LOG_PATH)

    try:
        cfg, cfg_dir = M._load_config(arg.config)
        cfg["_config_rel"] = arg.config
        if arg.epochs is not None:
            cfg["train"]["epochs"] = arg.epochs

        splits = M._build_dataset(cfg, cfg_dir)

        # 板块标签与股票代码
        data_cfg = cfg["dataset"]
        root = M._resolve(cfg_dir, data_cfg["root"])
        meta_path = os.path.join(root, "metadata.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        labels = np.array(meta.get("sector_labels", []))
        symbols = meta.get("symbols", [])
        cfg["_symbols"] = symbols
        if len(labels) != splits.num_nodes:
            raise ValueError(f"sector_labels 长度 {len(labels)} != 节点数 {splits.num_nodes}")
        sectors = sorted(set(labels.tolist()))
        groups = {s: [i for i, l in enumerate(labels) if l == s] for s in sectors}
        log(f"[sector-cv] config={arg.config} N={splits.num_nodes} F={splits.feature_dim} sectors={len(sectors)}")
        for s in sectors:
            log(f"    {s}: {groups[s]} -> {[symbols[i] for i in groups[s]]}")

        model_probe, m_cfg = M._build_model(cfg, splits)
        cache_root = M._resolve(cfg_dir, cfg.get("cache_dir", "cache"))
        name = data_cfg.get("name", data_cfg["source"])
        log(f"[sector-cv] precomputing Laplacian/hop/DTW (cache={cache_root}/{name}) ...")
        cached = {
            "lap": laplacian_eigenvectors(splits.adj, m_cfg.lape_dim),
            "hop": hop_distance_cached(splits.adj, cache_path=os.path.join(cache_root, f"{name}_hop.npy")),
            "dtw": None,
        }
        if "long" in m_cfg.use_spatial_strategies and splits.raw_flow is not None:
            dd = stock_dtw_matrix(splits.raw_flow, cache_path=os.path.join(cache_root, f"{name}_dtw.npy"))
            cached["dtw"] = dtw_topk_mask(dd, k=m_cfg.long_topk, exclude_self=True)
        log(f"[sector-cv] model params={count_parameters(model_probe)/1e6:.2f}M  "
            f"epochs={arg.epochs or cfg['train']['epochs']}  seed={arg.seed}")
        del model_probe

        csv_path = ROOT / "results" / "sector_cv.csv"

        if arg.summary_only:
            if not csv_path.exists():
                raise FileNotFoundError(f"找不到 {csv_path}，请先跑一次完整验证")
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            log(f"[sector-cv] summary-only: 从 {csv_path} 读取 {len(rows)} 折结果")
            write_summary(rows, arg, cfg)
            return

        if arg.dry_run:
            log("[sector-cv] dry-run: 计划 6 折（每折屏蔽 1 板块监督，测试只看该板块），未训练。")
            return

        rows = []
        for s in sectors:
            log(f"  === fold: holdout = {s} ===")
            rows.append(run_fold(cfg, cfg_dir, splits, m_cfg, cached, groups, s, arg))

        fields = list(rows[0].keys())
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        log(f"[sector-cv] 逐板块结果已写入 {csv_path}")
        write_summary(rows, arg, cfg)
    except Exception:
        log("[sector-cv] EXCEPTION:\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
