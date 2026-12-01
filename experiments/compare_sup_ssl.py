from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as M
from ssl_stmformer.data import make_loaders
from ssl_stmformer.utils import (
    count_parameters,
    dtw_topk_mask,
    dwa,
    hop_distance_cached,
    laplacian_eigenvectors,
    set_seed,
    stock_dtw_matrix,
    stock_metrics,
)

LOG_PATH = ROOT / "results" / "compare_sup_ssl_run.log"
CSV_PATH = ROOT / "results" / "compare_sup_ssl.csv"
SUMMARY_PATH = ROOT / "results" / "compare_sup_ssl_summary.txt"

# 分组定义：name -> (use_ssl, ssl_loss_weight, use_dwa)
GROUPS = {
    "sup":       (False, 1.0, False),
    "ssl_w1.0":  (True, 1.0, False),
    "ssl_w0.3":  (True, 0.3, False),
    "ssl_w0.1":  (True, 0.1, False),
    "ssl_dwa":   (True, 1.0, True),
}


def log(msg: str):
    line = str(msg)
    print(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_shared(cfg, cfg_dir):
    """数据与静态掩码只构建一次，所有组共用，保证输入完全一致。"""
    splits = M._build_dataset(cfg, cfg_dir)
    model_probe, m_cfg = M._build_model(cfg, splits)
    cache_root = M._resolve(cfg_dir, cfg.get("cache_dir", "cache"))
    os.makedirs(cache_root, exist_ok=True)
    name = cfg["dataset"].get("name", cfg["dataset"]["source"])

    adj = splits.adj
    lap = laplacian_eigenvectors(adj, m_cfg.lape_dim)
    hop = hop_distance_cached(adj, cache_path=os.path.join(cache_root, f"{name}_hop.npy"))
    dtw = None
    if "long" in m_cfg.use_spatial_strategies and splits.raw_flow is not None:
        dtw_dist = stock_dtw_matrix(splits.raw_flow, cache_path=os.path.join(cache_root, f"{name}_dtw.npy"))
        dtw = dtw_topk_mask(dtw_dist, k=m_cfg.long_topk, exclude_self=True)
    return splits, m_cfg, lap, hop, dtw


def predict_on_loader(model, loader, graph_t, lap_t, device, scaler, target_idx):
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
    preds, trues = torch.cat(preds, 0), torch.cat(trues, 0)
    if scaler is not None:
        preds = torch.tensor(scaler.inverse_transform(preds.numpy(), feature_idx=target_idx), dtype=torch.float32)
        trues = torch.tensor(scaler.inverse_transform(trues.numpy(), feature_idx=target_idx), dtype=torch.float32)
    return preds, trues


def run_group(name, use_ssl, ssl_w, use_dwa, cfg, cfg_dir, splits, m_cfg, lap, hop, dtw, arg):
    set_seed(arg.seed)  # 每组同 seed，控制变量

    # 覆盖 use_ssl 后重建模型（决定 shm/thm 是否存在）
    cfg_g = {k: v for k, v in cfg.items()}
    cfg_g["model"] = dict(cfg["model"])
    cfg_g["model"]["use_ssl"] = use_ssl
    model, _ = M._build_model(cfg_g, splits)
    model.set_static_masks(hop, dtw_mask=dtw)
    device = torch.device("cpu")
    model.to(device)
    lap_t = torch.from_numpy(lap).float().to(device)
    graph_t = torch.from_numpy(splits.adj).float().to(device)
    loaders = make_loaders(splits, batch_size=cfg["train"]["batch_size"],
                           num_workers=int(cfg["train"].get("num_workers", 0)))

    tcfg = cfg["train"]
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]),
                           weight_decay=float(tcfg.get("weight_decay", 0.0)))
    out_dim = int(m_cfg.output_dim)
    epochs = arg.epochs if arg.epochs is not None else int(tcfg["epochs"])
    patience = int(tcfg.get("early_stop_patience", 20))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    target_idx = int(getattr(splits, "target_feature_idx", 0))
    dwa_temp = float(tcfg.get("dwa_temp", 4.0))
    base_w = np.array([1.0, ssl_w, ssl_w])

    best_val, best_ep, not_improved = float("inf"), 0, 0
    best_state = None
    t0 = time.time()
    loss_tm1 = np.ones(3)
    loss_tm2 = np.ones(3)
    last_lt = float("nan")

    for ep in range(1, epochs + 1):
        # DWA 权重（与 trainer.fit 完全同逻辑）；非 DWA 用静态权重
        if use_dwa:
            weights = np.ones(3) if ep <= 2 else dwa(loss_tm1, loss_tm2, T=dwa_temp)
        else:
            weights = base_w

        model.train()
        tot = 0.0
        sep = np.zeros(3, dtype=np.float64)
        for batch in loaders["train"]:
            x, y = batch["X"].to(device), batch["y"].to(device)
            tod = batch.get("time_in_day")
            dow = batch.get("day_in_week")
            if tod is not None:
                tod, dow = tod.to(device), dow.to(device)
            r1, r2, pred = model(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow)
            lp, ls, lt = model.compute_losses(r1, r2, pred, y)
            loss = weights[0] * lp + weights[1] * ls + weights[2] * lt
            if torch.isnan(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            tot += loss.item()
            sep += np.array([lp.item(), ls.item(), lt.item()])
        ntr = max(1, len(loaders["train"]))
        sep /= ntr
        last_lt = sep[2]

        # 验证：monitor=pred，只看预测 MAE 的代理（用 l_p，反标准化前，口径组内一致）
        model.eval()
        vtot = 0.0
        with torch.no_grad():
            for batch in loaders["val"]:
                x, y = batch["X"].to(device), batch["y"].to(device)
                tod = batch.get("time_in_day")
                dow = batch.get("day_in_week")
                if tod is not None:
                    tod, dow = tod.to(device), dow.to(device)
                r1, r2, pred = model(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow, augment=False)
                vtot += torch.nn.functional.l1_loss(pred, y[..., :out_dim]).item()
        val = vtot / max(1, len(loaders["val"]))

        if ep == 1 or ep % 5 == 0 or val < best_val:
            log(f"    [{name}] ep{ep:02d} train={tot/ntr:.4f} val(l_p)={val:.4f} "
                f"l_p={sep[0]:.4f} l_s={sep[1]:.4f} l_t={sep[2]:.4f} "
                f"w={weights.round(2).tolist()} best={best_val:.4f}@{best_ep}")
        if val < best_val:
            best_val, best_ep, not_improved = val, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            not_improved += 1
            if not_improved >= patience:
                log(f"    [{name}] early stop @ ep{ep}")
                break
        loss_tm2 = loss_tm1
        loss_tm1 = sep

    model.load_state_dict(best_state)
    dt = time.time() - t0

    # 测试（原尺度，全 24 只）
    preds, trues = predict_on_loader(model, loaders["test"], graph_t, lap_t, device, splits.scaler, target_idx)
    metrics = stock_metrics(preds, trues)
    row = {
        "group": name,
        "use_ssl": use_ssl,
        "ssl_loss_weight": ssl_w,
        "use_dwa": use_dwa,
        "best_val_lp": f"{best_val:.6f}",
        "best_epoch": best_ep,
        "final_l_t": f"{last_lt:.4f}" if use_ssl else "NA",
        "params_M": f"{count_parameters(model)/1e6:.3f}",
        "seconds": f"{dt:.1f}",
        "MAE": f"{metrics['MAE']:.4f}",
        "RMSE": f"{metrics['RMSE']:.4f}",
        "MAPE": f"{metrics['MAPE']:.4f}",
        "Direction_Accuracy": f"{metrics['Direction_Accuracy']:.4f}",
        "Sharpe_Ratio": f"{metrics['Sharpe_Ratio']:.4f}",
    }
    log(f"  === [{name}] done in {dt:.1f}s  best_ep={best_ep}  "
        f"MAE={metrics['MAE']:.4f} MAPE={metrics['MAPE']:.2f}% DirAcc={metrics['Direction_Accuracy']:.2f}% ===")
    return row


def read_rows():
    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_summary(rows):
    by = {r["group"]: r for r in rows}
    sup = by.get("sup")
    lines = [
        "阶段三 B · 最优参数下 监督 vs SSL 严谨对比",
        "口径: embed_dim=8 / lr=1e-3 / enc_depth=1 / mask_ratio=0.1 / seed=42 / 24 只 / 20 epoch；",
        "      同数据、同 seed、同 early-stop(pred)，唯一变量 = use_ssl 与 SSL 损失权重。",
        "      l_t 已修复（线性投影 readout，真实参与优化）。",
        "",
        f"{'分组':<10s} {'use_ssl':>7s} {'w_ssl':>6s} {'DWA':>5s} {'MAE':>8s} {'RMSE':>8s} "
        f"{'MAPE%':>8s} {'DirAcc%':>8s} {'best_ep':>7s} {'l_t':>7s}",
    ]
    for r in rows:
        lines.append(f"{str(r['group']):<10s} {str(r['use_ssl']):>7s} {str(r['ssl_loss_weight']):>6s} {str(r['use_dwa']):>5s} "
                     f"{float(r['MAE']):>8.3f} {float(r['RMSE']):>8.3f} {float(r['MAPE']):>8.2f} "
                     f"{float(r['Direction_Accuracy']):>8.2f} {str(r['best_epoch']):>7s} {str(r['final_l_t']):>7s}")
    lines.append("")

    if sup:
        sup_mae = float(sup["MAE"])
        sup_mape = float(sup["MAPE"])
        sup_dir = float(sup["Direction_Accuracy"])
        lines.append("【相对监督基线的增益（负值 = SSL 更好）】")
        for r in rows:
            if r["group"] == "sup":
                continue
            d_mae = float(r["MAE"]) - sup_mae
            d_mape = float(r["MAPE"]) - sup_mape
            d_dir = float(r["Direction_Accuracy"]) - sup_dir
            lines.append(f"  {r['group']:<10s} ΔMAE={d_mae:+.3f}  ΔMAPE={d_mape:+.2f}pp  "
                         f"ΔDirAcc={d_dir:+.2f}pp")
        lines.append("")
        # 找最优 SSL 组
        ssl_rows = [r for r in rows if r["group"] != "sup"]
        if ssl_rows:
            best = min(ssl_rows, key=lambda x: float(x["MAE"]))
            gain = sup_mae - float(best["MAE"])
            lines.append(f"最优 SSL 组: {best['group']}  MAE={float(best['MAE']):.3f}")
            lines.append(f"相对监督: {'SSL 胜出 ' + format(gain, '.3f') if gain > 0 else '监督仍优 ' + format(-gain, '.3f')}")
            lines.append("")
            if gain <= 0:
                lines.append("判读: 在该数据集与最优参数下，自监督辅助损失未能超越纯监督基线。")
                lines.append("      可能原因：24 只/约 900 时间步样本量有限，SSL 任务与预测任务相关性弱；")
                lines.append("      时间鉴别器虽已修复(l_t 真实下降)，但其学到的表示对价格回归增益有限。")
                lines.append("      这是有价值的负结果——说明当前 SSL 设计需改进（任务相关性/权重/增强策略），")
                lines.append("      而非单纯加大 SSL 权重。")
            else:
                lines.append("判读: 调权后的 SSL 超过监督基线，自监督特征带来正向增益；")
                lines.append("      建议以该权重为默认，并做多种子 mean±std 验证稳健性。")
    lines += [
        "",
        "注: MAE/RMSE 为原始价格尺度(元)，跨实验可比；MAPE 为相对误差(%)。",
        f"完整日志: {LOG_PATH}",
    ]
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("\n".join(lines))
    log(f"[compare] 汇总已写入 {SUMMARY_PATH}")


def main():
    ap = argparse.ArgumentParser(description="监督 vs SSL 严谨对比（阶段三 B）")
    ap.add_argument("--config", default="configs/stock24_best.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--groups", default=None,
                    help="逗号分隔要跑的组，默认全部；如 sup,ssl_w0.1")
    ap.add_argument("--summary-only", action="store_true", help="从已有 CSV 重生成汇总，不重训")
    arg = ap.parse_args()

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    if arg.summary_only:
        rows = read_rows()
        write_summary(rows)
        return

    cfg, cfg_dir = M._load_config(arg.config)
    log(f"[compare] config={arg.config} epochs={arg.epochs or cfg['train']['epochs']} seed={arg.seed}")
    log("[compare] 构建共享数据与静态掩码 ...")
    splits, m_cfg, lap, hop, dtw = build_shared(cfg, cfg_dir)
    log(f"[data] N={splits.num_nodes} train/val/test={len(splits.train)}/{len(splits.val)}/{len(splits.test)}")

    sel = [g.strip() for g in arg.groups.split(",")] if arg.groups else list(GROUPS)
    rows = []
    for g in sel:
        if g not in GROUPS:
            log(f"[compare] 未知分组 {g}，跳过")
            continue
        use_ssl, ssl_w, use_dwa = GROUPS[g]
        tag = "DWA" if use_dwa else (f"w={ssl_w}" if use_ssl else "监督")
        log(f"\n[compare] === 分组 {g} (use_ssl={use_ssl}, {tag}) ===")
        rows.append(run_group(g, use_ssl, ssl_w, use_dwa, cfg, cfg_dir,
                              splits, m_cfg, lap, hop, dtw, arg))

    fields = list(rows[0].keys())
    with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    log(f"[compare] 逐组结果写入 {CSV_PATH}")
    write_summary(rows)


if __name__ == "__main__":
    main()
