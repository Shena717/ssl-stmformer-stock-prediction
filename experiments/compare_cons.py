from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as M
from compare_sup_ssl import build_shared, predict_on_loader
from ssl_stmformer.data import make_loaders
from ssl_stmformer.utils import set_seed, stock_metrics

LOG_PATH = ROOT / "results" / "compare_cons_run.log"
CSV_PATH = ROOT / "results" / "compare_cons.csv"
SUMMARY_PATH = ROOT / "results" / "compare_cons_summary.txt"


def log(msg):
    line = str(msg)
    print(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")

# 组名 -> 配置文件（相对 configs/）
GROUP_CFG = {
    "sup": "stock24_best.yaml",
    "ssl_old": "stock24_best_ssl.yaml",
    "cons": "stock24_cons.yaml",
}


def load_group_cfg(name):
    cfg, cfg_dir = M._load_config(str(ROOT / "configs" / GROUP_CFG[name]))
    if name == "sup":
        cfg["model"]["use_ssl"] = False
    elif name == "ssl_old":
        cfg["model"]["use_ssl"] = True
        cfg["model"]["use_consistency"] = False
        cfg["model"]["use_thm"] = True
        cfg["train"]["ssl_loss_weight"] = 0.1   # B 组最优旧 SSL 权重
    else:  # cons
        cfg["model"]["use_ssl"] = True
        cfg["model"]["use_consistency"] = True
        cfg["model"]["use_thm"] = False
    return cfg, cfg_dir


def run_group(name, cfg, cfg_dir, splits, m_cfg_base, lap, hop, dtw, seed, epochs):
    set_seed(seed)
    model, m_cfg = M._build_model(cfg, splits)
    model.set_static_masks(hop, dtw_mask=dtw)
    device = torch.device("cpu")
    model = model.to(device)
    lap_t = torch.from_numpy(lap).float().to(device)
    graph_t = torch.from_numpy(splits.adj).float().to(device)
    loaders = make_loaders(splits, batch_size=cfg["train"]["batch_size"],
                           num_workers=int(cfg["train"].get("num_workers", 0)))

    tcfg = cfg["train"]
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]),
                           weight_decay=float(tcfg.get("weight_decay", 0.0)))
    out_dim = int(m_cfg.output_dim)
    patience = int(tcfg.get("early_stop_patience", 20))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    target_idx = int(getattr(splits, "target_feature_idx", 0))
    ssl_w = float(tcfg.get("ssl_loss_weight", 1.0))
    weights = np.array([1.0, ssl_w, ssl_w])
    use_ssl = bool(cfg["model"].get("use_ssl", False))

    best_val, best_ep, not_improved = float("inf"), 0, 0
    best_state = None
    t0 = time.time()
    last_sep = np.zeros(3)

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        sep = np.zeros(3, dtype=np.float64)
        for batch in loaders["train"]:
            x, y = batch["X"].to(device), batch["y"].to(device)
            tod = batch.get("time_in_day"); dow = batch.get("day_in_week")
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
        last_sep = sep

        model.eval()
        vtot = 0.0
        with torch.no_grad():
            for batch in loaders["val"]:
                x, y = batch["X"].to(device), batch["y"].to(device)
                tod = batch.get("time_in_day"); dow = batch.get("day_in_week")
                if tod is not None:
                    tod, dow = tod.to(device), dow.to(device)
                _, _, pred = model(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow, augment=False)
                vtot += F.l1_loss(pred, y[..., :out_dim]).item()
        val = vtot / max(1, len(loaders["val"]))

        if ep == 1 or ep % 5 == 0 or val < best_val:
            log(f"    [s{seed}:{name}] ep{ep:02d} val={val:.4f} "
                f"l_p={sep[0]:.4f} l_s={sep[1]:.4f} l_t={sep[2]:.4f} best={best_val:.4f}@{best_ep}")
        if val < best_val:
            best_val, best_ep, not_improved = val, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            not_improved += 1
            if not_improved >= patience:
                break

    model.load_state_dict(best_state)
    dt = time.time() - t0
    preds, trues = predict_on_loader(model, loaders["test"], graph_t, lap_t, device,
                                     splits.scaler, target_idx)
    metrics = stock_metrics(preds, trues)
    row = {
        "seed": seed,
        "group": name,
        "use_ssl": use_ssl,
        "use_consistency": bool(cfg["model"].get("use_consistency", False)),
        "use_thm": bool(cfg["model"].get("use_thm", True)),
        "ssl_loss_weight": ssl_w,
        "best_epoch": best_ep,
        "final_l_p": f"{last_sep[0]:.4f}",
        "final_l_s": f"{last_sep[1]:.4f}",
        "final_l_t": f"{last_sep[2]:.4f}",
        "MAE": f"{metrics['MAE']:.4f}",
        "RMSE": f"{metrics['RMSE']:.4f}",
        "MAPE": f"{metrics['MAPE']:.4f}",
        "Direction_Accuracy": f"{metrics['Direction_Accuracy']:.4f}",
    }
    log(f"  === [s{seed}:{name}] {dt:.1f}s best_ep={best_ep} "
        f"MAE={metrics['MAE']:.4f} MAPE={metrics['MAPE']:.2f}% Dir={metrics['Direction_Accuracy']:.2f}% "
        f"l_s={last_sep[1]:.4f} l_t={last_sep[2]:.4f} ===")
    return row


def write_summary(rows):
    groups = list(GROUP_CFG.keys())
    by = {g: [r for r in rows if r["group"] == g] for g in groups}
    lines = [
        "阶段三 SSL 改进 A · 预测一致性 vs 旧 SSL vs 监督（严谨配对）",
        "口径: embed_dim=8 / lr=1e-3 / enc_depth=1 / mask_ratio=0.1 / 24 只 / 20 epoch；",
        "      三组同数据同超参、同 seed 同初始化，唯一变量 = SSL 目标函数。",
        "      sup=纯监督；ssl_old=SwAV+THM(w=0.1, B组最优)；cons=预测一致性(无THM)。",
        "",
        f"{'分组':<10s} {'n':>3s} {'MAE(mean±std)':>20s} {'MAPE%(mean±std)':>22s} {'DirAcc%(mean±std)':>22s}",
    ]
    for g in groups:
        rs = by[g]
        if not rs:
            continue
        mae = np.array([float(r["MAE"]) for r in rs])
        mape = np.array([float(r["MAPE"]) for r in rs])
        dr = np.array([float(r["Direction_Accuracy"]) for r in rs])
        lines.append(f"{g:<10s} {len(rs):>3d} {mae.mean():>9.3f}±{mae.std(ddof=1) if len(rs)>1 else 0:>8.3f} "
                     f"{mape.mean():>11.2f}±{mape.std(ddof=1) if len(rs)>1 else 0:>7.2f} "
                     f"{dr.mean():>11.2f}±{dr.std(ddof=1) if len(rs)>1 else 0:>7.2f}")
    lines.append("")

    # 配对差值（逐 seed，需两组 seed 完全对齐）
    seeds_common = None
    for g in groups:
        s = set(int(r["seed"]) for r in by[g])
        seeds_common = s if seeds_common is None else (seeds_common & s)
    seeds_common = sorted(seeds_common or [])
    if "sup" in by and "cons" in by and len(seeds_common) >= 2:
        sup = {int(r["seed"]): r for r in by["sup"]}
        cons = {int(r["seed"]): r for r in by["cons"]}
        old = {int(r["seed"]): r for r in by["ssl_old"]}
        lines.append("【配对差值 Δ = 改进组 − 监督组（负值 = 改进组更好）】")
        lines.append(f"{'seed':>5s} {'cons−sup MAE':>14s} {'old−sup MAE':>14s}")
        dc, do = [], []
        for s in seeds_common:
            if s in sup and s in cons:
                d = float(cons[s]["MAE"]) - float(sup[s]["MAE"]); dc.append(d)
                d2 = float(old[s]["MAE"]) - float(sup[s]["MAE"]) if s in old else float("nan")
                do.append(d2)
                lines.append(f"{s:>5d} {d:>+14.3f} {d2:>+14.3f}")
        dc = np.array(dc)
        lines.append("")
        lines.append(f"  cons−sup: mean={dc.mean():+.3f}  std={dc.std(ddof=1):.3f}  "
                     f"({sum(d>0 for d in dc)}正/{sum(d<0 for d in dc)}负)")
        lines.append(f"  判据: 若 cons 的 MAE 均值显著低于 sup（Δ均值<0 且 |均值|>std），改进才是真信号；")
        lines.append(f"        否则与 C 的结论一致——单次差异是种子噪声，方案 A 未带来稳健增益。")
    lines += [
        "",
        "注: MAE/RMSE 为原始价格尺度(元)；MAPE 为相对误差(%)。",
    ]
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("\n".join(lines))
    log(f"[cons] 汇总已写入 {SUMMARY_PATH}")


def main():
    ap = argparse.ArgumentParser(description="SSL 改进 A 配对验证")
    ap.add_argument("--config", default=str(ROOT / "configs" / "stock24_best.yaml"),
                    help="基础配置（仅用于构建共享数据/掩码）")
    ap.add_argument("--seeds", default="42", help="逗号分隔的随机种子")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--groups", default="sup,ssl_old,cons", help="逗号分隔的组名")
    ap.add_argument("--summary-only", action="store_true")
    arg = ap.parse_args()

    if arg.summary_only:
        with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
            write_summary(list(csv.DictReader(f)))
        print("SUMMARY_DONE")
        return

    seeds = [int(s) for s in arg.seeds.split(",") if s.strip()]
    groups = [g for g in arg.groups.split(",") if g.strip()]

    cfg_base, cfg_dir_base = M._load_config(arg.config)
    splits, m_cfg_base, lap, hop, dtw = build_shared(cfg_base, cfg_dir_base)
    epochs = arg.epochs if arg.epochs is not None else int(cfg_base["train"]["epochs"])

    log("=" * 70)
    log(f"阶段三 SSL 改进 A 配对验证: groups={groups} seeds={seeds} epochs={epochs}")

    rows = []
    for seed in seeds:
        for g in groups:
            cfg_g, cfg_dir_g = load_group_cfg(g)
            log(f"\n>>> seed={seed} group={g} cfg={GROUP_CFG[g]} "
                f"use_ssl={cfg_g['model'].get('use_ssl')} "
                f"cons={cfg_g['model'].get('use_consistency', False)} "
                f"thm={cfg_g['model'].get('use_thm', True)}")
            rows.append(run_group(g, cfg_g, cfg_dir_g, splits, m_cfg_base,
                                  lap, hop, dtw, seed, epochs))

    with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    log(f"[cons] 逐组结果已写入 {CSV_PATH}")
    write_summary(rows)
    print("COMPARE_CONS_DONE")


if __name__ == "__main__":
    main()
