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

LOG_PATH = ROOT / "results" / "ablate_sector_run.log"
CSV_PATH = ROOT / "results" / "ablate_sector.csv"
SUMMARY_PATH = ROOT / "results" / "ablate_sector_summary.txt"

CFG = {
    "base": ROOT / "configs" / "stock24_best.yaml",
    "ind": ROOT / "configs" / "stock24_best_ind.yaml",
}
ALL_GROUPS = ["base", "ind"]
SHARED = {}  # group -> (splits, m_cfg, lap, hop, dtw)


def log(msg):
    line = str(msg)
    print(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_all_shared():
    for g in ALL_GROUPS:
        cfg, cfg_dir = M._load_config(str(CFG[g]))
        cfg["model"]["use_ssl"] = False
        cfg["model"]["use_multiscale"] = False
        splits, m_cfg, lap, hop, dtw = build_shared(cfg, cfg_dir)
        SHARED[g] = (splits, m_cfg, lap, hop, dtw, cfg, cfg_dir)
        log(f"[sector] {g}: adj_edges={int(splits.adj.sum()//2)} "
            f"n_train/val/test={len(splits.train)}/{len(splits.val)}/{len(splits.test)} "
            f"dtw={None if dtw is None else dtw.shape}")


def run_group(name, seed, epochs):
    splits, m_cfg, lap, hop, dtw, cfg, cfg_dir = SHARED[name]
    set_seed(seed)
    model, m_cfg2 = M._build_model(cfg, splits)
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
    out_dim = int(m_cfg2.output_dim)
    patience = int(tcfg.get("early_stop_patience", 20))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    target_idx = int(getattr(splits, "target_feature_idx", 0))
    n_params = sum(p.numel() for p in model.parameters())

    best_val, best_ep, not_improved = float("inf"), 0, 0
    best_state = None
    t0 = time.time()
    last_lp = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        for batch in loaders["train"]:
            x, y = batch["X"].to(device), batch["y"].to(device)
            tod = batch.get("time_in_day"); dow = batch.get("day_in_week")
            if tod is not None:
                tod, dow = tod.to(device), dow.to(device)
            r1, r2, pred = model(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow)
            lp, ls, lt = model.compute_losses(r1, r2, pred, y)
            loss = lp
            if torch.isnan(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            last_lp = lp.item()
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
            log(f"    [s{seed}:{name}] ep{ep:02d} val={val:.4f} l_p={last_lp:.4f} best={best_val:.4f}@{best_ep}")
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
        "seed": seed, "group": name, "epochs": epochs,
        "adj_edges": int(splits.adj.sum() // 2),
        "n_params": n_params, "best_epoch": best_ep,
        "final_l_p": f"{last_lp:.5f}",
        "MAE": f"{metrics['MAE']:.4f}", "RMSE": f"{metrics['RMSE']:.4f}",
        "MAPE": f"{metrics['MAPE']:.4f}",
        "Direction_Accuracy": f"{metrics['Direction_Accuracy']:.4f}",
    }
    log(f"  === [s{seed}:{name}] {dt:.1f}s edges={row['adj_edges']} best_ep={best_ep} "
        f"MAE={metrics['MAE']:.4f} MAPE={metrics['MAPE']:.2f}% Dir={metrics['Direction_Accuracy']:.2f}% ===")
    return row


def write_summary(rows):
    by = {g: [r for r in rows if r["group"] == g] for g in ALL_GROUPS}
    epochs = rows[0].get("epochs", "?") if rows else "?"
    lines = [
        "阶段五 · 行业图谱先验（外部特征）贡献度",
        f"口径: embed_dim=8 / lr=1e-3 / enc_depth=1 / mask_ratio=0.1 / 24 只 / {epochs} epoch；",
        "      单尺度 + 全监督；同 x/y/raw/scaler/seed；唯一变量 = 邻接图（行业先验）。",
        "      base=收益相关邻接(20边)；ind=行业混合邻接(39边,板块内满连+收益边)。",
        "",
        f"{'分组':<8s} {'n':>3s} {'MAE(mean±std)':>20s} {'MAPE%(mean±std)':>22s} "
        f"{'DirAcc%(mean±std)':>22s} {'edges':>6s}",
    ]
    for g in ALL_GROUPS:
        rs = by[g]
        if not rs:
            continue
        mae = np.array([float(r["MAE"]) for r in rs])
        mape = np.array([float(r["MAPE"]) for r in rs])
        dr = np.array([float(r["Direction_Accuracy"]) for r in rs])
        sm = mae.std(ddof=1) if len(rs) > 1 else 0.0
        sp = mape.std(ddof=1) if len(rs) > 1 else 0.0
        sd = dr.std(ddof=1) if len(rs) > 1 else 0.0
        lines.append(f"{g:<8s} {len(rs):>3d} {mae.mean():>9.3f}±{sm:>8.3f} "
                     f"{mape.mean():>11.2f}±{sp:>7.2f} "
                     f"{dr.mean():>11.2f}±{sd:>7.2f} {int(rs[0]['adj_edges']):>6d}")
    lines.append("")
    base = {int(r["seed"]): r for r in by["base"]}
    ind = {int(r["seed"]): r for r in by["ind"]}
    common = sorted(set(base) & set(ind))
    if common:
        lines.append("【配对差值 Δ = ind − base（负值 = 行业先验更好）】")
        lines.append(f"{'seed':>5s} {'ΔMAE':>9s} {'ΔMAPE(pp)':>11s} {'ΔDir(pp)':>10s} "
                     f"{'baseEp':>8s} {'indEp':>7s}")
        for s in common:
            d_mae = float(ind[s]["MAE"]) - float(base[s]["MAE"])
            d_mape = float(ind[s]["MAPE"]) - float(base[s]["MAPE"])
            d_dir = float(ind[s]["Direction_Accuracy"]) - float(base[s]["Direction_Accuracy"])
            lines.append(f"{s:>5d} {d_mae:>+9.3f} {d_mape:>+11.2f} {d_dir:>+10.2f} "
                         f"{int(base[s]['best_epoch']):>8d} {int(ind[s]['best_epoch']):>7d}")
        lines.append("")
        for key in ["MAE", "MAPE", "Direction_Accuracy"]:
            d = np.array([float(ind[s][key]) - float(base[s][key]) for s in common])
            lines.append(f"  Δ{key}: mean={d.mean():+.4f} std={d.std(ddof=1):.4f} "
                         f"({sum(x<0 for x in d)}/{len(d)} 组行业先验更好)")
        lines.append("")
        lines.append("判据: ΔMAE/ΔMAPE 均值<0 且多数 seed 为负 ⇒ 行业先验有正贡献；否则如实报告。")
    lines += ["", "注: MAE/RMSE 为原始价格尺度(元)；MAPE 为相对误差(%)。"]
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="阶段五 行业图谱先验贡献度")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--groups", default=",".join(ALL_GROUPS))
    ap.add_argument("--summary-only", action="store_true")
    arg = ap.parse_args()

    if arg.summary_only:
        with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
            write_summary(list(csv.DictReader(f)))
        print("SUMMARY_DONE")
        return

    seeds = [int(s) for s in arg.seeds.split(",") if s.strip()]
    groups = [g for g in arg.groups.split(",") if g.strip()]
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    build_all_shared()
    epochs = arg.epochs or 80

    rows = []
    for seed in seeds:
        for g in groups:
            rows.append(run_group(g, seed, epochs))
    with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"[sector] 逐组结果已写入 {CSV_PATH}")
    write_summary(rows)
    log("ABLATE_SECTOR_DONE")


if __name__ == "__main__":
    main()
