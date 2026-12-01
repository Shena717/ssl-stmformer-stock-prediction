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

TAG = ""  # 结果隔离后缀：设 e40 则写 compare_ms_e40.*，默认 "" 保持原路径不变

def _apply_tag(tag: str):
    global LOG_PATH, CSV_PATH, SUMMARY_PATH, TAG
    TAG = tag
    suf = f"_{tag}" if tag else ""
    LOG_PATH = ROOT / "results" / f"compare_ms{suf}_run.log"
    CSV_PATH = ROOT / "results" / f"compare_ms{suf}.csv"
    SUMMARY_PATH = ROOT / "results" / f"compare_ms{suf}_summary.txt"


LOG_PATH = ROOT / "results" / "compare_ms_run.log"
CSV_PATH = ROOT / "results" / "compare_ms.csv"
SUMMARY_PATH = ROOT / "results" / "compare_ms_summary.txt"

ALL_GROUPS = ["single", "ms_gate", "ms_sum", "ms_cat"]

def log(msg):
    line = str(msg)
    print(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def load_group_cfg(name):
    if name == "single":
        cfg, cfg_dir = M._load_config(str(ROOT / "configs" / "stock24_best.yaml"))
        cfg["model"]["use_multiscale"] = False
    else:
        cfg, cfg_dir = M._load_config(str(ROOT / "configs" / "stock24_ms.yaml"))
        cfg["model"]["use_multiscale"] = True
        cfg["model"]["ms_aggregate"] = name.split("ms_")[1]  # gate/sum/cat
    cfg["model"]["use_ssl"] = False  # 纯监督，排除 SSL 干扰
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
    n_params = sum(p.numel() for p in model.parameters())

    best_val, best_ep, not_improved = float("inf"), 0, 0
    best_state = None
    t0 = time.time()
    last_lp = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for batch in loaders["train"]:
            x, y = batch["X"].to(device), batch["y"].to(device)
            tod = batch.get("time_in_day"); dow = batch.get("day_in_week")
            if tod is not None:
                tod, dow = tod.to(device), dow.to(device)
            r1, r2, pred = model(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow)
            lp, ls, lt = model.compute_losses(r1, r2, pred, y)
            loss = lp  # 监督版：ls=lt=0
            if torch.isnan(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            tot += loss.item()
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
        "seed": seed,
        "group": name,
        "epochs": epochs,
        "use_multiscale": bool(cfg["model"].get("use_multiscale", False)),
        "ms_aggregate": str(cfg["model"].get("ms_aggregate", "-")),
        "n_params": n_params,
        "best_epoch": best_ep,
        "final_l_p": f"{last_lp:.5f}",
        "MAE": f"{metrics['MAE']:.4f}",
        "RMSE": f"{metrics['RMSE']:.4f}",
        "MAPE": f"{metrics['MAPE']:.4f}",
        "Direction_Accuracy": f"{metrics['Direction_Accuracy']:.4f}",
    }
    log(f"  === [s{seed}:{name}] {dt:.1f}s params={n_params} best_ep={best_ep} "
        f"MAE={metrics['MAE']:.4f} MAPE={metrics['MAPE']:.2f}% Dir={metrics['Direction_Accuracy']:.2f}% ===")
    return row


def write_summary(rows):
    by = {g: [r for r in rows if r["group"] == g] for g in ALL_GROUPS}
    epochs = rows[0].get("epochs", "?") if rows else "?"
    lines = [
        "阶段四 · 多尺度 vs 单尺度（严谨配对，监督版）",
        f"口径: embed_dim=8 / lr=1e-3 / enc_depth=1 / mask_ratio=0.1 / 24 只 / {epochs} epoch；",
        "      全监督(use_ssl=false)，排除 SSL 干扰；同数据同掩码同 seed，唯一变量=多尺度与聚合方式。",
        "      single=单尺度基线；ms_gate/ms_sum/ms_cat=尺度[1,2,4]三种聚合。",
        "",
        f"{'分组':<10s} {'n':>3s} {'MAE(mean±std)':>20s} {'MAPE%(mean±std)':>22s} {'DirAcc%(mean±std)':>22s} {'params':>8s}",
    ]
    for g in ALL_GROUPS:
        rs = by[g]
        if not rs:
            continue
        mae = np.array([float(r["MAE"]) for r in rs])
        mape = np.array([float(r["MAPE"]) for r in rs])
        dr = np.array([float(r["Direction_Accuracy"]) for r in rs])
        std_mae = mae.std(ddof=1) if len(rs) > 1 else 0.0
        std_mape = mape.std(ddof=1) if len(rs) > 1 else 0.0
        std_dr = dr.std(ddof=1) if len(rs) > 1 else 0.0
        lines.append(f"{g:<10s} {len(rs):>3d} {mae.mean():>9.3f}±{std_mae:>8.3f} "
                     f"{mape.mean():>11.2f}±{std_mape:>7.2f} "
                     f"{dr.mean():>11.2f}±{std_dr:>7.2f} {int(rs[0]['n_params']):>8d}")
    lines.append("")

    # 配对差值（逐 seed）
    seeds_common = None
    for g in ALL_GROUPS:
        s = set(int(r["seed"]) for r in by[g])
        seeds_common = s if seeds_common is None else (seeds_common & s)
    seeds_common = sorted(seeds_common or [])
    base = {g: {int(r["seed"]): r for r in by[g]} for g in ALL_GROUPS}
    if "single" in base and len(seeds_common) >= 2:
        ms_groups = [g for g in ALL_GROUPS if g != "single" and base[g]]
        lines.append("【配对差值 Δ = 多尺度 − 单尺度（负值 = 多尺度更好）】")
        head = f"{'seed':>5s}" + "".join(f" {g+'−single':>15s}" for g in ms_groups)
        lines.append(head)
        diffs = {g: [] for g in ms_groups}
        for s in seeds_common:
            row = f"{s:>5d}"
            for g in ms_groups:
                if s in base[g] and s in base["single"]:
                    d = float(base[g][s]["MAE"]) - float(base["single"][s]["MAE"])
                    diffs[g].append(d)
                    row += f" {d:>+15.3f}"
                else:
                    row += f" {'nan':>15s}"
            lines.append(row)
        lines.append("")
        for g in ms_groups:
            d = np.array(diffs[g])
            if len(d) == 0:
                continue
            js = "正" if d.mean() > 0 else "负"
            lines.append(f"  {g}−single: mean={d.mean():+.3f} std={d.std(ddof=1):.3f} "
                         f"({sum(x>0 for x in d)}正/{sum(x<0 for x in d)}负, 均值{js})")
        lines.append("")
        lines.append("判据: 多尺度 MAE 均值显著低于单尺度(Δ均值<0 且 |Δ均值|>std)才算真增益；")
        lines.append("      否则与阶段三 C 一致——差异是种子噪声，多尺度未带来稳健收益。")
    lines += [
        "",
        "注: MAE/RMSE 为原始价格尺度(元)；MAPE 为相对误差(%)。",
    ]
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("\n".join(lines))
    log(f"[ms] 汇总已写入 {SUMMARY_PATH}")


def main():
    ap = argparse.ArgumentParser(description="阶段四 多尺度 vs 单尺度 配对验证")
    ap.add_argument("--config", default=str(ROOT / "configs" / "stock24_best.yaml"),
                    help="基础配置（仅用于构建共享数据/掩码）")
    ap.add_argument("--seeds", default="42", help="逗号分隔的随机种子")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--groups", default=",".join(ALL_GROUPS), help="逗号分隔的组名")
    ap.add_argument("--tag", default="", help="结果文件名后缀，隔离不同实验（如 e40）")
    ap.add_argument("--summary-only", action="store_true")
    arg = ap.parse_args()
    _apply_tag(arg.tag)

    if arg.summary_only:
        with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
            write_summary(list(csv.DictReader(f)))
        print("SUMMARY_DONE")
        return

    seeds = [int(s) for s in arg.seeds.split(",") if s.strip()]
    groups = [g for g in arg.groups.split(",") if g.strip()]

    if LOG_PATH.exists():
        LOG_PATH.unlink()
    base_cfg, base_dir = M._load_config(str(ROOT / "configs" / "stock24_best.yaml"))
    splits, m_cfg, lap, hop, dtw = build_shared(base_cfg, base_dir)
    epochs = arg.epochs or int(base_cfg["train"]["epochs"])
    log(f"[ms] groups={groups} seeds={seeds} epochs={epochs}")
    log(f"[ms] shared: n_train={len(splits.train)} n_val={len(splits.val)} n_test={len(splits.test)} "
        f"hop={hop.shape} dtw={None if dtw is None else dtw.shape}")

    rows = []
    for seed in seeds:
        for g in groups:
            cfg, cfg_dir = load_group_cfg(g)
            rows.append(run_group(g, cfg, cfg_dir, splits, m_cfg, lap, hop, dtw, seed, epochs))

    with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"[ms] 逐组结果已写入 {CSV_PATH}")
    write_summary(rows)
    log("COMPARE_MS_DONE")


if __name__ == "__main__":
    main()
