from __future__ import annotations

import argparse
import csv
import math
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
from compare_ms import load_group_cfg
from ssl_stmformer.data import make_loaders
from ssl_stmformer.utils import set_seed, stock_metrics

LOG_PATH = ROOT / "results" / "market_regime_run.log"
CSV_PATH = ROOT / "results" / "market_regime.csv"
SUMMARY_PATH = ROOT / "results" / "market_regime_summary.txt"
NPZ_PATH = ROOT / "results" / "market_regime_preds.npz"


def log(msg):
    line = str(msg)
    print(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def t_tail_p(t, df):
    """双尾 t 分布 p 值（不完全 beta 函数，环境无 scipy）。"""
    t = abs(t)
    if df <= 0:
        return float("nan")
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5

    def betacf(a, b, x):
        MAXIT, EPS, FPMIN = 200, 3e-14, 1e-300
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c, d = 1.0, 1.0 - qab * x / qap
        if abs(d) < FPMIN:
            d = FPMIN
        d = 1.0 / d
        h = d
        for m in range(1, MAXIT + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN:
                d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN:
                d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d = 1.0 / d
            de = d * c
            h *= de
            if abs(de - 1.0) < EPS:
                break
        return h

    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if x < (a + 1.0) / (a + b + 2.0):
        ib = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta) * betacf(a, b, x) / a
    else:
        ib = 1.0 - math.exp(b * math.log(1 - x) + a * math.log(x) - lbeta) * betacf(b, a, 1 - x) / b
    return min(1.0, max(0.0, ib))


def binom_two_sided(k, n, p=0.5):
    """符号检验双尾 p = 2*P(X<=min(k,n-k))。"""
    m = min(k, n - k)
    cdf = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, m + 1))
    return min(1.0, 2 * cdf)


def paired_stat(diffs):
    """diff = ms - single（负=多尺度更好）。"""
    n = len(diffs)
    if n < 2:
        return None
    mean = sum(diffs) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (n - 1))
    t = mean / (std / math.sqrt(n)) if std > 0 else (0.0 if mean == 0 else math.copysign(1e9, mean))
    p = t_tail_p(t, n - 1)
    win_ms = sum(1 for x in diffs if x < 0)
    pbin = binom_two_sided(win_ms, n)
    return {"n": n, "mean": mean, "std": std, "t": t, "p": p,
            "win_ms": win_ms, "pbin": pbin}

def compute_volatility(x_test):
    """x_test: (N, Tin, NumNodes, F)，Close=feature 0。
    返回 vol (N,) 与 high 掩码，只用输入窗口自身，无未来信息。"""
    close = x_test[:, :, :, 0]                       # (N, Tin, Nnodes), 标准化后
    mkt = close.mean(axis=2)                          # (N, Tin) 市场等权平均价
    dm = np.diff(mkt, axis=1)                          # (N, Tin-1) 逐日市场变动
    vol = dm.std(axis=1)                              # (N,) 波动率代理
    med = float(np.median(vol))
    high = vol >= med
    return vol, high, med

def run_group(name, cfg, cfg_dir, splits, m_cfg, lap, hop, dtw, seed, epochs):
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

    best_val, best_ep, not_improved = float("inf"), 0, 0
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for batch in loaders["train"]:
            x, y = batch["X"].to(device), batch["y"].to(device)
            tod = batch.get("time_in_day"); dow = batch.get("day_in_week")
            if tod is not None:
                tod, dow = tod.to(device), dow.to(device)
            r1, r2, pred = model(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow)
            lp, _, _ = model.compute_losses(r1, r2, pred, y)
            if torch.isnan(lp):
                continue
            opt.zero_grad(set_to_none=True)
            lp.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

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
        if ep == 1 or ep % 10 == 0 or val < best_val:
            log(f"    [s{seed}:{name}] ep{ep:02d} val={val:.4f} best={best_val:.4f}@{best_ep}")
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
    log(f"  === [s{seed}:{name}] {dt:.1f}s best_ep={best_ep} ===")
    return preds.numpy(), trues.numpy(), best_ep


def metrics_on(preds, trues, idx):
    """对指定样本子集算指标；preds/trues: (N, T, Nnodes, 1)。"""
    if len(idx) == 0:
        return None
    p = torch.from_numpy(preds[idx])
    t = torch.from_numpy(trues[idx])
    m = stock_metrics(p, t)
    return {k: float(m[k]) for k in ("MAE", "RMSE", "MAPE", "Direction_Accuracy")}


def main():
    ap = argparse.ArgumentParser(description="阶段四 市场状态分层判生死实验")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--epochs", type=int, default=80)
    arg = ap.parse_args()
    seeds = [int(s) for s in arg.seeds.split(",") if s.strip()]

    if LOG_PATH.exists():
        LOG_PATH.unlink()
    base_cfg, base_dir = M._load_config(str(ROOT / "configs" / "stock24_best.yaml"))
    splits, m_cfg, lap, hop, dtw = build_shared(base_cfg, base_dir)
    x_test = splits.test.x
    vol, high, med = compute_volatility(x_test)
    n_hi, n_lo = int(high.sum()), int((~high).sum())
    log(f"[regime] seeds={seeds} epochs={arg.epochs} n_test={len(x_test)} vol_med={med:.6f} "
        f"high={n_hi} low={n_lo} hop={hop.shape} dtw={None if dtw is None else dtw.shape}")

    groups = ["single", "ms_gate"]
    rows = []
    preds_store = {}
    for seed in seeds:
        for g in groups:
            cfg, cfg_dir = load_group_cfg(g)
            preds, trues, best_ep = run_group(g, cfg, cfg_dir, splits, m_cfg, lap, hop, dtw,
                                              seed, arg.epochs)
            preds_store[f"{seed}:{g}"] = {"pred": preds.astype(np.float32),
                                          "true": trues.astype(np.float32)}
            hi_idx = np.where(high)[0]
            lo_idx = np.where(~high)[0]
            for regime, idx in (("high", hi_idx), ("low", lo_idx)):
                m = metrics_on(preds, trues, idx)
                rows.append({
                    "seed": seed, "group": g, "regime": regime, "n": len(idx),
                    "vol_mean": f"{vol[idx].mean():.6f}",
                    "best_epoch": best_ep,
                    "MAE": f"{m['MAE']:.4f}", "RMSE": f"{m['RMSE']:.4f}",
                    "MAPE": f"{m['MAPE']:.4f}",
                    "Direction_Accuracy": f"{m['Direction_Accuracy']:.4f}",
                })
                log(f"  [s{seed}:{g}:{regime}] n={len(idx)} MAE={m['MAE']:.4f} "
                    f"MAPE={m['MAPE']:.2f}% Dir={m['Direction_Accuracy']:.2f}%")

    with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(NPZ_PATH, vol=vol, high=high, **preds_store)

    write_summary(rows, n_hi, n_lo, med)
    log("MARKET_REGIME_DONE")


def write_summary(rows, n_hi, n_lo, med):
    lines = [
        "阶段四 · 市场状态分层判生死实验（全监督，24 只，80 epoch）",
        f"口径: 波动率=test输入窗口内市场等权价逐日差分的std; 中位数={med:.6f}; "
        f"高波动={n_hi}样本, 低波动={n_lo}样本。",
        "      分组只用输入窗口自身(无未来信息)。single=单尺度, ms_gate=多尺度[1,2,4]门控。",
        "      diff = ms_gate − single（负=多尺度更好）。",
        "",
        f"{'档位':<6s} {'组':<9s} {'n':>3s} {'MAE(mean±std)':>20s} {'MAPE%':>9s} {'Dir%':>8s}",
    ]
    by = {}
    for r in rows:
        by.setdefault((r["regime"], r["group"]), []).append(r)
    for regime in ("high", "low"):
        for g in ("single", "ms_gate"):
            rs = by.get((regime, g), [])
            if not rs:
                continue
            mae = np.array([float(r["MAE"]) for r in rs])
            mape = np.array([float(r["MAPE"]) for r in rs])
            dr = np.array([float(r["Direction_Accuracy"]) for r in rs])
            sd = mae.std(ddof=1) if len(rs) > 1 else 0.0
            lines.append(f"{regime:<6s} {g:<9s} {len(rs):>3d} "
                         f"{mae.mean():>9.3f}±{sd:>8.3f} {mape.mean():>9.2f} {dr.mean():>8.2f}")
    lines.append("")

    # 逐 seed 配对
    s_by = {}
    for r in rows:
        s_by.setdefault((int(r["seed"]), r["regime"]), {})[r["group"]] = r
    lines.append("【逐 seed 配对 diff = ms_gate − single（负=多尺度更好）】")
    lines.append(f"{'seed':>5s} {'high_diff':>12s} {'low_diff':>12s}")
    for s in sorted(set(k[0] for k in s_by)):
        dh = dl = float("nan")
        if (s, "high") in s_by and set(s_by[(s, "high")]) >= {"single", "ms_gate"}:
            dh = float(s_by[(s, "high")]["ms_gate"]["MAE"]) - float(s_by[(s, "high")]["single"]["MAE"])
        if (s, "low") in s_by and set(s_by[(s, "low")]) >= {"single", "ms_gate"}:
            dl = float(s_by[(s, "low")]["ms_gate"]["MAE"]) - float(s_by[(s, "low")]["single"]["MAE"])
        lines.append(f"{s:>5d} {dh:>+12.4f} {dl:>+12.4f}")

    lines.append("")
    lines.append("【配对统计（n=seed 数）】")
    verdict = {}
    for regime in ("high", "low"):
        diffs = []
        for s in sorted(set(k[0] for k in s_by)):
            if (s, regime) in s_by and set(s_by[(s, regime)]) >= {"single", "ms_gate"}:
                diffs.append(float(s_by[(s, regime)]["ms_gate"]["MAE"]) -
                             float(s_by[(s, regime)]["single"]["MAE"]))
        st = paired_stat(diffs)
        if st is None:
            continue
        sig = st["p"] < 0.05 and st["mean"] < 0
        verdict[regime] = sig
        lines.append(f"  {regime:<4s}: mean={st['mean']:+.4f} std={st['std']:.4f} "
                     f"t={st['t']:+.3f} p={st['p']:.5f} "
                     f"多尺度胜{st['win_ms']}/{st['n']} 符号p={st['pbin']:.5f} "
                     f"→ {'显著更优' if sig else '未达显著'}")

    lines.append("")
    lines.append("【判生死结论】")
    if verdict.get("high"):
        lines.append("  高波动档多尺度显著更优 → '多尺度在高波动行情下有效'证据成立，")
        lines.append("  贡献点可定位为有条件有效，阶段四值得保留并扩充 seed。")
    elif verdict.get("low"):
        lines.append("  低波动档多尺度显著更优（高波动反而无）→ 与'复杂行情更需要多尺度'直觉相反，")
        lines.append("  需谨慎解释，不宜作为核心贡献。")
    else:
        lines.append("  高/低波动两档多尺度均未显著优于单尺度 → 未找到'有条件有效'证据。")
        lines.append("  建议：阶段四降级为诚实的探索性分析/附录，论文重心回到阶段三 SSL 主线；")
        lines.append("  停止继续投入多尺度实验（门控无效 + 整体增益弱 + 无行情条件增益）。")
    lines.append("")
    lines.append("注: 样本量 n=5 seed × 每档约 68 样本，统计功效有限；p 接近 0.05 时需扩 seed 复核。")
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("\n".join(lines))
    log(f"[regime] 汇总已写入 {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
