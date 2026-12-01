from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as M
import compare_sup_ssl as C

LOG_PATH = ROOT / "results" / "multi_seed_run.log"
CSV_PATH = ROOT / "results" / "multi_seed.csv"
SUMMARY_PATH = ROOT / "results" / "multi_seed_summary.txt"

# (name, use_ssl, ssl_w, use_dwa) —— 只对比监督与 B 里最优的 SSL 轻权重
GROUPS = [
    ("sup", False, 1.0, False),
    ("ssl_w0.1", True, 0.1, False),
]
METRICS = ["MAE", "RMSE", "MAPE", "Direction_Accuracy"]


def log(msg: str):
    line = str(msg)
    print(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_csv(rows):
    fields = ["seed", "group"] + [k for k in rows[0].keys() if k not in ("seed",)]
    with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_rows():
    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_summary(rows):
    seeds = sorted(set(int(r["seed"]) for r in rows))
    lookup = {(int(r["seed"]), r["group"]): r for r in rows}
    lines = [
        "阶段三 C · 多种子稳健性验证（监督 vs SSL w0.1）",
        "口径: 与 B 完全相同的超参(embed_dim=8/lr1e-3/depth1/mask0.1)与数据；",
        "      每个 seed 下 sup 与 ssl_w0.1 用同一 seed 初始化（配对比较），各独立训练。",
        f"种子: {seeds}  (n={len(seeds)})",
        "",
    ]
    # 每组 mean±std
    lines.append("【各组 mean±std】")
    lines.append(f"{'分组':<10s} " + " ".join(f"{m:>18s}" for m in METRICS))
    for name, _, _, _ in GROUPS:
        cells = []
        for m in METRICS:
            v = np.array([float(lookup[(s, name)][m]) for s in seeds if (s, name) in lookup])
            if len(v) == 0:
                cells.append(f"{'NA':>18s}")
                continue
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            cells.append(f"{v.mean():.3f}±{sd:.3f}".rjust(18))
        lines.append(f"{name:<10s} " + " ".join(cells))
    lines.append("")

    # 配对差值 d = ssl - sup，逐 seed
    lines.append("【配对差值 d = ssl_w0.1 − sup（负=SSL更好；看符号一致性）】")
    lines.append(f"{'seed':>6s} " + " ".join(f"{'d_'+m:>12s}" for m in METRICS))
    for s in seeds:
        if (s, "sup") not in lookup or (s, "ssl_w0.1") not in lookup:
            continue
        cells = []
        for m in METRICS:
            d = float(lookup[(s, "ssl_w0.1")][m]) - float(lookup[(s, "sup")][m])
            cells.append(f"{d:+.3f}".rjust(12))
        lines.append(f"{s:>6d} " + " ".join(cells))
    lines.append("")

    # 稳健性判定：符号一致性 + 差值相对噪声
    lines.append("【稳健性判定（5 seeds 功效有限，以符号一致性为主）】")
    for m in METRICS:
        ds = np.array([
            float(lookup[(s, "ssl_w0.1")][m]) - float(lookup[(s, "sup")][m])
            for s in seeds if (s, "sup") in lookup and (s, "ssl_w0.1") in lookup
        ])
        if len(ds) == 0:
            continue
        npos, nneg = int((ds > 0).sum()), int((ds < 0).sum())
        dm, dsd = ds.mean(), (ds.std(ddof=1) if len(ds) > 1 else 0.0)
        if npos == len(ds):
            verdict = "稳健：SSL 一致更差" if m in ("MAE", "RMSE", "MAPE") else "稳健：SSL 一致更好"
        elif nneg == len(ds):
            verdict = "稳健：SSL 一致更好" if m in ("MAE", "RMSE", "MAPE") else "稳健：SSL 一致更差"
        else:
            verdict = "不稳健：正负混杂（B 的单次差距可能是噪声）"
        lines.append(f"  {m:<20s} d_mean={dm:+.3f}  d_std={dsd:.3f}  (+{npos}/-{nneg})  {verdict}")

    lines += [
        "",
        "【如何读】",
        "  - MAE/RMSE/MAPE 的 d 若全为正 → l_t 修复后 SSL 分担预测梯度、幅度一致变差（真实效应）；",
        "    若正负混杂 → B 里 0.84 元的幅度差距主要是种子噪声。",
        "  - Direction_Accuracy 的 d 若全为正 → SSL 对涨跌方向的优势稳健，值得据此改进 SSL 任务；",
        "    若正负混杂 → B 里 1.3pp 的方向优势是噪声，没有可 exploited 的信号。",
        "  - 5 seeds 的 std 本身也反映模型对初始化有多敏感；std 大说明单次实验不可信。",
        f"完整日志: {LOG_PATH}",
    ]
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("\n".join(lines))
    log(f"[multi-seed] 汇总写入 {SUMMARY_PATH}")


def main():
    ap = argparse.ArgumentParser(description="多种子稳健性验证（阶段三 C）")
    ap.add_argument("--config", default="configs/stock24_best.yaml")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--summary-only", action="store_true")
    arg = ap.parse_args()

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists() and not arg.summary_only:
        LOG_PATH.unlink()

    if arg.summary_only:
        write_summary(read_rows())
        return

    # 把 run_group 内部的日志重定向到本脚本的日志文件
    C.LOG_PATH = LOG_PATH

    seeds = [int(s) for s in arg.seeds.split(",")]
    cfg, cfg_dir = M._load_config(arg.config)
    log(f"[multi-seed] config={arg.config} seeds={seeds} epochs={arg.epochs}")
    log("[multi-seed] 构建共享数据与静态掩码 ...")
    splits, m_cfg, lap, hop, dtw = C.build_shared(cfg, cfg_dir)
    log(f"[data] N={splits.num_nodes} train/val/test={len(splits.train)}/{len(splits.val)}/{len(splits.test)}")

    rows = []
    for seed in seeds:
        for name, use_ssl, ssl_w, use_dwa in GROUPS:
            tag = "SSL w0.1" if use_ssl else "监督"
            log(f"\n[multi-seed] === seed={seed}  {name} ({tag}) ===")
            a = SimpleNamespace(seed=seed, epochs=arg.epochs)
            row = C.run_group(name, use_ssl, ssl_w, use_dwa, cfg, cfg_dir,
                              splits, m_cfg, lap, hop, dtw, a)
            row["seed"] = seed
            rows.append(row)
            write_csv(rows)  # 增量落盘，防中断丢结果
            log(f"[multi-seed] 进度 {len(rows)}/{len(seeds)*len(GROUPS)} 已落盘")

    write_csv(rows)
    write_summary(rows)


if __name__ == "__main__":
    main()
