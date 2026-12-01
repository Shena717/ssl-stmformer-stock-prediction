from __future__ import annotations

import argparse
import ast
import csv
import itertools
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULT_CSV = ROOT / "results" / "experiments.csv"


def parse_grid(spec: str):
    """解析 'key=[v1,v2]' 为 (key, [v1,v2])；值列表用 Python 字面量解析。"""
    if "=" not in spec:
        raise ValueError(f"--grid 需要 key=[v1,v2,...] 形式，收到: {spec!r}")
    key, raw = spec.split("=", 1)
    key = key.strip()
    try:
        values = ast.literal_eval(raw.strip())
    except Exception:
        # 兜底：逗号分隔字符串
        values = [v.strip() for v in raw.strip().strip("[]").split(",")]
    if not isinstance(values, (list, tuple)) or len(values) == 0:
        values = [values]
    return key, list(values)


def make_name(combo: dict, prefix: str) -> str:
    """由本次组合生成可读且唯一的实验名。"""
    parts = [prefix]
    for k in combo:
        leaf = k.split(".")[-1]
        v = combo[k]
        # 数值转成紧凑字符串：0.0005 -> 5e-4
        if isinstance(v, float) and v != 0:
            token = f"{v:g}"
        else:
            token = str(v)
        parts.append(f"{leaf}{token}")
    return "_".join(parts).replace(".", "p").replace("-", "m")


def run_one(combo: dict, args) -> bool:
    name = make_name(combo, args.prefix)
    cmd = [sys.executable, str(ROOT / "main.py"),
           "--config", args.config,
           "--exp-name", name,
           "--epochs", str(args.epochs)]
    for k, v in combo.items():
        cmd += ["--set", f"{k}={v}"]
    if args.extra:
        cmd += ast.literal_eval(args.extra)  # 形如 "['--seed','7']"
    print(f"\n[sweep] >>> {' '.join(cmd)}")
    if args.dry_run:
        return True
    t0 = datetime.now()
    proc = subprocess.run(cmd, cwd=str(ROOT), text=True, encoding="utf-8", errors="replace")
    ok = proc.returncode == 0
    dt = (datetime.now() - t0).total_seconds()
    print(f"[sweep] <<< {name}  exit={proc.returncode}  {dt:.1f}s  {'OK' if ok else 'FAILED'}")
    if not ok and proc.stderr:
        print(proc.stderr[-800:])
    return ok


def summarize(names: list, metric: str):
    if not RESULT_CSV.exists():
        print("[sweep] 无结果文件可汇总")
        return
    with open(RESULT_CSV, "r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("exp_name") in names]
    if not rows:
        print("[sweep] 本次实验暂无结果行")
        return
    mcol = f"test.{metric}"
    rows = [r for r in rows if r.get(mcol) not in (None, "")]
    rows.sort(key=lambda r: float(r[mcol]))
    print(f"\n[sweep] 本次 {len(rows)} 组结果（按 {metric} 升序）：")
    print(f"  {'exp_name':<40s} {'best_val':>10s} {metric:>10s} {'DirAcc':>9s}")
    for r in rows:
        bv = r.get("best_val", "")
        bv = f"{float(bv):.4f}" if bv else "-"
        da = r.get("test.Direction_Accuracy", "")
        da = f"{float(da):.2f}" if da else "-"
        print(f"  {r['exp_name']:<40s} {bv:>10s} {float(r[mcol]):>10.4f} {da:>9s}")
    print(f"\n[sweep] 结果已全部落盘：{RESULT_CSV}")


def main():
    p = argparse.ArgumentParser(description="批量超参扫描（阶段三）")
    p.add_argument("--grid", action="append", default=[], metavar="KEY=[v1,v2,...]",
                   help="一个参数的取值列表，可重复指定多个参数形成网格")
    p.add_argument("--config", default="configs/stock.yaml")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--prefix", default="sw", help="实验名前缀")
    p.add_argument("--metric", default="MAE", help="汇总排序指标（默认 MAE，越小越好）")
    p.add_argument("--extra", default=None, help="额外透传给 main.py 的参数，Python 列表字面量，如 \"['--seed','7']\"")
    p.add_argument("--dry-run", action="store_true", help="只打印将运行的命令，不执行")
    args = p.parse_args()

    if not args.grid:
        p.error("至少需要一个 --grid 参数")

    grid = {}
    for spec in args.grid:
        k, vals = parse_grid(spec)
        grid[k] = vals
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    print(f"[sweep] 共 {len(combos)} 组实验，配置={args.config}，epochs={args.epochs}")

    # 记录本次实验名（用于汇总）；结果与 main.py 的默认记录共用同一 CSV
    names = [make_name(c, args.prefix) for c in combos]
    ok_count = 0
    for combo in combos:
        if run_one(combo, args):
            ok_count += 1
    print(f"\n[sweep] 完成：{ok_count}/{len(combos)} 组成功")
    if not args.dry_run:
        summarize(names, args.metric)


if __name__ == "__main__":
    main()
