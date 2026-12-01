"""板块联动分析工具（阶段三）。

读取 stock_data24 的邻接矩阵与 metadata 中的板块标签，统计：
- 板块内 / 板块间的邻接边数量与平均相关强度；
- 每个板块的节点数；
- 打印板块 x 板块的连接密度矩阵，为「板块内 vs 板块间联动建模」提供实验依据。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "stock_data24")


def main():
    adj = np.load(os.path.join(DATA_DIR, "adj_mx.npz"))["adj_mx"]
    meta = json.load(open(os.path.join(DATA_DIR, "metadata.json"), encoding="utf-8"))
    labels = np.array(meta.get("sector_labels", []))
    symbols = meta.get("symbols", [])
    n = adj.shape[0]

    if len(labels) != n:
        print(f"[warn] sector_labels 长度 {len(labels)} != 节点数 {n}，无法做板块分析")
        return

    sectors = sorted(set(labels.tolist()))
    sidx = {s: i for i, s in enumerate(sectors)}
    print(f"节点数 N={n}，板块数={len(sectors)}，邻接边={int((adj > 0).sum() / 2)}")
    for s in sectors:
        idx = [i for i, l in enumerate(labels) if l == s]
        print(f"  {s}: {len(idx)} 只 -> {[symbols[i] for i in idx]}")

    intra = inter = 0
    intra_w = inter_w = 0.0
    density = np.zeros((len(sectors), len(sectors)), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j] <= 0:
                continue
            if labels[i] == labels[j]:
                intra += 1; intra_w += adj[i, j]
            else:
                inter += 1; inter_w += adj[i, j]
            a, b = sidx[labels[i]], sidx[labels[j]]
            density[a, b] += 1; density[b, a] += 1
    total = intra + inter
    print(f"\n板块内边 {intra} ({intra/max(1,total)*100:.1f}%)，板块间边 {inter} ({inter/max(1,total)*100:.1f}%)")
    print("\n板块 x 板块 连接密度（对角线为板块内）：")
    header = "         " + " ".join(f"{s[:4]:>5s}" for s in sectors)
    print(header)
    for s in sectors:
        row = " ".join(f"{density[sidx[s], sidx[t]]:5d}" for t in sectors)
        print(f"  {s[:6]:<6s} {row}")


if __name__ == "__main__":
    main()
