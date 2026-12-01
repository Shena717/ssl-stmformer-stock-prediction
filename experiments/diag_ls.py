from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as M
from ssl_stmformer.data import make_loaders
from ssl_stmformer.ssl import _sinkhorn
from ssl_stmformer.utils import (
    dtw_topk_mask, hop_distance_cached, laplacian_eigenvectors,
    set_seed, stock_dtw_matrix,
)

OUT = ROOT / "results" / "diag_ls_out.txt"
_lines = []
def P(s=""):
    _lines.append(str(s))


def build():
    cfg, cfg_dir = M._load_config(str(ROOT / "configs" / "stock24_best_ssl.yaml"))
    splits = M._build_dataset(cfg, cfg_dir)
    model, m_cfg = M._build_model(cfg, splits)
    cache_root = M._resolve(cfg_dir, cfg.get("cache_dir", "cache"))
    os.makedirs(cache_root, exist_ok=True)
    name = cfg["dataset"].get("name", cfg["dataset"]["source"])
    adj = splits.adj
    lap = laplacian_eigenvectors(adj, m_cfg.lape_dim)
    hop = hop_distance_cached(adj, cache_path=os.path.join(cache_root, f"{name}_hop.npy"))
    dtw = None
    if "long" in m_cfg.use_spatial_strategies and splits.raw_flow is not None:
        dd = stock_dtw_matrix(splits.raw_flow, cache_path=os.path.join(cache_root, f"{name}_dtw.npy"))
        dtw = dtw_topk_mask(dd, k=m_cfg.long_topk, exclude_self=True)
    model.set_static_masks(hop, dtw_mask=dtw)
    model = model.to("cpu")
    return cfg, splits, model, m_cfg, hop, dtw


def get_batch(splits, cfg, device="cpu"):
    loaders = make_loaders(splits, batch_size=cfg["train"]["batch_size"], num_workers=0)
    b = next(iter(loaders["train"]))
    x = b["X"].to(device); y = b["y"].to(device)
    tod = b.get("time_in_day"); dow = b.get("day_in_week")
    if tod is not None:
        tod, dow = tod.to(device), dow.to(device)
    return x, y, tod, dow


def internal_state(model, m_cfg, x, tod, dow, lap_t, graph_t):
    """打印 SHM 内部状态。"""
    model.train()
    r1, r2, _ = model(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow, augment=True)
    B, T, N, C = r1.shape
    z1 = r1.reshape(-1, C); z2 = r2.reshape(-1, C)
    shm = model.shm
    K = shm.prototypes.out_features

    delta = (z1 - z2).norm().item() / max(z1.norm().item(), 1e-9)
    cos = F.cosine_similarity(z1, z2, dim=1).mean().item()

    zn1 = F.normalize(z1, dim=1, p=2); zn2 = F.normalize(z2, dim=1, p=2)
    with torch.no_grad():
        W = F.normalize(shm.prototypes.weight.data, dim=1, p=2)
    zc1 = zn1 @ W.t(); zc2 = zn2 @ W.t()   # (B*T*N, K) 余弦相似度

    q1 = _sinkhorn(zc1.detach()); q2 = _sinkhorn(zc2.detach())
    ent1 = -(q1 * q1.clamp_min(1e-9).log()).sum(1).mean().item()
    ent2 = -(q2 * q2.clamp_min(1e-9).log()).sum(1).mean().item()
    lnK = math.log(K)
    usage = q1.sum(0).detach().cpu().numpy()
    agree = (q1.argmax(1) == q2.argmax(1)).float().mean().item()

    l_s = shm(r1, r2).item()
    P(f"  B*T*N = {B*T*N}  K(原型数) = {K}  lnK = {lnK:.4f}")
    P(f"  增强视图差异 delta=||z1-z2||/||z1|| = {delta:.4f}   cos(r1,r2) = {cos:.4f}")
    P(f"  原型 logits zc1.std = {zc1.std().item():.4f}  zc2.std = {zc2.std().item():.4f}  (除以 tau 前)")
    P(f"  softmax(zc1/tau) 平均熵 = {-(zc1/0.5).softmax(1).log().mul((zc1/0.5).softmax(1)).sum(1).mean().item():.4f}")
    P(f"  Sinkhorn q1 熵 = {ent1:.4f}  q2 熵 = {ent2:.4f}  (接近 lnK={lnK:.3f} 表示分配均匀/坍缩)")
    P(f"  原型使用分布 q1.sum(0) = {np.round(usage, 1).tolist()}  (均匀应≈{B*T*N//K})")
    P(f"  两视图 argmax 一致率 = {agree:.4f}")
    P(f"  l_s 实测 = {l_s:.4f}   (lnK={lnK:.3f} 为随机基线；若≈lnK 说明 softmax 太平/无信号)")


def infonce(z1, z2, tau=0.2):
    """位置对齐 InfoNCE：同一 (样本,时间,节点) 位置两视图为正样本，其余为负。"""
    z1 = F.normalize(z1, dim=1); z2 = F.normalize(z2, dim=1)
    logits = z1 @ z2.t() / tau
    lbl = torch.arange(z1.size(0), device=z1.device)
    return (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.t(), lbl)) / 2


def short_traj(cfg, splits, model, m_cfg, x, y, tod, dow, lap_t, graph_t,
               hop, dtw, variant, steps=30, lr=1e-3):
    """短程训练，返回 l_s 序列 + l_p 序列。"""
    set_seed(42)
    # 每组重建模型，保证同初始化、同静态掩码
    cfg_g = {k: v for k, v in cfg.items()}
    cfg_g["model"] = dict(cfg["model"])
    cur, _ = M._build_model(cfg_g, splits)
    cur.set_static_masks(hop, dtw_mask=dtw)
    cur = cur.to("cpu")
    opt = torch.optim.Adam(cur.parameters(), lr=lr)
    tau_override = 0.1 if variant == "V2_lowtemp" else None
    ls_seq, lp_seq = [], []
    cur.train()
    for st in range(steps):
        r1, r2, pred = cur(x, graph_t, lap_t, time_in_day=tod, day_in_week=dow, augment=True)
        lp = F.l1_loss(pred, y[..., :m_cfg.output_dim])
        shm = cur.shm
        if variant == "V1_orig":
            ls = shm(r1, r2)
        elif variant == "V2_lowtemp":
            shm.tau = tau_override
            ls = shm(r1, r2)
        elif variant == "V3_infonce":
            C = r1.shape[-1]
            ls = infonce(r1.reshape(-1, C), r2.reshape(-1, C))
        else:
            raise ValueError(variant)
        loss = lp + ls
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if st % 5 == 0 or st == steps - 1:
            ls_seq.append(ls.item()); lp_seq.append(lp.item())
    return ls_seq, lp_seq


def main():
    P("=" * 72)
    P("l_s 空间自监督诊断（stock24_best_ssl, seed=42）")
    P("=" * 72)
    cfg, splits, model, m_cfg, hop, dtw = build()
    graph_t = torch.from_numpy(splits.adj).float()
    lap = laplacian_eigenvectors(splits.adj, m_cfg.lape_dim)
    lap_t = torch.from_numpy(lap).float()
    x, y, tod, dow = get_batch(splits, cfg)

    P("\n[1] 原始 SHM 内部状态：")
    internal_state(model, m_cfg, x, tod, dow, lap_t, graph_t)

    P("\n[2] 短程训练轨迹（30 步）— 看 l_s 能否下降、是否牺牲 l_p：")
    for v in ["V1_orig", "V2_lowtemp", "V3_infonce"]:
        ls, lp = short_traj(cfg, splits, model, m_cfg, x, y, tod, dow, lap_t, graph_t,
                            hop, dtw, v, steps=30)
        drop = ls[0] - ls[-1]
        P(f"  {v:12s} l_s: {ls[0]:.4f} -> {ls[-1]:.4f} (drop={drop:+.4f}) | "
          f"l_p: {lp[0]:.4f} -> {lp[-1]:.4f}")
        P(f"               l_s 轨迹 = {[round(s, 4) for s in ls]}")

    P("\n[3] 判据：")
    P("  - 若 V2(低温度) 显著降 l_s → 尺度问题（H1），降温度即可修")
    P("  - 若 V3(InfoNCE) 稳定降 l_s → 换任务可行（H2 的结构化替代）")
    P("  - 若都不降且 q 熵≈lnK → 原型坍缩，需换掉 SwAV 机制")
    P("  - 注意：l_s 能降 ≠ 对价格预测有用；最终要看完整训练的 test MAE")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(_lines) + "\n")
    print("DIAG_LS_DONE")


if __name__ == "__main__":
    main()
