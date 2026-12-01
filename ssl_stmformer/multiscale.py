from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def downsample_time(x: torch.Tensor, scale: int, mode: str = "stride") -> torch.Tensor:
    if scale <= 1:
        return x
    if mode == "stride":
        return x[:, ::scale, :, :]
    if mode == "avg":
        b, t, n, f = x.shape
        t_pad = int(torch.tensor(t).item())
        pad = (scale - t_pad % scale) % scale
        if pad:
            x = F.pad(x, (0, 0, 0, 0, 0, pad))  # pad time dim
        b, t2, n, f = x.shape
        # 折叠成 (B, T'/scale, scale, N, F) 再对 scale 维求均值
        x = x.reshape(b, t2 // scale, scale, n, f).mean(dim=2)
        return x
    raise ValueError(f"Unknown downsample mode: {mode}")


def align_time(x: torch.Tensor, target_t: int) -> torch.Tensor:
    """把 (B, T, N, D) 的时间维线性插值到 target_t。"""
    t = x.shape[1]
    if t == target_t:
        return x
    # F.interpolate 需要 (B, D, T) 形状；把 N 并进 batch
    b, _, n, d = x.shape
    y = x.permute(0, 3, 2, 1).reshape(b * n, d, t)
    y = F.interpolate(y, size=target_t, mode="linear", align_corners=False)
    y = y.reshape(b, d, n, target_t).permute(0, 3, 2, 1)
    return y.contiguous()


class CrossScaleFusion(nn.Module):
    def __init__(self, embed_dim: int, n_scales: int, mode: str = "gate"):
        super().__init__()
        self.mode = mode
        self.n_scales = n_scales
        if mode == "cat":
            self.proj = nn.Linear(embed_dim * n_scales, embed_dim)
        elif mode == "gate":
            self.gate_logits = nn.Parameter(torch.zeros(n_scales))
        elif mode != "sum":
            raise ValueError(f"Unknown aggregate mode: {mode}")

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        assert len(feats) == self.n_scales
        if self.mode == "sum":
            return sum(feats) / self.n_scales
        if self.mode == "cat":
            return self.proj(torch.cat(feats, dim=-1))
        # gate
        w = torch.softmax(self.gate_logits, dim=0)
        out = None
        for i, f in enumerate(feats):
            out = w[i] * f if out is None else out + w[i] * f
        return out
