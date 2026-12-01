from __future__ import annotations

import torch


def aug_traffic_gpu(t_sim_mx: torch.Tensor, flow_data: torch.Tensor,
                    percent: float = 0.1) -> torch.Tensor:

    if percent <= 0:
        return flow_data

    sim = torch.nan_to_num(t_sim_mx, nan=0.0, posinf=1.0, neginf=0.0)
    sim = sim.permute(1, 0, 2)  # (B, T, N)
    weight = (1.0 - sim).clamp_min(0.0)

    # Normalize so expected mask fraction == percent
    sample_mean = weight.mean(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    drop_prob = (weight / sample_mean * percent).clamp_max(1.0)
    keep = (torch.rand_like(drop_prob) > drop_prob).float().unsqueeze(-1)

    return flow_data * keep
