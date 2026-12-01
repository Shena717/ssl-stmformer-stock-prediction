"""
SSL-STMFormer model for stock prediction.
Modified from the original traffic flow prediction version.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .augment import aug_traffic_gpu
from .embedding import DataEmbedding
from .encoder import STAttentionConfig, STEncoderLayer
from .masks import long_range_mask, short_range_mask
from .multiscale import CrossScaleFusion, align_time, downsample_time
from .ssl import SpatialHeteroModel, TemporalHeteroModel


@dataclass
class SSLSTMFormerConfig:
    # Data dimensions
    num_nodes: int
    feature_dim: int = 1
    output_dim: int = 1

    # Embedding
    embed_dim: int = 64
    skip_dim: int = 256
    lape_dim: int = 8

    # Temporal windows
    input_window: int = 20
    output_window: int = 5

    # Encoder
    enc_depth: int = 3
    head_dim: int = 8
    spatial_heads_per_kind: int = 2
    temporal_heads_per_kind: int = 2
    mlp_ratio: float = 4.0
    drop: float = 0.15
    attn_drop: float = 0.05
    mask_ratio: float = 0.1

    # Static masks
    short_lambda: int = 3
    long_topk: int = 5

    # Time features
    add_time_in_day: bool = False  # 股票数据不需要一天内的时间
    add_day_in_week: bool = True  # 可以添加星期几

    # Attention strategies
    use_spatial_strategies: Sequence[str] = field(
        default_factory=lambda: ("rand", "tube", "block", "short", "long")
    )
    use_temporal_strategies: Sequence[str] = field(
        default_factory=lambda: ("rand", "tube", "block", "temp", "plain")
    )

    # SSL
    n_prototypes: int = 6
    shm_temp: float = 0.5
    aug_percent: float = 0.1
    use_ssl: bool = True
    # 阶段三改进 A：预测一致性自监督。开启后 l_s 槽位改为 pred1/pred2 一致性回归
    # （直接对齐价格回归目标），替代与价格弱相关的 SwAV 原型聚类。默认关闭，监督版零影响。
    use_consistency: bool = False
    use_thm: bool = True

    # 阶段四：多尺度时间编码。默认关闭，关闭时与基线逐位一致（可复现）。
    use_multiscale: bool = False
    ms_scales: Sequence[int] = field(default_factory=lambda: (1, 2, 4))
    ms_aggregate: str = "gate"      # gate / sum / cat
    ms_downsample: str = "stride"   # stride / avg
    ms_coarse_depth: int = 1        # 粗尺度分支 encoder 层数（轻量，防过拟合）


class SSLSTMFormer(nn.Module):
    """
    SSL-STMFormer for stock price prediction.

    The model takes historical stock data and predicts future prices.
    It uses self-supervised learning to capture spatial (stock-stock)
    and temporal (time) dependencies.
    """

    def __init__(self, cfg: SSLSTMFormerConfig):
        super().__init__()
        self.cfg = cfg

        self.embedding = DataEmbedding(
            feature_dim=cfg.feature_dim,
            embed_dim=cfg.embed_dim,
            lape_dim=cfg.lape_dim,
            add_time_in_day=cfg.add_time_in_day,
            add_day_in_week=cfg.add_day_in_week,
            dropout=cfg.drop,
            max_len=cfg.input_window,
        )

        attn_cfg = STAttentionConfig(
            embed_dim=cfg.embed_dim,
            head_dim=cfg.head_dim,
            spatial_heads_per_kind=cfg.spatial_heads_per_kind,
            temporal_heads_per_kind=cfg.temporal_heads_per_kind,
            attn_dropout=cfg.attn_drop,
            proj_dropout=cfg.drop,
            mask_ratio=cfg.mask_ratio,
            use_spatial_strategies=cfg.use_spatial_strategies,
            use_temporal_strategies=cfg.use_temporal_strategies,
        )
        self.encoder_blocks = nn.ModuleList([
            STEncoderLayer(attn_cfg, mlp_ratio=cfg.mlp_ratio, dropout=cfg.drop)
            for _ in range(cfg.enc_depth)
        ])

        self.skip_convs = nn.ModuleList([
            nn.Conv2d(cfg.embed_dim, cfg.skip_dim, kernel_size=1)
            for _ in range(cfg.enc_depth)
        ])
        self.end_conv1 = nn.Conv2d(cfg.input_window, cfg.output_window,
                                   kernel_size=1, bias=True)
        self.end_conv2 = nn.Conv2d(cfg.skip_dim, cfg.output_dim,
                                   kernel_size=1, bias=True)

        #阶段四：多尺度分支
        # 尺度 1x 直接复用上面的 encoder_blocks / skip_convs（可复现关键）。
        # 粗尺度各自建独立轻量 encoder；embedding 与主尺度共享（同一 value/pos/lap 投影）。
        self.ms_scales = tuple(int(s) for s in cfg.ms_scales) if cfg.use_multiscale else (1,)
        self.use_multiscale = bool(cfg.use_multiscale)
        self.ms_downsample = cfg.ms_downsample
        if self.use_multiscale:
            coarse = [s for s in self.ms_scales if s > 1]
            self.ms_encoder_blocks = nn.ModuleDict({
                str(s): nn.ModuleList([
                    STEncoderLayer(attn_cfg, mlp_ratio=cfg.mlp_ratio, dropout=cfg.drop)
                    for _ in range(cfg.ms_coarse_depth)
                ]) for s in coarse
            })
            self.ms_skip_convs = nn.ModuleDict({
                str(s): nn.ModuleList([
                    nn.Conv2d(cfg.embed_dim, cfg.skip_dim, kernel_size=1)
                    for _ in range(cfg.ms_coarse_depth)
                ]) for s in coarse
            })
            self.ms_fusion = CrossScaleFusion(cfg.skip_dim, len(self.ms_scales), cfg.ms_aggregate)

        if cfg.use_ssl:
            self.shm = SpatialHeteroModel(cfg.skip_dim, cfg.n_prototypes, cfg.shm_temp)
            self.thm = TemporalHeteroModel(cfg.skip_dim, cfg.num_nodes)

        # Static masks (filled by set_static_masks)
        self.register_buffer("short_mask", torch.empty(0))
        self.register_buffer("long_mask", torch.empty(0))

    def set_static_masks(self, hop_mx, dtw_mask=None) -> None:
        """Set the precomputed hop and DTW masks."""
        sm = short_range_mask(hop_mx, self.cfg.short_lambda)
        self.short_mask = torch.as_tensor(sm, dtype=torch.float32)

        if dtw_mask is None:
            dtw_mask = torch.eye(self.cfg.num_nodes).numpy()
        lm = long_range_mask(dtw_mask)
        self.long_mask = torch.as_tensor(lm, dtype=torch.float32)

    def _encode_with(
            self,
            x: torch.Tensor,
            lap_mx: torch.Tensor,
            time_in_day: Optional[torch.Tensor],
            day_in_week: Optional[torch.Tensor],
            blocks,
            skip_convs,
    ) -> torch.Tensor:
        """单尺度编码核心。与阶段四之前的实现逐位一致，保证可复现。"""
        h = self.embedding(x, lap_mx, time_in_day, day_in_week)
        skip = torch.zeros(h.size(0), h.size(1), h.size(2), self.cfg.skip_dim,
                           device=h.device)

        for i, block in enumerate(blocks):
            h = block(h, self.short_mask.to(h.device), self.long_mask.to(h.device))
            # (B, T, N, D) -> (B, D, N, T) for Conv2d
            sk = skip_convs[i](h.permute(0, 3, 2, 1))
            skip = skip + sk.permute(0, 3, 2, 1)

        return skip

    def encode(
            self,
            x: torch.Tensor,
            lap_mx: torch.Tensor,
            time_in_day: Optional[torch.Tensor] = None,
            day_in_week: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.use_multiscale:
            return self._encode_with(x, lap_mx, time_in_day, day_in_week,
                                     self.encoder_blocks, self.skip_convs)

        t = x.shape[1]
        feats = []
        for s in self.ms_scales:
            if s == 1:
                xs, tod, dow = x, time_in_day, day_in_week
                blocks, convs = self.encoder_blocks, self.skip_convs
            else:
                xs = downsample_time(x, s, self.ms_downsample)
                # 时间特征按相同 stride 下采样（默认 stride 模式，语义对齐）
                tod = time_in_day[:, ::s] if time_in_day is not None else None
                dow = day_in_week[:, ::s] if day_in_week is not None else None
                blocks, convs = self.ms_encoder_blocks[str(s)], self.ms_skip_convs[str(s)]
            fs = self._encode_with(xs, lap_mx, tod, dow, blocks, convs)
            fs = align_time(fs, t)  # (B, T, N, skip_dim)
            feats.append(fs)
        return self.ms_fusion(feats)

    def predict(self, hidden: torch.Tensor) -> torch.Tensor:
        x = F.relu(hidden.permute(0, 1, 3, 2))  # (B, T, skip_dim, N)
        x = self.end_conv1(x)  # (B, T', skip_dim, N)
        x = F.relu(x.permute(0, 2, 1, 3))  # (B, skip_dim, T', N)
        x = self.end_conv2(x)  # (B, output_dim, T', N)
        return x.permute(0, 2, 3, 1)  # (B, T', N, output_dim)
    def forward(
            self,
            x: torch.Tensor,
            graph: torch.Tensor,
            lap_mx: torch.Tensor,
            time_in_day: Optional[torch.Tensor] = None,
            day_in_week: Optional[torch.Tensor] = None,
            augment: bool = True,
    ):
        repr1 = self.encode(x, lap_mx, time_in_day, day_in_week)
        pred = self.predict(repr1)

        if not augment or not self.training or not self.cfg.use_ssl:
            # 纯监督 baseline：不做增强视图的二次编码，避免无谓算力与数值噪声
            return repr1, repr1, pred

        with torch.no_grad():
            t_sim_mx = self._temporal_sim(repr1)
            x_aug = aug_traffic_gpu(t_sim_mx, x, percent=self.cfg.aug_percent)

        repr2 = self.encode(x_aug, lap_mx, time_in_day, day_in_week)
        return repr1, repr2, pred

    @staticmethod
    def _temporal_sim(repr1: torch.Tensor) -> torch.Tensor:
        b, t, n, c = repr1.shape
        norm = F.normalize(repr1, dim=-1, eps=1e-6)
        mean_t = norm.mean(dim=1, keepdim=True)
        sim = (norm * mean_t).sum(dim=-1)
        sim = torch.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)
        sim = sim.permute(1, 0, 2)
        return torch.softmax(sim, dim=0)
    def compute_losses(
            self,
            repr1: torch.Tensor,
            repr2: torch.Tensor,
            pred: torch.Tensor,
            target: torch.Tensor,
    ):
        # Prediction loss: MAE on the target
        l_p = F.l1_loss(pred, target[..., :self.cfg.output_dim])

        if not self.cfg.use_ssl:
            zero = torch.zeros((), device=pred.device)
            return l_p, zero, zero
        if getattr(self.cfg, "use_consistency", False):
            # 改进 A：预测一致性。把增强视图表示过同一个预测头，约束两个视图的
            # 预测一致。与 SwAV 聚类不同，该损失直接作用在价格预测空间，与 l_p
            # 同向，缓解"表示层 SSL 与价格回归弱相关"的问题。
            # pred2 与 pred1 共享 predict 头（权重 tying），梯度经 repr2 回传到 encoder。
            pred2 = self.predict(repr2)
            # 用 SmoothL1 而非纯 MSE：对增强带来的合理偏差更稳健，避免少数大值主导。
            # 与 l_p 同空间、同量级 => 等权训练不再产生有害的梯度竞争。
            l_s = F.smooth_l1_loss(pred, pred2)
        else:
            l_s = self.shm(repr1, repr2)

        # 时间鉴别器开关：诊断表明 l_t 也作用在中间表示、与价格弱相关且拖累预测。
        # 方案 A 默认关闭（use_thm=false），做纯预测一致性；可用 --set 打开做消融。
        if getattr(self.cfg, "use_thm", True):
            l_t = self.thm(repr1, repr2)
        else:
            l_t = pred.new_zeros(())

        return l_p, l_s, l_t