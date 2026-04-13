"""
时间编码模块: 为 patch-level 视频特征注入时序位置信息。

支持两种编码方式:
  1. learnable — 可学习时间嵌入 (CLIP4Clip / X-CLIP 风格)
  2. seqTransf — 时间 Transformer (Cap4Video / CLIP4Clip seqTransf 风格)

用法:
  在 AGCModel.forward() 中, 对 (B, F, P, h) 的帧结构化特征注入时间编码后,
  展平为 (B, F*P, h) 再送入 Q-Former。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableTemporalEmbedding(nn.Module):
    """
    可学习时间嵌入: 为每个帧位置学习一个 embedding 向量,
    同一帧的所有 patch token 共享该帧的时间嵌入。

    参考: CLIP4Clip (seqLSTM/seqTransf 中的 frame_position_embeddings)
    """

    def __init__(self, max_frames: int, feature_dim: int):
        super().__init__()
        self.temporal_embedding = nn.Embedding(max_frames, feature_dim)
        # 初始化为较小值，避免破坏预训练特征空间
        nn.init.normal_(self.temporal_embedding.weight, std=0.02)

    def forward(self, x: torch.Tensor, num_frames: int = None) -> torch.Tensor:
        """
        Args:
            x: (B, F, P, h) — 帧结构化视频特征
            num_frames: 实际帧数 (可选, 默认用 x.size(1))
        Returns:
            x: (B, F, P, h) — 注入时间编码后的特征
        """
        F_frames = x.size(1)
        if num_frames is None:
            num_frames = F_frames

        # (F,) → (F, h) → (1, F, 1, h) 广播到所有 batch 和 patch
        position_ids = torch.arange(F_frames, device=x.device)
        temporal_emb = self.temporal_embedding(position_ids)  # (F, h)
        temporal_emb = temporal_emb.unsqueeze(0).unsqueeze(2)  # (1, F, 1, h)

        return x + temporal_emb


class TemporalTransformerBlock(nn.Module):
    """时间 Transformer 单层: Self-Attention + FFN, 用于帧级时序建模。"""

    def __init__(self, feature_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(feature_dim)
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, feature_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, F, h)
        Returns:
            x: (B, F, h)
        """
        residual = x
        sa_out, _ = self.self_attn(x, x, x)
        x = self.norm1(residual + self.dropout(sa_out))

        residual = x
        x = self.norm2(residual + self.ffn(x))
        return x


class TemporalTransformer(nn.Module):
    """
    时间 Transformer 编码器 (Cap4Video / CLIP4Clip seqTransf 风格):
      1. 对每帧做空间平均池化得到帧级特征 (B, F, h)
      2. 加可学习帧位置嵌入
      3. 通过 L 层 Transformer 编码帧间关系
      4. 残差连接: 将时间增强后的帧级特征广播回每个 patch

    与 CLIP4Clip 的区别: CLIP4Clip 在帧级 CLS token 上操作;
    本模块在 patch 均值上操作后广播回所有 patch, 适配 patch-level 特征。
    """

    def __init__(
        self,
        max_frames: int,
        feature_dim: int,
        num_layers: int = 2,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.frame_position_embeddings = nn.Embedding(max_frames, feature_dim)
        nn.init.normal_(self.frame_position_embeddings.weight, std=0.02)

        self.layers = nn.ModuleList([
            TemporalTransformerBlock(feature_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: (B, F, P, h) — 帧结构化视频特征
            frame_mask: (B, F) — 帧级掩码, 1=valid, 0=pad (当前未在attention中使用)
        Returns:
            x: (B, F, P, h) — 时间增强后的特征
        """
        B, F_frames, P, h = x.shape

        # Step 1: 帧级空间平均池化 → (B, F, h)
        frame_feats = x.mean(dim=2)  # (B, F, h)

        # Step 2: 加帧位置嵌入
        position_ids = torch.arange(F_frames, device=x.device)
        pos_emb = self.frame_position_embeddings(position_ids)  # (F, h)
        frame_feats = frame_feats + pos_emb.unsqueeze(0)  # (B, F, h)

        # Step 3: 多层 Transformer
        frame_feats_original = frame_feats
        for layer in self.layers:
            frame_feats = layer(frame_feats)
        frame_feats = self.norm(frame_feats)

        # Step 4: 残差连接 (CLIP4Clip 风格)
        frame_feats = frame_feats + frame_feats_original  # (B, F, h)

        # Step 5: 广播回 patch 维度 → (B, F, 1, h) + (B, F, P, h)
        temporal_delta = frame_feats.unsqueeze(2)  # (B, F, 1, h)
        x = x + temporal_delta

        return x


def build_temporal_encoder(temporal_type: str, cfg: dict):
    """
    根据配置构建时间编码模块。

    Args:
        temporal_type: "learnable" | "seqTransf" | "none"
        cfg: agc 配置字典
    Returns:
        temporal_encoder: nn.Module 或 None
    """
    feature_dim = cfg.get("feature_dim", 512)
    max_frames = cfg.get("max_frames", 12)

    if temporal_type == "learnable":
        return LearnableTemporalEmbedding(
            max_frames=max_frames,
            feature_dim=feature_dim,
        )
    elif temporal_type == "seqTransf":
        return TemporalTransformer(
            max_frames=max_frames,
            feature_dim=feature_dim,
            num_layers=cfg.get("temporal_transformer_layers", 2),
            num_heads=cfg.get("temporal_transformer_heads", 8),
            ffn_dim=cfg.get("temporal_transformer_ffn_dim", 2048),
            dropout=cfg.get("dropout", 0.1),
        )
    elif temporal_type == "none" or temporal_type is None:
        return None
    else:
        raise ValueError(f"Unknown temporal_encoding type: {temporal_type}")
