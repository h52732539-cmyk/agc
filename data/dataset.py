"""
AGC Dataset: 加载预提取的 CLIP 视觉特征 + GT caption 文本。

特征格式:
  - 新格式 (v2): (F, P, h) — F 帧, P=50 patches/帧, h=512
  - 旧格式 (v1): (n, h)   — n=F*P 打平, h=512
  加载时自动检测并统一转为三维格式。
"""
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Tuple


def _load_features(feat_path: str, patches_per_frame: int = 50) -> torch.Tensor:
    """加载特征文件，自动兼容 v1 (2D) 和 v2 (3D) 格式。

    Returns:
        features: (F, P, h) — 三维帧结构化特征
    """
    features = torch.load(feat_path, weights_only=True).float()
    if features.dim() == 2:
        # v1 旧格式: (n, h) → reshape 为 (F, P, h)
        n, h = features.shape
        F_frames = n // patches_per_frame
        features = features[:F_frames * patches_per_frame].reshape(F_frames, patches_per_frame, h)
    # v2 新格式: 已经是 (F, P, h)
    return features


class AGCDataset(Dataset):
    """
    训练/验证数据集。
    每条样本: (video_id, caption_text, frame_features)
    """

    def __init__(self, pairs: List[Tuple[str, str]], frame_feat_dir: str,
                 patches_per_frame: int = 50):
        self.pairs = pairs
        self.frame_feat_dir = Path(frame_feat_dir)
        self.patches_per_frame = patches_per_frame

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        vid, caption = self.pairs[idx]
        feat_path = self.frame_feat_dir / f"{vid}.pt"
        features = _load_features(str(feat_path), self.patches_per_frame)  # (F, P, h)
        return vid, caption, features


class AGCEvalVideoDataset(Dataset):
    """评估用: 按 video_id 索引，返回视频特征。"""

    def __init__(self, video_ids: List[str], frame_feat_dir: str,
                 patches_per_frame: int = 50):
        self.video_ids = video_ids
        self.frame_feat_dir = Path(frame_feat_dir)
        self.patches_per_frame = patches_per_frame

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        vid = self.video_ids[idx]
        feat_path = self.frame_feat_dir / f"{vid}.pt"
        features = _load_features(str(feat_path), self.patches_per_frame)  # (F, P, h)
        return vid, features


def agc_collate_fn(batch):
    """
    训练 collate: 处理可能不等帧数的视频特征。
    Returns:
        video_ids: List[str]
        captions: List[str]
        features: (B, F_max, P, h) padded
        mask: (B, F_max) — 帧级掩码, 1=valid, 0=pad
    """
    video_ids = [b[0] for b in batch]
    captions = [b[1] for b in batch]
    feat_list = [b[2] for b in batch]  # list of (F_i, P, h)

    num_frames_list = [f.size(0) for f in feat_list]
    F_max = max(num_frames_list)
    P = feat_list[0].size(1)
    h = feat_list[0].size(2)
    B = len(feat_list)

    padded = torch.zeros(B, F_max, P, h)
    mask = torch.zeros(B, F_max)
    for i, f in enumerate(feat_list):
        nf = f.size(0)
        padded[i, :nf] = f
        mask[i, :nf] = 1.0

    return video_ids, captions, padded, mask


def eval_video_collate_fn(batch):
    """评估 collate: 返回视频特征。"""
    video_ids = [b[0] for b in batch]
    feat_list = [b[1] for b in batch]  # list of (F_i, P, h)

    num_frames_list = [f.size(0) for f in feat_list]
    F_max = max(num_frames_list)
    P = feat_list[0].size(1)
    h = feat_list[0].size(2)
    B = len(feat_list)

    padded = torch.zeros(B, F_max, P, h)
    mask = torch.zeros(B, F_max)
    for i, f in enumerate(feat_list):
        nf = f.size(0)
        padded[i, :nf] = f
        mask[i, :nf] = 1.0

    return video_ids, padded, mask
