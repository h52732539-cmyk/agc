"""
AGC Dataset: 加载预提取的 CLIP 视觉特征 + GT caption 文本。
"""
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Tuple


class AGCDataset(Dataset):
    """
    训练/验证数据集。
    每条样本: (video_id, caption_text, frame_features)
    """

    def __init__(self, pairs: List[Tuple[str, str]], frame_feat_dir: str):
        self.pairs = pairs
        self.frame_feat_dir = Path(frame_feat_dir)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        vid, caption = self.pairs[idx]
        feat_path = self.frame_feat_dir / f"{vid}.pt"
        features = torch.load(feat_path, weights_only=True).float()  # (n, h)
        return vid, caption, features


class AGCEvalVideoDataset(Dataset):
    """评估用: 按 video_id 索引，返回视频特征。"""

    def __init__(self, video_ids: List[str], frame_feat_dir: str):
        self.video_ids = video_ids
        self.frame_feat_dir = Path(frame_feat_dir)

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        vid = self.video_ids[idx]
        feat_path = self.frame_feat_dir / f"{vid}.pt"
        features = torch.load(feat_path, weights_only=True).float()
        return vid, features


def agc_collate_fn(batch):
    """
    训练 collate: 处理可能不等长的视频特征。
    Returns:
        video_ids: List[str]
        captions: List[str]
        features: (B, n_max, h) padded
        mask: (B, n_max) — 1=valid, 0=pad
    """
    video_ids = [b[0] for b in batch]
    captions = [b[1] for b in batch]
    feat_list = [b[2] for b in batch]

    lengths = [f.size(0) for f in feat_list]
    n_max = max(lengths)
    h = feat_list[0].size(1)
    B = len(feat_list)

    padded = torch.zeros(B, n_max, h)
    mask = torch.zeros(B, n_max)
    for i, f in enumerate(feat_list):
        n = f.size(0)
        padded[i, :n] = f
        mask[i, :n] = 1.0

    return video_ids, captions, padded, mask


def eval_video_collate_fn(batch):
    """评估 collate: 返回视频特征。"""
    video_ids = [b[0] for b in batch]
    feat_list = [b[1] for b in batch]

    lengths = [f.size(0) for f in feat_list]
    n_max = max(lengths)
    h = feat_list[0].size(1)
    B = len(feat_list)

    padded = torch.zeros(B, n_max, h)
    mask = torch.zeros(B, n_max)
    for i, f in enumerate(feat_list):
        n = f.size(0)
        padded[i, :n] = f
        mask[i, :n] = 1.0

    return video_ids, padded, mask
