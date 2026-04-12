"""
预提取 CLIP ViT 视觉特征: 从 MSR-VTT 视频中均匀采样帧，
通过 CLIP ViT 提取 patch-level token 特征并保存为 .pt 文件。

用法:
    python data/extract_features.py --config configs/default_agc.yaml [--device cuda]
"""
import argparse
import os
import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm

if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import CLIPModel, CLIPProcessor


def extract_frames(video_path: str, num_frames: int = 12):
    """从视频中均匀采样 num_frames 帧，返回 RGB numpy 数组列表。"""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []

    indices = np.linspace(0, max(total - 1, 0), num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    cap.release()

    # 不足则重复最后一帧
    if len(frames) == 0:
        return []
    while len(frames) < num_frames:
        frames.append(frames[-1])

    return frames[:num_frames]


@torch.no_grad()
def extract_and_save(video_dir, output_dir, model_name, num_frames=12, device="cuda"):
    """批量提取所有视频的 CLIP ViT patch token 特征。"""
    print(f"Loading CLIP model: {model_name} ...")
    processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
    model = CLIPModel.from_pretrained(model_name, local_files_only=True).to(device)
    model.eval()

    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_files = sorted(video_dir.glob("*.mp4"))
    print(f"Found {len(video_files)} videos in {video_dir}")

    skipped = 0
    failed = 0

    for video_path in tqdm(video_files, desc="Extracting features"):
        vid = video_path.stem
        output_path = output_dir / f"{vid}.pt"
        if output_path.exists():
            skipped += 1
            continue

        frames = extract_frames(str(video_path), num_frames)
        if len(frames) == 0:
            print(f"  WARNING: No frames from {vid}, skipping")
            failed += 1
            continue

        # CLIP 预处理
        inputs = processor(images=frames, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)  # (F, 3, 224, 224)

        # ViT 前向: 提取 patch token 特征
        vision_outputs = model.vision_model(pixel_values=pixel_values)
        hidden = vision_outputs.last_hidden_state  # (F, 50, 768) — 1 CLS + 49 patches

        # 投影到 CLIP 共享空间 (512-dim)
        projected = model.visual_projection(hidden)  # (F, 50, 512)

        # 展平为 (F*50, 512)
        features = projected.reshape(-1, projected.size(-1))  # (n, h)

        # 保存为 float16 节省空间
        torch.save(features.cpu().half(), output_path)

    print(f"Done. Skipped {skipped} (already exist), Failed {failed}")
    print(f"Features saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Extract CLIP ViT features from MSR-VTT videos")
    parser.add_argument("--config", type=str, default="configs/default_agc.yaml")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    import yaml
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    extract_and_save(
        video_dir=cfg["data"]["video_dir"],
        output_dir=cfg["data"]["frame_feat_dir"],
        model_name=cfg["encoder"]["name"],
        num_frames=cfg["data"]["num_frames"],
        device=args.device,
    )


if __name__ == "__main__":
    main()
