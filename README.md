# AGC — Adaptive Granularity Clustering

基于 **Q-Former 范式**的视频-文本细粒度检索系统。通过可学习的伪查询（Pseudo Queries）经多层交叉注意力从视频帧中聚合语义信息，生成 $m$ 个连续多向量表示，配合 ColBERT 风格的 MaxSim 匹配完成跨模态检索。

评测数据集：**MSR-VTT**（文本→视频检索，R@1 / R@5 / R@10 / MdR / MnR）

---

## 目录

1. [架构概览](#架构概览)
2. [代码结构](#代码结构)
3. [环境配置](#环境配置)
4. [数据准备](#数据准备)
5. [特征提取](#特征提取)
6. [训练](#训练)
7. [评估](#评估)
8. [超参搜索](#超参搜索)
9. [配置文件说明](#配置文件说明)
10. [监控与失效分析](#监控与失效分析)

---

## 架构概览

```
视频帧特征 X (F×P×h)       ← F帧, P=50 patches/帧, h=512
       │
       ▼
  时间编码 (Temporal Encoding)  ← 可学习嵌入 / 时间Transformer / none
       │
       ▼
  展平为 (F×P, h)
       │
       ▼
  AttentionPool ──→ 全局摘要 x̄ (h)
       │
       ▼
  元查询条件化: M̃ = M + x̄    ← 可学习元查询 M (m×h)
       │
       ▼
  ┌────────────────────────────┐
  │  QFormerBlock × L 层        │
  │  Self-Attn → Cross-Attn → FFN │
  └────────────────────────────┘
       │
       ▼
  视频多向量表示 C (m×h)
       │
       ▼
  MaxSim( C, 文本Token T ) ──→ InfoNCE + Lattn_div 损失
```

### 核心设计要点

| 组件 | 作用 |
|------|------|
| `TemporalEncoding` | 为 patch-level 特征注入帧级时序位置信息，支持可学习嵌入或时间 Transformer |
| `AttentionPool` | 将变长视频帧序列聚合为单一全局摘要，用于条件化元查询 |
| `QFormerBlock` | Self-Attn 维持伪查询多样性；Cross-Attn 从视频帧提取细粒度信息 |
| `MaxSim` | ColBERT 思想：每个文本 Token 找最相似的视频伪查询后求和得总分 |
| `attention_diversity_loss` | 约束跨注意力权重矩阵 $AA^T \approx I$，防止伪查询全局坍缩 |
| CLIP Text Encoder | **完全冻结**，提供 Token 级文本特征用于 MaxSim 匹配 |

---

## 代码结构

```
agc/
├── train.py                  # 训练主循环（AMP / checkpoint / 监控）
├── evaluate.py               # 离线评估（预计算视频表示 + R@K 指标）
├── hpsearch.py               # 超参数网格搜索
├── failure_analysis.py       # 失效分析（得分间距 / 伪查询利用率等）
├── monitor.py                # 训练健康度监控工具
├── pipeline.md               # 架构详解（数学推导）
├── requirements.txt          # 项目依赖
├── configs/
│   └── default_agc.yaml      # 默认超参数配置
├── models/
│   ├── agc_module.py         # AGCModel 网络主体（时间编码 + Q-Former 流水线）
│   ├── temporal.py           # 时间编码模块（可学习嵌入 / 时间 Transformer）
│   ├── clip_encoder.py       # 冻结 CLIP 文本编码器
│   └── losses.py             # MaxSim / InfoNCE / 注意力多样性损失
├── data/
│   ├── dataset.py            # AGCDataset / collate_fn
│   └── extract_features.py   # 预提取 CLIP 视觉特征（需 opencv）
├── checkpoints/              # 训练保存的权重文件
│   ├── best.pt               # 验证集最优 checkpoint
│   └── latest.pt             # 最新 checkpoint
└── logs/                     # 评估日志（JSON 格式）
```

---

## 环境配置

### 推荐环境

- **操作系统**: Linux
- **Python**: 3.11.x
- **CUDA**: 12.6
- **Conda 环境**: `omnicolpress`（或参照下方手动安装）

### 使用 omnicolpress 环境（推荐）

```bash
conda activate omnicolpress

# omnicolpress 中未预装 opencv，需额外安装（用于视频特征提取）
pip install opencv-python>=4.8.0
```

### 手动创建新环境

```bash
conda create -n agc python=3.11 -y
conda activate agc

# 安装 PyTorch (CUDA 12.6)
pip install torch==2.9.0+cu126 torchvision==0.24.0+cu126 \
    --index-url https://download.pytorch.org/whl/cu126

# 安装其余依赖
pip install -r requirements.txt
```

> **注意**：`omnicolpress` 中已包含 `flash_attn`、`deepspeed`、`librosa` 等本项目**不需要**的库，直接使用该环境不会影响运行，但建议在新环境中按 `requirements.txt` 精简安装以避免依赖冲突。

### CLIP 模型下载

本项目使用 `openai/clip-vit-base-patch32`，需提前下载到本地（国内可用 HF 镜像）：

```bash
export HF_ENDPOINT=https://hf-mirror.com

python -c "
from transformers import CLIPModel, CLIPTokenizer, CLIPProcessor
CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
print('CLIP 模型下载完成')
"
```

模型默认缓存到 `~/.cache/huggingface/hub/`。脚本中使用 `local_files_only=True`，确保无网环境也可运行。

---

## 数据准备

### MSR-VTT 数据集

本项目使用 [MSR-VTT](https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/) 数据集。

#### 目录结构

确保数据按如下结构组织（路径需与 `configs/default_agc.yaml` 中一致）：

```
MSRVTT/
├── annotation/
│   └── MSR_VTT.json          # GT 标注文件（含 video_id → caption 映射）
└── videos/
    └── all/                  # 所有视频文件（video0.mp4 … video9999.mp4）
```

#### 数据集划分

代码内置了固定划分策略（对应 `split` 配置），无需手动划分：

| 集合 | Video ID 范围 | 数量 |
|------|-------------|------|
| train | video0 – video6512 | 6513 |
| val   | video6513 – video7009 | 497 |
| test  | video7010 – video9999 | 2990 |

---

## 特征提取

训练前须将所有视频帧编码为 CLIP 视觉特征（`.pt` 文件），**仅需运行一次**：

```bash
cd agc/
python data/extract_features.py --config configs/default_agc.yaml --device cuda
```

**输出**：每个视频生成一个 `<video_id>.pt` 文件，形状为 `(F, 50, 512)`（`F = num_frames`，50 = 1 CLS + 49 patches）。保留帧结构以支持时间编码。

> **旧版兼容**：旧版特征格式 `(n, 512)`（`n = F*50` 打平）可自动检测并转换，无需重新提取。但建议重新运行提取以获得标准三维格式。

**配置路径**（`configs/default_agc.yaml`）：

```yaml
data:
  video_dir: "/path/to/MSRVTT/videos/all"
  frame_feat_dir: "/path/to/output/msrvtt_clip_frames"  # 特征保存目录
  num_frames: 12                                          # 每视频均匀采样帧数
```

特征以 `float16` 格式保存以节省磁盘空间，加载时自动转为 `float32`。

---

## 训练

### 基础训练

```bash
cd agc/
python train.py --config configs/default_agc.yaml --device cuda
```

### 常用参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `--config` | 配置文件路径 | `configs/default_agc.yaml` |
| `--device` | 计算设备 | `cuda` / `cpu` |
| `--resume` | 从 checkpoint 继续训练 | `checkpoints/latest.pt` |
| `--overrides` | 动态覆盖配置项（分号分隔） | `'training.lr=3e-5;loss.beta_attn_div=0.05'` |
| `--run_name` | 本次运行名称（checkpoint 前缀） | `exp_r32_lr3e-5` |

### 示例：从断点继续 + 调整超参

```bash
python train.py \
    --config configs/default_agc.yaml \
    --resume checkpoints/latest.pt \
    --overrides 'training.lr=3e-5;loss.beta_attn_div=0.05;agc.num_pseudo_queries=16' \
    --device cuda
```

### 训练输出

- `checkpoints/best.pt` — 验证集 R@1 最优权重
- `checkpoints/latest.pt` — 最近一个 epoch 权重
- 控制台每 epoch 输出：训练 loss、验证 loss、R@1/R@5/R@10/MdR/MnR
- 每隔 `monitor.failure_analysis_every_n_epochs` 个 epoch 触发失效分析

---

## 评估

在独立测试集/验证集上评估已训练模型：

```bash
cd agc/
python evaluate.py \
    --config configs/default_agc.yaml \
    --checkpoint checkpoints/best.pt \
    --device cuda
```

### 常用参数

| 参数 | 说明 |
|------|------|
| `--config` | 配置文件路径 |
| `--checkpoint` | 模型权重路径（默认 `checkpoints/best.pt`） |
| `--split` | 评估集合（`val` / `test`，默认 `test`） |
| `--device` | 计算设备 |

评估结果以 JSON 格式保存至 `logs/eval_<split>_<timestamp>.json`，示例：

```json
{
  "split": "test",
  "R@1": 23.8,
  "R@5": 52.1,
  "R@10": 66.7,
  "MdR": 7.0,
  "MnR": 42.3
}
```

---

## 超参搜索

对关键超参数进行自动网格搜索：

```bash
cd agc/
python hpsearch.py --config configs/default_agc.yaml --device cuda
```

### 搜索维度

| 超参 | 搜索范围 | 说明 |
|------|----------|------|
| `loss.beta_attn_div` | `[0.01, 0.05, 0.1, 0.2]` | 注意力多样性损失权重 |
| `agc.num_qformer_layers` | `[2, 4, 6]` | Q-Former 层数 |
| `training.lr` | `[3e-5, 5e-5, 1e-4]` | 学习率 |
| `loss.label_smoothing` | `[0.0, 0.1]` | 标签平滑 |
| `agc.num_pseudo_queries` | `[16, 32]` | 伪查询数量 |
| `agc.temporal_encoding` | `["none", "learnable", "seqTransf"]` | 时间编码方式 |

搜索结果保存至 `logs/hpsearch_<timestamp>.json`，按 val R@1 排序。

加入 `--dry-run` 可预览搜索组合数量而不实际运行训练：

```bash
python hpsearch.py --dry-run
```

---

## 配置文件说明

默认配置位于 `configs/default_agc.yaml`：

```yaml
encoder:
  name: "openai/clip-vit-base-patch32"  # CLIP 模型名称
  feature_dim: 512                       # CLIP 投影维度
  max_token_length: 77                   # 文本最大 Token 长度

data:
  msrvtt_json: "/path/to/MSR_VTT.json"  # GT 标注文件路径
  video_dir: "/path/to/videos/all"       # 视频目录
  frame_feat_dir: "/path/to/features"    # 预提取特征目录
  num_frames: 12                         # 每视频采样帧数

split:
  train_end: 6513    # train: [0, train_end)
  val_end: 7010      # val: [train_end, val_end)，test: [val_end, 10000)

agc:
  num_pseudo_queries: 32    # 伪查询数量 m
  num_qformer_layers: 4     # Q-Former 层数 L
  num_heads: 8              # 多头注意力头数
  ffn_dim: 2048             # FFN 隐层维度
  dropout: 0.1
  temporal_encoding: "learnable"  # 时间编码: "none" | "learnable" | "seqTransf"
  max_frames: 12                  # 最大帧数
  temporal_transformer_layers: 2  # seqTransf 层数 (仅 seqTransf 模式)
  temporal_transformer_heads: 8   # seqTransf 注意力头数
  temporal_transformer_ffn_dim: 2048  # seqTransf FFN 维度

loss:
  temperature_init: 0.07    # logit_scale 初始温度
  beta_attn_div: 0.1        # 注意力多样性损失权重 β
  label_smoothing: 0.1      # InfoNCE 标签平滑
  logit_scale_max: 20.0     # 温度缩放上限（防梯度爆炸）

training:
  epochs: 30
  batch_size: 32
  lr: 5.0e-5
  weight_decay: 0.01
  early_stop_patience: 5    # 验证集 R@1 连续不提升的最大 epoch 数
  warmup_ratio: 0.1         # 学习率 warmup 占总步数比例
  gradient_clip: 1.0        # 梯度裁剪范数
  fp16: true                # 开启自动混合精度（AMP）
  seed: 42
  num_workers: 4

monitor:
  check_every_n_epochs: 1           # 每 N epoch 输出伪查询健康度
  failure_analysis_every_n_epochs: 5  # 每 N epoch 触发失效分析
```

---

## 监控与失效分析

### 训练期间监控指标

每个 epoch 结束后自动输出（由 `monitor.py` 驱动）：

| 指标 | 含义 | 健康范围 |
|------|------|---------|
| `cos_mean` | 伪查询输出特征的两两余弦相似度均值 | 越低越好（< 0.3 为佳） |
| `effective_rank` | 密码本有效秩 | 越高越好（接近 m） |
| `attn_overlap` | 交叉注意力权重重叠度 | 越低越好 |

### 失效分析

每隔 `failure_analysis_every_n_epochs` 个 epoch 触发（由 `failure_analysis.py` 驱动），分析：

1. **得分间距** — R@1 未命中样本中 GT vs 预测视频的分差
2. **得分方差** — 模型对候选库的区分能力（方差过小说明检索面退化）
3. **伪查询利用率** — $m$ 个伪查询实际贡献的 MaxSim 分布
4. **视频表示区分度** — 压缩后视频间相似度分布

失效分析报告一并写入训练日志。

---

## 注意事项

- **CLIP 特征路径**：`configs/default_agc.yaml` 中 `data.frame_feat_dir` 必须指向已提取完毕的特征目录，否则训练启动即报错。
- **特征格式**：新版特征格式为 `(F, 50, 512)` 三维张量，保留帧结构信息。旧版 `(n, 512)` 格式可自动兼容（加载时自动 reshape），但建议重新提取。
- **时间编码**：默认启用 `learnable` 可学习时间嵌入。可通过 `--overrides 'agc.temporal_encoding=seqTransf'` 切换为时间 Transformer，或 `agc.temporal_encoding=none` 关闭时间编码进行消融实验。
- **本地模型**：`clip_encoder.py` 和 `extract_features.py` 均使用 `local_files_only=True`，需确保 CLIP 模型已缓存到本地（见[CLIP 模型下载](#clip-模型下载)）。
- **AMP 精度**：默认开启 `fp16: true`，适用于 NVIDIA GPU（CUDA >= 11.0）。CPU 运行请在配置或 `--overrides` 中设置 `training.fp16=false`。
- **`--overrides` 语法**：多个参数用分号 `;` 分隔，键路径用点号 `.` 表示层级，例如 `'agc.num_pseudo_queries=16;training.lr=3e-5'`。
