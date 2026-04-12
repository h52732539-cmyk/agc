# AGC: Adaptive Granularity Clustering for Video-Text Retrieval

基于 **Q-Former 范式**的伪查询视频-文本细粒度检索框架。通过可学习的元查询经多层交叉注意力从视频帧中聚合语义信息，生成多向量视频表示，配合 MaxSim（ColBERT-style）实现精细的跨模态检索。

---

## 目录

- [架构概述](#架构概述)
- [项目结构](#项目结构)
- [数据集准备](#数据集准备)
- [环境配置](#环境配置)
- [训练](#训练)
- [评估](#评估)
- [超参数搜索](#超参数搜索)
- [配置文件说明](#配置文件说明)
- [核心模块说明](#核心模块说明)

---

## 架构概述

```
视频帧特征 X (n×h)
       │
       ▼
  Attention Pooling → 全局摘要 x̄
       │
       ▼
元查询条件化: M̃ = M + x̄    (M 为可学习参数)
       │
       ▼
多层 Q-Former Cross-Attention
  ┌─ Self-Attn (伪查询间多样性) ─┐
  ├─ Cross-Attn (从视频帧提取)  ─┤  × L 层
  └─ FFN + LayerNorm            ─┘
       │
       ▼
视频多向量表示 C ∈ R^{m×h}      (m 个伪查询向量)
       │
       ▼
MaxSim 匹配 ← 文本 Token 特征 T (冻结 CLIP Text Encoder)
       │
       ▼
InfoNCE Loss + 注意力多样性损失
```

**与旧版区别**：移除了全局语义密码本 E、退火聚类分配和显著性加权聚合，解决了路由崩塌和聚类坍缩问题。

---

## 项目结构

```
AGC/
├── train.py                  # 训练主入口
├── evaluate.py               # 评估主入口
├── hpsearch.py               # 超参数网格搜索
├── monitor.py                # 训练健康度监控工具
├── failure_analysis.py       # 失效分析（R@1 诊断）
├── pipeline.md               # 架构详细推导文档
├── configs/
│   └── default_agc.yaml      # 默认超参数配置
├── models/
│   ├── agc_module.py         # 核心模型（AttentionPool + QFormer + AGCModel）
│   ├── clip_encoder.py       # 冻结 CLIP 文本编码器
│   └── losses.py             # MaxSim、InfoNCE、注意力多样性损失
├── data/
│   ├── dataset.py            # PyTorch Dataset + DataLoader collate
│   ├── extract_features.py   # 预提取 CLIP 视觉帧特征
│   └── msrvtt_clip_frames/   # 预提取特征缓存目录（.pt 文件）
├── checkpoints/              # 模型权重保存目录
└── logs/                     # 训练日志目录
```

---

## 数据集准备

本项目使用 **MSR-VTT** 数据集（共 10,000 个视频）。

### 1. 数据集划分

| 分割 | Video ID 范围 | 数量 |
|------|--------------|------|
| Train | video0 – video6512 | 6,513 |
| Val | video6513 – video7009 | 497 |
| Test | video7010 – video9999 | 2,990 |

### 2. 预提取视频帧特征

训练前**必须先提取 CLIP 视觉特征**，将视频帧转为 `.pt` 文件缓存，以加速训练：

```bash
cd /hpc2hdd/home/yuxuanzhao/xuhaodong/pseudo-query

python AGC/data/extract_features.py \
    --config AGC/configs/default_agc.yaml \
    --device cuda
```

- 每个视频均匀采样 `num_frames=12` 帧
- 通过 `openai/clip-vit-base-patch32` 提取 patch-level token 特征
- 输出：`AGC/data/msrvtt_clip_frames/{video_id}.pt`，每个文件形状为 `(n_frames × n_patches, 512)`

**注意**：需要预先下载 CLIP 模型到本地（代码使用 `local_files_only=True`）：

```bash
# 推荐使用 HF Mirror
HF_ENDPOINT=https://hf-mirror.com python -c "
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer
CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
"
```

---

## 环境配置

### 使用预配置的 `agc` conda 环境

```bash
# 激活环境
conda activate agc

# 验证安装
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 手动创建环境（如 agc 环境不存在）

```bash
conda create -n agc python=3.11 -y
conda activate agc

# 安装 PyTorch（CUDA 12.6）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 安装其余依赖
pip install transformers numpy tqdm pyyaml opencv-python pillow
```

**最小依赖清单**：

| 包 | 用途 |
|----|------|
| `torch` / `torchvision` | 核心深度学习框架及 AMP 混合精度 |
| `transformers` | CLIP 模型加载、Tokenizer |
| `numpy` | 指标计算、帧提取索引 |
| `tqdm` | 训练/评估进度条 |
| `pyyaml` | 读取 YAML 配置文件 |
| `opencv-python` (cv2) | 从视频文件中解码帧 |
| `pillow` | CLIP Processor 图像预处理 |

---

## 训练

```bash
cd /hpc2hdd/home/yuxuanzhao/xuhaodong/pseudo-query

# 使用默认配置训练
conda run -n agc python AGC/train.py \
    --config AGC/configs/default_agc.yaml \
    --device cuda

# 从 checkpoint 恢复训练
conda run -n agc python AGC/train.py \
    --config AGC/configs/default_agc.yaml \
    --resume AGC/checkpoints/best.pt \
    --device cuda

# 临时覆盖超参数（无需修改配置文件）
conda run -n agc python AGC/train.py \
    --config AGC/configs/default_agc.yaml \
    --overrides "training.lr=3e-5;loss.beta_attn_div=0.05;agc.num_pseudo_queries=16"
```

### 训练输出

- `AGC/checkpoints/best.pt` — 验证集 R@1 最优权重
- `AGC/checkpoints/latest.pt` — 最新 epoch 权重
- `AGC/logs/` — 训练日志与指标记录

### 训练监控指标

训练过程中每 epoch 自动输出：

| 指标 | 含义 | 健康范围 |
|------|------|---------|
| `cos_sim_mean` | 伪查询两两余弦相似度均值 | < 0.5 |
| `attn_overlap` | 交叉注意力权重重叠度 | < 0.3 |
| Val R@1 / R@5 / R@10 | 文本→视频检索准确率 | 越高越好 |
| Val MdR / MnR | 中位/均值排名 | 越低越好 |

---

## 评估

```bash
cd /hpc2hdd/home/yuxuanzhao/xuhaodong/pseudo-query

# 在测试集上评估
conda run -n agc python AGC/evaluate.py \
    --config AGC/configs/default_agc.yaml \
    --checkpoint AGC/checkpoints/best.pt \
    --device cuda
```

评估流程：
1. **预计算阶段**：将所有测试视频通过 AGCModel 批量编码为多向量表示 C（离线）
2. **检索阶段**：对每条文本 query，用冻结 CLIP 提取 Token 特征，与所有视频表示做 MaxSim 评分
3. **指标计算**：R@1、R@5、R@10、MdR（中位排名）、MnR（均值排名）

---

## 超参数搜索

```bash
cd /hpc2hdd/home/yuxuanzhao/xuhaodong/pseudo-query

# 运行完整网格搜索
conda run -n agc python AGC/hpsearch.py \
    --config AGC/configs/default_agc.yaml \
    --device cuda

# 演练模式（不实际训练，只打印组合数量）
conda run -n agc python AGC/hpsearch.py --dry-run
```

搜索空间：

| 超参数 | 搜索范围 |
|--------|---------|
| `loss.beta_attn_div` | [0.01, 0.05, 0.1, 0.2] |
| `agc.num_qformer_layers` | [2, 4, 6] |
| `training.lr` | [3e-5, 5e-5, 1e-4] |
| `loss.label_smoothing` | [0.0, 0.1] |
| `agc.num_pseudo_queries` | [16, 32] |

结果保存至 `AGC/hpsearch_results_{timestamp}.json`。

---

## 配置文件说明

配置文件路径：`AGC/configs/default_agc.yaml`

```yaml
encoder:
  name: "openai/clip-vit-base-patch32"  # CLIP 模型名（本地路径或 HF Hub ID）
  feature_dim: 512                        # CLIP 特征维度
  max_token_length: 77                    # 文本最大 token 长度

data:
  msrvtt_json: "..."      # MSR-VTT 标注文件路径（绝对路径）
  video_dir: "..."        # 视频文件目录
  frame_feat_dir: "..."   # 预提取帧特征目录
  num_frames: 12          # 每个视频采样帧数

agc:
  num_pseudo_queries: 32  # 伪查询数量 m（多向量维度）
  num_qformer_layers: 4   # Q-Former 层数 L
  num_heads: 8            # 多头注意力头数
  ffn_dim: 2048           # FFN 中间层维度
  dropout: 0.1            # Dropout 比例

loss:
  temperature_init: 0.07    # InfoNCE 温度初始值（可学习）
  beta_attn_div: 0.1        # 注意力多样性损失权重 β
  label_smoothing: 0.1      # 标签平滑系数
  logit_scale_max: 20.0     # logit_scale 上限

training:
  epochs: 30
  batch_size: 32
  lr: 5.0e-5
  weight_decay: 0.01
  early_stop_patience: 5    # 连续 N 个 epoch 无改善则停止
  warmup_ratio: 0.1         # Warmup 步数占总步数比例
  gradient_clip: 1.0        # 梯度裁剪最大范数
  fp16: true                # 是否使用 AMP 混合精度
  seed: 42
  num_workers: 4
```

---

## 核心模块说明

### `models/agc_module.py`

| 类 | 功能 |
|----|------|
| `AttentionPool` | 可学习 query 的注意力池化，将帧特征序列压缩为全局摘要向量 |
| `QFormerBlock` | Q-Former 单层：Self-Attn → Cross-Attn → FFN，含 LayerNorm 和 Dropout |
| `PseudoQueryGenerator` | 组合多层 QFormerBlock，执行完整的条件化元查询聚合流程 |
| `AGCModel` | 完整模型：含可学习元查询 M、注意力池化、Q-Former 各层及可学习温度 |

### `models/clip_encoder.py`

完全冻结的 CLIP Text Encoder。提供：
- `encode_tokens(texts)` → `(B, L, d)` Token 级特征（用于 MaxSim）
- `encode_sentence(texts)` → `(B, d)` 句级特征（用于全局匹配）

### `models/losses.py`

| 函数 | 功能 |
|------|------|
| `max_sim_scores(c, q_tokens, q_mask)` | ColBERT-style MaxSim 评分矩阵，shape `(B_v, B_q)` |
| `info_nce_loss(scores)` | 对称 InfoNCE 对比损失（支持 label smoothing） |
| `attention_diversity_loss(attn_weights)` | 注意力多样性损失 `‖AA^T - I‖_F²`，促进伪查询关注不同帧 |

### `data/extract_features.py`

预提取脚本，离线将所有视频帧转为 CLIP patch token 特征并缓存为 `.pt` 文件。训练时直接加载缓存，无需在线推理 ViT，大幅加速训练。

---

## 损失函数

总损失：

$$\mathcal{L}_{Total} = \mathcal{L}_{NCE} + \beta_{attn\_div} \cdot \mathcal{L}_{attn\_div}$$

- **InfoNCE**：对称跨模态对比损失，对角线为正样本
- **注意力多样性损失**：约束最后一层交叉注意力权重矩阵 $A \in \mathbb{R}^{B \times m \times n}$ 满足 $AA^T \approx I$，强制不同伪查询关注视频的不同时间区域，防止全局坍缩

