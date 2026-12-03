# VQA_task — VizWiz-VQA 双编码器鲁棒性研究平台

> 一套用于**系统性评估双编码器（dual-encoder）视觉问答模型在低质量/退化图像上鲁棒性**的 PyTorch 实验平台。
> 项目以 VizWiz-VQA 数据集为核心，统一训练/融合协议下对比多种视觉与文本编码器，并通过
> **合成退化扫描（Synthetic Degradation）** + **真实质量缺陷分层（Real Quality Stratification）** + **随机种子方差控制**
> 三条实验线，回答"退化如何影响双编码器 VQA、不同架构为何响应不同"这一类评估型（Evaluations & Datasets）问题。

---

## 0. 项目定位与论文背景

- **研究性质**：系统对比 / 经验性评估研究（**非方法创新**，不提出新架构、不声称 SOTA）。
- **应用场景**：盲人辅助 VQA（assistive VQA）——真实拍摄条件恶劣，图像天然低质量。
- **核心卖点**（对标 WACV / ICTAI / 通用 CV 会议 E&D 方向）：
  1. 提出一套 **unified evaluation protocol**（固定融合与训练配方，只变编码器，3-seed 控方差）；
  2. 揭示 **退化 × 架构归纳偏置的交互效应**（ResNet50 对噪声极脆弱、VGG16 对亮度/压缩脆弱、ViT/ConvNeXt 近免疫）；
  3. 量化 **合成↔真实退化的发散**（合成 blur 因 "unanswerable" 标注伪影而虚高，真实 blur 反而降分）；
  4. 通过方差控制**推翻"增强普遍有益"**的结论——增强是**容量依赖的正则化器**，符号常反转，仅 Mixup/CutMix 一致有害。
- **论文大纲**见 `outputs/paper_outline_2.0.md`（含完整分段草案、表件、红线清单）。

---

## 1. 目录结构

```
VQA_task/
├─ AGENTS.md                       # 给 AI/Agent 的工程约定（环境、入口、红线）
├─ README.md                       # 本文件
├─ requirements.txt                # 依赖（torch 2.6 + transformers 等）
├─ src/
│  ├─ configs/                    # 每个模型一个 config + path_cfgs + 注册表 __init__
│  │  ├─ __init__.py              #   _CONFIG_REGISTRY：model_name → config 模块
│  │  ├─ path_cfgs.py            #   数据/标注路径、词表上限、文本最大长度
│  │  └─ <model>_config.py        #   10 个模型配置（见 §4）
│  ├─ models/
│  │  ├─ common/                  # 可复用编码器：VGG / ResNet50 / ViT / ConvNeXt / LSTM / BERT / RoBERTa / DeBERTa / DistilBERT
│  │  ├─ vgg_lstm_concat.py       #   Concat 融合模型（9 个）
│  │  └─ convnext_deberta_crossattn.py  # Cross-Attention (MCAN-ed) 模型（独立架构线）
│  ├─ dataset.py                  # VizWizVQADataset + 词表/目标构建 + 软标签
│  ├─ engine.py                   # train_one_epoch / validate / predict
│  ├─ metrics.py                  # vqa_accuracy（官方）/ sbert_similarity（辅助）
│  ├─ augmentation.py             # 训练增强 + 测试期退化变换（ImageNet-C 校准）
│  ├─ quality_flaws.py            # 官方 VizWiz 质量缺陷标注加载与聚合
│  ├─ utils.py                    # set_seed / get_logger / AverageMeter / now_str
│  └─ wb_utils.py                 # W&B 封装（未安装时自动降级）
├─ scripts/
│  ├─ train.py                    # 单模型/单 seed 训练入口
│  ├─ test.py                     # 评估入口（支持测试期退化）
│  ├─ run_seeds.py                # 多 seed 编排 + 配对 t 检验（基线对比）
│  ├─ degradation_sweep.py        # 实验 A：合成退化扫描（test-only）
│  ├─ quality_stratify.py         # 实验 B：真实质量缺陷分层
│  ├─ retrain_and_eval_3seed.py   # 将退化/分层两实验补到 3-seed（可断点续跑）
│  └─ plot_training.py            # 从训练日志画曲线
├─ data/VizWiz-VQA/raw/          # 官方数据集（train/val/test 标注 + 图片 + 质量缺陷 CSV）
├─ checkpoints/<model>/seed_N/    # best.pt + answer_vocab.json + question_vocab.json
├─ outputs/<model>/               # predictions_test.json 等
├─ logs/<model>/                  # 训练/评估日志
├─ results/
│  ├─ run_seeds_summary/          # 基线编码器对比（baseline/ 与 augment/）
│  ├─ degradation/                # 实验 A：summary.csv + 图 + baseline_contamination.csv
│  └─ quality_stratify/           # 实验 B：summary.csv + 图
├─ figures/                       # 训练曲线、退化图等
├─ papers/                        # paper-v2.docx（活稿，论文正文）
└─ outputs/                       # 论文大纲、抽取文本、vision statement 等写作产物
```

---

## 2. 环境安装

> ⚠️ **必须用项目指定的 conda 环境**，不要用系统 Python（系统 `python` 没有 torch）。

```bash
# 1) 创建/激活环境（已存在则直接激活）
conda activate VQA_task          # 或 D:\Anaconda\envs\VQA_task\python.exe
# 环境内含：torch 2.6.0+cu126, torchvision 0.21.0+cu126, numpy 1.26.4,
#           transformers 4.57.6, sentence-transformers 3.3.1, matplotlib, pillow

# 2) 安装依赖（如需补充）
pip install -r requirements.txt

# 3) 所有脚本以模块方式从仓库根目录运行
python -m scripts.train --model_name vgg_lstm_concat
```

**W&B（可选）**：`pip install wandb` 后 `wandb login` 可启用实验追踪。
不安装或 `wandb login` 失败时会**自动降级**为仅写日志文件（`src/wb_utils.py` 的 no-op 设计）。

---

## 3. 数据集准备

数据集为官方 **VizWiz-VQA**（约 39K 标注图，train/val/test 三份），已放置于：

```
data/VizWiz-VQA/raw/
├─ Annotations/{train,val,test}.json
├─ train/train/  val/val/  test/test/      # 图片目录
└─ image_quality_annotations/
   └─ VizWiz_quality_issues_train_val_test.csv   # 官方质量缺陷标注（实验 B 用）
```

路径在 `src/configs/path_cfgs.py` 中硬编码，无需额外配置。

**词表约定**（来自 `path_cfgs.py`）：
- 答案词表：`ANSWER_TOP_K=1000`，并**强制保留** `unanswerable` / `yes` / `no`；
- 问题词表：最大 `10000` 词，最大长度 `30`（LSTM）/ `64`（Transformer 文本编码器）。

> 附属数据 `data/VQA - Computer Vision & NLP/raw/`（1449 图 + CSV）是另一独立数据集，本平台未使用。

---

## 4. 配置系统（Configs）

每个模型在 `src/configs/` 下有一个 `<model>_config.py`，由 `configs/__init__.py` 的
`_CONFIG_REGISTRY` 动态加载（`get_config(model_name)`）。

### 4.1 统一训练配方（已验证，勿随意改动）

全部 10 个 config 当前统一为：

| 参数 | 值 | 说明 |
|---|---|---|
| `EPOCHS` | 30 | 固定 30 epoch |
| `BATCH_SIZE` | 64 | |
| `LR_IMAGE` | 5e-5 | 视觉编码器（保护预训练特征）|
| `LR_TEXT` | 5e-4 | 文本编码器 / 融合头 |
| `WEIGHT_DECAY` | 0.05 | |
| `EARLY_STOP` | **False** | **所有 config 均未启用早停**——baseline 一律跑满 30 epoch |
| `USE_SOFT_LABEL` | False | 硬标签（取最高频答案）|

> ⚠️ **生成方差研究时必须保持固定 epoch、不开早停**，否则 seed 间不可比、配对 t 检验失效。

### 4.2 模型注册表（新增模型需改 3 处）

模型名同时登记在：
1. `src/configs/__init__.py` 的 `_CONFIG_REGISTRY`
2. `scripts/train.py` 的 `_MODEL_REGISTRY`
3. `scripts/test.py` 的 `_MODEL_REGISTRY`

以及一个对应的 `src/configs/<model>_config.py`。**漏改 test.py 会让评估找不到模型；遗漏的旧条目（如已删的 `vit_bert_concat`）无害但应清理。**

当前已注册 10 个：

| model_name | 视觉编码器 | 文本编码器 | 融合 | 状态 |
|---|---|---|---|---|
| `vgg_lstm_concat` | VGG16 (4096) | LSTM (1024) | Concat+MLP | ✅ 基线 |
| `vgg_bert_concat` | VGG16 | BERT | Concat | ✅ |
| `vgg_distilbert_concat` | VGG16 | DistilBERT | Concat | ✅ |
| `vgg_roberta_concat` | VGG16 | RoBERTa | Concat | ✅ |
| `vgg_deberta_concat` | VGG16 | DeBERTa-v3 | Concat | ✅ |
| `res50_lstm_concat` | ResNet50 (2048) | LSTM | Concat | ✅ |
| `vit_lstm_concat` | ViT-B/16 (768) | LSTM | Concat | ✅ |
| `convnext_lstm_concat` | ConvNeXt-B (1024) | LSTM | Concat | ✅ |
| `convnext_deberta_concat` | ConvNeXt-B | DeBERTa-v3 | Concat | ✅ 最佳组合 |
| `convnext_deberta_crossattn` | ConvNeXt-B | DeBERTa-v3 | **MCAN-ed** | 🔶 独立架构线（不纳入融合对比）|

> 论文评估的 **9 个模型** = VGG16 系列 5 个 + LSTM 固定换视觉编码器 3 个 + 最佳组合 `convnext_deberta_concat`。
> Cross-Attention 为独立架构探索，不进融合对比表。

---

## 5. 核心架构

### 5.1 双编码器 + Concat 融合（主力）

```
Image ──► ImageEncoder ──► img_feat (C_i)
                                      │
Question ──► TextEncoder ──► qst_feat (C_t)  ── concat(C_i, C_t) ──► MLP ──► answer logits
```

- **ImageEncoder**（可复用，见 `src/models/common/`）：
  - VGG16 → fc7 **4096-d**（conv 冻结，仅 classifier 训练）；
  - ResNet50 → avgpool **2048-d**；
  - ViT-B/16 → [CLS] **768-d**；
  - ConvNeXt-B → avgpool **1024-d**。
  - 均用 ImageNet 预训练权重；按"训练最后一段"策略**部分冻结**（见 §5.3）。
- **TextEncoder**：
  - LSTM：`Embedding(300) → LSTM(1024)`，取最后隐状态 **1024-d**；
  - BERT/RoBERTa/DeBERTa-v3/DistilBERT：取 [CLS] **768-d**（transformers）。
- **Fusion (MLP)**：`Linear(FUSION_DIM, MLP_HIDDEN=1024) → ReLU → Dropout → Linear(MLP_HIDDEN, num_answers)`。

### 5.2 Cross-Attention 融合（MCAN-ed，独立线）

`convnext_deberta_crossattn.py` 实现完整 MCAN-ed：
- 图像 token（49 个空间位置）过 N 层 **Self-Attention + FFN（encoder）**；
- 文本 token 过 N 层 **Self-Attention + Cross-Attention(向图像查询) + FFN（decoder）**；
- 取文本 [CLS] → MLP 分类。已修复为完整实现（非静态 K/V）。

### 5.3 冻结 / 可训练参数约定（必须与论文一致）

论文必须描述为 **"training the last stage"（公平对比）**，而非自定义冻结方案：

| 编码器 | 可训练范围 | 约占比 |
|---|---|---|
| VGG16 | fc6+fc7 全训练 | ~89% |
| ResNet50 | layer4 | ~64% |
| ViT-B | 最后 4/12 blocks | ~34% |
| ConvNeXt-B | 仅最后 stage（`FREEZE_ENCODER_LAYERS=3`）| ~31% |
| BERT/RoBERTa/DeBERTa | 冻结 10/12，末 2 层可训练 | — |
| DistilBERT | 冻结 4/6，末 2 层可训练 | — |

> ConvNeXt 的 stage 索引映射在 `src/models/common/ConvNeXt.py` 中为
> `{0:0,1:2,2:4,3:6,4:8}`（带 `min(idx, len(features))` 保护）。

---

## 6. 指标体系（务必与论文逐字一致）

`src/metrics.py`：

- **`vqa_accuracy`**（官方 VizWiz 指标）：
  `score = min(1, count_of_pred_in_gt / 3)`，且**过滤 `answer_confidence == "no"` 的答案**。
- **`sbert_similarity`**（自定义辅助指标，使用 `all-MiniLM-L6-v2`）：
  预测与 top-3 真实答案的余弦相似度均值。**非官方**，仅作定性辅助诊断，**不得作为结果标题**；
  论文中必须显式定义。

---

## 7. 数据增强与退化变换

`src/augmentation.py` 分三类：

### 7.1 单图增强（训练期，`build_train_transform`）
classical：`random_crop`、`random_rotation`(±10°)、`brightness`、`gaussian_blur`(**p=0.5 随机应用**)、`cutout`、`augmix`；
enhancement（信息保持，单选）：`sharpen`、`clahe`、`autocontrast`、`zoom_in_crop`、`center_crop`、`trivial_augment`。

### 7.2 批级增强（`get_batch_aug_fn`）
`mixup`(alpha=0.2)、`cutmix`(alpha=1.0)：在 DataLoader 组批后对整批做，返回软标签，`CrossEntropyLoss` 直接接受。

### 7.3 测试期退化（**仅评估用，不重训**，`build_eval_transform_with_degradation`）
5 种类型 × 5 级 severity，量级**对齐 ImageNet-C**（使其与 WACV'25 等可直接比较）：

| 退化 | 量程（severity 1→5）|
|---|---|
| blur | GaussianBlur σ = (1,2,3,4,6) |
| noise | 像素标准差 = (20,31,46,66,97) |
| brightness | HSV-V 加性偏移 = (26,51,77,102,128) |
| jpeg | 质量因子 = (25,18,15,10,7) |
| occlusion | 遮挡面积占比 = (0.05,0.10,0.20,0.30,0.40)（VizWiz 专属，模拟手指遮挡）|

> ⚠️ 需在论文中说明：`gaussian_blur` 训练增强是 **p=0.5 随机应用**（非恒开）；
> 像素级增强（sharpen/clahe/autocontrast/zoom_in_crop）为**单选**；批级 mixup/cutmix 走 `get_batch_aug_fn`。

---

## 8. 训练（`scripts/train.py`）

```bash
# 单模型单 seed（默认 vgg_lstm_concat / seed=42）
python -m scripts.train --model_name vgg_lstm_concat --seed 42 --no_wandb

# 覆盖超参（其余沿用 config）
python -m scripts.train --model_name convnext_deberta_concat \
    --epochs 30 --batch_size 64 --lr_image 5e-5 --lr_text 5e-4 --seed 42

# 训练期增强（单变量消融用）
python -m scripts.train --model_name vgg_lstm_concat --augmentation random_crop

# 小样本调试
python -m scripts.train --model_name vgg_lstm_concat --max_train_samples 500 --max_val_samples 100
```

**关键行为**：
- **差异化学习率**：image / text / fusion 三分组（保护预训练特征）。
- **调度**：`LinearLR` warmup（5% epochs）+ `CosineAnnealingLR` 衰减。
- **早停**：代码支持（`--early_stop --patience`），但默认 config 全为 `False`，baseline 跑满 30 epoch。
- **最优模型仅存于内存**，训练结束一次性落盘 `best_<timestamp>.pt` 与 `best.pt`（避免 I/O 阻塞）。
- **词表随 checkpoint 一起保存**到 `checkpoints/<model>/seed_N/`：`answer_vocab.json` + `question_vocab.json`（评估时必须在此目录，否则找不到词表）。

---

## 9. 评估（`scripts/test.py`）

```bash
# 评估某 checkpoint（默认 test split）
python -m scripts.test --ckpt checkpoints/vgg_lstm_concat/seed_42/best.pt \
    --model_name vgg_lstm_concat --split test --no_wandb

# 测试期施加退化（鲁棒性分析，test-only）
python -m scripts.test --ckpt ... --model_name ... \
    --degradation blur --severity 5 --deg_seed 0
```

- 输出 `outputs/<model>/predictions_<split>.json`（image / answer / answerable_conf）；
- 打印 **VQA Accuracy** 与 **SBERT Similarity**；
- `--save_dir` 必须指向含 `answer_vocab.json` 的目录（即 checkpoint 目录）。

---

## 10. 三大实验

### 10.1 实验 0 — 基线编码器对比 + 种子方差（`scripts/run_seeds.py`）

```bash
# 9 个模型各跑 3 seed，配对 t 检验 vs 基线 vgg_lstm_concat
python -m scripts.run_seeds --models vgg_lstm_concat vgg_bert_concat vgg_distilbert_concat \
    vgg_roberta_concat vgg_deberta_concat res50_lstm_concat vit_lstm_concat \
    convnext_lstm_concat convnext_deberta_concat --no_wandb

# 增强消融（8 法 × 2 模型，各自 vs 无增强基线做配对检验）
python -m scripts.run_seeds --models vgg_lstm_concat convnext_deberta_concat \
    --augmentation --no_wandb
```

- 默认 seed 集 `[42, 123, 456]`（`--seeds` 可覆盖；seed=42 复现原始单跑）。
- **配对 t 检验用样本标准差 `stdev` (ddof=1)**，与全篇口径一致。
- 每个非基线模型仅与固定基线 `vgg_lstm_concat` 比较（避免多重比较）。
- 输出：`results/run_seeds_summary/baseline/summary.txt`（**追加**，含 METRICS LEGEND）、`summary.json`；
  增强模式写 `results/run_seeds_summary/augment/<model>.txt` 与 `.json`。
- **增强 8 法清单**：`random_crop, random_rotation, sharpen, gaussian_blur, autocontrast, clahe, cutmix, mixup`
  （`run_seeds.py` 顶部 `AUGMENTATIONS` 列表可按需编辑；当前默认示例为 `["cutmix","mixup"]`）。

### 10.2 实验 A — 合成退化扫描（`scripts/degradation_sweep.py`）

```bash
python -m scripts.degradation_sweep --no_wandb            # 全量：4 模型 × 5 退化 × 5 级 × 3 seed
python -m scripts.degradation_sweep --models vit_lstm_concat \
    --corruptions blur noise --severities 3 5 --no_wandb  # 子集
```

- **test-only，不重训**；在已训干净模型上施加 §7.3 的退化。
- 指标：每格 VQA Acc → 派生 ΔAcc 与 **相对鲁棒性 RR = Acc_corrupt / Acc_clean**。
- 先算 **baseline contamination**（92.26% test 图含 ≥1 质量缺陷，含 framing；其中 81.25% 含 ≥1 真实退化，不含 framing）。
- 写 `results/degradation/summary.csv`（**增量合并**——重跑只覆盖同 key 的格，保留其余）；
  图：`figures/degradation/{severity_curves, robustness_heatmap, robustness_grouped_bar}.png`。
- `--no_plot` 可跳过绘图，仅写 CSV（之后可重画）。
- `--seeds` **不是合法参数**（SEEDS 硬编码 `[42,123,456]` 以匹配已有 checkpoint）。

### 10.3 实验 B — 真实质量缺陷分层（`scripts/quality_stratify.py`）

```bash
python -m scripts.quality_stratify --verify_only           # 校验缺陷标注与图片对应
python -m scripts.quality_stratify --run_inference          # 对 4 模型跑干净 test 推理
python -m scripts.quality_stratify                          # 分组统计 + 画图
```

- 数据源：官方 `VizWiz_quality_issues_train_val_test.csv`（test 标注存在，5 worker/图）。
- 8 个分组：`clean / blur / bright / dark / obstruction / framing / rotated / other`。
- `src/quality_flaws.py` 负责把 CSV 的 id 偏移（TEST +20000）还原成本地图片名。
- 读取 `results/quality_stratify/<model>/predictions_test.json`（缺失则先 `--run_inference`）。
- 输出 `results/quality_stratify/summary.csv` + `grouped_bar.png`。

### 10.4 把 A/B 两实验补到 3-seed（`scripts/retrain_and_eval_3seed.py`）

```bash
# 推荐：仅重训 seed 123/456（8 次），seed=42 数值从备份 CSV 合并（≈18.5h）
python -m scripts.retrain_and_eval_3seed --no_wandb

# 仅重跑两实验评估（假定 123/456 checkpoint 已存在）
python -m scripts.retrain_and_eval_3seed --no_wandb --skip_training

# 完整重训 3 seed（12 次，≈28h，不合并）
python -m scripts.retrain_and_eval_3seed --no_wandb --seeds 42 123 456
```

- **断点续跑**：每个 cell / group 算完即 append 到 `_progress.csv` 并 flush；崩溃最多丢在途一格，重跑自动跳过已完成。
- **自动备份**：首次运行把原 `summary.csv` 备份为 `summary_seed42_backup.csv`（永不覆盖），保证 seed=42 原值可恢复。
- 合并前提：训练流水线自 seed=42 初跑后未改动（config 相同）。

---

## 11. 可视化（`scripts/plot_training.py`）

```bash
python -m scripts.plot_training --log_file logs/vgg_lstm_concat/train_xxx.log
python -m scripts.plot_training --log_file a.log --log_file b.log --log_file c.log   # 多模型对比
python -m scripts.plot_training --model_name vgg_lstm_concat                          # 扫描目录
```

论文风格：白底、去上/右边框、彩色盲友好配色、DPI 250，输出 `figures/<model>/training_curves.{png,svg}`。

---

## 12. 结果产物布局

| 路径 | 内容 |
|---|---|
| `checkpoints/<model>/seed_N/best.pt` | 模型权重（含 epoch / best_vqa_acc）|
| `checkpoints/<model>/seed_N/answer_vocab.json` | 答案词表（评估必需）|
| `checkpoints/<model>/seed_N/question_vocab.json` | 问题词表 |
| `outputs/<model>/predictions_test.json` | 测试预测 |
| `logs/<model>/train_*.log` | 训练日志（可被 plot_training 解析）|
| `results/run_seeds_summary/{baseline,augment}/` | 编码器对比 / 增强消融 |
| `results/degradation/summary.csv` | 实验 A（增量合并）|
| `results/quality_stratify/summary.csv` | 实验 B |
| `figures/degradation/`, `figures/<model>/` | 各类图 |

---

## 13. 论文写作约定（红线，投稿前逐条核对）

来自 `outputs/paper_outline_2.0.md`：

1. **不声称**新架构 / 新 SOTA / 新 framework——改为 "unified protocol + systematic understanding"。
2. **不写** "CNN 比 ViT 鲁棒"：数据为 ViT≈ConvNeXt、ResNet 最弱；只写 **"no single encoder dominates"**。
3. **blur RR>1 须标注为标注伪影**（unanswerable 标注机制），不得当作真实鲁棒性。
4. **不含 VLM 结论**：未实际运行 VLM 基线，论文中不引用任何 VLM 数字；原 Discussion 的 "A note on large vision-language models" 段已删除。Discussion 已内联入 §5（不再单列章节）。
5. **增强非普遍有益**：容量依赖 + 常符号反转 + 仅 Mixup/CutMix 一致有害。
6. **标准差口径**：全篇模型准确率 `±` 统一用**样本标准差（ddof=1）**；增强配对差值同样 ddof=1。
7. **双盲**：投稿前按 paper_outline §12 清单匿名化（作者块、致谢、元数据、自引改第三人称、去个人链接）。

---

## 14. 常见坑与注意事项

- **环境**：系统 `python` 无 torch，务必用 `D:\Anaconda\envs\VQA_task\python.exe`（或 `conda activate VQA_task`）。
- **scipy 导入**：在含本地 `inspect.py` 的目录运行需要 scipy/numpy 的一次性统计脚本会失败（标准库遮蔽），用 `python -I`（隔离 cwd）运行。
- **模型注册 3 处同步**：新增模型务必同时改 `configs/__init__.py`、`train.py`、`test.py`，否则评估报 "Unknown model"。
- **评估词表路径**：`test.py` 的 `--save_dir` 必须指向 `checkpoints/<model>/seed_N/`（含 vocab 文件），指错会找不到 `answer_vocab.json` 崩溃。
- **W&B 至少降级**：未安装或 `wandb login` 失败不影响训练，仅写日志文件。
- **退化扫描的 `--seeds` 无效**：`degradation_sweep.py` 硬编码 `[42,123,456]` 以匹配已有 checkpoint，传 `--seeds` 会报错。
- **评估只能对"一个 venue"投稿时顺序进行**：同一篇论文在任一时刻只在一处审稿（一稿两投禁令）；若要投多个会议，须前一拒后再转投下一，绝不重叠在审。
- **路径约定**：所有脚本以模块方式从仓库根运行（`python -m scripts.xxx`），`scripts/` 会把项目根加入 `sys.path`。

---

## 15. 快速上手示例（端到端）

```bash
# 0) 激活环境
conda activate VQA_task

# 1) 训练基线（单 seed）
python -m scripts.train --model_name vgg_lstm_concat --seed 42 --no_wandb

# 2) 训练最佳组合（单 seed）
python -m scripts.train --model_name convnext_deberta_concat --seed 42 --no_wandb

# 3) 评估
python -m scripts.test --ckpt checkpoints/vgg_lstm_concat/seed_42/best.pt \
    --model_name vgg_lstm_concat --split test --no_wandb

# 4) 多 seed 基线对比（3 seed + 配对 t 检验）
python -m scripts.run_seeds --models vgg_lstm_concat convnext_deberta_concat --no_wandb

# 5) 合成退化扫描（自动写 results/degradation/summary.csv + 图）
python -m scripts.degradation_sweep --no_wandb

# 6) 真实质量分层
python -m scripts.quality_stratify --run_inference
python -m scripts.quality_stratify

# 7) 画训练曲线
python -m scripts.plot_training --model_name vgg_lstm_concat
```

---

## 16. 引用与本仓库关键文件索引

| 想了解… | 看 |
|---|---|
| 论文定位 / 大纲 / 红线 | `outputs/paper_outline_2.0.md` |
| 工程约定（环境/入口/指标口径）| `AGENTS.md` |
| 模型组合与冻结策略 | `src/configs/*`、`src/models/common/*` |
| 数据加载与词表 | `src/dataset.py` |
| 训练/验证/预测循环 | `src/engine.py` |
| 指标定义 | `src/metrics.py` |
| 增强与退化变换 | `src/augmentation.py` |
| 三大实验编排 | `scripts/run_seeds.py`、`degradation_sweep.py`、`quality_stratify.py`、`retrain_and_eval_3seed.py` |
| 质量缺陷标注加载 | `src/quality_flaws.py` |
