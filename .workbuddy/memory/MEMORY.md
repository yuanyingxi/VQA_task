# VQA_task 项目记忆

## 项目概述

VizWiz-VQA 视觉问答实验平台。基于 PyTorch，探索双模态（图像+文本）融合架构在盲人辅助 VQA 场景上的表现。

## 核心架构

**两条路线并行：**
1. **传统双编码器融合模型**（主力）：图像编码器 + 文本编码器 → 融合层 → 答案分类
2. **VLM 零样本基线**：Qwen2.5-VL / LLaVA-1.5 直接问答

**组件矩阵：**
- 图像编码器：VGG16(4096), ResNet50(2048), ViT(768), ConvNeXt-B(1024)
- 文本编码器：LSTM(embed 300→hidden 1024), BERT(768), DeBERTa-v3(768), DistilBERT(768), RoBERTa(768)
- 融合方式：Concat + MLP, Cross-Attention(MCAN-style)
- 共 14 个已注册模型组合

## 数据

- 官方 VizWiz-VQA 数据集（~39K 图片，JSON 标注），train/val/test 三份
- 路径：`data/VizWiz-VQA/raw/`
- 额外附属数据：`data/VQA - Computer Vision & NLP/raw/`（1449 张图，CSV 标注，独立数据集）
- 答案词表 top-K=1000，强制保留 "unanswerable"/"yes"/"no"
- 问题词表最大 10000 词，最大长度 30（LSTM）/ 64（BERT tokenizer）

## 训练机制

- 差异化学习率：image_lr（低） / text_lr（中） / fusion_lr（高）
- LR schedule：Linear warmup（5% epochs）+ Cosine decay
- AdamW optimizer，硬/软标签可选
- Early stopping（patience 可配）
- 数据增强套件：经典（random_crop/rotation/brightness/blur/cutout/augmix）+ 增强（sharpen/clahe/autocontrast/zoom_in_crop/center_crop/trivial_augment）+ 批级（mixup/cutmix）
- 问题改写增强脚本（OpenAI/Qwen/Fallback）
- Optuna 超参搜索支持
- AutoDL 远程 GPU 训练同步脚本（sync.ps1）
- W&B 实验追踪（`src/wb_utils.py`，与 log 文件并行，`--no_wandb` 可关闭）

## 评估指标

- VQA Accuracy：min(1, count_of_pred_in_gt / 3)，过滤 "no" 置信度的答案
- SBERT Similarity：all-MiniLM-L6-v2 语义相似度

## 实验状态

- 已训练模型 checkpoint：res50_lstm, vit_lstm, convnext_lstm, convnext_bert, convnext_deberta, convnext_distilbert, convnext_roberta, convnext_deberta_crossattn, vgg_lstm, vgg_bert, vgg_deberta, vgg_distilbert, vgg_roberta
- vgg_lstm 和 convnext_deberta 上做了大量 augmentation 消融实验
- 多数模型的 test set 预测已生成（outputs/ 下有 14 个 predictions JSON）
- 训练曲线图在 figures/ 下

## 代码组织

```
src/
├── configs/        # 14 个模型配置 + path_cfgs
│   └── __init__.py # 配置注册表，动态加载
├── models/
│   ├── common/     # 可复用编码器（VGG, LSTM, BERT, DeBERTa, DistilBERT, RoBERTa）
│   └── *_concat.py / *_crossattn.py  # 各组合模型定义
├── dataset.py      # VizWizVQADataset + 词汇表构建
├── engine.py       # 训练/验证/预测循环
├── metrics.py      # VQA Accuracy + SBERT Similarity
├── augmentation.py # 数据增强（图像级+批级）
├── wb_utils.py     # W&B 封装（可选，未安装时自动降级）
└── utils.py        # 种子/日志/AverageMeter/时间戳
scripts/
├── train.py        # 训练入口
├── test.py         # 测试/评估入口
├── vlm_baseline.py # VLM 零样本基线
├── augment_questions.py  # 问题改写增强
└── plot_training.py      # 训练曲线绘制（论文风格）
```

## 关键约定

- 模型注册通过 `_MODEL_REGISTRY` 字典，train.py 和 test.py 各维护一份（注意同步）
- 配置通过 `get_config(model_name)` 动态导入 config 模块
- 模型初始化签名统一为 `(vocab_size, num_answers)`，但 BERT 系模型实际忽略 vocab_size
- checkpoint 先保存在内存，训练结束后一次性写盘（避免 I/O 阻塞）
- 图片默认预加载到 RAM（--no_cache_images 关闭）

## 论文写作

- 论文体裁：研究型（非创新型），面向低质量图像的 VQA 方法研究
- 参考论文已整理至 `outputs/reference_papers.md`
- 最核心参考：
  1. IEEE ELECO 2025 — 编码器系统对比（双分支架构，和本项目几乎一样）
  2. IEEE ICCIT 2025 — VLM 在 VizWiz 上的基准测试
  3. WACV 2025 — VQA 视觉鲁棒性基准（低质量图像核心参考）
  4. arXiv 2026 — Concat vs Cross-Attention 融合策略对比
  5. ACM Computing Surveys 2025 — VQA 综述（写 Related Work 用）
