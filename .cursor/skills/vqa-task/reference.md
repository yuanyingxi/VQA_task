# VQA_task — Reference

Load from [SKILL.md](SKILL.md) only when you need details.

## Registered models

| model_name | Vision | Text | Fusion | Notes |
|---|---|---|---|---|
| `vgg_lstm_concat` | VGG16 (4096) | LSTM (1024) | Concat+MLP | **Baseline** |
| `vgg_bert_concat` | VGG16 | BERT | Concat | |
| `vgg_distilbert_concat` | VGG16 | DistilBERT | Concat | |
| `vgg_roberta_concat` | VGG16 | RoBERTa | Concat | |
| `vgg_deberta_concat` | VGG16 | DeBERTa-v3 | Concat | |
| `res50_lstm_concat` | ResNet50 (2048) | LSTM | Concat | |
| `vit_lstm_concat` | ViT-B/16 (768) | LSTM | Concat | |
| `convnext_lstm_concat` | ConvNeXt-B (1024) | LSTM | Concat | |
| `convnext_deberta_concat` | ConvNeXt-B | DeBERTa-v3 | Concat | Best combo |
| `convnext_deberta_crossattn` | ConvNeXt-B | DeBERTa-v3 | MCAN-ed | Separate arch line |

## Freeze / trainable (paper: “last stage”)

| Encoder | Trainable | ~% |
|---|---|---|
| VGG16 | fc6+fc7 | ~89% (intentional) |
| ResNet50 | layer4 | ~64% |
| ViT-B | last 4/12 blocks | ~34% |
| ConvNeXt-B | last stage only | ~31% (`ConvNeXt.py` idx `{0:0,1:2,2:4,3:6,4:8}`) |
| BERT/RoBERTa/DeBERTa | last 2 of 12 | — |
| DistilBERT | last 2 of 6 | — |

## Common commands

```bash
conda activate VQA_task

# train / eval
python -m scripts.train --model_name vgg_lstm_concat --seed 42 --no_wandb
python -m scripts.test --model_name vgg_lstm_concat --ckpt checkpoints/vgg_lstm_concat/seed_42/best.pt --split test

# multi-seed (default seeds 42,123,456)
python -m scripts.run_seeds --models vgg_lstm_concat convnext_deberta_concat

# Exp A (omit args for full default sweep; NO --seeds)
python -m scripts.degradation_sweep
python -m scripts.degradation_sweep --no_plot

# Exp B
python -m scripts.quality_stratify --run_inference   # if preds missing
python -m scripts.quality_stratify
python -m scripts.quality_stratify --verify_only

# WACV-R2 revision controls (CPU; uses existing quality_stratify preds)
python scripts/revision_controls.py
python scripts/revision_blur_mechanism.py            # CPU rates
python scripts/revision_blur_mechanism.py --run_gpu  # clean vs blur-5
python scripts/revision_aug_native.py                # aug×degraded protocol note
```

## Test-time degradations (ImageNet-C calibrated)

| Kind | Severity 1→5 |
|---|---|
| blur | σ = 1,2,3,4,6 |
| noise | pixel-σ = 20,31,46,66,97 |
| brightness | add = 26,51,77,102,128 |
| jpeg | q = 25,18,15,10,7 |
| occlusion | area = 0.05,0.10,0.20,0.30,0.40 |

API: `build_degradation_transform` / `build_eval_transform_with_degradation` in `src/augmentation.py`.

## Data layout

```
data/VizWiz-VQA/raw/
  Annotations/{train,val,test}.json
  train/train/  val/val/  test/test/
  image_quality_annotations/VizWiz_quality_issues_train_val_test.csv
```

Paths hardcoded in `src/configs/path_cfgs.py`. Vocab: `ANSWER_TOP_K=1000` (keep unanswerable/yes/no); question max 10000 / len 30 (LSTM) or 64 (transformers).

## Results artifacts

| Artifact | Behavior |
|---|---|
| `results/run_seeds_summary/<aug>/summary.txt` | Append-only RUN blocks |
| `results/run_seeds_summary/<aug>/summary.json` | Machine-readable |
| `results/degradation/summary.csv` | Merged by (model,corruption,severity); clean = severity 0 |
| `results/quality_stratify/<model>/predictions_test.json` | Clean test preds for Exp B |
| `figures/degradation/` | Exp A publication PNGs |

## Architecture sketch

```
Image → ImageEncoder → img_feat
Question → TextEncoder → qst_feat
concat(img, qst) → MLP → answer logits
```

Cross-attn variant: spatial image tokens + text decoder with cross-attention (`convnext_deberta_crossattn.py`).
