"""
ViT-B/16 + BERT + Concat configuration for VizWiz-VQA.
"""
import os
from pathlib import Path

from src.configs.path_cfgs import (
    PROJECT_ROOT,
    TRAIN_ANN, VAL_ANN, TEST_ANN,
    TRAIN_IMG_ROOT, VAL_IMG_ROOT, TEST_IMG_ROOT,
)

# Model name (overridable via env var)
MODEL_NAME = os.environ.get("VQA_MODEL_NAME", "vit_bert_concat")

CKPT_DIR       = str(PROJECT_ROOT / "checkpoints" / MODEL_NAME)
OUTPUT_DIR     = str(PROJECT_ROOT / "outputs" / MODEL_NAME)
LOG_DIR        = str(PROJECT_ROOT / "logs" / MODEL_NAME)
BEST_CKPT_PATH = str(Path(CKPT_DIR) / "best.pt")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
IMG_ENCODER    = "vit_b_16"            # visual backbone
IMG_FEAT_DIM   = 768                   # ViT-B/16 [CLS] token dimension
TEXT_FEAT_DIM  = 768                   # BERT-base [CLS] output dim
FUSION_DIM     = 1536                  # 768 + 768, concatenated
MLP_HIDDEN     = 1024                  # fusion MLP hidden layer size
DROPOUT        = 0.5

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
SEED           = 42
BATCH_SIZE     = 64
LR_BACKBONE    = 5e-5                  # ViT
LR_HEAD        = 5e-5                  # BERT + fusion
WEIGHT_DECAY   = 0.01                  # BERT-typical weight decay
EPOCHS         = 30
NUM_WORKERS    = 4

# ---------------------------------------------------------------------------
# ViT-B/16 Fine-tune Control
# ---------------------------------------------------------------------------
FREEZE_BACKBONE = True
FREEZE_ENCODER_LAYERS = 8    # freeze first 8 of 12 encoder blocks,
                              # keep last 4 + class_token + ln trainable

# ---------------------------------------------------------------------------
# BERT Fine-tune Control
# ---------------------------------------------------------------------------
FREEZE_BERT = True
FREEZE_BERT_ENCODER_LAYERS = 10   # freeze first 10 of 12 layers;
                                  # keep last 2 layers trainable

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
DEVICE         = "cuda"
PIN_MEMORY     = True

# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------
EARLY_STOP     = False
PATIENCE       = 3

# ---------------------------------------------------------------------------
# Label Type
# ---------------------------------------------------------------------------
USE_SOFT_LABEL = False
