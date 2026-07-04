"""
VGG16 + DeBERTa-v3 + Concat configuration for VizWiz-VQA.
"""
import os
from pathlib import Path

from src.configs.path_cfgs import (
    PROJECT_ROOT,
    TRAIN_ANN, VAL_ANN, TEST_ANN,
    TRAIN_IMG_ROOT, VAL_IMG_ROOT, TEST_IMG_ROOT, TEXT_MAX_LEN,
)

MODEL_NAME = os.environ.get("VQA_MODEL_NAME", "vgg_deberta_concat")

CKPT_DIR       = str(PROJECT_ROOT / "checkpoints" / MODEL_NAME)
OUTPUT_DIR     = str(PROJECT_ROOT / "outputs" / MODEL_NAME)
LOG_DIR        = str(PROJECT_ROOT / "logs" / MODEL_NAME)
BEST_CKPT_PATH = str(Path(CKPT_DIR) / "best.pt")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
IMG_ENCODER    = "vgg16"
IMG_FEAT_DIM   = 4096
TEXT_ENCODER   = "microsoft/deberta-v3-base"
TEXT_FEAT_DIM  = 768
FUSION_DIM     = 4864                   # 4096 + 768
MLP_HIDDEN     = 1024
DROPOUT        = 0.5

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
SEED           = 42
BATCH_SIZE     = 64
LR_IMAGE  = 5e-5
LR_TEXT  = 5e-4
WEIGHT_DECAY   = 0.05
EPOCHS         = 30
NUM_WORKERS    = 4

# ---------------------------------------------------------------------------
# VGG16 Fine-tune Control
# ---------------------------------------------------------------------------
FREEZE_CONV    = True

# ---------------------------------------------------------------------------
# DeBERTa Fine-tune Control
# ---------------------------------------------------------------------------
FREEZE_DEBERTA              = True
FREEZE_DEBERTA_ENCODER_LAYERS = 10

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
DEVICE         = "cuda"
PIN_MEMORY     = True
EARLY_STOP     = False
PATIENCE       = 5
USE_SOFT_LABEL = False
