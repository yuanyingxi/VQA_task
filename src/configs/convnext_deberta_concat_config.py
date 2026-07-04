"""
ConvNeXt-Base + DEBERTA + Concat configuration for VizWiz-VQA.
"""
import os
from pathlib import Path

from src.configs.path_cfgs import (
    PROJECT_ROOT,
    TRAIN_ANN, VAL_ANN, TEST_ANN,
    TRAIN_IMG_ROOT, VAL_IMG_ROOT, TEST_IMG_ROOT, TEXT_MAX_LEN
)

# Model name (overridable via env var)
MODEL_NAME = os.environ.get("VQA_MODEL_NAME", "convnext_deberta_concat")

CKPT_DIR       = str(PROJECT_ROOT / "checkpoints" / MODEL_NAME)
OUTPUT_DIR     = str(PROJECT_ROOT / "outputs" / MODEL_NAME)
LOG_DIR        = str(PROJECT_ROOT / "logs" / MODEL_NAME)
BEST_CKPT_PATH = str(Path(CKPT_DIR) / "best.pt")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
IMG_ENCODER    = "convnext_base"        # visual backbone
IMG_FEAT_DIM   = 1024                   # ConvNeXt-B avgpool feature dim
TEXT_ENCODER = "microsoft/deberta-v3-base"
TEXT_FEAT_DIM  = 768                    # DEBERTA-base [CLS] output dim
FUSION_DIM     = 1792                   # 1024 + 768, concatenated
MLP_HIDDEN     = 1024                   # fusion MLP hidden layer size
DROPOUT        = 0.5

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
SEED           = 42
BATCH_SIZE     = 64
LR_IMAGE  = 5e-5                 # ConvNeXt-B
LR_TEXT  = 5e-4                 # DEBERTA + fusion
WEIGHT_DECAY   = 0.05               # DEBERTA-typical weight decay
EPOCHS         = 30
NUM_WORKERS    = 4

# ---------------------------------------------------------------------------
# ConvNeXt-B Fine-tune Control
# ---------------------------------------------------------------------------
FREEZE_BACKBONE = True
FREEZE_ENCODER_LAYERS = 3    # freeze stem + stage0/1/2, keep stage3 trainable

# ---------------------------------------------------------------------------
# DEBERTA Fine-tune Control
# ---------------------------------------------------------------------------
FREEZE_DEBERTA = True
FREEZE_DEBERTA_ENCODER_LAYERS = 10   # freeze first 10 of 12 layers;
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

# ---------------------------------------------------------------------------
# Data Augmentation
# ---------------------------------------------------------------------------
AUGMENTATION = None