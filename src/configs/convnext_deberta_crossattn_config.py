"""
ConvNeXt-Base + DEBERTA + Cross-Attention (MCAN-ed) configuration for VizWiz-VQA.
"""
import os
from pathlib import Path

from src.configs.path_cfgs import (
    PROJECT_ROOT,
    TRAIN_ANN, VAL_ANN, TEST_ANN,
    TRAIN_IMG_ROOT, VAL_IMG_ROOT, TEST_IMG_ROOT, TEXT_MAX_LEN
)

# Model name (overridable via env var)
MODEL_NAME = os.environ.get("VQA_MODEL_NAME", "convnext_deberta_crossattn")

CKPT_DIR       = str(PROJECT_ROOT / "checkpoints" / MODEL_NAME)
OUTPUT_DIR     = str(PROJECT_ROOT / "outputs" / MODEL_NAME)
LOG_DIR        = str(PROJECT_ROOT / "logs" / MODEL_NAME)
BEST_CKPT_PATH = str(Path(CKPT_DIR) / "best.pt")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
IMG_ENCODER    = "convnext_base"        # visual backbone
IMG_FEAT_DIM   = 1024                   # ConvNeXt-B visual channel dim
TEXT_ENCODER = "microsoft/deberta-v3-base"
TEXT_FEAT_DIM  = 768                    # DeBERTa hidden dim
DROPOUT        = 0.5

# Cross-Attention Fusion (MCAN-ed)
D_MODEL             = 512                    # common projection dim
NHEAD               = 8                      # multi-head attention heads
D_FFN               = 2048                   # FFN hidden dim
NUM_LAYERS          = 3                      # stacked encoder/decoder layers
MLP_HIDDEN          = 1024                   # classifier MLP hidden size
CROSS_ATTN_DROPOUT  = 0.1                    # dropout for attn

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
SEED           = 42
BATCH_SIZE     = 64
LR_IMAGE  = 5e-5                 # ConvNeXt-B
LR_TEXT  = 5e-4                 # DeBERTa
LR_FUSION    = 1e-4                 # fusion head (random init, large param count)
                                      # lowered from 5e-4 for training stability
WEIGHT_DECAY   = 0.05
WEIGHT_DECAY_FUSION = 0.01          # fusion head (random init, needs lower WD)
EPOCHS         = 30
NUM_WORKERS    = 4

# Gradient clipping (critical for transformer training stability)
GRAD_CLIP      = 1.0

# Warmup epochs (longer warmup for large random-init fusion params)
WARMUP_EPOCHS  = 5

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
EARLY_STOP     = False
PATIENCE       = 3
USE_SOFT_LABEL = False
