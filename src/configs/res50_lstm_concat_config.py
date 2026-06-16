"""
ResNet-50 + LSTM + Concat configuration for VizWiz-VQA ablation study.
"""
import os
from pathlib import Path

from src.configs.path_cfgs import (
    PROJECT_ROOT, TRAIN_ANN, VAL_ANN, TEST_ANN,
    TRAIN_IMG_ROOT, VAL_IMG_ROOT, TEST_IMG_ROOT,
    MAX_QUSETION_VOCAB, MAX_QUESTION, ANSWER_TOP_K,
    PAD_TOKEN, UNK_TOKEN,
)

# Model name (overridable via env var)
MODEL_NAME = os.environ.get("VQA_MODEL_NAME", "res50_lstm_concat")

CKPT_DIR       = str(PROJECT_ROOT / "checkpoints" / MODEL_NAME)
OUTPUT_DIR     = str(PROJECT_ROOT / "outputs" / MODEL_NAME)
LOG_DIR        = str(PROJECT_ROOT / "logs" / MODEL_NAME)
BEST_CKPT_PATH = str(Path(CKPT_DIR) / "best.pt")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
IMG_ENCODER   = "resnet50"          # backbone name
IMG_FEAT_DIM  = 2048                # ResNet-50 pooled feature dim (after avgpool)
EMBED_DIM     = 300                 # word embedding dimension
LSTM_HIDDEN   = 1024                # LSTM hidden size
FUSION_DIM    = 3072                # 2048 + 1024, concatenated
MLP_HIDDEN    = 1024                # fusion MLP hidden layer size
DROPOUT       = 0.5

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
SEED          = 42
BATCH_SIZE    = 64
LR_BACKBONE   = 5e-5
LR_HEAD       = 5e-4
WEIGHT_DECAY  = 0.05
EPOCHS        = 30
NUM_WORKERS   = 4

# ---------------------------------------------------------------------------
# ResNet-50 Fine-tune Control
# ---------------------------------------------------------------------------
FREEZE_BACKBONE = True
FREEZE_ENCODER_LAYERS = 2     # the number of unfreezing layers

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
DEVICE        = "cuda"    # will fallback to cpu if unavailable
PIN_MEMORY    = True

# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------
EARLY_STOP     = False     # enable early stopping (set True to activate)
PATIENCE       = 3         # stop after N epochs without val VQA improvement

# ---------------------------------------------------------------------------
# Label Type
# ---------------------------------------------------------------------------
USE_SOFT_LABEL = False      # True=soft labels, False=hard labels
