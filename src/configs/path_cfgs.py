from pathlib import Path

# Project & Data Root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "VizWiz-VQA" / "raw"

ANNOT_DIR = DATA_ROOT / "Annotations"
TRAIN_ANN  = str(ANNOT_DIR / "train.json")
VAL_ANN    = str(ANNOT_DIR / "val.json")
TEST_ANN   = str(ANNOT_DIR / "test.json")

TRAIN_IMG_ROOT = str(DATA_ROOT / "train" / "train")
VAL_IMG_ROOT   = str(DATA_ROOT / "val"   / "val")
TEST_IMG_ROOT  = str(DATA_ROOT / "test"  / "test")

# Vocabulary
MAX_QUSETION_VOCAB = 10000    # max question word vocabulary size
MAX_QUESTION       = 30       # max question length
ANSWER_TOP_K       = 1000     # keep top-K most frequent answers

# Token Constants
PAD_TOKEN = "<pad>"  # fill token for padding
UNK_TOKEN = "<unk>"  # replacement for out-of-vocabulary words

# BERT Tokenizer (shared by all BERT-based models)
TEXT_ENCODER = "bert-base-uncased"
BERT_MAX_LEN = 64