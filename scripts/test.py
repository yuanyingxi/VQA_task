"""
Usage:
    python -m scripts.test --ckpt checkpoints/best.pt [--split val] [--batch_size 64]
"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.configs import get_config
from src.utils import get_logger, AverageMeter, now_str
from src.dataset import VizWizVQADataset, build_question_vocab
from src.engine import predict
from src.metrics import vqa_accuracy, sbert_similarity

from src.configs.path_cfgs import (
    TRAIN_ANN, VAL_ANN, TEST_ANN,
    TRAIN_IMG_ROOT, VAL_IMG_ROOT, TEST_IMG_ROOT,
    MAX_QUSETION_VOCAB, MAX_QUESTION,
)

# ---------------------------------------------------------------------------
# Model registry — add new models here
# ---------------------------------------------------------------------------
_MODEL_REGISTRY = {
    "vgg_lstm_concat": ("src.models.vgg_lstm_concat", "VGG_LSTM_Concat"),
    "res50_lstm_concat": ("src.models.res50_lstm_concat", "ResNet_LSTM_Concat"),
    "vit_lstm_concat": ("src.models.vit_lstm_concat", "ViT_LSTM_Concat"),
    "convnext_lstm_concat": ("src.models.convnext_lstm_concat", "ConvNeXt_LSTM_Concat"),
    "convnext_bert_concat": ("src.models.convnext_bert_concat", "ConvNeXt_BERT_Concat"),
    "vit_bert_concat": ("src.models.vit_bert_concat", "ViT_BERT_Concat"),
}


def _get_model_class(model_name: str):
    """Dynamically import and return the model class by name."""
    if model_name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {list(_MODEL_REGISTRY.keys())}"
        )
    mod_path, cls_name = _MODEL_REGISTRY[model_name]
    mod = importlib.import_module(mod_path)
    return getattr(mod, cls_name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VizWiz-VQA Test / Eval")
    parser.add_argument("--model_name", type=str, default=None,
                        help="Model name (subdirectory under checkpoints/outputs/logs; "
                             "default: src.config.MODEL_NAME, env: VQA_MODEL_NAME)")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint .pt file")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Which split to evaluate")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Directory with vocab files (default: checkpoints/<model_name>)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ensure model name, if environment does't have model name, using default vgg_lstm_concat
    model_name = args.model_name or os.environ.get("VQA_MODEL_NAME", "vgg_lstm_concat")

    # ensure model configs
    cfg = get_config(model_name)

    # Recompute paths (in case MODEL_NAME changed via CLI or env var)
    cfg.CKPT_DIR   = str(Path(cfg.PROJECT_ROOT) / "checkpoints" / model_name)
    cfg.OUTPUT_DIR = str(Path(cfg.PROJECT_ROOT) / "outputs" / model_name)

    # Resolve argparse defaults (were captured at module import time)
    args.save_dir = args.save_dir or cfg.CKPT_DIR
    args.batch_size = args.batch_size or cfg.BATCH_SIZE

    # ── Setup log file ──
    ts = now_str()
    log_dir = str(Path(cfg.PROJECT_ROOT) / "logs" / cfg.MODEL_NAME)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{args.split}_{ts}.log")

    logger = get_logger("test", log_file=log_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "Config: model=%s  split=%s  batch=%d  ckpt=%s  device=%s  workers=%d",
        model_name, args.split, args.batch_size, args.ckpt, device, cfg.NUM_WORKERS,
    )

    # ── Load checkpoint ───────────────────────────────────────────────
    logger.info("Loading checkpoint from %s", args.ckpt)
    checkpoint = torch.load(args.ckpt, map_location="cpu")

    # ── Load vocabs ───────────────────────────────────────────────────
    save_dir = args.save_dir
    with open(os.path.join(save_dir, "answer_vocab.json"), "r", encoding="utf-8") as f:
        vocab_data = json.load(f)
    answer_to_idx = vocab_data["answer_to_idx"]
    idx_to_answer = {int(k): v for k, v in vocab_data["idx_to_answer"].items()}
    num_answers = len(answer_to_idx)
    logger.info("Answer vocab size: %d", num_answers)

    with open(os.path.join(save_dir, "question_vocab.json"), "r", encoding="utf-8") as f:
        word_to_idx = json.load(f)
    vocab_size = len(word_to_idx)
    logger.info("Question vocab size: %d", vocab_size)

    # Disable image preloading — test doesn't need it
    os.environ.setdefault("VQA_CACHE_IMAGES", "0")

    # ── Dataset & DataLoader ──────────────────────────────────────────
    if args.split == "val":
        ann_path = VAL_ANN
        img_root = VAL_IMG_ROOT
    else:
        ann_path = TEST_ANN
        img_root = TEST_IMG_ROOT

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    use_bert = "bert" in model_name
    dataset = VizWizVQADataset(
        ann_path=ann_path,
        img_root=img_root,
        answer_to_idx=answer_to_idx,
        word_to_idx=word_to_idx,
        transform=transform,
        max_samples=None,
        use_bert=use_bert,
    )
    logger.info("Loaded %s split with %d samples", args.split, len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY,
    )

    # ── Model ─────────────────────────────────────────────────────────
    ModelClass = _get_model_class(cfg.MODEL_NAME)
    model = ModelClass(
        vocab_size=vocab_size,
        num_answers=num_answers,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    logger.info("Model loaded from epoch %d", checkpoint.get("epoch", "?"))

    # ── Predict ───────────────────────────────────────────────────────
    predictions = predict(model, loader, device, idx_to_answer)

    # Save predictions
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(cfg.OUTPUT_DIR, f"predictions_{args.split}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)
    logger.info("Predictions saved to %s (%d entries)", out_path, len(predictions))

    # ── Evaluate (if answers available) ───────────────────────────────
    # Load annotations to get ground truth answers
    with open(ann_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    # Build a mapping: image_id -> ground_truth_answers
    gt_map = {}
    for ann in annotations:
        img_id = os.path.splitext(ann["image"])[0]
        gt_map[img_id] = ann["answers"]

    vqa_meter = AverageMeter()
    for pred in predictions:
        img_id = pred["image"]
        gt_answers = gt_map.get(img_id, [])
        if gt_answers:
            score = vqa_accuracy(pred["answer"], gt_answers)
            vqa_meter.update(score, 1)

    logger.info(
        "%s VQA Accuracy over %d samples: %.4f",
        args.split, vqa_meter.count, vqa_meter.avg,
    )

    # ── SBERT Similarity ───────────────────────────────────────────────
    sbert_meter = AverageMeter()
    logger.info("Computing SBERT similarity...")
    for pred in predictions:
        img_id = pred["image"]
        gt_answers = gt_map.get(img_id, [])
        if gt_answers:
            score = sbert_similarity(pred["answer"], gt_answers)
            sbert_meter.update(score, 1)

    logger.info(
        "%s SBERT Similarity over %d samples: %.4f",
        args.split, sbert_meter.count, sbert_meter.avg,
    )


if __name__ == "__main__":
    main()
