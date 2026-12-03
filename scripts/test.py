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

from src.configs import get_config
from src.utils import get_logger, AverageMeter, now_str
from src.wb_utils import init_wandb, log_wandb, finish_wandb
from src.dataset import VizWizVQADataset, build_question_vocab
from src.engine import predict
from src.metrics import vqa_accuracy, sbert_similarity
from src.augmentation import build_val_transform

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
    "vgg_bert_concat": ("src.models.vgg_bert_concat", "VGG_BERT_Concat"),
    "vgg_deberta_concat": ("src.models.vgg_deberta_concat", "VGG_DeBERTa_Concat"),
    "vgg_distilbert_concat": ("src.models.vgg_distilbert_concat", "VGG_DistilBERT_Concat"),
    "vgg_roberta_concat": ("src.models.vgg_roberta_concat", "VGG_RoBERTa_Concat"),
    "res50_lstm_concat": ("src.models.res50_lstm_concat", "ResNet_LSTM_Concat"),
    "vit_lstm_concat": ("src.models.vit_lstm_concat", "ViT_LSTM_Concat"),
    "convnext_lstm_concat": ("src.models.convnext_lstm_concat", "ConvNeXt_LSTM_Concat"),
    "convnext_deberta_concat": ("src.models.convnext_deberta_concat", "ConvNeXt_DeBERTa_Concat"),
    "convnext_deberta_crossattn": ("src.models.convnext_deberta_crossattn", "ConvNeXt_DeBERTa_CrossAttention"),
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
    parser.add_argument("--no_cache_images", action="store_true",
                        help="Disable preloading images into RAM (save memory, slower I/O)")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Disable Weights & Biases logging (log files still work)")
    parser.add_argument("--degradation", type=str, default=None,
                        choices=["blur", "noise", "brightness", "jpeg", "occlusion"],
                        help="Apply a test-time degradation (robustness analysis). "
                             "None = clean evaluation (default).")
    parser.add_argument("--severity", type=int, default=1, choices=[1, 2, 3, 4, 5],
                        help="Degradation severity 1..5 (only used with --degradation)")
    parser.add_argument("--deg_seed", type=int, default=0,
                        help="Fixed seed for stochastic degradations (noise/occlusion)")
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

    # ── Load checkpoint & vocabs ──
    checkpoint = torch.load(args.ckpt, map_location="cpu")

    save_dir = args.save_dir
    with open(os.path.join(save_dir, "answer_vocab.json"), "r", encoding="utf-8") as f:
        vocab_data = json.load(f)
    answer_to_idx = vocab_data["answer_to_idx"]
    idx_to_answer = {int(k): v for k, v in vocab_data["idx_to_answer"].items()}
    num_answers = len(answer_to_idx)

    with open(os.path.join(save_dir, "question_vocab.json"), "r", encoding="utf-8") as f:
        word_to_idx = json.load(f)
    vocab_size = len(word_to_idx)

    logger.info(
        "Checkpoint: %s (epoch %s) | answer_vocab=%d  question_vocab=%d",
        args.ckpt, checkpoint.get("epoch", "?"), num_answers, vocab_size,
    )

    # ── W&B init ──
    ckpt_basename = os.path.splitext(os.path.basename(args.ckpt))[0]
    aug_label = ckpt_basename.replace("best_", "", 1) if ckpt_basename.startswith("best_") else ckpt_basename
    if aug_label in ("best", "") or aug_label.startswith("20"):  # timestamp/baseline
        aug_label = "baseline"
    wb_project = os.environ.get("WANDB_PROJECT", "vizwiz-vqa")
    wb_run_name = f"{model_name}_{args.split}_{aug_label}_{ts}"
    wb_tags = ["eval", model_name, aug_label]
    wb_config = {
        "model_name": model_name,
        "ckpt": args.ckpt,
        "split": args.split,
        "batch_size": args.batch_size,
        "augmentation": aug_label,
        "ckpt_epoch": checkpoint.get("epoch", "?"),
        "num_answers": num_answers,
        "vocab_size": vocab_size,
    }
    wb_active = init_wandb(
        project=wb_project,
        run_name=wb_run_name,
        config=wb_config,
        tags=wb_tags,
        group=model_name,
        job_type="eval",
        enabled=not args.no_wandb,
    )
    if wb_active:
        logger.info("W&B run: %s (project=%s)", wb_run_name, wb_project)

    # Disable image preloading — test doesn't need it
    os.environ.setdefault("VQA_CACHE_IMAGES", "0")

    # ── Dataset & DataLoader ──────────────────────────────────────────
    if args.split == "val":
        ann_path = VAL_ANN
        img_root = VAL_IMG_ROOT
    else:
        ann_path = TEST_ANN
        img_root = TEST_IMG_ROOT

    if args.degradation:
        transform = build_eval_transform_with_degradation(
            args.degradation, args.severity, seed=args.deg_seed)
        logger.info("Degradation eval: %s (severity=%d, seed=%d)",
                    args.degradation, args.severity, args.deg_seed)
    else:
        transform = build_val_transform()

    use_tf_text_encoder = hasattr(cfg, "TEXT_ENCODER")
    text_encoder_name = getattr(cfg, "TEXT_ENCODER", None)
    text_max_len = getattr(cfg, "TEXT_MAX_LEN", None)
    dataset = VizWizVQADataset(
        ann_path=ann_path,
        img_root=img_root,
        answer_to_idx=answer_to_idx,
        word_to_idx=word_to_idx,
        transform=transform,
        max_samples=None,
        use_tf_text_encoder=use_tf_text_encoder,
        text_encoder_name=text_encoder_name,
        text_max_len=text_max_len,
        cache_images=not args.no_cache_images,
    )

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

    logger.info("Data: %s split, %d samples | device=%s", args.split, len(dataset), device)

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

    # ── W&B eval metrics & finish ──
    log_wandb({
        f"{args.split}/vqa_acc": vqa_meter.avg,
        f"{args.split}/sbert_sim": sbert_meter.avg,
        f"{args.split}/num_samples": vqa_meter.count,
    })
    finish_wandb()


if __name__ == "__main__":
    main()
