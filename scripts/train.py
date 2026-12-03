"""
Usage:
    python -m scripts.train [--epochs N] [--batch_size N] [--lr_image F] [--lr_text F] ...
"""
import argparse
import importlib
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Optional

# Add project root to path so `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import optuna
except ImportError:
    optuna = None

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

warnings.filterwarnings(
    "ignore",
    message="The epoch parameter in `scheduler.step\\(\\)`",
    category=UserWarning,
)

from src.utils import set_seed, get_logger, now_str
from src.wb_utils import init_wandb, define_metrics, log_wandb, finish_wandb
from src.dataset import (
    build_answer_vocab,
    build_question_vocab,
    VizWizVQADataset,
)

from src.configs.path_cfgs import (
    TRAIN_ANN, VAL_ANN, TEST_ANN,
    TRAIN_IMG_ROOT, VAL_IMG_ROOT, TEST_IMG_ROOT,
    MAX_QUSETION_VOCAB, MAX_QUESTION,
)

from src.engine import train_one_epoch, validate, predict
from src.configs import get_config
import src.configs.path_cfgs as path_cfg 
from src.augmentation import build_train_transform, build_val_transform, get_batch_aug_fn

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
    """
    Dynamically import and return the model class by name.
    """
    if model_name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {list(_MODEL_REGISTRY.keys())}"
        )
    mod_path, cls_name = _MODEL_REGISTRY[model_name]
    mod = importlib.import_module(mod_path)
    return getattr(mod, cls_name)


def train_model(
    model_name: str,
    *,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr_image: Optional[float] = None,
    lr_text: Optional[float] = None,
    weight_decay: Optional[float] = None,
    seed: Optional[int] = None,
    top_k_answers: Optional[int] = None,
    early_stop: bool = False,
    patience: Optional[int] = None,
    use_soft: Optional[bool] = None,
    text_encoder: Optional[str] = None,
    cache_images: bool = True,
    augmentation: Optional[str] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    save_dir: Optional[str] = None,
    log_dir: Optional[str] = None,
    trial=None,
    no_wandb: bool = False,
) -> float:
    """
    train VQA model with given hyper-params, return best val VQA Acc.
    """
    cfg = get_config(model_name)

    # ── resolve defaults from config ──
    def _cfg(key: str, default):
        return getattr(cfg, key, default)

    epochs = epochs if epochs is not None else _cfg("EPOCHS", 30)
    batch_size = batch_size if batch_size is not None else _cfg("BATCH_SIZE", 64)
    lr_text = lr_text if lr_text is not None else _cfg("LR_TEXT", 1e-4)
    lr_image = lr_image if lr_image is not None else _cfg("LR_IMAGE", lr_text * 0.1)
    weight_decay = weight_decay if weight_decay is not None else _cfg("WEIGHT_DECAY", 0.0)
    seed = seed if seed is not None else _cfg("SEED", 42)
    top_k_answers = top_k_answers if top_k_answers is not None else _cfg("ANSWER_TOP_K", 1000)
    patience = patience if patience is not None else _cfg("PATIENCE", 3)
    use_soft = use_soft if use_soft is not None else getattr(cfg, "USE_SOFT_LABEL", False)
    use_tf_text_encoder = hasattr(cfg, "TEXT_ENCODER")
    text_encoder_name = text_encoder or getattr(cfg, "TEXT_ENCODER", None)
    text_max_len = getattr(cfg, "TEXT_MAX_LEN", None)

    # ── paths ──
    project_root = Path(path_cfg.PROJECT_ROOT)
    ts = now_str()

    if trial is not None:
        subdir = f"trial_{trial.number:03d}"
        save_dir = save_dir or str(project_root / "checkpoints" / model_name / subdir)
        log_dir = log_dir or str(project_root / "logs" / model_name / subdir)
    else:
        save_dir = save_dir or str(project_root / "checkpoints" / model_name)
        log_dir = log_dir or str(project_root / "logs" / model_name)

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # ── logger ──
    log_file = os.path.join(log_dir, f"train_{ts}.log")
    logger = get_logger(f"train_{model_name}_{ts}", log_file=log_file)

    # ── seed / device ──
    set_seed(seed)
    lr_fusion = getattr(cfg, "LR_FUSION", lr_text)
    wd_fusion = getattr(cfg, "WEIGHT_DECAY_FUSION", weight_decay)
    grad_clip = getattr(cfg, "GRAD_CLIP", None)
    warmup_epochs_cfg = getattr(cfg, "WARMUP_EPOCHS", None)
    logger.info(
        "Hyper-params: epochs=%d  batch=%d  seed=%d  top_k=%d  early_stop=%s  patience=%d  soft_label=%s",
        epochs, batch_size, seed, top_k_answers, early_stop, patience, use_soft,
    )
    logger.info(
        "Hyper-params (LR-related): image_lr=%.6f  text_lr=%.6f  fusion_lr=%.6f  wd=%.1e  fusion_wd=%.1e",
        lr_image, lr_text, lr_fusion, weight_decay, wd_fusion,
    )
    if grad_clip is not None:
        logger.info("Gradient clipping: max_norm=%.1f", grad_clip)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # ── Load annotations ──
    with open(TRAIN_ANN, "r", encoding="utf-8") as f:
        train_ann = json.load(f)
    with open(VAL_ANN, "r", encoding="utf-8") as f:
        val_ann = json.load(f)

    if max_train_samples:
        train_ann = train_ann[:max_train_samples]
    if max_val_samples:
        val_ann = val_ann[:max_val_samples]

    # ── Build vocab ──
    answer_to_idx, idx_to_answer = build_answer_vocab(
        train_ann + val_ann, top_k=top_k_answers,
    )
    num_answers = len(answer_to_idx)

    # Save answer vocab
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "answer_vocab.json"), "w", encoding="utf-8") as f:
        json.dump({
            "answer_to_idx": answer_to_idx,
            "idx_to_answer": {int(k): v for k, v in idx_to_answer.items()},
        }, f)

    word_to_idx, _, vocab_size = build_question_vocab(
        train_ann + val_ann, max_vocab=MAX_QUSETION_VOCAB,
    )

    with open(os.path.join(save_dir, "question_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(word_to_idx, f)

    logger.info(
        "Data: train=%d  val=%d  answer_vocab=%d  question_vocab=%d",
        len(train_ann), len(val_ann), num_answers, vocab_size,
    )

    # ── Datasets & DataLoaders ──
    aug_name = augmentation if augmentation is not None else getattr(cfg, "AUGMENTATION", None)
    logger.info("Data augmentation: %s", aug_name if aug_name else "none")
    train_transform = build_train_transform(aug_name)
    val_transform = build_val_transform()
    batch_aug_fn = get_batch_aug_fn(aug_name, num_classes=num_answers)  # None for non-mixup/cutmix augs

    train_dataset = VizWizVQADataset(
        ann_path=TRAIN_ANN, img_root=TRAIN_IMG_ROOT,
        answer_to_idx=answer_to_idx, word_to_idx=word_to_idx,
        transform=train_transform, max_samples=max_train_samples,
        use_soft_label=use_soft, use_tf_text_encoder=use_tf_text_encoder,
        text_encoder_name=text_encoder_name, text_max_len=text_max_len,
        cache_images=False if aug_name else cache_images,
    )
    val_dataset = VizWizVQADataset(
        ann_path=VAL_ANN, img_root=VAL_IMG_ROOT,
        answer_to_idx=answer_to_idx, word_to_idx=word_to_idx,
        transform=val_transform, max_samples=max_val_samples,
        use_soft_label=use_soft, use_tf_text_encoder=use_tf_text_encoder,
        text_encoder_name=text_encoder_name, text_max_len=text_max_len,
        cache_images=cache_images,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY,
    )

    # ── Model ──
    logger.info("Building model (%s)...", cfg.MODEL_NAME)
    ModelClass = _get_model_class(cfg.MODEL_NAME)
    model = ModelClass(vocab_size=vocab_size, num_answers=num_answers)
    model.to(device)
    logger.info("Model parameters: %.2fM", sum(p.numel() for p in model.parameters()) / 1e6)
    logger.info("Trainable parameters: %.2fM",
                sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6)
    

    # ── Optimizer, loss, scheduler ──
    # Discriminative learning rates:
    #   image_encoder: lr_image  (protect pretrained features)
    #   text_encoder:  lr_text   (pretrained language model)
    #   fusion head:   lr_fusion (randomly initialized)
    image_params = [
        p for p in model.image_encoder.parameters() if p.requires_grad
    ]

    # Separate fusion head only when the model exposes both text_encoder and fusion.
    # This keeps concat/simple-fusion baselines compatible with the original 2-group setup.
    if hasattr(model, "text_encoder") and hasattr(model, "fusion"):
        text_params = [
            p for p in model.text_encoder.parameters() if p.requires_grad
        ]
        fusion_params = [
            p for p in model.fusion.parameters() if p.requires_grad
        ]
        optimizer = torch.optim.AdamW([
            {"params": image_params,  "lr": lr_image,  "weight_decay": weight_decay},
            {"params": text_params,   "lr": lr_text,   "weight_decay": weight_decay},
            {"params": fusion_params, "lr": lr_fusion, "weight_decay": wd_fusion},
        ])
    else:
        # Fallback for models without separate text_encoder/fusion attributes:
        # group all non-image trainable parameters as the "head".
        image_ids = {id(p) for p in image_params}
        head_params = [
            p for p in model.parameters()
            if p.requires_grad and id(p) not in image_ids
        ]
        optimizer = torch.optim.AdamW([
            {"params": image_params, "lr": lr_image},
            {"params": head_params,  "lr": lr_text},
        ], weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    num_batches_per_epoch = len(train_loader)
    warmup_epochs = warmup_epochs_cfg if warmup_epochs_cfg is not None else max(1, epochs // 20)
    warmup_batches = warmup_epochs * num_batches_per_epoch
    total_batches = epochs * num_batches_per_epoch

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_batches,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_batches - warmup_batches,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_batches],
    )
    logger.info(
        "LR schedule: warmup %d batches (%.1f epochs), "
        "then cosine decay over %d batches (%.1f epochs)",
        warmup_batches, warmup_epochs,
        total_batches - warmup_batches, epochs - warmup_epochs,
    )

    # ── W&B init ──
    aug_label = aug_name if aug_name else "baseline"
    wb_project = os.environ.get("WANDB_PROJECT", "vizwiz-vqa")
    wb_run_name = f"{model_name}_{aug_label}_{ts}"
    if trial is not None:
        wb_run_name = f"{model_name}_{aug_label}_trial{trial.number:03d}_{ts}"
    wb_tags = ["train", model_name, aug_label]
    if trial is not None:
        wb_tags.append("optuna")
    wb_config = {
        "model_name": model_name,
        "augmentation": aug_label,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr_image": lr_image,
        "lr_text": lr_text,
        "lr_fusion": lr_fusion,
        "weight_decay": weight_decay,
        "weight_decay_fusion": wd_fusion,
        "grad_clip": grad_clip,
        "warmup_epochs": warmup_epochs_cfg if warmup_epochs_cfg is not None else max(1, epochs // 20),
        "seed": seed,
        "top_k_answers": top_k_answers,
        "early_stop": early_stop,
        "patience": patience,
        "use_soft_label": use_soft,
        "num_answers": num_answers,
        "vocab_size": vocab_size,
        "num_train_samples": len(train_ann),
        "num_val_samples": len(val_ann),
        "total_params_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "trainable_params_M": sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6,
    }
    if text_encoder_name:
        wb_config["text_encoder"] = text_encoder_name
    if text_max_len:
        wb_config["text_max_len"] = text_max_len
    if trial is not None:
        wb_config["trial_number"] = trial.number

    wb_active = init_wandb(
        project=wb_project,
        run_name=wb_run_name,
        config=wb_config,
        tags=wb_tags,
        group=model_name,
        job_type="train",
        enabled=not no_wandb,
    )
    if wb_active:
        define_metrics()
        logger.info("W&B run: %s (project=%s)", wb_run_name, wb_project)
    else:
        logger.info("W&B not active — log files only")

    # ── Training loop ──
    best_vqa_acc = 0.0
    best_epoch = -1
    best_state_dict = None
    epochs_no_improve = 0

    logger.info("=" * 60)
    logger.info("Starting training for %d epochs", epochs)
    logger.info("=" * 60)

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, logger,
            scheduler=scheduler, batch_aug_fn=batch_aug_fn,
            grad_clip=grad_clip,
        )
        val_metrics = validate(
            model, val_loader, criterion, device, idx_to_answer, logger,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            "Epoch %2d | Train Loss %.4f | Train Acc %.4f | Val Loss %.4f | "
            "Val Acc %.4f | Val VQA %.4f | LR %.6f",
            epoch,
            train_metrics["loss"], train_metrics["acc"],
            val_metrics["loss"], val_metrics["acc"], val_metrics["vqa_acc"],
            current_lr,
        )

        # Optuna pruning (if called from tune.py)
        if trial is not None:
            trial.report(val_metrics["vqa_acc"], epoch)
            if trial.should_prune():
                logger.info("Trial %d pruned at epoch %d (VQA=%.4f)",
                            trial.number, epoch, val_metrics["vqa_acc"])
                log_wandb({"epoch": epoch, "trial/pruned": 1, "trial/prune_epoch": epoch})
                raise optuna.TrialPruned()

        # Track best model in memory only (no disk I/O during training)
        is_new_best = val_metrics["vqa_acc"] > best_vqa_acc
        if is_new_best:
            best_vqa_acc = val_metrics["vqa_acc"]
            best_epoch = epoch
            best_state_dict = model.state_dict()
            epochs_no_improve = 0
            logger.info("New best VQA Acc: %.4f at epoch %d", best_vqa_acc, best_epoch)
        else:
            epochs_no_improve += 1

        # ── W&B per-epoch logging ──
        lr_metrics = {}
        group_names = ["image", "text", "fusion"]
        for i, pg in enumerate(optimizer.param_groups):
            name = group_names[i] if i < len(group_names) else f"group_{i}"
            lr_metrics[f"lr/{name}"] = pg["lr"]
        log_wandb({
            "epoch": epoch,
            "train/epoch_loss": train_metrics["loss"],
            "train/epoch_acc": train_metrics["acc"],
            "val/loss": val_metrics["loss"],
            "val/acc": val_metrics["acc"],
            "val/vqa_acc": val_metrics["vqa_acc"],
            "best/vqa_acc": best_vqa_acc,
            "best/epoch": best_epoch,
            "is_new_best": 1 if is_new_best else 0,
            **lr_metrics,
        })

        # Early stopping (after W&B log so this epoch's metrics are recorded)
        if not is_new_best and early_stop and epochs_no_improve >= patience:
            logger.info(
                "Early stopping at epoch %d: no improvement for %d epochs "
                "(best VQA %.4f at epoch %d)",
                epoch, epochs_no_improve, best_vqa_acc, best_epoch,
            )
            break

    logger.info("=" * 60)
    logger.info("Training finished. Best VQA Acc: %.4f at epoch %d", best_vqa_acc, best_epoch)

    # Save best model once at the end (timestamped + overwrite latest)
    if best_state_dict is not None:
        ts_path = os.path.join(save_dir, f"best_{ts}.pt")
        torch.save({
            "epoch": best_epoch,
            "model_state_dict": best_state_dict,
            "best_vqa_acc": best_vqa_acc,
        }, ts_path)
        logger.info("Best model saved to %s", ts_path)

        latest_path = os.path.join(save_dir, "best.pt")
        torch.save({
            "epoch": best_epoch,
            "model_state_dict": best_state_dict,
            "best_vqa_acc": best_vqa_acc,
        }, latest_path)
        logger.info("Best model saved to %s", latest_path)
    else:
        logger.warning("No best model saved (no improvement over initial 0.0 VQA)")

    # ── W&B final log & finish ──
    log_wandb({
        "epoch": epoch,
        "final/best_vqa_acc": best_vqa_acc,
        "final/best_epoch": best_epoch,
        "final/total_epochs_trained": epoch,
    })
    finish_wandb()

    return best_vqa_acc


def parse_args() -> argparse.Namespace:
    """
    adjust hyperparameters dynamically through terminal commands
    """
    parser = argparse.ArgumentParser(description="VizWiz-VQA Training")
    parser.add_argument("--model_name", type=str, default=None,
                        help="Model name (subdirectory under checkpoints/outputs/logs; "
                             "default: {MODEL_NAME}, env: VQA_MODEL_NAME)")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr_image", type=float, default=None, help="Image encoder learning rate")
    parser.add_argument("--lr_text", type=float, default=None, help="Text encoder learning rate")
    parser.add_argument("--weight_decay", type=float, default=None, help="Weight decay")
    parser.add_argument("--top_k_answers", type=int, default=None, help="Top-K answer vocab")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Checkpoint save dir (default: checkpoints/<model_name>)")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Limit train samples for debug")
    parser.add_argument("--max_val_samples", type=int, default=None, help="Limit val samples for debug")
    parser.add_argument("--log_dir", type=str, default=None,
                        help="Log directory (default: logs/<model_name>)")
    parser.add_argument("--early_stop", action="store_true",
                        help="Stop training when val VQA doesn't improve for --patience epochs")
    parser.add_argument("--patience", type=int, default=None,
                        help="Early-stopping patience (epochs with no improvement)")
    parser.add_argument("--soft_label", action="store_true",
                        help="Use soft labels (default: from config USE_SOFT_LABEL)")
    parser.add_argument("--text_encoder", type=str, default=None,
                        help="Pretrained text encoder name (overrides config)")
    parser.add_argument("--no_cache_images", action="store_true",
                        help="Disable preloading images into RAM (save memory, slower I/O)")
    parser.add_argument("--augmentation", type=str, default=None,
                        help="Data augmentation: random_crop | random_rotation | brightness | gaussian_blur | cutout | augmix | mixup | cutmix")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Disable Weights & Biases logging (log files still work)")
    return parser.parse_args()


def main() -> None:
    global CKPT_DIR, OUTPUT_DIR, LOG_DIR
    args = parse_args()

    model_name = args.model_name or os.environ.get("VQA_MODEL_NAME", "vgg_lstm_concat")
    cfg = get_config(model_name)

    # Recompute paths (in case MODEL_NAME changed via CLI or env var)
    cfg.CKPT_DIR   = str(Path(path_cfg.PROJECT_ROOT) / "checkpoints" / model_name)
    cfg.OUTPUT_DIR = str(Path(path_cfg.PROJECT_ROOT) / "outputs" / model_name)
    cfg.LOG_DIR    = str(Path(path_cfg.PROJECT_ROOT) / "logs" / model_name)

    # Sync module-level names so downstream code sees updated paths
    CKPT_DIR   = cfg.CKPT_DIR
    OUTPUT_DIR = cfg.OUTPUT_DIR
    LOG_DIR    = cfg.LOG_DIR
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Fill args from config where not explicitly provided
    default_map = {
        "epochs": "EPOCHS", "batch_size": "BATCH_SIZE",
        "lr_image": "LR_IMAGE", "lr_text": "LR_TEXT",
        "weight_decay": "WEIGHT_DECAY", "seed": "SEED",
        "top_k_answers": "ANSWER_TOP_K", "patience": "PATIENCE",
    }
    for arg_key, cfg_key in default_map.items():
        arg_val = getattr(args, arg_key)
        if arg_val is None and hasattr(cfg, cfg_key):
            setattr(args, arg_key, getattr(cfg, cfg_key))
    # store_true: default is False, so check separately
    if not args.early_stop and hasattr(cfg, "EARLY_STOP"):
        args.early_stop = getattr(cfg, "EARLY_STOP")
    if not args.soft_label and hasattr(cfg, "USE_SOFT_LABEL"):
        args.soft_label = getattr(cfg, "USE_SOFT_LABEL")

    train_model(
        model_name=model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_image=args.lr_image,
        lr_text=args.lr_text,
        weight_decay=args.weight_decay,
        seed=args.seed,
        top_k_answers=args.top_k_answers,
        early_stop=args.early_stop,
        patience=args.patience,
        use_soft=args.soft_label,
        text_encoder=args.text_encoder,
        cache_images=not args.no_cache_images,
        augmentation=args.augmentation,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        save_dir=args.save_dir or cfg.CKPT_DIR,
        log_dir=args.log_dir or cfg.LOG_DIR,
        no_wandb=args.no_wandb,
    )


if __name__ == "__main__":
    main()
