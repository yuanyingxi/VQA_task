"""
Optuna hyperparameter tuning for VizWiz-VQA.

Usage:
    python -m scripts.tune --model_name res50_lstm_concat --n_trials 30
    python -m scripts.tune --model_name vit_lstm_concat   --n_trials 30
"""
import argparse
import logging
import os
import sys
from pathlib import Path

# Add project root to path so `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import optuna
from optuna.pruners import MedianPruner

from scripts.train import train_model
from src.utils import get_logger, now_str
import src.configs.path_cfgs as path_cfg


# ── Per-model search spaces ──────────────────────────────────────────────────
SEARCH_SPACES = {
    "res50_lstm_concat": {
        "lr":           {"low": 5e-5, "high": 3e-4},
        "weight_decay": {"low": 1e-5, "high": 1e-2},
    },
    "vit_lstm_concat": {
        "lr":           {"low": 2e-5, "high": 2e-4},
        "weight_decay": {"low": 0.01, "high": 0.1},
    },
}


# ── Callbacks for Optuna logging ─────────────────────────────────────────────

class LoggingCallback:
    """Optuna callback that logs trial lifecycle events."""

    def __init__(self, logger: logging.Logger, model_name: str):
        self.logger = logger
        self.model_name = model_name

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            self.logger.info(
                "Trial %3d | VQA=%.4f | lr=%.6f | wd=%.1e",
                trial.number, trial.value,
                trial.params.get("lr", 0),
                trial.params.get("weight_decay", 0),
            )
        elif trial.state == optuna.trial.TrialState.PRUNED:
            self.logger.info("Trial %3d | PRUNED | lr=%.6f | wd=%.1e",
                             trial.number,
                             trial.params.get("lr", 0),
                             trial.params.get("weight_decay", 0))


def objective_factory(model_name: str, logger: logging.Logger):
    """Return an objective function for the given model."""

    space = SEARCH_SPACES.get(model_name)
    if space is None:
        raise ValueError(f"Unknown model '{model_name}'. Known: {list(SEARCH_SPACES)}")

    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", space["lr"]["low"], space["lr"]["high"], log=True)
        wd = trial.suggest_float(
            "weight_decay", space["weight_decay"]["low"], space["weight_decay"]["high"], log=True,
        )

        logger.info("Trial %3d | START  | lr=%.6f | wd=%.1e", trial.number, lr, wd)

        try:
            best_vqa = train_model(
                model_name=model_name,
                epochs=30, lr=lr, weight_decay=wd,
                early_stop=True, patience=5,
                trial=trial,
            )
        except optuna.TrialPruned:
            logger.info("Trial %3d | PRUNED at epoch", trial.number)
            raise
        except Exception as e:
            logger.error("Trial %3d | FAILED: %s", trial.number, e)
            raise optuna.TrialPruned()

        logger.info("Trial %3d | DONE   | VQA=%.4f", trial.number, best_vqa)
        return best_vqa

    return objective


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna hyperparameter tuning")
    parser.add_argument("--model_name", type=str, required=True,
                        help="Model name to tune (e.g., res50_lstm_concat)")
    parser.add_argument("--n_trials", type=int, default=30,
                        help="Number of Optuna trials (default: 30)")
    parser.add_argument("--study_name", type=str, default=None,
                        help="Study name (default: <model_name>_tune)")
    parser.add_argument("--storage", type=str, default=None,
                        help="SQLite URL (default: sqlite:///optuna_<model_name>.db)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--timeout", type=int, default=None,
                        help="Stop after N seconds (default: no limit)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_name = args.model_name
    study_name = args.study_name or f"{model_name}_tune"
    storage_url = args.storage or f"sqlite:///optuna_{model_name}.db"

    if model_name not in SEARCH_SPACES:
        print(f"Error: unknown model '{model_name}'. Available: {list(SEARCH_SPACES)}", file=sys.stderr)
        sys.exit(1)

    # ── Logger (log file goes under logs/<model_name>/tune_<timestamp>.log) ──
    log_dir = str(Path(path_cfg.PROJECT_ROOT) / "logs" / model_name)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"tune_{now_str()}.log")
    logger = get_logger(f"tune_{model_name}", log_file=log_file)

    # ── Study ──
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        load_if_exists=True,
        direction="maximize",
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=5, interval_steps=1),
    )

    logger.info("Study '%s' — maximizing val VQA Acc", study_name)
    logger.info("  Model:    %s", model_name)
    logger.info("  Trials:   %d", args.n_trials)
    logger.info("  Storage:  %s", storage_url)
    logger.info("  Pruner:   MedianPruner (startup=5, warmup=5)")
    if args.timeout:
        logger.info("  Timeout:  %ds", args.timeout)
    logger.info("-" * 60)

    objective = objective_factory(model_name, logger)
    callback = LoggingCallback(logger, model_name)

    study.optimize(
        objective,
        n_trials=args.n_trials,
        timeout=args.timeout,
        show_progress_bar=True,
        callbacks=[callback],
    )

    logger.info("=" * 60)
    logger.info("Tuning complete!")
    logger.info("  Best trial:  #%d", study.best_trial.number)
    logger.info("  Best VQA:    %.4f", study.best_trial.value)
    logger.info("  Best params:")
    for key, val in study.best_trial.params.items():
        formatted = f"{val:.6f}" if isinstance(val, float) else str(val)
        logger.info("    %s: %s", key, formatted)
    logger.info("To retrain:")
    logger.info(
        "  python -m scripts.train --model_name %s "
        "--lr %.6f --weight_decay %.1e",
        model_name,
        study.best_trial.params["lr"],
        study.best_trial.params["weight_decay"],
    )

    # Also print to console for convenience
    print(f"\nBest VQA Acc: {study.best_trial.value:.4f}")
    print(f"Best lr={study.best_trial.params['lr']:.6f}  "
          f"wd={study.best_trial.params['weight_decay']:.1e}")
    print(f"Log: {log_file}")


if __name__ == "__main__":
    main()
