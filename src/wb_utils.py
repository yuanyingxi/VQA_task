"""
Weights & Biases integration wrapper.

All public functions are no-ops if wandb is not installed, not logged in,
or explicitly disabled.  This keeps the training pipeline working
with or without W&B — existing log-file behaviour is untouched.
"""
from typing import Any, Dict, List, Optional

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

_wandb_enabled: bool = False


def init_wandb(
    project: str,
    run_name: str,
    config: Optional[Dict[str, Any]] = None,
    tags: Optional[List[str]] = None,
    group: Optional[str] = None,
    job_type: Optional[str] = None,
    enabled: bool = True,
) -> bool:
    """
    Initialize a W&B run.

    Returns ``True`` if W&B is active, ``False`` otherwise (not installed,
    not logged in, or disabled).  Failure is non-fatal — the caller should
    continue training without W&B.
    """
    global _wandb_enabled

    if not enabled:
        _wandb_enabled = False
        return False

    if not _WANDB_AVAILABLE:
        print("[W&B] wandb not installed — skipping. "
              "Install with: pip install wandb")
        _wandb_enabled = False
        return False

    try:
        wandb.init(
            project=project,
            name=run_name,
            config=config or {},
            tags=tags or [],
            group=group,
            job_type=job_type,
            settings=wandb.Settings(start_method="thread"),
        )
        _wandb_enabled = True
        return True
    except Exception as exc:
        print(f"[W&B] Init failed (not logged in?): {exc}")
        print("[W&B] Run `wandb login` to authenticate. "
              "Continuing without W&B.")
        _wandb_enabled = False
        return False


def define_metrics() -> None:
    """
    Define custom step axes so batch-level and epoch-level metrics
    don't collide on W&B's internal (monotonic) step counter.

    Call once after init_wandb().
    """
    if not _wandb_enabled:
        return
    # Custom x-axis metrics
    wandb.define_metric("batch_step")
    wandb.define_metric("epoch")
    # Batch-level metrics — plotted against batch_step
    wandb.define_metric("train/batch_*", step_metric="batch_step")
    wandb.define_metric("train/running_*", step_metric="batch_step")
    # Epoch-level metrics — plotted against epoch
    wandb.define_metric("train/epoch_*", step_metric="epoch")
    wandb.define_metric("val/*", step_metric="epoch")
    wandb.define_metric("best/*", step_metric="epoch")
    wandb.define_metric("lr/*", step_metric="epoch")
    wandb.define_metric("final/*", step_metric="epoch")
    wandb.define_metric("trial/*", step_metric="epoch")


def log_wandb(metrics: Dict[str, Any], step: Optional[int] = None) -> None:
    """Log a dict of metrics to the active W&B run.  No-op if not enabled."""
    if not _wandb_enabled:
        return
    if step is not None:
        wandb.log(metrics, step=step)
    else:
        wandb.log(metrics)


def finish_wandb() -> None:
    """Finish the current W&B run (flush buffers, mark run as done)."""
    global _wandb_enabled
    if not _wandb_enabled:
        return
    wandb.finish()
    _wandb_enabled = False


def is_wandb_enabled() -> bool:
    """Return whether a W&B run is currently active."""
    return _wandb_enabled
