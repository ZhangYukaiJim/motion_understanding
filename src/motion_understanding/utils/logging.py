from __future__ import annotations

import os
from pathlib import Path

from lightning.pytorch.loggers import CSVLogger, Logger, WandbLogger


def build_optional_wandb_logger(root_dir: Path, experiment_name: str) -> WandbLogger | None:
    try:
        import wandb
    except Exception:
        return None
    settings = wandb.Settings(start_method="thread", init_timeout=60)
    mode = os.environ.get("WANDB_MODE")
    if mode is None and os.environ.get("WANDB_API_KEY") is None:
        mode = "offline"
    try:
        return WandbLogger(
            save_dir=str(root_dir),
            project=os.environ.get("WANDB_PROJECT", "motion_understanding"),
            name=experiment_name,
            settings=settings,
            mode=mode,
            log_model=False,
        )
    except Exception:
        return None


def build_loggers(root_dir: Path, experiment_name: str) -> Logger | list[Logger]:
    csv_logger = CSVLogger(save_dir=str(root_dir), name=experiment_name)
    wandb_logger = build_optional_wandb_logger(root_dir, experiment_name)
    if wandb_logger is None:
        return csv_logger
    return [csv_logger, wandb_logger]
