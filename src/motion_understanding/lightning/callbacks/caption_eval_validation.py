from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import lightning as L
import torch
from torch.utils.data import DataLoader, Subset

from motion_understanding.data import PoseImageDataConfig, PoseImageDataModule, PoseImageDataset, pose_image_collate
from motion_understanding.evaluation import CaptionEvalConfig, DatasetVLMEvaluator, load_vlm_config
from motion_understanding.inference.vlm_hosts import Gemma3Host, build_vlm_host
from motion_understanding.models import PoseImageEncoderConfig

DEFAULT_TRAINING_OUTPUT_PATH = "outputs/eval/${experiment_name}_epoch_${epoch}_val_caption_eval.jsonl"
DEFAULT_TRAINING_METRICS_PATH = "outputs/eval/${experiment_name}_epoch_${epoch}_val_caption_metrics.json"


@dataclass(slots=True)
class TrainingCaptionEvalConfig:
    enabled: bool = False
    every_n_epochs: int | None = 1
    every_n_train_steps: int | None = None
    max_samples: int | None = 64
    batch_size: int = 4
    metric_batch_size: int | None = 4
    num_workers: int = 0
    subset_strategy: str = "fixed_random"
    subset_seed: int = 0
    save_outputs: bool = True
    output_path: str | None = DEFAULT_TRAINING_OUTPUT_PATH
    metrics_path: str | None = DEFAULT_TRAINING_METRICS_PATH
    vlm_device: str | None = None
    bertscore_device: str | None = None
    skip_sanity_check: bool = True

    def __post_init__(self) -> None:
        if self.every_n_epochs is not None and self.every_n_epochs < 1:
            raise ValueError("every_n_epochs must be >= 1")
        if self.every_n_train_steps is not None and self.every_n_train_steps < 1:
            raise ValueError("every_n_train_steps must be >= 1")
        if self.enabled and self.every_n_epochs is None and self.every_n_train_steps is None:
            raise ValueError("At least one of every_n_epochs or every_n_train_steps must be set when enabled=True")
        if self.max_samples is not None and self.max_samples < 1:
            raise ValueError("max_samples must be >= 1 when provided")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.metric_batch_size is not None and self.metric_batch_size < 1:
            raise ValueError("metric_batch_size must be >= 1 when provided")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")
        if self.subset_strategy not in {"first_n", "fixed_random"}:
            raise ValueError("subset_strategy must be one of {'first_n', 'fixed_random'}")


class CaptionEvalValidationCallback(L.Callback):
    def __init__(
        self,
        *,
        caption_eval_config: CaptionEvalConfig,
        train_validation_config: TrainingCaptionEvalConfig,
        model_config: PoseImageEncoderConfig,
        data_config: PoseImageDataConfig,
        experiment_name: str,
    ) -> None:
        super().__init__()
        self.caption_eval_config = caption_eval_config
        self.train_validation_config = train_validation_config
        self.model_config = model_config
        self.data_config = data_config
        self.experiment_name = experiment_name
        self._host: Gemma3Host | None = None
        self._subset_dataset: Subset[PoseImageDataset] | None = None
        self._selected_indices: list[int] | None = None

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del outputs, batch, batch_idx
        if self._should_skip_common(trainer):
            return
        if not self._should_run_on_train_batch_end(trainer):
            return
        self._run_caption_eval(trainer=trainer, pl_module=pl_module, trigger="step")

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._should_skip_common(trainer):
            return
        if not self._should_run_on_validation_epoch_end(trainer):
            return
        self._run_caption_eval(trainer=trainer, pl_module=pl_module, trigger="epoch")

    def _run_caption_eval(self, *, trainer: L.Trainer, pl_module: L.LightningModule, trigger: str) -> None:
        subset_dataset = self._get_or_build_subset(getattr(trainer, "datamodule", None))
        if subset_dataset is None or len(subset_dataset) == 0:
            return

        dataloader = self._build_dataloader(subset_dataset)
        runtime_config = self._build_runtime_config(pl_module)
        evaluator = DatasetVLMEvaluator(
            host=self._get_or_build_host(),
            student=getattr(pl_module, "student", None),
            teacher=getattr(pl_module, "teacher", None),
        )

        student = getattr(pl_module, "student", None)
        if student is None:
            raise AttributeError("CaptionEvalValidationCallback requires pl_module.student")
        was_training = bool(student.training)
        student.eval()
        try:
            with torch.no_grad():
                records, aggregate = evaluator.evaluate_dataloader(dataloader=dataloader, config=runtime_config)
        finally:
            student.train(was_training)

        self._log_metrics(trainer=trainer, pl_module=pl_module, aggregate=aggregate, trigger=trigger)
        if self.train_validation_config.save_outputs:
            self._write_outputs(
                records=records,
                aggregate=aggregate,
                trainer=trainer,
                runtime_config=runtime_config,
                trigger=trigger,
            )

    def _should_skip_common(self, trainer: L.Trainer) -> bool:
        if not self.train_validation_config.enabled:
            return True
        if getattr(trainer, "sanity_checking", False) and self.train_validation_config.skip_sanity_check:
            return True
        if not getattr(trainer, "is_global_zero", True):
            return True
        return False

    def _should_run_on_validation_epoch_end(self, trainer: L.Trainer) -> bool:
        every_n_epochs = self.train_validation_config.every_n_epochs
        if every_n_epochs is None:
            return False
        return (int(trainer.current_epoch) + 1) % every_n_epochs == 0

    def _should_run_on_train_batch_end(self, trainer: L.Trainer) -> bool:
        every_n_train_steps = self.train_validation_config.every_n_train_steps
        if every_n_train_steps is None:
            return False
        global_step = int(getattr(trainer, "global_step", 0))
        return global_step > 0 and global_step % every_n_train_steps == 0

    def _get_or_build_host(self) -> Gemma3Host:
        if self._host is not None:
            return self._host
        if not self.caption_eval_config.vlm_config:
            raise ValueError("caption_eval.vlm_config is required when training-time caption evaluation is enabled")
        vlm_config = load_vlm_config(self.caption_eval_config.vlm_config)
        if self.train_validation_config.vlm_device is not None:
            vlm_config["device"] = self.train_validation_config.vlm_device
        self._host = build_vlm_host(vlm_config)
        return self._host

    def _get_or_build_subset(self, datamodule: Any) -> Subset[PoseImageDataset] | None:
        if self._subset_dataset is not None:
            return self._subset_dataset
        if not isinstance(datamodule, PoseImageDataModule):
            raise TypeError("CaptionEvalValidationCallback requires a PoseImageDataModule")
        dataset = datamodule.build_dataset_for_split(
            "val",
            person_selection="primary",
            load_reference_captions=True,
            reference_caption_model_key=self.caption_eval_config.reference_caption_model_key,
            max_samples=None,
        )
        if len(dataset) == 0:
            return None
        self._selected_indices = self._select_subset_indices(len(dataset))
        if not self._selected_indices:
            return None
        self._subset_dataset = Subset(dataset, self._selected_indices)
        return self._subset_dataset

    def _select_subset_indices(self, dataset_size: int) -> list[int]:
        if dataset_size < 1:
            return []
        limit = self.train_validation_config.max_samples
        if limit is None or limit >= dataset_size:
            return list(range(dataset_size))
        if self.train_validation_config.subset_strategy == "first_n":
            return list(range(limit))
        generator = torch.Generator().manual_seed(self.train_validation_config.subset_seed)
        return torch.randperm(dataset_size, generator=generator).tolist()[:limit]

    def _build_dataloader(self, dataset: Subset[PoseImageDataset]) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.train_validation_config.batch_size,
            shuffle=False,
            num_workers=self.train_validation_config.num_workers,
            pin_memory=self.data_config.pin_memory,
            persistent_workers=self.data_config.persistent_workers and self.train_validation_config.num_workers > 0,
            drop_last=False,
            collate_fn=pose_image_collate,
        )

    def _build_runtime_config(self, pl_module: L.LightningModule) -> CaptionEvalConfig:
        return replace(
            self.caption_eval_config,
            batch_size=self.train_validation_config.batch_size,
            metric_batch_size=self.train_validation_config.metric_batch_size,
            max_samples=self.train_validation_config.max_samples,
            bertscore_device=self.train_validation_config.bertscore_device or self._infer_module_device(pl_module),
            show_progress=False,
        )

    def _write_outputs(
        self,
        *,
        records: list[dict[str, Any]],
        aggregate: dict[str, Any],
        trainer: L.Trainer,
        runtime_config: CaptionEvalConfig,
        trigger: str,
    ) -> None:
        output_path = self._resolve_artifact_path(
            self.train_validation_config.output_path or DEFAULT_TRAINING_OUTPUT_PATH,
            trainer=trainer,
        )
        metrics_path = self._resolve_artifact_path(
            self.train_validation_config.metrics_path or DEFAULT_TRAINING_METRICS_PATH,
            trainer=trainer,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=True) + "\n")
        metrics_payload = {
            **aggregate,
            "trigger": trigger,
            "mode": runtime_config.mode,
            "output_path": str(output_path),
            "metrics_output_path": str(metrics_path),
            "selected_indices": list(self._selected_indices or []),
        }
        metrics_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    def _resolve_artifact_path(self, raw_path: str, *, trainer: L.Trainer) -> Path:
        resolved = (
            raw_path.replace("${experiment_name}", self.experiment_name)
            .replace("${epoch}", str(int(trainer.current_epoch)))
            .replace("${global_step}", str(int(getattr(trainer, "global_step", 0))))
        )
        return Path(resolved).expanduser().resolve()

    @staticmethod
    def _infer_module_device(pl_module: L.LightningModule) -> str:
        student = getattr(pl_module, "student", None)
        if student is None:
            return "cpu"
        try:
            return str(next(student.parameters()).device)
        except StopIteration:
            return "cpu"

    @staticmethod
    def _log_metrics(
        *,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        aggregate: dict[str, Any],
        trigger: str,
    ) -> None:
        log_on_step = trigger == "step"
        logger_metrics: dict[str, float] = {}
        for key, value in aggregate.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            metric_name = f"val_caption/{key}"
            logger_metrics[metric_name] = float(value)
            pl_module.log(
                metric_name,
                value,
                prog_bar=key in {"rouge_l", "bleu", "bertscore_f1"},
                logger=False,
                on_step=log_on_step,
                on_epoch=not log_on_step,
                sync_dist=False,
            )
        if not logger_metrics:
            return
        step = int(getattr(trainer, "global_step", 0))
        loggers = list(getattr(trainer, "loggers", []) or [])
        if not loggers:
            logger = getattr(trainer, "logger", None)
            if logger is not None:
                loggers = [logger]
        for logger in loggers:
            log_metrics = getattr(logger, "log_metrics", None)
            if callable(log_metrics):
                log_metrics(logger_metrics, step=step)
