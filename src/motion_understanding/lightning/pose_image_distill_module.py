from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Mapping

import lightning as L
import torch

from motion_understanding.losses import EmbeddingMatchLoss, EmbeddingMatchLossConfig
from motion_understanding.metrics import compute_embedding_metrics
from motion_understanding.models import PoseImageEncoder, PoseImageEncoderConfig, build_teacher


@dataclass(slots=True)
class PoseImageOptimizationConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    min_lr: float = 1e-6


def _to_mapping(config: Any) -> dict[str, Any]:
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError(f"Unsupported config type: {type(config)!r}")


class PoseImageDistillLightningModule(L.LightningModule):
    def __init__(
        self,
        *,
        model_config: PoseImageEncoderConfig | Mapping[str, Any],
        loss_config: EmbeddingMatchLossConfig | Mapping[str, Any],
        optimization_config: PoseImageOptimizationConfig | Mapping[str, Any],
        use_precomputed_teacher_embeddings: bool = False,
    ) -> None:
        super().__init__()
        model_kwargs = _to_mapping(model_config)
        loss_kwargs = _to_mapping(loss_config)
        optimization_kwargs = _to_mapping(optimization_config)
        self.model_config = PoseImageEncoderConfig(**model_kwargs)
        self.loss_config = EmbeddingMatchLossConfig(**loss_kwargs)
        self.optimization_config = PoseImageOptimizationConfig(**optimization_kwargs)
        self.use_precomputed_teacher_embeddings = bool(use_precomputed_teacher_embeddings)
        self.student = PoseImageEncoder(self.model_config)
        self.teacher = None
        if not self.use_precomputed_teacher_embeddings:
            self.teacher = build_teacher(self.model_config.teacher or None)
            self.teacher.eval()
            for parameter in self.teacher.parameters():
                parameter.requires_grad = False
        self.loss_fn = EmbeddingMatchLoss(self.loss_config)
        self.save_hyperparameters(
            {
                "model_config": model_kwargs,
                "loss_config": loss_kwargs,
                "optimization_config": optimization_kwargs,
                "use_precomputed_teacher_embeddings": self.use_precomputed_teacher_embeddings,
            }
        )

    def forward(
        self,
        scene_image: torch.Tensor,
        pose: torch.Tensor | None = None,
        pose_depth_image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.student(scene_image, pose=pose, pose_depth_image=pose_depth_image)

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, stage="train")

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, stage="val")

    def test_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, stage="test")

    def _shared_step(self, batch: dict[str, Any], *, stage: str) -> torch.Tensor:
        if self.student.requires_pose_depth and "pose_depth_image" not in batch:
            raise ValueError(
                "Student model requires pose_depth_image, but the batch is missing it. Set data.load_depth=true in the data config."
            )
        student_tokens = self(
            batch["scene_image"],
            pose=batch.get("pose"),
            pose_depth_image=batch.get("pose_depth_image"),
        )
        teacher_tokens = self._target_tokens(batch, student_tokens)
        loss_metrics = self.loss_fn(student_tokens, teacher_tokens)
        metric_values = compute_embedding_metrics(student_tokens, teacher_tokens)
        self.log(f"{stage}/loss", loss_metrics["loss"], prog_bar=stage != "train", on_step=stage == "train", on_epoch=True)
        for key, value in metric_values.items():
            self.log(f"{stage}/{key}", value, prog_bar=(key == "cosine_similarity"), on_step=False, on_epoch=True)
        for key, value in loss_metrics.items():
            if key == "loss":
                continue
            self.log(f"{stage}/{key}", value, on_step=False, on_epoch=True)
        return loss_metrics["loss"]

    def _target_tokens(self, batch: dict[str, Any], student_tokens: torch.Tensor) -> torch.Tensor:
        if self.use_precomputed_teacher_embeddings:
            if "teacher_tokens" not in batch:
                raise ValueError("Cached-token mode requires batch['teacher_tokens']; no online teacher fallback is allowed")
            teacher_tokens = batch["teacher_tokens"].to(device=student_tokens.device, dtype=student_tokens.dtype)
            if tuple(teacher_tokens.shape) != tuple(student_tokens.shape):
                raise ValueError(
                    f"Cached teacher token shape mismatch: teacher_tokens={tuple(teacher_tokens.shape)} "
                    f"student_tokens={tuple(student_tokens.shape)}"
                )
            return teacher_tokens
        if self.teacher is None:
            raise RuntimeError("Online teacher is not initialized")
        with torch.no_grad():
            return self.teacher.encode_image(batch["teacher_image"]).to(device=student_tokens.device, dtype=student_tokens.dtype)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.student.parameters(),
            lr=self.optimization_config.learning_rate,
            weight_decay=self.optimization_config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(int(getattr(self.trainer, "max_epochs", 1) or 1), 1),
            eta_min=self.optimization_config.min_lr,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
