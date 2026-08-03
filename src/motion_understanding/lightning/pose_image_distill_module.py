from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Mapping

import lightning as L
import torch
import torch.nn.functional as F

from motion_understanding.losses import EmbeddingMatchLoss, EmbeddingMatchLossConfig
from motion_understanding.metrics import compute_embedding_metrics
from motion_understanding.models import PoseImageEncoder, PoseImageEncoderConfig, build_teacher


@dataclass(slots=True)
class PoseImageOptimizationConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    min_lr: float = 1e-6
    betas: tuple[float, float] = (0.9, 0.999)
    pretrained_learning_rate: float | None = None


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
        token_weights, foreground_occupancy = self._build_token_weights(batch, student_tokens)
        loss_metrics = self.loss_fn(student_tokens, teacher_tokens, token_weights=token_weights)
        metric_values = compute_embedding_metrics(student_tokens, teacher_tokens)
        self.log(f"{stage}/loss", loss_metrics["loss"], prog_bar=stage != "train", on_step=stage == "train", on_epoch=True)
        for key, value in metric_values.items():
            self.log(f"{stage}/{key}", value, prog_bar=(key == "cosine_similarity"), on_step=False, on_epoch=True)
        for key, value in loss_metrics.items():
            if key == "loss":
                continue
            self.log(f"{stage}/loss_{key}", value, on_step=False, on_epoch=True)
        if foreground_occupancy is not None:
            foreground_mse, background_mse = _foreground_background_mse(
                student_tokens,
                teacher_tokens,
                foreground_occupancy,
            )
            self.log(f"{stage}/foreground_coverage", foreground_occupancy.mean(), on_step=False, on_epoch=True)
            self.log(f"{stage}/foreground_mse", foreground_mse, on_step=False, on_epoch=True)
            self.log(f"{stage}/background_mse", background_mse, on_step=False, on_epoch=True)
        return loss_metrics["loss"]

    def _build_token_weights(
        self,
        batch: dict[str, Any],
        student_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        boost = float(self.loss_config.foreground_boost)
        if boost <= 0.0:
            return None, None
        mask_key = self.loss_config.foreground_mask_key
        if mask_key not in batch:
            raise ValueError(f"Foreground-aware loss requires batch[{mask_key!r}]")
        mask = batch[mask_key].to(device=student_tokens.device, dtype=student_tokens.dtype)
        if mask.ndim != 4 or mask.shape[1] != 1:
            raise ValueError(f"Foreground mask must have shape [B, 1, H, W], got {tuple(mask.shape)}")
        grid_side = int(round(student_tokens.shape[1] ** 0.5))
        if grid_side * grid_side != student_tokens.shape[1]:
            raise ValueError(f"Student token count must be square, got {student_tokens.shape[1]}")
        patch_size = self.loss_config.foreground_patch_size
        if patch_size is None:
            if mask.shape[-2] % grid_side != 0 or mask.shape[-1] % grid_side != 0:
                raise ValueError(
                    "foreground_patch_size is required when the mask dimensions are not exactly divisible "
                    f"by the {grid_side}x{grid_side} token grid"
                )
            patch_height = mask.shape[-2] // grid_side
            patch_width = mask.shape[-1] // grid_side
            occupancy = F.avg_pool2d(
                mask.clamp(0.0, 1.0),
                kernel_size=(patch_height, patch_width),
                stride=(patch_height, patch_width),
            )
        else:
            covered_size = grid_side * int(patch_size)
            if covered_size > mask.shape[-2] or covered_size > mask.shape[-1]:
                raise ValueError(
                    f"Foreground patch grid requires {covered_size} pixels, got {tuple(mask.shape[-2:])}"
                )
            occupancy = F.avg_pool2d(
                mask[:, :, :covered_size, :covered_size].clamp(0.0, 1.0),
                kernel_size=int(patch_size),
                stride=int(patch_size),
            )
        occupancy = occupancy.flatten(2).squeeze(1)
        raw_weights = 1.0 + boost * occupancy
        weights = raw_weights / raw_weights.mean(dim=1, keepdim=True)
        return weights, occupancy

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
        trainable_named_parameters = [
            (name, parameter)
            for name, parameter in self.student.named_parameters()
            if parameter.requires_grad
        ]
        if not trainable_named_parameters:
            raise RuntimeError("Student has no trainable parameters")
        pretrained_parameters = [
            parameter
            for name, parameter in trainable_named_parameters
            if name.startswith("image_encoder.model.")
        ]
        task_parameters = [
            parameter
            for name, parameter in trainable_named_parameters
            if not name.startswith("image_encoder.model.")
        ]
        parameter_groups: list[dict[str, Any]] = []
        if task_parameters:
            parameter_groups.append(
                {
                    "params": task_parameters,
                    "lr": self.optimization_config.learning_rate,
                    "group_name": "task",
                }
            )
        if pretrained_parameters:
            pretrained_learning_rate = self.optimization_config.pretrained_learning_rate
            if pretrained_learning_rate is None:
                pretrained_learning_rate = self.optimization_config.learning_rate
            parameter_groups.append(
                {
                    "params": pretrained_parameters,
                    "lr": pretrained_learning_rate,
                    "group_name": "pretrained",
                }
            )
        optimizer = torch.optim.AdamW(
            parameter_groups,
            lr=self.optimization_config.learning_rate,
            weight_decay=self.optimization_config.weight_decay,
            betas=self.optimization_config.betas,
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


def _foreground_background_mse(
    student_tokens: torch.Tensor,
    teacher_tokens: torch.Tensor,
    occupancy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    token_mse = (student_tokens - teacher_tokens).square().mean(dim=-1)
    foreground_denominator = occupancy.sum().clamp_min(torch.finfo(token_mse.dtype).eps)
    background = 1.0 - occupancy
    background_denominator = background.sum().clamp_min(torch.finfo(token_mse.dtype).eps)
    return (
        (token_mse * occupancy).sum() / foreground_denominator,
        (token_mse * background).sum() / background_denominator,
    )
