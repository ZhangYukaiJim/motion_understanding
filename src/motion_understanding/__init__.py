"""Motion-understanding training scaffold."""

from .data import PoseImageDataConfig, PoseImageDataModule
from .lightning import CaptionEvalLightningModule, PoseImageDistillLightningModule, PoseImageOptimizationConfig
from .losses import EmbeddingMatchLoss, EmbeddingMatchLossConfig
from .models import PoseImageEncoder, PoseImageEncoderConfig, build_teacher
from .utils import load_experiment_config

__all__ = [
    "EmbeddingMatchLoss",
    "EmbeddingMatchLossConfig",
    "CaptionEvalLightningModule",
    "PoseImageDataConfig",
    "PoseImageDataModule",
    "PoseImageDistillLightningModule",
    "PoseImageEncoder",
    "PoseImageEncoderConfig",
    "PoseImageOptimizationConfig",
    "build_teacher",
    "load_experiment_config",
]
