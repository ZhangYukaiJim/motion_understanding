from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open


@dataclass(frozen=True, slots=True)
class DrActionRenderConfig:
    render_frames: int = 12
    render_size: int = 448
    fov_degrees: float = 60.0
    sample_seed: int = 0


class SkeletonLLMDrActionAdapter:
    """Load the released SkeletonLLM renderer without vendoring its source."""

    def __init__(
        self,
        *,
        skeletonllm_root: str | Path,
        weights_path: str | Path,
        device: str = "cuda:0",
        config: DrActionRenderConfig | None = None,
    ) -> None:
        self.skeletonllm_root = Path(skeletonllm_root).expanduser().resolve()
        self.weights_path = Path(weights_path).expanduser().resolve()
        self.device = torch.device(device)
        self.config = config or DrActionRenderConfig()
        if not (self.skeletonllm_root / "visualize" / "draction_visualize.py").is_file():
            raise FileNotFoundError(f"SkeletonLLM checkout is incomplete: {self.skeletonllm_root}")
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"DrAction weights not found: {self.weights_path}")
        with safe_open(self.weights_path, framework="pt", device="cpu") as handle:
            self.weight_metadata = dict(handle.metadata() or {})
        self.enable_nfm = self.weight_metadata.get("enable_nfm", "false").lower() == "true"
        self.num_line_samples = int(self.weight_metadata.get("num_line_samples", 10))
        self._module: Any | None = None

    @property
    def weight_name(self) -> str:
        return self.weight_metadata.get("name", self.weights_path.stem)

    def render(self, skeleton_path: str | Path) -> tuple[np.ndarray, tuple[int, ...], dict[str, Any]]:
        module = self._load_module()
        frames, indices, load_report = module.render_file(
            input_path=Path(skeleton_path),
            weight_path=self.weights_path,
            skeleton_type="ntu",
            render_frames=self.config.render_frames,
            render_size=self.config.render_size,
            num_line_samples=self.num_line_samples,
            fov_degrees=self.config.fov_degrees,
            enable_nfm=self.enable_nfm,
            sample_seed=self.config.sample_seed,
            device=self.device,
        )
        rgb = (
            frames.detach()
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .byte()
            .cpu()
            .numpy()
        )
        report = {
            "skeletonllm_commit": _git_commit(self.skeletonllm_root),
            "weights_path": str(self.weights_path),
            "weight_name": self.weight_name,
            "enable_nfm": self.enable_nfm,
            "render_size": self.config.render_size,
            "render_frames": self.config.render_frames,
            "load_report": load_report,
        }
        return rgb, tuple(int(index) for index in indices), report

    def _load_module(self) -> Any:
        if self._module is not None:
            return self._module
        root = str(self.skeletonllm_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        self._module = importlib.import_module("visualize.draction_visualize")
        return self._module


def _git_commit(root: Path) -> str | None:
    head = root / ".git" / "HEAD"
    if not head.is_file():
        return None
    value = head.read_text(encoding="utf-8").strip()
    if value.startswith("ref: "):
        ref_path = root / ".git" / value.removeprefix("ref: ")
        return ref_path.read_text(encoding="utf-8").strip() if ref_path.is_file() else None
    return value or None
