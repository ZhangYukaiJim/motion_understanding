from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch

from motion_understanding.data import load_pose_depth_tensors
from motion_understanding.data.transforms import build_image_transform
from motion_understanding.inference import StudentVisionTower, TeacherVisionTower, VisionSourceMode
from motion_understanding.inference.vlm_hosts import Gemma3Host
from motion_understanding.models import PoseImageEncoder
from motion_understanding.models.vlm_teachers.base import BaseVisionTeacher
from motion_understanding.utils.io import load_rgb_image


@dataclass(slots=True)
class EvalSample:
    sample_id: str
    prompt: str
    scene_image: Path
    teacher_image: Path
    pose_npz: Path
    depth_npz: Path | None = None
    pose_key: str = "mhr_model_params"
    person_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VLMEvalRunConfig:
    mode: VisionSourceMode = "student_swap"
    samples_path: str = ""
    output_path: str = "outputs/eval/gemma3_end2end_student.jsonl"
    max_samples: int | None = None


def load_eval_samples(path: str | Path, *, max_samples: int | None = None) -> list[EvalSample]:
    sample_path = Path(path).expanduser().resolve()
    samples: list[EvalSample] = []
    with sample_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            metadata = dict(payload.get("metadata", {}))
            sample_id = str(payload.get("sample_id", f"sample_{line_number:04d}"))
            metadata.setdefault("sample_id", sample_id)
            samples.append(
                EvalSample(
                    sample_id=sample_id,
                    prompt=str(payload["prompt"]),
                    scene_image=_resolve_sample_path(sample_path.parent, payload["scene_image"]),
                    teacher_image=_resolve_sample_path(sample_path.parent, payload["teacher_image"]),
                    pose_npz=_resolve_sample_path(sample_path.parent, payload["pose_npz"]),
                    depth_npz=_resolve_optional_sample_path(sample_path.parent, payload.get("depth_npz")),
                    pose_key=str(payload.get("pose_key", "mhr_model_params")),
                    person_index=int(payload.get("person_index", 0)),
                    metadata=metadata,
                )
            )
            if max_samples is not None and len(samples) >= max_samples:
                break
    if not samples:
        raise ValueError(f"No eval samples found in {sample_path}")
    return samples


class EndToEndVLMEvaluator:
    def __init__(
        self,
        *,
        host: Gemma3Host,
        student: PoseImageEncoder | None,
        teacher: BaseVisionTeacher | None,
    ) -> None:
        self.host = host
        self.student = student
        self.teacher = teacher

    def run(self, *, samples: Iterable[EvalSample], config: VLMEvalRunConfig) -> list[dict[str, Any]]:
        output_path = Path(config.output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        with output_path.open("w", encoding="utf-8") as handle:
            for sample in samples:
                record = self._evaluate_sample(sample=sample, mode=config.mode)
                handle.write(json.dumps(record, ensure_ascii=True) + "\n")
                records.append(record)
        return records

    def _evaluate_sample(self, *, sample: EvalSample, mode: VisionSourceMode) -> dict[str, Any]:
        teacher_image = load_rgb_image(sample.teacher_image)
        scene_image = load_rgb_image(sample.scene_image)
        pose_tensor = self._load_pose(sample).unsqueeze(0)
        bridge = None
        bridge_inputs: dict[str, Any] = {}
        host_image = teacher_image
        if mode == "teacher_swap":
            if self.teacher is None:
                raise ValueError("teacher_swap mode requires a teacher model")
            bridge = TeacherVisionTower(self.teacher)
            bridge_inputs = {"teacher_image": self._prepare_teacher_image(teacher_image)}
        elif mode == "student_swap":
            if self.student is None:
                raise ValueError("student_swap mode requires a student model")
            bridge = StudentVisionTower(self.student)
            bridge_inputs = {
                "scene_image": self._prepare_student_image(scene_image),
                "pose": pose_tensor,
            }
            if self.student.requires_pose_depth:
                bridge_inputs["pose_depth_image"] = self._load_pose_depth(sample)
            host_image = scene_image
        result = self.host.generate(
            prompt=sample.prompt,
            image=host_image,
            mode=mode,
            bridge=bridge,
            bridge_inputs=bridge_inputs,
            sample_metadata=sample.metadata,
        )
        return {
            "sample_id": sample.sample_id,
            "prompt": sample.prompt,
            "response": result.response,
            "mode": mode,
            "backend": result.backend,
            "host_model": result.host_model,
            "metadata": {
                **sample.metadata,
                "scene_image": str(sample.scene_image),
                "teacher_image": str(sample.teacher_image),
                "pose_npz": str(sample.pose_npz),
                "depth_npz": None if sample.depth_npz is None else str(sample.depth_npz),
                "pose_key": sample.pose_key,
                "person_index": sample.person_index,
            },
        }

    def _prepare_student_image(self, image) -> torch.Tensor:
        if self.student is None:
            raise ValueError("student model is required")
        image_size = int(getattr(self.student.image_encoder, "input_image_size", 224))
        tensor = build_image_transform(image_size)(image).unsqueeze(0)
        return tensor.to(self._infer_student_device())

    def _prepare_teacher_image(self, image) -> torch.Tensor:
        if self.teacher is None:
            raise ValueError("teacher model is required")
        image_size = int(self.teacher.config.image_size)
        tensor = build_image_transform(image_size)(image).unsqueeze(0)
        return tensor.to(self._infer_teacher_device())

    def _load_pose(self, sample: EvalSample) -> torch.Tensor:
        with np.load(sample.pose_npz, allow_pickle=False) as payload:
            if sample.pose_key not in payload.files:
                raise KeyError(f"Pose key {sample.pose_key!r} not found in {sample.pose_npz}")
            pose_value = np.asarray(payload[sample.pose_key][sample.person_index], dtype=np.float32).reshape(-1)
        tensor = torch.from_numpy(pose_value)
        return tensor.to(self._infer_student_device()) if self.student is not None else tensor

    def _load_pose_depth(self, sample: EvalSample) -> torch.Tensor:
        if self.student is None:
            raise ValueError("student model is required")
        depth_path = sample.depth_npz
        if depth_path is None:
            sibling_depth = sample.pose_npz.with_name("depth.npz")
            if sibling_depth.exists():
                depth_path = sibling_depth
        if depth_path is None or not depth_path.exists():
            raise ValueError(
                f"Student model requires pose depth, but no valid depth_npz was found for sample {sample.sample_id}"
            )
        depth_tensors = load_pose_depth_tensors(
            depth_path,
            image_size=self._infer_pose_depth_image_size(),
            depth_max_meters=10.0,
            pose_depth_channels=("depth", "mask"),
        )
        return depth_tensors["pose_depth_image"].unsqueeze(0).to(self._infer_student_device())

    def _infer_pose_depth_image_size(self) -> int:
        if self.student is None:
            return 224
        pose_depth_encoder = getattr(self.student, "pose_depth_encoder", None)
        if pose_depth_encoder is not None:
            return int(getattr(pose_depth_encoder, "input_image_size", 224))
        return int(getattr(self.student.image_encoder, "input_image_size", 224))

    def _infer_student_device(self) -> torch.device:
        if self.student is None:
            return torch.device("cpu")
        return next(self.student.parameters()).device

    def _infer_teacher_device(self) -> torch.device:
        if self.teacher is None:
            return torch.device("cpu")
        try:
            return next(self.teacher.parameters()).device
        except StopIteration:
            return torch.device("cpu")


def _resolve_sample_path(base_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (base_dir / candidate).resolve()


def _resolve_optional_sample_path(base_dir: Path, raw_path: str | None) -> Path | None:
    if raw_path is None:
        return None
    return _resolve_sample_path(base_dir, raw_path)
