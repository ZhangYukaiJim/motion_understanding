from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from motion_understanding.data import PoseImageDataset
from motion_understanding.data.transforms import build_image_transform
from motion_understanding.inference import StudentVisionTower, TeacherVisionTower, VisionSourceMode
from motion_understanding.inference.vlm_hosts import Gemma3Host
from motion_understanding.models import PoseImageEncoder
from motion_understanding.models.vlm_teachers.base import BaseVisionTeacher
from motion_understanding.utils.io import load_json, load_rgb_image

from .caption_metrics import aggregate_caption_metrics, compute_caption_metrics


@dataclass(slots=True)
class CaptionEvalConfig:
    mode: VisionSourceMode = "student_swap"
    prompt: str = "Write one concise sentence describing only the person's visible action. No reasoning, no bullet points, no extra commentary."
    output_path: str = "outputs/eval/captions.jsonl"
    metrics_output_path: str = "outputs/eval/caption_metrics.json"
    metrics: tuple[str, ...] = ("rouge_l", "bleu", "bertscore")
    normalize: bool = True
    normalization: str = "caption_v1"
    max_samples: int | None = None


@dataclass(slots=True)
class CaptionEvalRecord:
    sample_id: str
    sequence_id: str
    video_id: str
    frame_index: int
    person_index: int
    prompt: str
    mode: VisionSourceMode
    response: str
    references: list[str]
    metrics: dict[str, float]
    metadata: dict[str, Any]

    def asdict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "sequence_id": self.sequence_id,
            "video_id": self.video_id,
            "frame_index": self.frame_index,
            "person_index": self.person_index,
            "prompt": self.prompt,
            "mode": self.mode,
            "response": self.response,
            "references": self.references,
            "metrics": self.metrics,
            "metadata": self.metadata,
        }


class DatasetVLMEvaluator:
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

    def run(
        self,
        *,
        dataset: PoseImageDataset | Iterable[dict[str, Any]],
        config: CaptionEvalConfig,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        output_path = Path(config.output_path).expanduser().resolve()
        metrics_output_path = Path(config.metrics_output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        with output_path.open("w", encoding="utf-8") as handle:
            for sample_index, item in enumerate(dataset):
                if config.max_samples is not None and sample_index >= config.max_samples:
                    break
                record = self._evaluate_item(item=item, config=config)
                payload = record.asdict()
                handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
                records.append(payload)
        aggregate = aggregate_caption_metrics(records)
        aggregate_payload = {
            **aggregate,
            "mode": config.mode,
            "output_path": str(output_path),
            "metrics_output_path": str(metrics_output_path),
        }
        metrics_output_path.write_text(json.dumps(aggregate_payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        return records, aggregate_payload

    def _evaluate_item(self, *, item: dict[str, Any], config: CaptionEvalConfig) -> CaptionEvalRecord:
        meta = dict(item["meta"])
        reference_payload = item.get("reference_captions")
        references = list(reference_payload.get("captions", [])) if isinstance(reference_payload, Mapping) else []
        prompt = str(reference_payload.get("prompt") or config.prompt) if isinstance(reference_payload, Mapping) else config.prompt
        bridge = None
        bridge_inputs: dict[str, Any] = {}
        host_image = load_rgb_image(meta["frame_path"])
        if config.mode == "teacher_swap":
            if self.teacher is None:
                raise ValueError("teacher_swap mode requires a teacher model")
            bridge = TeacherVisionTower(self.teacher)
            bridge_inputs = {"teacher_image": self._prepare_teacher_image(host_image)}
        elif config.mode == "student_swap":
            if self.student is None:
                raise ValueError("student_swap mode requires a student model")
            bridge = StudentVisionTower(self.student)
            host_image = load_rgb_image(meta["background_path"])
            bridge_inputs = {
                "scene_image": item["scene_image"].unsqueeze(0).to(self._infer_student_device()),
                "pose": item["pose"].unsqueeze(0).to(self._infer_student_device()),
            }
            if self.student.requires_pose_depth:
                if "pose_depth_image" not in item:
                    raise ValueError("Student model requires pose_depth_image for caption evaluation")
                bridge_inputs["pose_depth_image"] = item["pose_depth_image"].unsqueeze(0).to(self._infer_student_device())
        result = self.host.generate(
            prompt=prompt,
            image=host_image,
            mode=config.mode,
            bridge=bridge,
            bridge_inputs=bridge_inputs,
            sample_metadata=meta,
        )
        metrics = compute_caption_metrics(
            response=result.response,
            references=references,
            metrics=config.metrics,
            normalize=config.normalize,
            normalization=config.normalization,
        ).values
        sample_id = f"{meta['sequence_id']}/{meta['video_id']}/{int(meta['frame_index']):06d}/person_{meta['person_index']}"
        return CaptionEvalRecord(
            sample_id=sample_id,
            sequence_id=str(meta["sequence_id"]),
            video_id=str(meta["video_id"]),
            frame_index=int(meta["frame_index"]),
            person_index=int(meta["person_index"]),
            prompt=prompt,
            mode=config.mode,
            response=result.response,
            references=references,
            metrics=metrics,
            metadata={
                "frame_path": str(meta["frame_path"]),
                "background_path": str(meta["background_path"]),
                "pose_path": str(meta["pose_path"]),
                "depth_path": str(meta["depth_path"]),
                "reference_captions_path": str(meta["reference_captions_path"]),
            },
        )

    def _prepare_teacher_image(self, image) -> torch.Tensor:
        if self.teacher is None:
            raise ValueError("teacher model is required")
        image_size = int(self.teacher.config.image_size)
        tensor = build_image_transform(image_size)(image).unsqueeze(0)
        return tensor.to(self._infer_teacher_device())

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


def load_student_model_from_checkpoint(*, model_config, checkpoint_path: str | Path | None) -> PoseImageEncoder:
    student = PoseImageEncoder(model_config)
    if checkpoint_path is None:
        student.eval()
        return student
    checkpoint_file = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(checkpoint_file, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    student_state = {
        key.removeprefix("student."): value
        for key, value in state_dict.items()
        if key == "student" or key.startswith("student.")
    }
    if not student_state:
        raise KeyError(f"No student.* weights found in checkpoint {checkpoint_file}")
    student.load_state_dict(student_state, strict=True)
    student.eval()
    return student


def load_vlm_config(path: str | Path) -> dict[str, Any]:
    payload = load_json(path) if str(path).endswith(".json") else _load_yaml_config(path)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected mapping config for VLM host at {path}")
    return payload


def _load_yaml_config(path: str | Path) -> dict[str, Any]:
    from motion_understanding.utils.config import _load_yaml

    return _load_yaml(Path(path).expanduser().resolve())
