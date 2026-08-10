from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

try:
    from tqdm import tqdm
except ImportError:
    class _TqdmFallback:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def update(self, _n: int = 1) -> None:
            pass

        def close(self) -> None:
            pass

    def tqdm(iterable=None, *args, **kwargs):  # type: ignore[no-redef]
        if iterable is not None:
            return iterable
        return _TqdmFallback(*args, **kwargs)

from motion_understanding.data import PoseImageDataset
from motion_understanding.data.transforms import build_image_transform
from motion_understanding.inference import StudentVisionTower, TeacherVisionTower, VisionSourceMode
from motion_understanding.inference.vlm_hosts import Gemma3Host
from motion_understanding.inference.vlm_hosts.gemma3 import VLMGenerationBatchItem
from motion_understanding.models import PoseImageEncoder
from motion_understanding.models.vlm_teachers.base import BaseVisionTeacher
from motion_understanding.utils.io import load_json, load_rgb_image

from .caption_metrics import BatchedCaptionMetricComputer, CaptionMetricConfig, aggregate_caption_metrics


@dataclass(slots=True)
class CaptionEvalConfig:
    mode: VisionSourceMode = "student_swap"
    prompt: str = "Write one concise sentence describing only the person's visible action. No reasoning, no bullet points, no extra commentary."
    vlm_config: str | None = None
    reference_caption_model_key: str | None = None
    output_path: str = "outputs/eval/captions.jsonl"
    metrics_output_path: str = "outputs/eval/caption_metrics.json"
    metrics: tuple[str, ...] = ("rouge_l", "bleu", "bertscore")
    normalize: bool = True
    normalization: str = "caption_v1"
    max_samples: int | None = None
    batch_size: int = 1
    metric_batch_size: int | None = None
    show_progress: bool = True
    bertscore_model_name: str = "roberta-large"
    bertscore_device: str | None = None
    native_image_source: str = "frame"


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
        if config.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        output_path = Path(config.output_path).expanduser().resolve()
        metrics_output_path = Path(config.metrics_output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        pending_items: list[dict[str, Any]] = []
        metric_computer = self.build_metric_computer(config)
        progress = tqdm(
            total=self._resolve_total_samples(dataset=dataset, max_samples=config.max_samples),
            unit="sample",
            disable=not config.show_progress,
        )

        def flush_batch(handle) -> None:
            if not pending_items:
                return
            batch_records = self._evaluate_batch(items=pending_items, config=config, metric_computer=metric_computer)
            for record in batch_records:
                payload = record.asdict()
                handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
                records.append(payload)
            progress.update(len(batch_records))
            pending_items.clear()

        try:
            with output_path.open("w", encoding="utf-8") as handle:
                for sample_index, item in enumerate(dataset):
                    if config.max_samples is not None and sample_index >= config.max_samples:
                        break
                    pending_items.append(item)
                    if len(pending_items) >= config.batch_size:
                        flush_batch(handle)
                flush_batch(handle)
        finally:
            progress.close()
        aggregate = self.aggregate_records(records)
        aggregate_payload = {
            **aggregate,
            "mode": config.mode,
            "output_path": str(output_path),
            "metrics_output_path": str(metrics_output_path),
        }
        metrics_output_path.write_text(json.dumps(aggregate_payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        return records, aggregate_payload

    @staticmethod
    def aggregate_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return aggregate_caption_metrics(records)

    def _evaluate_item(self, *, item: dict[str, Any], config: CaptionEvalConfig) -> CaptionEvalRecord:
        metric_computer = self.build_metric_computer(config)
        return self._evaluate_batch(items=[item], config=config, metric_computer=metric_computer)[0]

    def evaluate_collated_batch(
        self,
        *,
        batch: dict[str, Any],
        config: CaptionEvalConfig,
        metric_computer: BatchedCaptionMetricComputer,
    ) -> list[CaptionEvalRecord]:
        items = self._uncollate_batch(batch)
        return self._evaluate_batch(items=items, config=config, metric_computer=metric_computer)

    def evaluate_dataloader(
        self,
        *,
        dataloader: Iterable[dict[str, Any]],
        config: CaptionEvalConfig,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        records: list[dict[str, Any]] = []
        metric_computer = self.build_metric_computer(config)
        dataset = getattr(dataloader, "dataset", dataloader)
        progress = tqdm(
            total=self._resolve_total_samples(dataset=dataset, max_samples=config.max_samples),
            unit="sample",
            disable=not config.show_progress,
        )
        remaining = config.max_samples
        try:
            for batch in dataloader:
                items = self._uncollate_batch(batch)
                if remaining is not None:
                    if remaining <= 0:
                        break
                    items = items[:remaining]
                if not items:
                    continue
                batch_records = self._evaluate_batch(items=items, config=config, metric_computer=metric_computer)
                records.extend(record.asdict() for record in batch_records)
                progress.update(len(batch_records))
                if remaining is not None:
                    remaining -= len(batch_records)
        finally:
            progress.close()
        return records, self.aggregate_records(records)

    def _evaluate_batch(
        self,
        *,
        items: Sequence[dict[str, Any]],
        config: CaptionEvalConfig,
        metric_computer: BatchedCaptionMetricComputer,
    ) -> list[CaptionEvalRecord]:
        if not items:
            return []
        batch_inputs = [self._prepare_batch_item(item=item, config=config) for item in items]
        bridge = self._build_bridge(config.mode)
        results = self.host.generate_batch(
            [
                VLMGenerationBatchItem(
                    prompt=entry["prompt"],
                    image=entry["host_image"],
                    mode=config.mode,
                    bridge_inputs=entry["bridge_inputs"],
                    sample_metadata=entry["meta"],
                )
                for entry in batch_inputs
            ],
            bridge=bridge,
        )
        if len(results) != len(items):
            raise ValueError(f"Host returned {len(results)} results for {len(items)} batch items")
        metric_bundles = metric_computer.compute_batch(
            responses=[result.response for result in results],
            references=[entry["references"] for entry in batch_inputs],
        )
        records: list[CaptionEvalRecord] = []
        for entry, result, metric_bundle in zip(batch_inputs, results, metric_bundles, strict=True):
            meta = entry["meta"]
            sample_id = f"{meta['sequence_id']}/{meta['video_id']}/{int(meta['frame_index']):06d}/person_{meta['person_index']}"
            records.append(
                CaptionEvalRecord(
                    sample_id=sample_id,
                    sequence_id=str(meta["sequence_id"]),
                    video_id=str(meta["video_id"]),
                    frame_index=int(meta["frame_index"]),
                    person_index=int(meta["person_index"]),
                    prompt=entry["prompt"],
                    mode=config.mode,
                    response=result.response,
                    references=entry["references"],
                    metrics=metric_bundle.values,
                    metadata={
                        "frame_path": str(meta["frame_path"]),
                        "background_path": str(meta["background_path"]),
                        "pose_path": str(meta["pose_path"]),
                        "depth_path": str(meta["depth_path"]),
                        "reference_captions_path": str(meta["reference_captions_path"]),
                        "host_image_source": (
                            config.native_image_source if config.mode == "native" else config.mode
                        ),
                    },
                )
            )
        return records

    def _prepare_batch_item(self, *, item: dict[str, Any], config: CaptionEvalConfig) -> dict[str, Any]:
        meta = dict(item["meta"])
        reference_payload = item.get("reference_captions")
        references = list(reference_payload.get("captions", [])) if isinstance(reference_payload, Mapping) else []
        if isinstance(reference_payload, Mapping):
            stored_prompt_value = reference_payload.get("prompt")
            stored_prompt = stored_prompt_value.strip() if isinstance(stored_prompt_value, str) else ""
            expected_prompt = config.prompt.strip()
            reference_path = meta.get("reference_captions_path", "<unknown>")
            model_key = reference_payload.get("model_key") or config.reference_caption_model_key
            model_context = f" for model key {model_key!r}" if model_key else ""
            if not stored_prompt:
                raise ValueError(
                    f"Reference captions at {reference_path}{model_context} contain a missing or empty prompt; "
                    f"expected {expected_prompt!r}"
                )
            if stored_prompt != expected_prompt:
                raise ValueError(
                    f"Reference caption prompt mismatch at {reference_path}{model_context}: "
                    f"expected {expected_prompt!r}, stored {stored_prompt!r}"
                )
        prompt = config.prompt
        bridge_inputs: dict[str, Any] = {}
        if config.native_image_source not in {"frame", "background"}:
            raise ValueError(
                f"native_image_source must be 'frame' or 'background', got {config.native_image_source!r}"
            )
        if config.mode == "student_swap":
            host_image = load_rgb_image(meta["background_path"])
        elif config.mode == "native" and config.native_image_source == "background":
            host_image = load_rgb_image(meta["background_path"])
        else:
            host_image = load_rgb_image(meta["frame_path"])
        if config.mode == "teacher_swap":
            bridge_inputs = {"teacher_image": self._prepare_teacher_image(host_image)}
        elif config.mode == "student_swap":
            bridge_inputs = {
                "scene_image": item["scene_image"].to(self._infer_student_device()),
                "pose": item["pose"].to(self._infer_student_device()),
            }
            if self.student is None:
                raise ValueError("student_swap mode requires a student model")
            if self.student.requires_pose_depth:
                if "pose_depth_image" not in item:
                    raise ValueError("Student model requires pose_depth_image for caption evaluation")
                bridge_inputs["pose_depth_image"] = item["pose_depth_image"].to(self._infer_student_device())
        return {
            "meta": meta,
            "references": references,
            "prompt": prompt,
            "host_image": host_image,
            "bridge_inputs": bridge_inputs,
        }

    @staticmethod
    def build_metric_computer(config: CaptionEvalConfig) -> BatchedCaptionMetricComputer:
        return BatchedCaptionMetricComputer(
            CaptionMetricConfig(
                metrics=config.metrics,
                normalize=config.normalize,
                normalization=config.normalization,
                metric_batch_size=config.metric_batch_size,
                bertscore_model_name=config.bertscore_model_name,
                bertscore_device=config.bertscore_device,
            )
        )

    def _build_bridge(self, mode: VisionSourceMode) -> torch.nn.Module | None:
        if mode == "native":
            return None
        if mode == "teacher_swap":
            if self.teacher is None:
                raise ValueError("teacher_swap mode requires a teacher model")
            return TeacherVisionTower(self.teacher)
        if self.student is None:
            raise ValueError("student_swap mode requires a student model")
        return StudentVisionTower(self.student)

    def _prepare_teacher_image(self, image) -> torch.Tensor:
        if self.teacher is None:
            raise ValueError("teacher model is required")
        image_size = int(self.teacher.config.image_size)
        tensor = build_image_transform(image_size)(image)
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

    @staticmethod
    def _resolve_total_samples(*, dataset: PoseImageDataset | Iterable[dict[str, Any]], max_samples: int | None) -> int | None:
        try:
            total = len(dataset)
        except TypeError:
            total = None
        if total is None or max_samples is None:
            return total if max_samples is None else max_samples if total is None else min(total, max_samples)
        return min(total, max_samples)

    @staticmethod
    def _uncollate_batch(batch: dict[str, Any]) -> list[dict[str, Any]]:
        batch_size = len(batch["meta"])
        items: list[dict[str, Any]] = []
        for index in range(batch_size):
            item = {
                "scene_image": batch["scene_image"][index],
                "teacher_image": batch["teacher_image"][index],
                "pose": batch["pose"][index],
                "meta": dict(batch["meta"][index]),
            }
            for optional_key in ("pose_depth_image", "depth_image", "depth_mask", "teacher_tokens"):
                if optional_key in batch:
                    item[optional_key] = batch[optional_key][index]
            if "reference_captions" in batch:
                item["reference_captions"] = dict(batch["reference_captions"][index])
            items.append(item)
        return items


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
