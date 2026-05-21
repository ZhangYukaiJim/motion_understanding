from __future__ import annotations

import json
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from motion_understanding.data.datasets import PoseImageDataset
from motion_understanding.evaluation import (
    CaptionEvalConfig,
    DatasetVLMEvaluator,
    MissingCaptionMetricDependencyError,
    aggregate_caption_metrics,
    compute_caption_metrics,
    normalize_caption,
)
from motion_understanding.inference.vlm_bridge import StudentVisionTower, TeacherVisionTower
from motion_understanding.inference.vlm_hosts import Gemma3Host, Gemma3HostConfig
from motion_understanding.inference.vlm_hosts.gemma3 import VLMGenerationResult, _TransformersGemma3Backend
from motion_understanding.models import PoseImageEncoder, PoseImageEncoderConfig
from motion_understanding.models.vlm_teachers.base import BaseVisionTeacher, VisionTeacherConfig
from motion_understanding.utils.io import load_manifest


class TinyTokenBackbone(torch.nn.Module):
    def __init__(self, *, in_chans: int, num_features: int = 24, spatial_size: int = 4) -> None:
        super().__init__()
        self.num_features = num_features
        self.patch_embed = SimpleNamespace(img_size=(32, 32))
        self.proj = torch.nn.Conv2d(in_chans, num_features, kernel_size=1)
        self.spatial_size = spatial_size

    def forward_features(self, image: torch.Tensor) -> torch.Tensor:
        pooled = torch.nn.functional.adaptive_avg_pool2d(image, (self.spatial_size, self.spatial_size))
        return self.proj(pooled)


def _patch_timm_create_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def create_model(_name: str, *, in_chans: int = 3, **_kwargs):
        return TinyTokenBackbone(in_chans=in_chans)

    monkeypatch.setattr("motion_understanding.models.components.image_encoder.timm.create_model", create_model)


class RecordingHost:
    backend_name = "recording"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        *,
        prompt: str,
        image,
        mode,
        bridge=None,
        bridge_inputs=None,
        sample_metadata=None,
    ) -> VLMGenerationResult:
        self.calls.append(
            {
                "prompt": prompt,
                "image_size": image.size,
                "mode": mode,
                "bridge_type": None if bridge is None else type(bridge).__name__,
                "bridge_inputs": dict(bridge_inputs or {}),
                "sample_metadata": dict(sample_metadata or {}),
            }
        )
        return VLMGenerationResult(
            response=f"response-for-{mode}",
            backend=self.backend_name,
            host_model="recording-host",
            mode=mode,
        )


class TinyTeacher(BaseVisionTeacher):
    def __init__(self) -> None:
        super().__init__(VisionTeacherConfig(name="tiny", image_size=32, token_dim=24, num_tokens=16))
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def encode_image(self, image) -> torch.Tensor:
        pixels = self._to_batched_tensor(image).to(self.anchor.device)
        batch_size = pixels.shape[0]
        return torch.zeros(
            batch_size,
            self.config.num_tokens,
            self.config.token_dim,
            device=self.anchor.device,
        )


def _build_dataset(sample_pose_dataset: Path, **kwargs) -> PoseImageDataset:
    manifest = load_manifest(sample_pose_dataset)
    return PoseImageDataset(manifest_path=sample_pose_dataset, video_records=manifest["videos"][:1], **kwargs)


def test_normalize_caption_is_deterministic():
    assert normalize_caption("  Hello,   WORLD!  ") == "hello, world!"


def test_caption_metrics_aggregate_average_correctly():
    aggregate = aggregate_caption_metrics(
        [
            {"references": ["a"], "metrics": {"rouge_l": 0.4, "bleu": 0.2}},
            {"references": ["b"], "metrics": {"rouge_l": 0.6, "bleu": 0.4}},
            {"references": [], "metrics": {}},
        ]
    )
    assert aggregate["num_samples"] == 3
    assert aggregate["num_missing_references"] == 1
    assert aggregate["skipped_samples"] == 1
    assert aggregate["rouge_l"] == pytest.approx(0.5)
    assert aggregate["bleu"] == pytest.approx(0.3)


def test_caption_metrics_missing_dependency_error(monkeypatch: pytest.MonkeyPatch):
    def _raise_import(_name: str):
        raise ImportError("missing")

    monkeypatch.setattr("motion_understanding.evaluation.caption_metrics.importlib.import_module", _raise_import)
    with pytest.raises(MissingCaptionMetricDependencyError, match="uv sync --extra eval"):
        compute_caption_metrics(response="a", references=["b"], metrics=["rouge_l"])


def test_caption_metrics_bertscore_path_is_mockable(monkeypatch: pytest.MonkeyPatch):
    fake_module = types.SimpleNamespace(
        score=lambda candidates, references, lang, verbose: (
            torch.tensor([0.8]),
            torch.tensor([0.7]),
            torch.tensor([0.75]),
        )
    )

    def _fake_import(name: str):
        if name == "bert_score":
            return fake_module
        raise ImportError(name)

    monkeypatch.setattr("motion_understanding.evaluation.caption_metrics.importlib.import_module", _fake_import)
    metrics = compute_caption_metrics(response="hello", references=["hello there"], metrics=["bertscore"]).values
    assert metrics["bertscore_f1"] == pytest.approx(0.75)


def test_gemma3_host_raises_when_transformers_backend_cannot_load(monkeypatch: pytest.MonkeyPatch):
    class BrokenAutoProcessor:
        @staticmethod
        def from_pretrained(_name: str):
            raise RuntimeError("processor load failed")

    broken_transformers = SimpleNamespace(
        AutoProcessor=BrokenAutoProcessor,
        AutoModelForImageTextToText=SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: object()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: object()),
    )

    monkeypatch.setitem(__import__("sys").modules, "transformers", broken_transformers)

    with pytest.raises(RuntimeError, match="processor load failed"):
        Gemma3Host(Gemma3HostConfig(pretrained_model_name="google/gemma-3-4b-it"))


def test_gemma3_backend_decodes_generated_tokens_only():
    backend = object.__new__(_TransformersGemma3Backend)
    backend.config = Gemma3HostConfig()
    backend.device = torch.device("cpu")
    backend.processor = SimpleNamespace(batch_decode=lambda tokens, skip_special_tokens: ["final concise caption"])
    backend.model = SimpleNamespace(generate=lambda **_kwargs: torch.tensor([[11, 12, 13, 21, 22, 23]]))
    backend._build_inputs = lambda *, prompt, image: {"input_ids": torch.tensor([[11, 12, 13]])}
    backend._build_generation_kwargs = lambda: {}

    text = backend._generate_text(prompt="ignored", image=SimpleNamespace())

    assert text == "final concise caption"


def test_caption_eval_config_uses_concise_default_prompt():
    assert CaptionEvalConfig().prompt == (
        "Write one concise sentence describing only the person's visible action. "
        "No reasoning, no bullet points, no extra commentary."
    )


def test_dataset_vlm_evaluator_writes_jsonl_for_all_modes(sample_pose_dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("motion_understanding.evaluation.vlm_evaluator.compute_caption_metrics", lambda **_kwargs: SimpleNamespace(values={"rouge_l": 0.5}))
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    host = RecordingHost()
    student = PoseImageEncoder(PoseImageEncoderConfig(token_dim=24, num_tokens=16, teacher={"image_size": 32}))
    teacher = TinyTeacher()
    evaluator = DatasetVLMEvaluator(host=host, student=student, teacher=teacher)

    expected_bridge_types = {
        "native": None,
        "teacher_swap": "TeacherVisionTower",
        "student_swap": "StudentVisionTower",
    }

    for index, mode in enumerate(("native", "teacher_swap", "student_swap")):
        output_path = tmp_path / f"{mode}.jsonl"
        metrics_path = tmp_path / f"{mode}.json"
        records, aggregate = evaluator.run(
            dataset=[dataset[0]],
            config=CaptionEvalConfig(mode=mode, output_path=str(output_path), metrics_output_path=str(metrics_path), metrics=("rouge_l",)),
        )
        assert len(records) == 1
        payload = json.loads(output_path.read_text(encoding="utf-8").strip())
        assert payload["mode"] == mode
        assert payload["response"] == f"response-for-{mode}"
        assert payload["references"]
        assert payload["metadata"]["reference_captions_path"].endswith("reference_captions.json")
        assert aggregate["num_samples"] == 1

        call = host.calls[index]
        assert call["mode"] == mode
        assert call["bridge_type"] == expected_bridge_types[mode]
        bridge_inputs = call["bridge_inputs"]
        if mode == "native":
            assert bridge_inputs == {}
        elif mode == "teacher_swap":
            teacher_image = bridge_inputs["teacher_image"]
            assert tuple(teacher_image.shape) == (1, 3, 32, 32)
        else:
            scene_image = bridge_inputs["scene_image"]
            pose = bridge_inputs["pose"]
            assert tuple(scene_image.shape) == (1, 3, 32, 32)
            assert tuple(pose.shape) == (1, 204)


def test_dataset_vlm_evaluator_includes_pose_depth_for_depth_student(sample_pose_dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    monkeypatch.setattr("motion_understanding.evaluation.vlm_evaluator.compute_caption_metrics", lambda **_kwargs: SimpleNamespace(values={"rouge_l": 0.5}))
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True, load_depth=True, depth_image_size=32)
    host = RecordingHost()
    student = PoseImageEncoder(
        PoseImageEncoderConfig(
            architecture="pose_depth_gated_query_decoder",
            pose_input_type="depth_image",
            image_backbone_name="fake_backbone",
            pose_depth_backbone_name="fake_backbone",
            pose_depth_in_chans=2,
            token_dim=24,
            num_tokens=16,
            fusion_type="aligned_gated",
            query_num_heads=4,
            teacher={"image_size": 32},
        )
    )
    evaluator = DatasetVLMEvaluator(host=host, student=student, teacher=TinyTeacher())
    evaluator.run(
        dataset=[dataset[0]],
        config=CaptionEvalConfig(mode="student_swap", output_path=str(tmp_path / "depth.jsonl"), metrics_output_path=str(tmp_path / "depth.json"), metrics=("rouge_l",)),
    )
    bridge_inputs = host.calls[0]["bridge_inputs"]
    assert tuple(bridge_inputs["pose_depth_image"].shape) == (1, 2, 32, 32)


def test_teacher_and_student_bridges_produce_runtime_tokens_for_depth_student(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    student = PoseImageEncoder(
        PoseImageEncoderConfig(
            architecture="pose_depth_gated_query_decoder",
            pose_input_type="depth_image",
            image_backbone_name="fake_backbone",
            pose_depth_backbone_name="fake_backbone",
            pose_depth_in_chans=2,
            token_dim=24,
            num_tokens=16,
            fusion_type="aligned_gated",
            query_num_heads=4,
            teacher={"image_size": 32},
        )
    )
    student_bridge = StudentVisionTower(student)
    student_bridge.set_runtime_inputs(scene_image=torch.zeros(1, 3, 32, 32), pose_depth_image=torch.zeros(1, 2, 32, 32))
    try:
        student_outputs = student_bridge()
    finally:
        student_bridge.clear_runtime_inputs()
    assert tuple(student_outputs.last_hidden_state.shape) == (1, 16, 24)


def test_gemma3_config_defaults_to_nested_vision_tower_path():
    config = Gemma3HostConfig()
    assert config.vision_tower_attr == "model.vision_tower"


def test_teacher_and_student_bridges_produce_runtime_tokens():
    teacher = TinyTeacher()
    teacher_bridge = TeacherVisionTower(teacher)
    teacher_image = torch.zeros(1, 3, 32, 32)
    teacher_outputs = teacher_bridge(pixel_values=teacher_image)
    assert tuple(teacher_outputs.last_hidden_state.shape) == (1, 16, 24)

    student = PoseImageEncoder(PoseImageEncoderConfig(token_dim=24, num_tokens=16, teacher={"image_size": 32}))
    student_bridge = StudentVisionTower(student)
    student_bridge.set_runtime_inputs(scene_image=torch.zeros(1, 3, 32, 32), pose=torch.zeros(1, 204))
    try:
        student_outputs = student_bridge()
    finally:
        student_bridge.clear_runtime_inputs()
    assert tuple(student_outputs.last_hidden_state.shape) == (1, 16, 24)
