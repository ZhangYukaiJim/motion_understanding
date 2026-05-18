from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from motion_understanding.evaluation import EndToEndVLMEvaluator, VLMEvalRunConfig, load_eval_samples
from motion_understanding.inference.vlm_bridge import StudentVisionTower, TeacherVisionTower
from motion_understanding.inference.vlm_hosts import Gemma3Host, Gemma3HostConfig
from motion_understanding.inference.vlm_hosts.gemma3 import VLMGenerationResult
from motion_understanding.models import PoseImageEncoder, PoseImageEncoderConfig
from motion_understanding.models.vlm_teachers.base import BaseVisionTeacher, VisionTeacherConfig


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


def test_vlm_evaluator_writes_jsonl_for_all_modes(sample_pose_dataset, tmp_path: Path):
    dataset_root = sample_pose_dataset.parent / "170915_office1" / "kinect_50_01" / "frames"
    samples_path = tmp_path / "samples.jsonl"
    entries = [
        {
            "sample_id": "fixture_000001",
            "prompt": "Describe the human motion.",
            "scene_image": str(dataset_root / "000001" / "background.jpg"),
            "teacher_image": str(dataset_root / "000001" / "frame.jpg"),
            "pose_npz": str(dataset_root / "000001" / "mhr_pose.npz"),
            "pose_key": "mhr_model_params",
            "person_index": 0,
            "metadata": {"frame_index": 1},
        }
    ]
    samples_path.write_text("\n".join(json.dumps(item) for item in entries) + "\n", encoding="utf-8")

    samples = load_eval_samples(samples_path)
    host = RecordingHost()
    student = PoseImageEncoder(PoseImageEncoderConfig(token_dim=24, num_tokens=16, teacher={"image_size": 32}))
    teacher = TinyTeacher()
    evaluator = EndToEndVLMEvaluator(host=host, student=student, teacher=teacher)

    expected_bridge_types = {
        "native": None,
        "teacher_swap": "TeacherVisionTower",
        "student_swap": "StudentVisionTower",
    }

    for index, mode in enumerate(("native", "teacher_swap", "student_swap")):
        output_path = tmp_path / f"{mode}.jsonl"
        records = evaluator.run(
            samples=samples,
            config=VLMEvalRunConfig(mode=mode, samples_path=str(samples_path), output_path=str(output_path)),
        )
        assert len(records) == 1
        payload = json.loads(output_path.read_text(encoding="utf-8").strip())
        assert payload["mode"] == mode
        assert payload["prompt"] == "Describe the human motion."
        assert payload["backend"] == "recording"
        assert payload["response"] == f"response-for-{mode}"
        assert "used_mock_fallback" not in payload

        call = host.calls[index]
        assert call["mode"] == mode
        assert call["bridge_type"] == expected_bridge_types[mode]
        assert call["sample_metadata"] == {"frame_index": 1, "sample_id": "fixture_000001"}
        bridge_inputs = call["bridge_inputs"]
        if mode == "native":
            assert bridge_inputs == {}
        elif mode == "teacher_swap":
            teacher_image = bridge_inputs["teacher_image"]
            assert tuple(teacher_image.shape) == (1, 3, 32, 32)
        else:
            scene_image = bridge_inputs["scene_image"]
            pose = bridge_inputs["pose"]
            assert tuple(scene_image.shape) == (1, 3, student.image_encoder.input_image_size, student.image_encoder.input_image_size)
            assert tuple(pose.shape) == (1, 204)


def test_load_eval_samples_resolves_relative_paths(tmp_path: Path):
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    (assets_dir / "scene.jpg").write_bytes(b"scene")
    (assets_dir / "teacher.jpg").write_bytes(b"teacher")
    (assets_dir / "pose.npz").write_bytes(b"pose")
    samples_path = tmp_path / "samples.jsonl"
    samples_path.write_text(
        json.dumps(
            {
                "sample_id": "relative_sample",
                "prompt": "Describe the person.",
                "scene_image": "assets/scene.jpg",
                "teacher_image": "assets/teacher.jpg",
                "pose_npz": "assets/pose.npz",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    [sample] = load_eval_samples(samples_path)
    assert sample.scene_image == (assets_dir / "scene.jpg").resolve()
    assert sample.teacher_image == (assets_dir / "teacher.jpg").resolve()
    assert sample.pose_npz == (assets_dir / "pose.npz").resolve()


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
