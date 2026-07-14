from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
PREDICT_SCRIPT_PATH = REPO_ROOT / "scripts" / "predict.py"
if str(PREDICT_SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(PREDICT_SCRIPT_PATH.parent))
SPEC = importlib.util.spec_from_file_location("predict_script_module", PREDICT_SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
predict_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(predict_script)


class FakeStudent(torch.nn.Module):
    def __init__(self, *, requires_pose_depth: bool = False) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.requires_pose_depth = requires_pose_depth
        self.image_encoder = SimpleNamespace(input_image_size=32)
        self.pose_depth_encoder = SimpleNamespace(input_image_size=16)

    def forward(self, image, *, pose=None, pose_depth_image=None):
        batch_size = image.shape[0]
        token_dim = 8
        num_tokens = 4
        if self.requires_pose_depth and pose_depth_image is None:
            raise ValueError("pose_depth_image is required")
        if not self.requires_pose_depth and pose is None:
            raise ValueError("pose is required")
        return torch.zeros(batch_size, num_tokens, token_dim, device=image.device)


class RecordingHost:
    backend_name = "transformers"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate(self, *, prompt, image, mode, bridge=None, bridge_inputs=None, sample_metadata=None):
        self.calls.append(
            {
                "prompt": prompt,
                "image_size": image.size,
                "mode": mode,
                "bridge": bridge,
                "bridge_inputs": dict(bridge_inputs or {}),
                "sample_metadata": sample_metadata,
            }
        )
        return SimpleNamespace(
            asdict=lambda: {
                "response": f"fake-response-{mode}",
                "backend": self.backend_name,
                "host_model": "google/gemma-3-4b-it",
                "mode": mode,
            }
        )

    def generate_multi_image(self, *, prompt, images, mode, bridge=None, bridge_inputs=None, sample_metadata=None):
        self.calls.append(
            {
                "prompt": prompt,
                "image_sizes": [image.size for image in images],
                "image_count": len(images),
                "mode": mode,
                "bridge": bridge,
                "bridge_inputs": dict(bridge_inputs or {}),
                "sample_metadata": sample_metadata,
            }
        )
        return SimpleNamespace(
            asdict=lambda: {
                "response": f"fake-video-response-{mode}",
                "backend": self.backend_name,
                "host_model": "google/gemma-3-4b-it",
                "mode": mode,
            }
        )


def _sample_frame_paths(sample_pose_dataset: Path) -> dict[str, Path]:
    root = sample_pose_dataset.parent
    frame_dir = root / "170915_office1" / "kinect_50_01" / "frames" / "000001"
    return {
        "scene_image": frame_dir / "background.jpg",
        "pose_npz": frame_dir / "mhr_pose.npz",
        "depth_npz": frame_dir / "depth.npz",
        "host_image": frame_dir / "frame.jpg",
    }


def _write_rgb(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=color).save(path)


def _write_video_frame_artifacts(frame_dir: Path, *, color: tuple[int, int, int], include_depth: bool = True) -> None:
    _write_rgb(frame_dir / "frame.jpg", color)
    _write_rgb(frame_dir / "background.jpg", color)
    pose = np.zeros((1, 204), dtype=np.float32)
    pose[0, 0] = float(color[0])
    np.savez(frame_dir / "mhr_pose.npz", mhr_model_params=pose)
    if include_depth:
        depth = np.full((8, 8), fill_value=1.5, dtype=np.float32)
        mask = np.ones((8, 8), dtype=np.float32)
        np.savez(frame_dir / "depth.npz", depth=depth, mask=mask)


def _write_video_level_background(frames_dir: Path, filename: str, color: tuple[int, int, int]) -> Path:
    video_dir = frames_dir.parent
    _write_rgb(video_dir / filename, color)
    return video_dir / filename


def test_caption_path_calls_host_with_student_swap(monkeypatch: pytest.MonkeyPatch, sample_pose_dataset: Path, tmp_path: Path):
    paths = _sample_frame_paths(sample_pose_dataset)
    recording_host = RecordingHost()

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {
        "caption_eval": {
            "vlm_config": str(tmp_path / "vlm.yaml"),
            "prompt": "Default prompt",
        },
        "model": {},
    })
    monkeypatch.setattr(predict_script, "build_model_config", lambda _config: SimpleNamespace())
    monkeypatch.setattr(predict_script, "load_student_model_from_checkpoint", lambda **_kwargs: FakeStudent())
    monkeypatch.setattr(predict_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})
    monkeypatch.setattr(predict_script, "build_vlm_host", lambda _config: recording_host)

    output_path = tmp_path / "prediction.json"
    args = argparse.Namespace(
        config="unused.yaml",
        checkpoint=None,
        scene_image=str(paths["scene_image"]),
        pose_npz=str(paths["pose_npz"]),
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="caption",
        vlm_config=None,
        prompt=None,
        host_image=None,
        caption_mode="student_swap",
        eval_device="cpu",
        vlm_device="cuda:1",
        device=None,
        output=str(output_path),
    )

    monkeypatch.setattr(predict_script, "parse_args", lambda: args)
    predict_script.main()

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["predict_mode"] == "caption"
    assert payload["caption_mode"] == "student_swap"
    assert payload["response"] == "fake-response-student_swap"
    assert payload["backend"] == "transformers"
    assert payload["host_model"] == "google/gemma-3-4b-it"
    assert payload["eval_device"] == "cpu"
    assert payload["vlm_device_config"] == "cuda:1"
    assert payload["host_image"] == str(paths["scene_image"].resolve())
    assert len(recording_host.calls) == 1
    call = recording_host.calls[0]
    assert call["mode"] == "student_swap"
    assert type(call["bridge"]).__name__ == "StudentVisionTower"
    assert set(call["bridge_inputs"].keys()) == {"scene_image", "pose"}
    assert tuple(call["bridge_inputs"]["scene_image"].shape) == (1, 3, 32, 32)
    assert tuple(call["bridge_inputs"]["pose"].shape) == (1, 204)


def test_vlm_device_split_helpers():
    config = {"host_type": "gemma3", "device": "auto"}
    predict_script.apply_vlm_device_override(
        config,
        argparse.Namespace(device="cuda", eval_device="cpu", vlm_device=None),
    )
    assert config["device"] == "auto"

    predict_script.apply_vlm_device_override(
        config,
        argparse.Namespace(device=None, eval_device="cuda", vlm_device="cuda:1"),
    )
    assert config["device"] == "cuda:1"

    assert predict_script._resolve_eval_device_request(argparse.Namespace(device="cpu", eval_device=None)) == "cpu"
    assert predict_script._resolve_eval_device_request(argparse.Namespace(device=None, eval_device="cuda")) == "cuda"


def test_device_and_eval_device_conflict_raises():
    with pytest.raises(ValueError, match="--eval-device"):
        predict_script._resolve_eval_device_request(argparse.Namespace(device="cpu", eval_device="cuda"))


def test_pose_depth_required_behavior(monkeypatch: pytest.MonkeyPatch, sample_pose_dataset: Path):
    paths = _sample_frame_paths(sample_pose_dataset)
    student = FakeStudent(requires_pose_depth=True)
    args = argparse.Namespace(
        scene_image=str(paths["scene_image"]),
        pose_npz=str(paths["pose_npz"]),
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
    )

    with pytest.raises(ValueError, match="--depth-npz"):
        predict_script.prepare_prediction_inputs(student=student, args=args, eval_device=torch.device("cpu"))

    args.depth_npz = str(paths["depth_npz"])
    prepared = predict_script.prepare_prediction_inputs(student=student, args=args, eval_device=torch.device("cpu"))
    assert prepared["pose_depth_image"] is not None
    assert tuple(prepared["pose_depth_image"].shape) == (1, 2, 16, 16)


def test_caption_path_includes_pose_depth_when_required(monkeypatch: pytest.MonkeyPatch, sample_pose_dataset: Path, tmp_path: Path):
    paths = _sample_frame_paths(sample_pose_dataset)
    recording_host = RecordingHost()

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {
        "caption_eval": {
            "vlm_config": str(tmp_path / "vlm.yaml"),
            "prompt": "Depth prompt",
        },
        "model": {},
    })
    monkeypatch.setattr(predict_script, "build_model_config", lambda _config: SimpleNamespace())
    monkeypatch.setattr(
        predict_script,
        "load_student_model_from_checkpoint",
        lambda **_kwargs: FakeStudent(requires_pose_depth=True),
    )
    monkeypatch.setattr(predict_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})
    monkeypatch.setattr(predict_script, "build_vlm_host", lambda _config: recording_host)

    args = argparse.Namespace(
        config="unused.yaml",
        checkpoint=None,
        scene_image=str(paths["scene_image"]),
        pose_npz=str(paths["pose_npz"]),
        depth_npz=str(paths["depth_npz"]),
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="caption",
        vlm_config=None,
        prompt=None,
        host_image=None,
        caption_mode="student_swap",
        eval_device="cpu",
        vlm_device=None,
        device=None,
        output=str(tmp_path / "depth_prediction.json"),
    )

    monkeypatch.setattr(predict_script, "parse_args", lambda: args)
    predict_script.main()

    call = recording_host.calls[0]
    assert set(call["bridge_inputs"].keys()) == {"scene_image", "pose", "pose_depth_image"}
    assert tuple(call["bridge_inputs"]["pose_depth_image"].shape) == (1, 2, 16, 16)


def test_embedding_mode_compatibility(monkeypatch: pytest.MonkeyPatch, sample_pose_dataset: Path, capsys: pytest.CaptureFixture[str]):
    paths = _sample_frame_paths(sample_pose_dataset)

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {"model": {}})
    monkeypatch.setattr(predict_script, "build_model_config", lambda _config: SimpleNamespace())
    monkeypatch.setattr(predict_script, "load_student_model_from_checkpoint", lambda **_kwargs: FakeStudent())

    args = argparse.Namespace(
        config="unused.yaml",
        checkpoint=None,
        scene_image=str(paths["scene_image"]),
        pose_npz=str(paths["pose_npz"]),
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="embedding",
        vlm_config=None,
        prompt=None,
        host_image=None,
        caption_mode="student_swap",
        eval_device="cpu",
        vlm_device=None,
        device=None,
        output=None,
    )

    monkeypatch.setattr(predict_script, "parse_args", lambda: args)
    predict_script.main()

    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "predict_mode": "embedding",
        "last_hidden_state_shape": [1, 4, 8],
        "pooler_output_shape": [1, 8],
    }


def test_caption_native_mode_uses_host_image_override(monkeypatch: pytest.MonkeyPatch, sample_pose_dataset: Path, tmp_path: Path):
    paths = _sample_frame_paths(sample_pose_dataset)
    recording_host = RecordingHost()

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {
        "caption_eval": {
            "vlm_config": str(tmp_path / "vlm.yaml"),
            "prompt": "Native prompt",
        },
        "model": {},
    })
    monkeypatch.setattr(predict_script, "build_model_config", lambda _config: SimpleNamespace())
    monkeypatch.setattr(predict_script, "load_student_model_from_checkpoint", lambda **_kwargs: FakeStudent())
    monkeypatch.setattr(predict_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})
    monkeypatch.setattr(predict_script, "build_vlm_host", lambda _config: recording_host)

    args = argparse.Namespace(
        config="unused.yaml",
        checkpoint=None,
        scene_image=str(paths["scene_image"]),
        pose_npz=str(paths["pose_npz"]),
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="caption",
        vlm_config=None,
        prompt="CLI prompt",
        host_image=str(paths["host_image"]),
        caption_mode="native",
        eval_device="cpu",
        vlm_device=None,
        device=None,
        output=str(tmp_path / "native_prediction.json"),
    )

    monkeypatch.setattr(predict_script, "parse_args", lambda: args)
    predict_script.main()

    payload = json.loads((tmp_path / "native_prediction.json").read_text(encoding="utf-8"))
    assert payload["caption_mode"] == "native"
    assert payload["prompt"] == "CLI prompt"
    assert payload["host_image"] == str(paths["host_image"].resolve())
    call = recording_host.calls[0]
    assert call["mode"] == "native"
    assert call["bridge"] is None
    assert call["bridge_inputs"] == {}


def test_caption_native_mode_does_not_require_student_inputs(monkeypatch: pytest.MonkeyPatch, sample_pose_dataset: Path, tmp_path: Path):
    paths = _sample_frame_paths(sample_pose_dataset)
    recording_host = RecordingHost()

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {
        "caption_eval": {
            "vlm_config": str(tmp_path / "vlm.yaml"),
            "prompt": "Native prompt",
        },
        "model": {},
    })
    monkeypatch.setattr(
        predict_script,
        "load_student_model_from_checkpoint",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("student should not load for native caption")),
    )
    monkeypatch.setattr(predict_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})
    monkeypatch.setattr(predict_script, "build_vlm_host", lambda _config: recording_host)

    args = argparse.Namespace(
        config="unused.yaml",
        checkpoint=None,
        scene_image=None,
        pose_npz=None,
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="caption",
        vlm_config=None,
        prompt="CLI prompt",
        host_image=str(paths["host_image"]),
        caption_mode="native",
        frames_dir=None,
        frame_glob="*/frame.jpg",
        start_frame=None,
        max_frames=16,
        frame_stride=1,
        eval_device="cpu",
        vlm_device=None,
        device=None,
        output=str(tmp_path / "native_host_only_prediction.json"),
    )

    monkeypatch.setattr(predict_script, "parse_args", lambda: args)
    predict_script.main()

    payload = json.loads((tmp_path / "native_host_only_prediction.json").read_text(encoding="utf-8"))
    assert payload["caption_mode"] == "native"
    assert payload["scene_image"] is None
    assert payload["pose_npz"] is None
    assert payload["host_image"] == str(paths["host_image"].resolve())
    assert "eval_device" not in payload
    call = recording_host.calls[0]
    assert call["mode"] == "native"


def test_collect_video_frame_paths_sorts_numerically_and_applies_start_stride_max(tmp_path: Path):
    frames_dir = tmp_path / "frames"
    for frame_name in ("000001", "000002", "000004", "000010"):
        _write_rgb(frames_dir / frame_name / "frame.jpg", (1, 2, 3))

    selected = predict_script.collect_video_frame_paths(
        frames_dir=frames_dir,
        frame_glob="*/frame.jpg",
        start_frame=2,
        max_frames=2,
        frame_stride=2,
    )

    assert [predict_script._extract_frame_index(path) for path in selected] == [2, 10]
    assert [path.parent.name for path in selected] == ["000002", "000010"]


def test_collect_video_frame_paths_raises_for_empty_selection(tmp_path: Path):
    frames_dir = tmp_path / "frames"
    _write_rgb(frames_dir / "000001" / "frame.jpg", (1, 2, 3))

    with pytest.raises(ValueError, match="produced no frames"):
        predict_script.collect_video_frame_paths(
            frames_dir=frames_dir,
            frame_glob="*/frame.jpg",
            start_frame=5,
            max_frames=2,
            frame_stride=1,
        )


def test_video_caption_calls_host_with_multiple_native_images(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    frames_dir = tmp_path / "frames"
    for index, frame_name in enumerate(("000001", "000002", "000004"), start=1):
        _write_rgb(frames_dir / frame_name / "frame.jpg", (index, index, index))
    recording_host = RecordingHost()

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {
        "caption_eval": {
            "vlm_config": str(tmp_path / "vlm.yaml"),
            "prompt": "Video default prompt",
        },
        "model": {},
    })
    monkeypatch.setattr(
        predict_script,
        "load_student_model_from_checkpoint",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("student should not load for video caption")),
    )
    monkeypatch.setattr(predict_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})
    monkeypatch.setattr(predict_script, "build_vlm_host", lambda _config: recording_host)

    args = argparse.Namespace(
        config="unused.yaml",
        checkpoint=None,
        scene_image=None,
        pose_npz=None,
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="video-caption",
        vlm_config=None,
        prompt="Describe clip",
        host_image=None,
        caption_mode="native",
        frames_dir=str(frames_dir),
        frame_glob="*/frame.jpg",
        start_frame=2,
        max_frames=2,
        frame_stride=1,
        eval_device="cuda",
        vlm_device="auto",
        device=None,
        output=str(tmp_path / "video_prediction.json"),
    )

    monkeypatch.setattr(predict_script, "parse_args", lambda: args)
    predict_script.main()

    payload = json.loads((tmp_path / "video_prediction.json").read_text(encoding="utf-8"))
    assert payload["predict_mode"] == "video-caption"
    assert payload["caption_mode"] == "native"
    assert payload["response"] == "fake-video-response-native"
    assert payload["frame_count"] == 2
    assert payload["frame_indices"] == [2, 4]
    assert [Path(path).parent.name for path in payload["frame_paths"]] == ["000002", "000004"]
    assert payload["vlm_device_config"] == "auto"
    assert "eval_device" not in payload
    call = recording_host.calls[0]
    assert call["mode"] == "native"
    assert call["prompt"] == "Describe clip"
    assert call["image_count"] == 2
    assert call["bridge"] is None
    assert call["bridge_inputs"] == {}


def test_video_caption_applies_only_vlm_device_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    frames_dir = tmp_path / "frames"
    _write_rgb(frames_dir / "000005" / "frame.jpg", (5, 5, 5))
    recording_host = RecordingHost()
    seen_config: dict[str, object] = {}

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {
        "caption_eval": {
            "vlm_config": str(tmp_path / "vlm.yaml"),
            "prompt": "Video default prompt",
        },
        "model": {},
    })
    monkeypatch.setattr(
        predict_script,
        "load_student_model_from_checkpoint",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("student should not load for video caption")),
    )
    monkeypatch.setattr(predict_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})

    def _build_vlm_host(config):
        seen_config.update(config)
        return recording_host

    monkeypatch.setattr(predict_script, "build_vlm_host", _build_vlm_host)

    args = argparse.Namespace(
        config="unused.yaml",
        checkpoint=None,
        scene_image=None,
        pose_npz=None,
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="video-caption",
        vlm_config=None,
        prompt=None,
        host_image=None,
        caption_mode="native",
        frames_dir=str(frames_dir),
        frame_glob="*/frame.jpg",
        start_frame=None,
        max_frames=16,
        frame_stride=1,
        eval_device="cuda",
        vlm_device="cuda:1",
        device=None,
        output=str(tmp_path / "video_device_prediction.json"),
    )

    monkeypatch.setattr(predict_script, "parse_args", lambda: args)
    predict_script.main()

    payload = json.loads((tmp_path / "video_device_prediction.json").read_text(encoding="utf-8"))
    assert seen_config["device"] == "cuda:1"
    assert payload["vlm_device_config"] == "cuda:1"
    assert "eval_device" not in payload


def test_video_student_swap_requires_checkpoint():
    args = argparse.Namespace(
        checkpoint=None,
        scene_image=None,
        pose_npz=None,
        host_image=None,
        caption_mode="student_swap",
        predict_mode="video-caption",
        frames_dir="/tmp/frames",
    )

    with pytest.raises(ValueError, match="--checkpoint is required"):
        predict_script._validate_predict_args(args)


def test_video_student_swap_prepares_per_frame_bridge_inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    frames_dir = tmp_path / "frames"
    _write_video_frame_artifacts(frames_dir / "000001", color=(1, 1, 1), include_depth=False)
    _write_video_frame_artifacts(frames_dir / "000002", color=(2, 2, 2), include_depth=False)
    recording_host = RecordingHost()

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {
        "caption_eval": {
            "vlm_config": str(tmp_path / "vlm.yaml"),
            "prompt": "Video student prompt",
        },
        "model": {},
    })
    monkeypatch.setattr(predict_script, "build_model_config", lambda _config: SimpleNamespace())
    monkeypatch.setattr(predict_script, "load_student_model_from_checkpoint", lambda **_kwargs: FakeStudent())
    monkeypatch.setattr(predict_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})
    monkeypatch.setattr(predict_script, "build_vlm_host", lambda _config: recording_host)

    args = argparse.Namespace(
        config="unused.yaml",
        checkpoint="student.ckpt",
        scene_image=None,
        pose_npz=None,
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="video-caption",
        vlm_config=None,
        prompt="Describe clip with student",
        host_image=None,
        caption_mode="student_swap",
        frames_dir=str(frames_dir),
        frame_glob="*/frame.jpg",
        start_frame=1,
        max_frames=2,
        frame_stride=1,
        eval_device="cpu",
        vlm_device="auto",
        device=None,
        output=str(tmp_path / "video_student_prediction.json"),
    )

    monkeypatch.setattr(predict_script, "parse_args", lambda: args)
    predict_script.main()

    payload = json.loads((tmp_path / "video_student_prediction.json").read_text(encoding="utf-8"))
    assert payload["predict_mode"] == "video-caption"
    assert payload["caption_mode"] == "student_swap"
    assert payload["response"] == "fake-video-response-student_swap"
    assert payload["frame_count"] == 2
    assert payload["frame_indices"] == [1, 2]
    assert payload["eval_device"] == "cpu"
    assert payload["pose_key"] == "mhr_model_params"
    assert payload["vlm_device_config"] == "auto"
    assert len(payload["pose_npz_paths"]) == 2
    assert len(payload["placeholder_image_paths"]) == 2
    assert payload["background_filename"] == "background.jpg"
    assert payload["depth_npz_paths"] is None
    call = recording_host.calls[0]
    assert call["mode"] == "student_swap"
    assert type(call["bridge"]).__name__ == "StudentVisionTower"
    assert call["image_count"] == 2
    assert tuple(call["bridge_inputs"]["scene_image"].shape) == (2, 3, 32, 32)
    assert tuple(call["bridge_inputs"]["pose"].shape) == (2, 204)


def test_video_student_swap_includes_pose_depth_when_required(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    frames_dir = tmp_path / "frames"
    _write_video_frame_artifacts(frames_dir / "000003", color=(3, 3, 3), include_depth=True)
    _write_video_frame_artifacts(frames_dir / "000004", color=(4, 4, 4), include_depth=True)
    recording_host = RecordingHost()

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {
        "caption_eval": {
            "vlm_config": str(tmp_path / "vlm.yaml"),
            "prompt": "Depth video student prompt",
        },
        "model": {},
    })
    monkeypatch.setattr(predict_script, "build_model_config", lambda _config: SimpleNamespace())
    monkeypatch.setattr(
        predict_script,
        "load_student_model_from_checkpoint",
        lambda **_kwargs: FakeStudent(requires_pose_depth=True),
    )
    monkeypatch.setattr(predict_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})
    monkeypatch.setattr(predict_script, "build_vlm_host", lambda _config: recording_host)

    args = argparse.Namespace(
        config="unused.yaml",
        checkpoint="student.ckpt",
        scene_image=None,
        pose_npz=None,
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="video-caption",
        vlm_config=None,
        prompt=None,
        host_image=None,
        caption_mode="student_swap",
        frames_dir=str(frames_dir),
        frame_glob="*/frame.jpg",
        start_frame=3,
        max_frames=2,
        frame_stride=1,
        eval_device="cpu",
        vlm_device=None,
        device=None,
        output=str(tmp_path / "video_student_depth_prediction.json"),
    )

    monkeypatch.setattr(predict_script, "parse_args", lambda: args)
    predict_script.main()

    payload = json.loads((tmp_path / "video_student_depth_prediction.json").read_text(encoding="utf-8"))
    assert len(payload["depth_npz_paths"]) == 2
    call = recording_host.calls[0]
    assert tuple(call["bridge_inputs"]["pose_depth_image"].shape) == (2, 2, 16, 16)


def test_video_student_swap_uses_experiment_background_filename(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    frames_dir = tmp_path / "video" / "frames"
    _write_video_frame_artifacts(frames_dir / "000001", color=(1, 1, 1), include_depth=False)
    alternate_background = _write_video_level_background(frames_dir, "background_omnieraser.jpg", (9, 9, 9))
    recording_host = RecordingHost()

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {
        "caption_eval": {"vlm_config": str(tmp_path / "vlm.yaml")},
        "data": {"background_filename": "background_omnieraser.jpg"},
        "model": {},
    })
    monkeypatch.setattr(predict_script, "build_model_config", lambda _config: SimpleNamespace())
    monkeypatch.setattr(predict_script, "load_student_model_from_checkpoint", lambda **_kwargs: FakeStudent())
    monkeypatch.setattr(predict_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})
    monkeypatch.setattr(predict_script, "build_vlm_host", lambda _config: recording_host)

    args = argparse.Namespace(
        config="unused.yaml",
        checkpoint="student.ckpt",
        scene_image=None,
        pose_npz=None,
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="video-caption",
        vlm_config=None,
        prompt=None,
        host_image=None,
        caption_mode="student_swap",
        frames_dir=str(frames_dir),
        frame_glob="*/frame.jpg",
        background_filename=None,
        start_frame=None,
        max_frames=1,
        frame_stride=1,
        eval_device="cpu",
        vlm_device=None,
        device=None,
        output=str(tmp_path / "video_student_alt_prediction.json"),
    )

    monkeypatch.setattr(predict_script, "parse_args", lambda: args)
    predict_script.main()

    payload = json.loads((tmp_path / "video_student_alt_prediction.json").read_text(encoding="utf-8"))
    assert payload["background_filename"] == "background_omnieraser.jpg"
    assert payload["placeholder_image_paths"] == [str(alternate_background)]


def test_video_student_swap_cli_background_filename_overrides_experiment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    frames_dir = tmp_path / "video" / "frames"
    _write_video_frame_artifacts(frames_dir / "000001", color=(1, 1, 1), include_depth=False)
    cli_background = _write_video_level_background(frames_dir, "background_cli.jpg", (7, 7, 7))
    _write_video_level_background(frames_dir, "background_omnieraser.jpg", (9, 9, 9))

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {
        "caption_eval": {"vlm_config": str(tmp_path / "vlm.yaml")},
        "data": {"background_filename": "background_omnieraser.jpg"},
        "model": {},
    })
    monkeypatch.setattr(predict_script, "build_model_config", lambda _config: SimpleNamespace())
    monkeypatch.setattr(predict_script, "load_student_model_from_checkpoint", lambda **_kwargs: FakeStudent())
    monkeypatch.setattr(predict_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})
    monkeypatch.setattr(predict_script, "build_vlm_host", lambda _config: RecordingHost())

    args = argparse.Namespace(
        config="unused.yaml",
        checkpoint="student.ckpt",
        scene_image=None,
        pose_npz=None,
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="video-caption",
        vlm_config=None,
        prompt=None,
        host_image=None,
        caption_mode="student_swap",
        frames_dir=str(frames_dir),
        frame_glob="*/frame.jpg",
        background_filename="background_cli.jpg",
        start_frame=None,
        max_frames=1,
        frame_stride=1,
        eval_device="cpu",
        vlm_device=None,
        device=None,
        output=str(tmp_path / "video_student_cli_background_prediction.json"),
    )

    monkeypatch.setattr(predict_script, "parse_args", lambda: args)
    predict_script.main()

    payload = json.loads((tmp_path / "video_student_cli_background_prediction.json").read_text(encoding="utf-8"))
    assert payload["background_filename"] == "background_cli.jpg"
    assert payload["placeholder_image_paths"] == [str(cli_background)]


def test_video_student_swap_rejects_unsafe_background_filename():
    with pytest.raises(ValueError, match="background_filename"):
        predict_script.resolve_video_background_filename(
            experiment={"data": {"background_filename": "background.jpg"}},
            args=argparse.Namespace(background_filename="../background.jpg"),
        )


def test_video_student_swap_missing_depth_file_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    frames_dir = tmp_path / "frames"
    _write_video_frame_artifacts(frames_dir / "000005", color=(5, 5, 5), include_depth=True)
    _write_video_frame_artifacts(frames_dir / "000006", color=(6, 6, 6), include_depth=False)

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {
        "caption_eval": {
            "vlm_config": str(tmp_path / "vlm.yaml"),
            "prompt": "Depth video student prompt",
        },
        "model": {},
    })
    monkeypatch.setattr(predict_script, "build_model_config", lambda _config: SimpleNamespace())
    monkeypatch.setattr(
        predict_script,
        "load_student_model_from_checkpoint",
        lambda **_kwargs: FakeStudent(requires_pose_depth=True),
    )
    monkeypatch.setattr(predict_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})
    monkeypatch.setattr(predict_script, "build_vlm_host", lambda _config: RecordingHost())

    args = argparse.Namespace(
        config="unused.yaml",
        checkpoint="student.ckpt",
        scene_image=None,
        pose_npz=None,
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="video-caption",
        vlm_config=None,
        prompt=None,
        host_image=None,
        caption_mode="student_swap",
        frames_dir=str(frames_dir),
        frame_glob="*/frame.jpg",
        start_frame=5,
        max_frames=2,
        frame_stride=1,
        eval_device="cpu",
        vlm_device=None,
        device=None,
        output=None,
    )

    monkeypatch.setattr(predict_script, "parse_args", lambda: args)
    with pytest.raises(FileNotFoundError, match="Missing depth artifact"):
        predict_script.main()


def test_frame_selection_metadata_reused_by_native_and_student_video_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    frames_dir = tmp_path / "frames"
    _write_video_frame_artifacts(frames_dir / "000001", color=(1, 1, 1), include_depth=False)
    _write_video_frame_artifacts(frames_dir / "000002", color=(2, 2, 2), include_depth=False)
    _write_video_frame_artifacts(frames_dir / "000004", color=(4, 4, 4), include_depth=False)

    monkeypatch.setattr(predict_script, "load_experiment_config", lambda _path: {
        "caption_eval": {
            "vlm_config": str(tmp_path / "vlm.yaml"),
            "prompt": "Shared prompt",
        },
        "model": {},
    })
    monkeypatch.setattr(predict_script, "build_model_config", lambda _config: SimpleNamespace())
    monkeypatch.setattr(predict_script, "load_student_model_from_checkpoint", lambda **_kwargs: FakeStudent())
    monkeypatch.setattr(predict_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})

    native_host = RecordingHost()
    student_host = RecordingHost()
    build_calls = {"count": 0}

    def _build_vlm_host(_config):
        build_calls["count"] += 1
        return native_host if build_calls["count"] == 1 else student_host

    monkeypatch.setattr(predict_script, "build_vlm_host", _build_vlm_host)

    base_args = dict(
        config="unused.yaml",
        scene_image=None,
        pose_npz=None,
        depth_npz=None,
        depth_max_meters=10.0,
        person_index=0,
        pose_key="mhr_model_params",
        predict_mode="video-caption",
        vlm_config=None,
        prompt=None,
        host_image=None,
        frames_dir=str(frames_dir),
        frame_glob="*/frame.jpg",
        background_filename=None,
        start_frame=2,
        max_frames=2,
        frame_stride=1,
        eval_device="cpu",
        vlm_device=None,
        device=None,
    )

    native_payload = predict_script.run_video_caption_prediction(
        experiment=predict_script.load_experiment_config("unused.yaml"),
        args=argparse.Namespace(checkpoint=None, caption_mode="native", output=None, **base_args),
    )
    student_payload = predict_script.run_video_caption_prediction(
        experiment=predict_script.load_experiment_config("unused.yaml"),
        args=argparse.Namespace(checkpoint="student.ckpt", caption_mode="student_swap", output=None, **base_args),
    )

    assert native_payload["frame_indices"] == [2, 4]
    assert student_payload["frame_indices"] == [2, 4]
    assert native_payload["frame_paths"] == student_payload["frame_paths"]
