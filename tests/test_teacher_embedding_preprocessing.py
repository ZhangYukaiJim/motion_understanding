from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = REPO_ROOT / "data_preprocessing" / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from patch_teacher_embeddings import patch_video_teacher_embeddings, rewrite_manifest_teacher_embeddings  # noqa: E402
from validate_pose_image_dataset import validate_video_dir  # noqa: E402


class FakeTeacher(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = argparse.Namespace(name="siglip", image_size=32)
        self.calls = 0

    def encode_image(self, image):
        batch_size = image.shape[0]
        start = self.calls
        self.calls += batch_size
        return torch.stack([torch.full((4, 8), float(start + index + 1)) for index in range(batch_size)], dim=0)


def test_patch_teacher_embeddings_writes_artifacts_and_metadata(sample_pose_dataset):
    output_root = sample_pose_dataset.parent
    video_dir = output_root / "170915_office1" / "kinect_50_01"
    teacher = FakeTeacher()
    video_meta = patch_video_teacher_embeddings(
        video_dir,
        output_root=output_root,
        teacher=teacher,
        teacher_config={"name": "siglip", "pretrained_model_name": "fake/model", "image_size": 32},
        model_key="fake__model",
        overwrite=True,
        max_frames=None,
        batch_size=2,
    )
    rewrite_manifest_teacher_embeddings(output_root, [video_meta], model_key="fake__model")
    artifact = video_dir / "frames" / "000001" / "precomputed_teacher_embedding" / "fake__model.npz"
    assert artifact.exists()
    with __import__("numpy").load(artifact, allow_pickle=False) as payload:
        assert payload["tokens"].shape == (4, 8)
        assert str(payload["pretrained_model_name"]) == "fake/model"
    assert video_meta["teacher_embedding_pipeline_version"] == "teacher_embedding_v1"
    manifest = json.loads(sample_pose_dataset.read_text(encoding="utf-8"))
    assert "fake__model" in manifest["teacher_embedding_models"]


def test_patch_teacher_embeddings_respects_overwrite(sample_pose_dataset):
    output_root = sample_pose_dataset.parent
    video_dir = output_root / "170915_office1" / "kinect_50_01"
    teacher = FakeTeacher()
    patch_video_teacher_embeddings(
        video_dir,
        output_root=output_root,
        teacher=teacher,
        teacher_config={"name": "siglip", "pretrained_model_name": "fake/model", "image_size": 32},
        model_key="fake__model",
        overwrite=True,
        max_frames=1,
        batch_size=1,
    )
    calls_after_write = teacher.calls
    patch_video_teacher_embeddings(
        video_dir,
        output_root=output_root,
        teacher=teacher,
        teacher_config={"name": "siglip", "pretrained_model_name": "fake/model", "image_size": 32},
        model_key="fake__model",
        overwrite=False,
        max_frames=1,
        batch_size=1,
    )
    assert teacher.calls == calls_after_write


def test_validator_requires_marked_teacher_embeddings(sample_pose_dataset):
    video_dir = sample_pose_dataset.parent / "170915_office1" / "kinect_50_01"
    artifact = video_dir / "frames" / "000001" / "precomputed_teacher_embedding" / "google__siglip-so400m-patch14-384.npz"
    artifact.unlink()
    try:
        validate_video_dir(video_dir)
    except FileNotFoundError as exc:
        assert "Missing teacher embedding artifact" in str(exc)
    else:
        raise AssertionError("validate_video_dir should fail when required teacher embedding is missing")
