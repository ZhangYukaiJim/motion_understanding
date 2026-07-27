from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import Dataset

from motion_understanding.data.depth import DEFAULT_POSE_DEPTH_CHANNELS, load_pose_depth_tensors
from motion_understanding.data.teacher_embeddings import load_teacher_embedding, teacher_embedding_path
from motion_understanding.utils.io import load_manifest, load_rgb_image, resolve_dataset_root


def validate_background_filename(background_filename: str) -> str:
    background_filename = str(background_filename)
    path = Path(background_filename)
    if (
        not background_filename
        or path.name != background_filename
        or path.is_absolute()
        or background_filename in {".", ".."}
        or "\\" in background_filename
    ):
        raise ValueError(f"background_filename must be a filename, got {background_filename!r}")
    return background_filename


@dataclass(frozen=True, slots=True)
class PoseImageSampleRef:
    sequence_id: str
    video_id: str
    frame_index: int
    person_index: int
    frame_path: Path
    background_path: Path
    pose_path: Path
    camera_path: Path
    detections_path: Path
    depth_path: Path
    reference_captions_path: Path


class PoseImageDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        *,
        manifest_path: str | Path,
        video_records: list[dict[str, Any]],
        pose_key: str = "mhr_model_params",
        person_selection: str = "all",
        image_transform: Callable[[Any], torch.Tensor] | None = None,
        teacher_image_transform: Callable[[Any], torch.Tensor] | None = None,
        load_depth: bool = False,
        depth_image_size: int | None = None,
        depth_max_meters: float = 10.0,
        pose_depth_channels: Sequence[str] = DEFAULT_POSE_DEPTH_CHANNELS,
        load_reference_captions: bool = False,
        reference_caption_model_key: str | None = None,
        load_teacher_embeddings: bool = False,
        teacher_embedding_key: str | None = None,
        teacher_embedding_num_tokens: int | None = None,
        teacher_embedding_token_dim: int | None = None,
        background_filename: str = "background.jpg",
        skip_missing_background: bool = False,
        max_samples: int | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.dataset_root = resolve_dataset_root(self.manifest_path)
        self.manifest = load_manifest(self.manifest_path)
        self.video_records = list(video_records)
        self.pose_key = pose_key
        self.person_selection = person_selection
        self.image_transform = image_transform
        self.teacher_image_transform = teacher_image_transform or image_transform
        self.load_depth = bool(load_depth)
        self.depth_image_size = depth_image_size
        self.depth_max_meters = float(depth_max_meters)
        self.pose_depth_channels = tuple(pose_depth_channels)
        self.load_reference_captions = bool(load_reference_captions)
        self.reference_caption_model_key = reference_caption_model_key
        self.load_teacher_embeddings = bool(load_teacher_embeddings)
        self.teacher_embedding_key = teacher_embedding_key
        self.teacher_embedding_num_tokens = teacher_embedding_num_tokens
        self.teacher_embedding_token_dim = teacher_embedding_token_dim
        self.background_filename = validate_background_filename(background_filename)
        self.skip_missing_background = bool(skip_missing_background)
        self.skipped_missing_background = 0
        if self.load_teacher_embeddings and not self.teacher_embedding_key:
            raise ValueError("teacher_embedding_key is required when load_teacher_embeddings=True")
        self.samples = self._build_samples(max_samples=max_samples)
        if self.skipped_missing_background:
            warnings.warn(
                f"Skipped {self.skipped_missing_background} frame(s) missing configured background "
                f"{self.background_filename!r}",
                stacklevel=2,
            )
        if not self.samples:
            raise ValueError("PoseImageDataset resolved zero samples")

    def _build_samples(self, *, max_samples: int | None) -> list[PoseImageSampleRef]:
        samples: list[PoseImageSampleRef] = []
        for video_meta in self.video_records:
            video_dir = self.dataset_root / video_meta["sequence_id"] / video_meta["video_id"]
            frames_dir = video_dir / "frames"
            if not frames_dir.exists():
                continue
            for frame_dir in sorted(path for path in frames_dir.iterdir() if path.is_dir()):
                detections_path = frame_dir / "detections.json"
                if not detections_path.exists():
                    continue
                with detections_path.open("r", encoding="utf-8") as handle:
                    detections = json.load(handle)
                num_persons = int(detections.get("num_persons", len(detections.get("persons", []))))
                if num_persons <= 0:
                    continue
                background_path = self._resolve_background_path(
                    video_dir=video_dir,
                    frame_dir=frame_dir,
                    sequence_id=str(video_meta["sequence_id"]),
                    video_id=str(video_meta["video_id"]),
                )
                if background_path is None:
                    self.skipped_missing_background += 1
                    continue
                person_indices = [0] if self.person_selection == "primary" else list(range(num_persons))
                for person_index in person_indices:
                    samples.append(
                        PoseImageSampleRef(
                            sequence_id=str(video_meta["sequence_id"]),
                            video_id=str(video_meta["video_id"]),
                            frame_index=int(frame_dir.name),
                            person_index=person_index,
                            frame_path=frame_dir / "frame.jpg",
                            background_path=background_path,
                            pose_path=frame_dir / "mhr_pose.npz",
                            camera_path=frame_dir / "camera.json",
                            detections_path=detections_path,
                            depth_path=frame_dir / "depth.npz",
                            reference_captions_path=frame_dir / "reference_captions.json",
                        )
                    )
                    if max_samples is not None and len(samples) >= max_samples:
                        return samples
        return samples

    def _resolve_background_path(
        self,
        *,
        video_dir: Path,
        frame_dir: Path,
        sequence_id: str,
        video_id: str,
    ) -> Path | None:
        for candidate in (frame_dir / self.background_filename, video_dir / self.background_filename):
            if candidate.exists() and candidate.is_file():
                return candidate
        if self.skip_missing_background:
            return None
        raise FileNotFoundError(
            "Configured background image not found for "
            f"sequence={sequence_id!r} video={video_id!r} frame={frame_dir.name!r}: "
            f"{self.background_filename!r}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        scene_image = load_rgb_image(sample.background_path)
        teacher_image = load_rgb_image(sample.frame_path)
        if self.image_transform is not None:
            scene_tensor = self.image_transform(scene_image)
        else:
            scene_tensor = torch.from_numpy(np.array(scene_image, dtype=np.float32)).permute(2, 0, 1) / 255.0
        if self.teacher_image_transform is not None:
            teacher_tensor = self.teacher_image_transform(teacher_image)
        else:
            teacher_tensor = torch.from_numpy(np.array(teacher_image, dtype=np.float32)).permute(2, 0, 1) / 255.0

        with np.load(sample.pose_path, allow_pickle=False) as pose_npz:
            if self.pose_key not in pose_npz.files:
                raise KeyError(f"Pose key {self.pose_key!r} not found in {sample.pose_path}")
            pose_value = np.asarray(pose_npz[self.pose_key][sample.person_index], dtype=np.float32).reshape(-1)

        with sample.camera_path.open("r", encoding="utf-8") as handle:
            camera_payload = json.load(handle)

        pose_tensor = torch.from_numpy(pose_value)
        payload = {
            "scene_image": scene_tensor,
            "teacher_image": teacher_tensor,
            "pose": pose_tensor,
            "meta": {
                "sequence_id": sample.sequence_id,
                "video_id": sample.video_id,
                "frame_index": sample.frame_index,
                "person_index": sample.person_index,
                "frame_path": str(sample.frame_path),
                "background_path": str(sample.background_path),
                "pose_path": str(sample.pose_path),
                "camera_path": str(sample.camera_path),
                "detections_path": str(sample.detections_path),
                "depth_path": str(sample.depth_path),
                "reference_captions_path": str(sample.reference_captions_path),
                "intrinsic": camera_payload.get("intrinsic"),
            },
        }
        if self.load_teacher_embeddings:
            embedding_path = teacher_embedding_path(sample.frame_path.parent, self.teacher_embedding_key or "")
            payload["teacher_tokens"] = load_teacher_embedding(
                embedding_path,
                expected_num_tokens=self.teacher_embedding_num_tokens,
                expected_token_dim=self.teacher_embedding_token_dim,
            )
            payload["meta"]["teacher_embedding_path"] = str(embedding_path)
        if self.load_reference_captions:
            payload["reference_captions"] = self._load_reference_captions(sample)
        if self.load_depth:
            depth_image_size = self.depth_image_size or tuple(int(size) for size in scene_tensor.shape[-2:])
            payload.update(
                load_pose_depth_tensors(
                    sample.depth_path,
                    image_size=depth_image_size,
                    depth_max_meters=self.depth_max_meters,
                    pose_depth_channels=self.pose_depth_channels,
                )
            )
        return payload

    def _load_reference_captions(self, sample: PoseImageSampleRef) -> dict[str, Any]:
        if not sample.reference_captions_path.exists():
            raise FileNotFoundError(f"Reference captions file not found: {sample.reference_captions_path}")
        with sample.reference_captions_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        references = payload.get("references")
        if not isinstance(references, dict) or not references:
            raise ValueError(f"No references found in {sample.reference_captions_path}")
        model_key = self.reference_caption_model_key
        if model_key is None:
            model_key = next(iter(references.keys()))
        if model_key not in references:
            raise KeyError(f"Reference caption model key {model_key!r} not found in {sample.reference_captions_path}")
        entry = references[model_key]
        captions = entry.get("captions", [])
        if not isinstance(captions, list) or not all(isinstance(item, str) for item in captions):
            raise ValueError(f"Reference captions for {model_key!r} must be a list of strings")
        prompt = entry.get("prompt")
        return {
            "model_key": model_key,
            "prompt": prompt if isinstance(prompt, str) else "",
            "captions": list(captions),
            "normalization": str(entry.get("normalization", "caption_v1")),
            "generation_config": dict(entry.get("generation_config", {})),
        }
