from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .frame_record import (
    DEPTH_ARRAY_KEY,
    DEPTH_MASK_KEY,
    EXPECTED_FRAME_FILES,
    EXPECTED_FRAME_FILES_WITH_DEPTH,
    FrameArtifacts,
    FrameRecord,
    build_camera_block,
    build_detection_record,
    validate_depth_arrays,
    validate_pose_arrays,
)


@dataclass(frozen=True, slots=True)
class WriterConfig:
    jpeg_quality: int = 95
    overwrite: bool = False
    render_depth: bool = False
    background_scope: str = "video"

    def __post_init__(self) -> None:
        if self.background_scope not in {"video", "frame"}:
            raise ValueError(
                f"background_scope must be 'video' or 'frame', got {self.background_scope!r}"
            )


@dataclass(frozen=True, slots=True)
class WriteResult:
    frame_dir: Path
    written: bool
    artifacts: FrameArtifacts


class PoseImageFrameWriter:
    """Writes one frame directory with resumability checks."""

    def __init__(self, output_root: str | Path, config: WriterConfig | None = None) -> None:
        self.output_root = Path(output_root).expanduser().resolve()
        self.config = config or WriterConfig()

    @staticmethod
    def frame_dir(video_dir: str | Path, frame_index: int) -> Path:
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        return Path(video_dir) / "frames" / f"{frame_index:06d}"

    @staticmethod
    def background_path(video_dir: str | Path) -> Path:
        return Path(video_dir) / "background.jpg"

    @staticmethod
    def expected_frame_filenames(*, require_depth: bool = False) -> tuple[str, ...]:
        return EXPECTED_FRAME_FILES_WITH_DEPTH if require_depth else EXPECTED_FRAME_FILES

    def is_frame_complete(
        self,
        video_dir: str | Path,
        frame_index: int,
        *,
        require_depth: bool | None = None,
    ) -> bool:
        frame_dir = self.frame_dir(video_dir, frame_index)
        artifacts = FrameArtifacts.from_frame_dir(frame_dir)
        depth_required = self.config.render_depth if require_depth is None else require_depth
        if not artifacts.is_complete(require_depth=depth_required):
            return False
        if self.config.background_scope == "video":
            if not artifacts.background_link_path.is_symlink():
                return False
            target = artifacts.background_link_path.resolve(strict=False)
            if not target.exists():
                return False
        elif artifacts.background_link_path.is_symlink() or not artifacts.background_link_path.is_file():
            return False
        return True

    def write_background(self, video_dir: str | Path, frame_rgb: np.ndarray) -> Path:
        video_dir = Path(video_dir)
        video_dir.mkdir(parents=True, exist_ok=True)
        background_path = self.background_path(video_dir)
        if background_path.exists() and not self.config.overwrite:
            return background_path
        self._save_rgb_jpeg(background_path, frame_rgb)
        return background_path

    def write_frame(
        self,
        video_dir: str | Path,
        frame_index: int,
        frame_rgb: np.ndarray,
        pose_arrays: Mapping[str, Any],
        detections: Mapping[str, Any] | Any,
        camera: Mapping[str, Any] | Any,
        background_rgb: np.ndarray | None = None,
    ) -> WriteResult:
        frame_dir = self.frame_dir(video_dir, frame_index)
        artifacts = FrameArtifacts.from_frame_dir(frame_dir)
        if self.is_frame_complete(video_dir, frame_index, require_depth=False) and not self.config.overwrite:
            return WriteResult(frame_dir=frame_dir, written=False, artifacts=artifacts)

        detection_record = (
            detections if hasattr(detections, "to_dict") else build_detection_record(detections)
        )
        camera_block = camera if hasattr(camera, "to_dict") else build_camera_block(camera)
        normalized_pose = validate_pose_arrays(
            pose_arrays, expected_persons=detection_record.num_persons
        )
        record = FrameRecord(
            frame_index=frame_index,
            frame_rgb=frame_rgb,
            pose_arrays=normalized_pose,
            detections=detection_record,
            camera=camera_block,
        )
        record.validate()

        frame_dir.mkdir(parents=True, exist_ok=True)
        self._save_rgb_jpeg(artifacts.frame_path, frame_rgb)
        if self.config.background_scope == "video":
            background_path = self.background_path(video_dir)
            if not background_path.exists():
                raise FileNotFoundError(
                    f"Background image must exist before writing frames: {background_path}"
                )
            self._write_relative_background_symlink(artifacts.background_link_path, background_path)
        else:
            if background_rgb is None:
                raise ValueError("background_rgb is required when background_scope='frame'")
            self._save_rgb_jpeg(artifacts.background_link_path, background_rgb)
        self._write_pose_npz(artifacts.pose_path, normalized_pose)
        self._write_json(artifacts.camera_path, record.camera.to_dict())
        self._write_json(artifacts.detections_path, record.detections.to_dict())
        return WriteResult(frame_dir=frame_dir, written=True, artifacts=artifacts)

    def write_depth(
        self,
        frame_dir: str | Path,
        depth: np.ndarray,
        mask: np.ndarray,
        *,
        expected_resolution: tuple[int, int],
    ) -> Path:
        frame_path = Path(frame_dir)
        artifacts = FrameArtifacts.from_frame_dir(frame_path)
        depth_array, mask_array = validate_depth_arrays(depth, mask, expected_resolution)
        self._write_depth_npz(
            artifacts.depth_path,
            depth_array.astype(np.float16, copy=False),
            mask_array.astype(np.uint8, copy=False),
        )
        return artifacts.depth_path

    def write_segmentation_masks(
        self,
        frame_dir: str | Path,
        *,
        masks: np.ndarray,
        boxes_xyxy: np.ndarray,
        scores: np.ndarray,
        source: str,
    ) -> Path:
        frame_path = Path(frame_dir)
        output_path = frame_path / "segmentation_masks.npz"

        mask_array = np.asarray(masks)
        if mask_array.ndim != 3:
            raise ValueError(f"masks must have shape (P, H, W), got {mask_array.shape}")
        if mask_array.dtype == np.bool_:
            mask_array = mask_array.astype(np.uint8)
        elif mask_array.dtype != np.uint8:
            mask_array = mask_array.astype(np.uint8, copy=False)
        unique_mask_values = np.unique(mask_array)
        if np.setdiff1d(unique_mask_values, np.array([0, 1], dtype=np.uint8)).size > 0:
            raise ValueError(
                f"segmentation masks must be binary uint8/bool, got values {unique_mask_values.tolist()}"
            )

        boxes_array = np.asarray(boxes_xyxy, dtype=np.float32)
        if boxes_array.shape != (mask_array.shape[0], 4):
            raise ValueError(
                f"boxes_xyxy must have shape ({mask_array.shape[0]}, 4), got {boxes_array.shape}"
            )
        scores_array = np.asarray(scores, dtype=np.float32).reshape(-1)
        if scores_array.shape != (mask_array.shape[0],):
            raise ValueError(
                f"scores must have shape ({mask_array.shape[0]},), got {scores_array.shape}"
            )

        self._write_npz(
            output_path,
            {
                "masks": mask_array,
                "boxes_xyxy": boxes_array,
                "scores": scores_array,
                "source": np.asarray(source),
                "schema_version": np.asarray("segmentation_masks_v1"),
            },
        )
        return output_path

    def write_raw_person_masks(
        self,
        frame_dir: str | Path,
        *,
        masks: np.ndarray,
        union_mask: np.ndarray,
        boxes_xyxy: np.ndarray,
        scores: np.ndarray,
        prompt: str = "person",
        score_threshold: float = 0.5,
    ) -> Path:
        frame_path = Path(frame_dir)
        output_path = frame_path / "raw_sam3_masks.npz"
        mask_array = np.asarray(masks, dtype=np.uint8)
        union_array = np.asarray(union_mask, dtype=np.uint8)
        if mask_array.ndim != 3:
            raise ValueError(f"masks must have shape (P, H, W), got {mask_array.shape}")
        if union_array.shape != mask_array.shape[1:]:
            raise ValueError(
                f"union_mask must have shape {mask_array.shape[1:]}, got {union_array.shape}"
            )
        expected_union = np.any(mask_array > 0, axis=0).astype(np.uint8)
        if not np.array_equal(union_array, expected_union):
            raise ValueError("union_mask must equal the union of masks")
        boxes_array = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        scores_array = np.asarray(scores, dtype=np.float32).reshape(-1)
        if boxes_array.shape[0] != mask_array.shape[0] or scores_array.shape[0] != mask_array.shape[0]:
            raise ValueError("Raw SAM3 mask, box, and score counts must match")
        self._write_npz(
            output_path,
            {
                "masks": mask_array,
                "union_mask": union_array,
                "boxes_xyxy": boxes_array,
                "scores": scores_array,
                "prompt": np.asarray(prompt),
                "score_threshold": np.asarray(float(score_threshold), dtype=np.float32),
                "source": np.asarray("sam3_text_person_raw"),
                "schema_version": np.asarray("raw_sam3_masks_v1"),
            },
        )
        return output_path

    def _save_rgb_jpeg(self, output_path: Path, frame_rgb: np.ndarray) -> None:
        image = Image.fromarray(frame_rgb, mode="RGB")
        with NamedTemporaryFile(dir=output_path.parent, suffix=".jpg", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            image.save(temp_path, format="JPEG", quality=self.config.jpeg_quality)
            os.replace(temp_path, output_path)
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    def _write_relative_background_symlink(self, link_path: Path, background_path: Path) -> None:
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        relative_target = os.path.relpath(background_path, start=link_path.parent)
        link_path.symlink_to(relative_target)

    def _write_pose_npz(self, output_path: Path, pose_arrays: Mapping[str, np.ndarray]) -> None:
        self._write_npz(output_path, pose_arrays)

    def _write_json(self, output_path: Path, payload: Mapping[str, Any]) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output_path.parent, suffix=".json", mode="w", encoding="utf-8", delete=False) as tmp:
            json.dump(payload, tmp, indent=2, sort_keys=False)
            tmp.write("\n")
            temp_path = Path(tmp.name)
        try:
            os.replace(temp_path, output_path)
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    def _write_depth_npz(self, output_path: Path, depth: np.ndarray, mask: np.ndarray) -> None:
        self._write_npz(output_path, {DEPTH_ARRAY_KEY: depth, DEPTH_MASK_KEY: mask})

    def _write_npz(self, output_path: Path, arrays: Mapping[str, Any]) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output_path.parent, suffix=".npz", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            np.savez_compressed(temp_path, **arrays)
            os.replace(temp_path, output_path)
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
