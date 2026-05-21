from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


REQUIRED_POSE_KEYS = (
    "pred_pose_raw",
    "body_pose_params",
    "hand_pose_params",
    "shape_params",
    "expr_params",
    "scale_params",
    "global_rot",
    "pred_cam_t",
    "pred_keypoints_3d",
    "pred_keypoints_2d",
    "mhr_model_params",
)

OPTIONAL_POSE_KEYS = (
    "bbox",
    "focal_length",
    "pred_vertices",
    "pred_joint_coords",
    "pred_global_rots",
)

EXPECTED_FRAME_FILES = (
    "frame.jpg",
    "background.jpg",
    "mhr_pose.npz",
    "camera.json",
    "detections.json",
)

EXPECTED_FRAME_FILES_WITH_DEPTH = EXPECTED_FRAME_FILES + ("depth.npz",)
REFERENCE_CAPTIONS_FILE = "reference_captions.json"

DEPTH_ARRAY_KEY = "depth"
DEPTH_MASK_KEY = "mask"


@dataclass(frozen=True, slots=True)
class DetectionPerson:
    person_id: int
    bbox_xyxy: list[float]
    bbox_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "person_id": int(self.person_id),
            "bbox_xyxy": [float(v) for v in self.bbox_xyxy],
        }
        if self.bbox_score is not None:
            data["bbox_score"] = float(self.bbox_score)
        return data


@dataclass(frozen=True, slots=True)
class DetectionRecord:
    frame_index: int
    video_uri: str
    persons: list[DetectionPerson] = field(default_factory=list)

    @property
    def num_persons(self) -> int:
        return len(self.persons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "video_uri": self.video_uri,
            "num_persons": self.num_persons,
            "persons": [person.to_dict() for person in self.persons],
        }


@dataclass(frozen=True, slots=True)
class PanopticCalibrationBlock:
    K_color: list[list[float]]
    M_color: list[list[float]]
    distCoeffs_color: list[float]
    color_width: int
    color_height: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "K_color": self.K_color,
            "M_color": self.M_color,
            "distCoeffs_color": self.distCoeffs_color,
            "color_width": int(self.color_width),
            "color_height": int(self.color_height),
        }


@dataclass(frozen=True, slots=True)
class CameraBlock:
    image_size: tuple[int, int]
    source: str
    intrinsic: list[list[float]] | None = None
    focal_length: list[float] | None = None
    predicted_per_person: list[dict[str, Any]] = field(default_factory=list)
    panoptic_calibration: PanopticCalibrationBlock | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "source": self.source,
            "predicted_per_person": list(self.predicted_per_person),
        }
        if self.intrinsic is not None:
            data["intrinsic"] = self.intrinsic
        if self.focal_length is not None:
            data["focal_length"] = self.focal_length
        if self.panoptic_calibration is not None:
            data["panoptic_calibration"] = self.panoptic_calibration.to_dict()
        return data


@dataclass(frozen=True, slots=True)
class FrameArtifacts:
    frame_path: Path
    background_link_path: Path
    pose_path: Path
    camera_path: Path
    detections_path: Path
    depth_path: Path

    @classmethod
    def from_frame_dir(cls, frame_dir: Path) -> "FrameArtifacts":
        return cls(
            frame_path=frame_dir / "frame.jpg",
            background_link_path=frame_dir / "background.jpg",
            pose_path=frame_dir / "mhr_pose.npz",
            camera_path=frame_dir / "camera.json",
            detections_path=frame_dir / "detections.json",
            depth_path=frame_dir / "depth.npz",
        )

    def paths(self) -> tuple[Path, ...]:
        return (
            self.frame_path,
            self.background_link_path,
            self.pose_path,
            self.camera_path,
            self.detections_path,
            self.depth_path,
        )

    def is_complete(self, *, require_depth: bool = False) -> bool:
        paths = self.paths() if require_depth else self.paths()[:-1]
        return all(path.exists() for path in paths)


@dataclass(frozen=True, slots=True)
class FrameRecord:
    frame_index: int
    frame_rgb: np.ndarray
    pose_arrays: Mapping[str, np.ndarray]
    detections: DetectionRecord
    camera: CameraBlock

    def validate(self) -> None:
        validate_frame_rgb(self.frame_rgb)
        validate_pose_arrays(self.pose_arrays, expected_persons=self.detections.num_persons)
        validate_detection_record(self.detections)
        validate_camera_block(self.camera)


@dataclass(frozen=True, slots=True)
class VideoRecord:
    sequence_id: str
    video_id: str
    video_uri: str
    fps: float
    resolution: tuple[int, int]
    total_frames: int
    kept_frames: int
    skipped_frames: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_id": self.sequence_id,
            "video_id": self.video_id,
            "video_uri": self.video_uri,
            "fps": float(self.fps),
            "resolution": [int(self.resolution[0]), int(self.resolution[1])],
            "total_frames": int(self.total_frames),
            "kept_frames": int(self.kept_frames),
            "skipped_frames": int(self.skipped_frames),
        }


def validate_frame_rgb(frame_rgb: np.ndarray) -> None:
    if not isinstance(frame_rgb, np.ndarray):
        raise TypeError("frame_rgb must be a numpy.ndarray")
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(f"frame_rgb must have shape (H, W, 3), got {frame_rgb.shape}")
    if frame_rgb.dtype != np.uint8:
        raise ValueError(f"frame_rgb must have dtype uint8, got {frame_rgb.dtype}")


def _ensure_dense_array(value: Any, *, key: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype == np.dtype("O"):
        raise ValueError(f"Pose field {key} must be a dense numeric array, got object dtype")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"Pose field {key} must be numeric, got dtype {array.dtype}")
    return array


def validate_pose_arrays(
    pose_arrays: Mapping[str, Any],
    *,
    expected_persons: int | None = None,
    required_keys: Sequence[str] = REQUIRED_POSE_KEYS,
) -> dict[str, np.ndarray]:
    missing = [key for key in required_keys if key not in pose_arrays]
    if missing:
        raise KeyError(f"Missing required pose keys: {missing}")

    validated: dict[str, np.ndarray] = {}
    person_count: int | None = None
    for key, value in pose_arrays.items():
        array = _ensure_dense_array(value, key=key)
        if array.ndim == 0:
            array = array.reshape(1)
        if person_count is None:
            person_count = int(array.shape[0])
        elif int(array.shape[0]) != person_count:
            raise ValueError(
                f"Pose field {key} has inconsistent leading axis {array.shape[0]} != {person_count}"
            )
        validated[key] = array

    if person_count is None:
        raise ValueError("pose_arrays must not be empty")
    if expected_persons is not None and person_count != expected_persons:
        raise ValueError(
            f"pose_arrays person count {person_count} != detection count {expected_persons}"
        )
    return validated


def validate_detection_record(record: DetectionRecord) -> None:
    if record.frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    if not record.video_uri:
        raise ValueError("video_uri must be non-empty")
    for person in record.persons:
        if len(person.bbox_xyxy) != 4:
            raise ValueError(
                f"Detection bbox for person {person.person_id} must have 4 values"
            )


def validate_camera_block(camera: CameraBlock) -> None:
    if len(camera.image_size) != 2:
        raise ValueError("camera.image_size must be length 2")
    if camera.intrinsic is not None:
        intrinsic = np.asarray(camera.intrinsic, dtype=np.float32)
        if intrinsic.shape != (3, 3):
            raise ValueError(f"camera.intrinsic must have shape (3, 3), got {intrinsic.shape}")
    if camera.focal_length is not None and len(camera.focal_length) not in (1, 2):
        raise ValueError("camera.focal_length must have length 1 or 2")


def validate_depth_arrays(
    depth: Any,
    mask: Any,
    expected_resolution: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    depth_array = np.asarray(depth)
    mask_array = np.asarray(mask)
    expected_shape = (int(expected_resolution[1]), int(expected_resolution[0]))
    if depth_array.shape != expected_shape:
        raise ValueError(
            f"depth must have shape {expected_shape}, got {depth_array.shape}"
        )
    if mask_array.shape != expected_shape:
        raise ValueError(
            f"mask must have shape {expected_shape}, got {mask_array.shape}"
        )
    if depth_array.dtype not in (np.float16, np.float32):
        raise ValueError(f"depth must be float16 or float32, got {depth_array.dtype}")
    if mask_array.dtype != np.uint8:
        raise ValueError(f"mask must be uint8, got {mask_array.dtype}")
    if np.any(depth_array < 0):
        raise ValueError("depth must be non-negative")
    unique_mask_values = np.unique(mask_array)
    if np.setdiff1d(unique_mask_values, np.array([0, 1], dtype=np.uint8)).size > 0:
        raise ValueError(f"mask must be binary uint8, got values {unique_mask_values.tolist()}")
    return depth_array, mask_array


def build_detection_record(data: Mapping[str, Any]) -> DetectionRecord:
    persons = [
        DetectionPerson(
            person_id=int(person["person_id"]),
            bbox_xyxy=[float(v) for v in person["bbox_xyxy"]],
            bbox_score=(None if person.get("bbox_score") is None else float(person["bbox_score"])),
        )
        for person in data.get("persons", [])
    ]
    return DetectionRecord(
        frame_index=int(data["frame_index"]),
        video_uri=str(data["video_uri"]),
        persons=persons,
    )


def _normalize_dist_coeffs(raw_value: Any) -> list[float]:
    array = np.asarray(raw_value, dtype=np.float32).reshape(-1)
    return [float(v) for v in array]


def build_camera_block(data: Mapping[str, Any]) -> CameraBlock:
    panoptic_block = None
    if data.get("panoptic_calibration") is not None:
        panoptic_data = data["panoptic_calibration"]
        panoptic_block = PanopticCalibrationBlock(
            K_color=[[float(v) for v in row] for row in panoptic_data["K_color"]],
            M_color=[[float(v) for v in row] for row in panoptic_data["M_color"]],
            distCoeffs_color=_normalize_dist_coeffs(panoptic_data["distCoeffs_color"]),
            color_width=int(panoptic_data["color_width"]),
            color_height=int(panoptic_data["color_height"]),
        )
    return CameraBlock(
        image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
        source=str(data["source"]),
        intrinsic=(
            None
            if data.get("intrinsic") is None
            else [[float(v) for v in row] for row in data["intrinsic"]]
        ),
        focal_length=(
            None
            if data.get("focal_length") is None
            else [float(v) for v in data["focal_length"]]
        ),
        predicted_per_person=list(data.get("predicted_per_person", [])),
        panoptic_calibration=panoptic_block,
    )
