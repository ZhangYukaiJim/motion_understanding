from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from preprocessing.io.video import VideoFrameReader, VideoMetadata


DEFAULT_SEQUENCE_ID = "170915_office1"
DEFAULT_VIDEOS_DIR = Path("/data/shared/panoptic-toolbox/170915_office1/kinectVideos")
DEFAULT_CALIBRATION_PATH = Path(
    "/data/shared/panoptic-toolbox/170915_office1/kcalibration_170915_office1.json"
)
VIDEO_GLOB = "kinect_50_*.mp4"


@dataclass(frozen=True, slots=True)
class PanopticKinectCalibration:
    sequence_id: str
    calibration_path: Path
    sensors: list[dict[str, Any]]

    @classmethod
    def load(
        cls,
        calibration_path: str | Path = DEFAULT_CALIBRATION_PATH,
        *,
        sequence_id: str = DEFAULT_SEQUENCE_ID,
    ) -> "PanopticKinectCalibration":
        path = Path(calibration_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Calibration file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        sensors = payload.get("sensors")
        if not isinstance(sensors, list) or len(sensors) < 10:
            raise ValueError(
                f"Expected at least 10 sensors in calibration file {path}, got {len(sensors) if isinstance(sensors, list) else 'invalid'}"
            )
        return cls(sequence_id=sequence_id, calibration_path=path, sensors=sensors)

    @staticmethod
    def _sensor_index_for_video_id(video_id: str) -> int:
        prefix = "kinect_50_"
        if not video_id.startswith(prefix):
            raise ValueError(f"Unexpected Panoptic video id: {video_id}")
        stream_idx = int(video_id[len(prefix) :])
        sensor_idx = stream_idx - 1
        if sensor_idx < 0:
            raise ValueError(f"Invalid Panoptic stream index for {video_id}")
        return sensor_idx

    def sensor_for_video(self, video_id: str) -> dict[str, Any]:
        sensor_idx = self._sensor_index_for_video_id(video_id)
        if sensor_idx >= len(self.sensors):
            raise IndexError(
                f"Video {video_id} maps to sensor {sensor_idx}, but calibration only has {len(self.sensors)} sensors"
            )
        return self.sensors[sensor_idx]

    def camera_intrinsic(self, video_id: str) -> np.ndarray:
        sensor = self.sensor_for_video(video_id)
        intrinsic = np.asarray(sensor["K_color"], dtype=np.float32)
        if intrinsic.shape != (3, 3):
            raise ValueError(
                f"K_color for {video_id} must have shape (3, 3), got {intrinsic.shape}"
            )
        return intrinsic

    def panoptic_calibration_block(self, video_id: str) -> dict[str, Any]:
        sensor = self.sensor_for_video(video_id)
        dist = np.asarray(sensor["distCoeffs_color"], dtype=np.float32).reshape(-1)
        return {
            "K_color": np.asarray(sensor["K_color"], dtype=np.float32).astype(float).tolist(),
            "M_color": np.asarray(sensor["M_color"], dtype=np.float32).astype(float).tolist(),
            "distCoeffs_color": dist.astype(float).tolist(),
            "color_width": int(sensor["color_width"]),
            "color_height": int(sensor["color_height"]),
        }


@dataclass(frozen=True, slots=True)
class PanopticVideoSource:
    sequence_id: str
    video_id: str
    video_path: Path
    metadata: VideoMetadata
    intrinsic: np.ndarray
    panoptic_calibration: dict[str, Any]

    def frame_reader(self) -> VideoFrameReader:
        return VideoFrameReader(self.video_path)

    def iter_frames(self, *, skip_inference_frame_zero: bool = True):
        start_index = 1 if skip_inference_frame_zero else 0
        return self.frame_reader().iter_frames(start_index=start_index)


class PanopticKinectDataset:
    """Panoptic Kinect source adapter for reusable preprocessing pipelines."""

    def __init__(
        self,
        videos_dir: str | Path = DEFAULT_VIDEOS_DIR,
        calibration_path: str | Path = DEFAULT_CALIBRATION_PATH,
        *,
        sequence_id: str = DEFAULT_SEQUENCE_ID,
        video_glob: str = VIDEO_GLOB,
    ) -> None:
        self.videos_dir = Path(videos_dir).expanduser().resolve()
        if not self.videos_dir.exists():
            raise FileNotFoundError(f"Videos directory not found: {self.videos_dir}")
        self.sequence_id = sequence_id
        self.video_glob = video_glob
        self.calibration = PanopticKinectCalibration.load(
            calibration_path, sequence_id=sequence_id
        )

    def iter_video_paths(self) -> Iterator[Path]:
        yield from sorted(self.videos_dir.glob(self.video_glob))

    def iter_sources(self) -> Iterator[PanopticVideoSource]:
        for video_path in self.iter_video_paths():
            if not video_path.is_file():
                continue
            video_id = video_path.stem
            reader = VideoFrameReader(video_path)
            yield PanopticVideoSource(
                sequence_id=self.sequence_id,
                video_id=video_id,
                video_path=video_path,
                metadata=reader.metadata,
                intrinsic=self.calibration.camera_intrinsic(video_id),
                panoptic_calibration=self.calibration.panoptic_calibration_block(video_id),
            )

    def get_source(self, video_id: str) -> PanopticVideoSource:
        for source in self.iter_sources():
            if source.video_id == video_id:
                return source
        raise KeyError(f"Panoptic video source not found: {video_id}")
