from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    fourcc: str | None = None

    @property
    def image_size(self) -> tuple[int, int]:
        return (self.width, self.height)


@dataclass(frozen=True, slots=True)
class VideoFrame:
    index: int
    rgb: np.ndarray


class VideoFrameReader:
    """Sequential OpenCV video reader yielding RGB uint8 frames."""

    def __init__(self, video_path: str | Path) -> None:
        self.video_path = Path(video_path).expanduser().resolve()
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        if not self.video_path.is_file():
            raise ValueError(f"Video path is not a file: {self.video_path}")
        self._metadata: VideoMetadata | None = None

    @property
    def metadata(self) -> VideoMetadata:
        if self._metadata is None:
            self._metadata = self._read_metadata()
        return self._metadata

    @staticmethod
    def _cv2_module():
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise RuntimeError("opencv-python is required to use VideoFrameReader") from exc
        return cv2

    def _open_capture(self):
        cv2 = self._cv2_module()
        capture = cv2.VideoCapture(str(self.video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Failed to open video: {self.video_path}")
        return capture

    def _read_metadata(self) -> VideoMetadata:
        cv2 = self._cv2_module()
        capture = self._open_capture()
        try:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fourcc_int = int(capture.get(cv2.CAP_PROP_FOURCC) or 0)
            fourcc = None
            if fourcc_int:
                chars = [chr((fourcc_int >> (8 * shift)) & 0xFF) for shift in range(4)]
                fourcc = "".join(ch for ch in chars if ch != "\x00") or None
        finally:
            capture.release()
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid video dimensions for {self.video_path}: {(width, height)}")
        return VideoMetadata(
            path=self.video_path,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            fourcc=fourcc,
        )

    def iter_frames(self, start_index: int = 0, stop_index: int | None = None) -> Iterator[VideoFrame]:
        if start_index < 0:
            raise ValueError("start_index must be non-negative")
        if stop_index is not None and stop_index < start_index:
            raise ValueError("stop_index must be >= start_index")

        cv2 = self._cv2_module()
        capture = self._open_capture()
        try:
            if start_index:
                capture.set(cv2.CAP_PROP_POS_FRAMES, float(start_index))
            frame_index = start_index
            while True:
                if stop_index is not None and frame_index >= stop_index:
                    break
                ok, frame_bgr = capture.read()
                if not ok:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                if frame_rgb.dtype != np.uint8:
                    frame_rgb = frame_rgb.astype(np.uint8, copy=False)
                yield VideoFrame(index=frame_index, rgb=frame_rgb)
                frame_index += 1
        finally:
            capture.release()

    def read_frame(self, frame_index: int) -> np.ndarray:
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        cv2 = self._cv2_module()
        capture = self._open_capture()
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, float(frame_index))
            ok, frame_bgr = capture.read()
            if not ok:
                raise IndexError(f"Frame {frame_index} is not available in {self.video_path}")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            return frame_rgb.astype(np.uint8, copy=False)
        finally:
            capture.release()

    def __iter__(self) -> Iterator[VideoFrame]:
        return self.iter_frames()
