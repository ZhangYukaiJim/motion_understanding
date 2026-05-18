"""Pipeline schema and writing helpers."""

from .frame_record import (
    CameraBlock,
    DetectionPerson,
    DetectionRecord,
    FrameArtifacts,
    FrameRecord,
    PanopticCalibrationBlock,
    VideoRecord,
)
from .pose_image_writer import PoseImageFrameWriter, WriterConfig, WriteResult

__all__ = [
    "CameraBlock",
    "DetectionPerson",
    "DetectionRecord",
    "FrameArtifacts",
    "FrameRecord",
    "PanopticCalibrationBlock",
    "PoseImageFrameWriter",
    "VideoRecord",
    "WriteResult",
    "WriterConfig",
]
