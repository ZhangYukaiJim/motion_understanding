"""Pipeline schema and writing helpers."""

from .background import build_mask_fill_background
from .frame_record import (
    CameraBlock,
    DEPTH_ARRAY_KEY,
    DEPTH_MASK_KEY,
    DetectionPerson,
    DetectionRecord,
    EXPECTED_FRAME_FILES_WITH_DEPTH,
    FrameArtifacts,
    FrameRecord,
    PanopticCalibrationBlock,
    VideoRecord,
    validate_depth_arrays,
)
from .pose_image_writer import PoseImageFrameWriter, WriterConfig, WriteResult

__all__ = [
    "build_mask_fill_background",
    "CameraBlock",
    "DEPTH_ARRAY_KEY",
    "DEPTH_MASK_KEY",
    "DetectionPerson",
    "DetectionRecord",
    "EXPECTED_FRAME_FILES_WITH_DEPTH",
    "FrameArtifacts",
    "FrameRecord",
    "PanopticCalibrationBlock",
    "PoseImageFrameWriter",
    "VideoRecord",
    "WriteResult",
    "WriterConfig",
    "validate_depth_arrays",
]
