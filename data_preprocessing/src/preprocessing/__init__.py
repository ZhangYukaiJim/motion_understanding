"""Reusable preprocessing utilities for motion understanding datasets."""

from .datasets.panoptic_kinect import PanopticKinectCalibration, PanopticKinectDataset
from .detectors.sam3d_body import SAM3DBodyWrapper, Sam3DCheckpointPaths, Sam3DDetectionResult
from .io.video import VideoFrame, VideoFrameReader, VideoMetadata
from .pipeline.frame_record import (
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
from .pipeline.pose_image_writer import PoseImageFrameWriter, WriterConfig, WriteResult
from .rendering.mesh_depth_renderer import DepthRenderConfig, MeshDepthRenderer
from .rendering.mesh_rgb_renderer import MeshRgbRenderConfig, MeshRgbRenderer, composite_mesh_rgba
from .rendering.mhr_topology import extract_mhr_faces, load_mhr_model

__all__ = [
    "CameraBlock",
    "DEPTH_ARRAY_KEY",
    "DEPTH_MASK_KEY",
    "DepthRenderConfig",
    "DetectionPerson",
    "DetectionRecord",
    "EXPECTED_FRAME_FILES_WITH_DEPTH",
    "FrameArtifacts",
    "FrameRecord",
    "MeshDepthRenderer",
    "MeshRgbRenderConfig",
    "MeshRgbRenderer",
    "PanopticCalibrationBlock",
    "PanopticKinectCalibration",
    "PanopticKinectDataset",
    "PoseImageFrameWriter",
    "SAM3DBodyWrapper",
    "Sam3DCheckpointPaths",
    "Sam3DDetectionResult",
    "VideoFrame",
    "VideoFrameReader",
    "VideoMetadata",
    "VideoRecord",
    "WriteResult",
    "WriterConfig",
    "extract_mhr_faces",
    "composite_mesh_rgba",
    "load_mhr_model",
    "validate_depth_arrays",
]
