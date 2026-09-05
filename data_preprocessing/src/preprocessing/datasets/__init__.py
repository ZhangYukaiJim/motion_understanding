"""Dataset-specific source adapters."""

from .egoexo4d_local import (
    EgoExo4DCameraSource,
    EgoExo4DLocalDataset,
    evenly_spaced_frame_indices,
    stable_take_split,
    stable_take_shard,
)
from .ntu_rgbd import (
    NTU60_CLASSES,
    NTU60_SPLIT_PRESETS,
    NTURGBDDataset,
    NTUSampleId,
    NTUSequence,
    action_ids_for_split,
    load_ntu_skeleton,
)
from .panoptic_kinect import PanopticKinectCalibration, PanopticKinectDataset
from .penn_action import PENN_ACTION_CLASSES, PennActionDataset, PennActionSequence
from .person_in_context import PersonInContextDataset, PersonInContextImageSource

__all__ = [
    "EgoExo4DCameraSource",
    "EgoExo4DLocalDataset",
    "NTU60_CLASSES",
    "NTU60_SPLIT_PRESETS",
    "NTURGBDDataset",
    "NTUSampleId",
    "NTUSequence",
    "PENN_ACTION_CLASSES",
    "PanopticKinectCalibration",
    "PanopticKinectDataset",
    "PennActionDataset",
    "PennActionSequence",
    "PersonInContextDataset",
    "PersonInContextImageSource",
    "action_ids_for_split",
    "evenly_spaced_frame_indices",
    "load_ntu_skeleton",
    "stable_take_shard",
    "stable_take_split",
]
