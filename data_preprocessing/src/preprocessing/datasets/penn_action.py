from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from PIL import Image
from scipy.io import loadmat


PENN_ACTION_CLASSES = (
    "baseball_pitch",
    "baseball_swing",
    "bench_press",
    "bowling",
    "clean_and_jerk",
    "golf_swing",
    "jump_rope",
    "jumping_jacks",
    "pull_ups",
    "push_ups",
    "sit_ups",
    "squats",
    "strumming_guitar",
    "tennis_forehand",
    "tennis_serve",
)

PENN_ACTION_LABEL_ALIASES = {
    "bowl": "bowling",
    "pullup": "pull_ups",
    "pushup": "push_ups",
    "situp": "sit_ups",
    "squat": "squats",
    "strum_guitar": "strumming_guitar",
}


@dataclass(frozen=True, slots=True)
class PennActionSequence:
    sequence_id: str
    action: str
    split: str
    viewpoint: str
    frames_dir: Path
    label_path: Path
    frame_paths: tuple[Path, ...]
    bbox_xyxy: np.ndarray
    visibility: np.ndarray
    image_size: tuple[int, int]
    annotation_image_size: tuple[int, int]
    source_num_frames: int
    dropped_tail_frames: int

    @property
    def num_frames(self) -> int:
        return len(self.frame_paths)

    @property
    def mean_visible_joint_fraction(self) -> float:
        if self.visibility.size == 0:
            return 0.0
        return float(np.asarray(self.visibility, dtype=np.float32).mean())

    @property
    def mean_bbox_area_fraction(self) -> float:
        width, height = self.image_size
        boxes = np.asarray(self.bbox_xyxy, dtype=np.float32)
        box_width = np.clip(boxes[:, 2] - boxes[:, 0], a_min=0.0, a_max=None)
        box_height = np.clip(boxes[:, 3] - boxes[:, 1], a_min=0.0, a_max=None)
        return float(np.mean(box_width * box_height) / float(width * height))

    @property
    def quality_score(self) -> float:
        return self.mean_visible_joint_fraction * np.sqrt(max(self.mean_bbox_area_fraction, 0.0))

    def sample_frame_indices(self, count: int) -> tuple[int, ...]:
        if count < 1:
            raise ValueError(f"count must be positive, got {count}")
        sample_count = min(count, self.num_frames)
        return tuple(int(index) for index in np.linspace(0, self.num_frames - 1, sample_count).round())


class PennActionDataset:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.frames_root = self.root / "frames"
        self.labels_root = self.root / "labels"
        if not self.frames_root.is_dir():
            raise FileNotFoundError(f"Penn Action frames directory not found: {self.frames_root}")
        if not self.labels_root.is_dir():
            raise FileNotFoundError(f"Penn Action labels directory not found: {self.labels_root}")

    def iter_sequences(
        self,
        *,
        actions: Iterable[str] | None = None,
        split: str | None = None,
    ) -> Iterator[PennActionSequence]:
        action_filter = None if actions is None else {_normalize_action(action) for action in actions}
        if action_filter is not None:
            unknown = sorted(action_filter.difference(PENN_ACTION_CLASSES))
            if unknown:
                raise ValueError(f"Unknown Penn Action classes: {unknown}")
        if split not in {None, "train", "test"}:
            raise ValueError(f"split must be train, test, or None, got {split!r}")

        for label_path in sorted(self.labels_root.glob("*.mat")):
            sequence = self._load_sequence(label_path)
            if action_filter is not None and sequence.action not in action_filter:
                continue
            if split is not None and sequence.split != split:
                continue
            yield sequence

    def select_sequences(
        self,
        *,
        actions: Iterable[str],
        split: str,
        samples_per_class: int,
    ) -> list[PennActionSequence]:
        if samples_per_class < 1:
            raise ValueError(f"samples_per_class must be positive, got {samples_per_class}")
        normalized_actions = tuple(_normalize_action(action) for action in actions)
        sequences_by_action = {action: [] for action in normalized_actions}
        for sequence in self.iter_sequences(actions=normalized_actions, split=split):
            sequences_by_action[sequence.action].append(sequence)

        selected: list[PennActionSequence] = []
        missing: list[str] = []
        for action in normalized_actions:
            ranked = sorted(
                sequences_by_action[action],
                key=lambda item: (-item.quality_score, item.sequence_id),
            )
            if not ranked:
                missing.append(action)
                continue
            selected.extend(ranked[:samples_per_class])
        if missing:
            raise ValueError(f"No Penn Action {split} sequences found for classes: {missing}")
        return selected

    def _load_sequence(self, label_path: Path) -> PennActionSequence:
        payload = loadmat(label_path, squeeze_me=True, struct_as_record=False)
        sequence_id = label_path.stem
        frames_dir = self.frames_root / sequence_id
        if not frames_dir.is_dir():
            raise FileNotFoundError(f"Penn Action frame directory missing for {sequence_id}: {frames_dir}")
        frame_paths = tuple(sorted(frames_dir.glob("*.jpg")))
        if not frame_paths:
            raise FileNotFoundError(f"Penn Action sequence contains no JPG frames: {frames_dir}")

        raw_action = _normalize_action(_as_text(payload.get("action"), field="action", path=label_path))
        action = PENN_ACTION_LABEL_ALIASES.get(raw_action, raw_action)
        if action not in PENN_ACTION_CLASSES:
            raise ValueError(f"Unsupported Penn Action label {action!r} in {label_path}")
        viewpoint = _as_text(payload.get("pose", "unknown"), field="pose", path=label_path)
        split_value = int(np.asarray(payload.get("train", 0)).item())
        if split_value not in {-1, 1}:
            raise ValueError(f"Penn Action train field must be -1 or 1 in {label_path}, got {split_value}")
        split = "train" if split_value == 1 else "test"

        bbox = _normalize_time_major(payload.get("bbox"), columns=4, field="bbox", path=label_path)
        visibility = _normalize_time_major(
            payload.get("visibility"), columns=13, field="visibility", path=label_path
        ).astype(bool, copy=False)
        source_num_frames = len(frame_paths)
        dropped_tail_frames = 0
        if bbox.shape[0] != source_num_frames or visibility.shape[0] != source_num_frames:
            if bbox.shape[0] == source_num_frames - 1 and visibility.shape[0] == source_num_frames:
                frame_paths = frame_paths[:-1]
                visibility = visibility[:-1]
                dropped_tail_frames = 1
            else:
                raise ValueError(
                    f"Penn Action annotation length mismatch for {sequence_id}: "
                    f"frames={source_num_frames}, bbox={bbox.shape[0]}, visibility={visibility.shape[0]}"
                )

        dimensions = np.asarray(payload.get("dimensions"), dtype=np.int64).reshape(-1)
        if dimensions.size < 2:
            raise ValueError(f"dimensions must provide height and width in {label_path}")
        height, width = int(dimensions[0]), int(dimensions[1])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid Penn Action image dimensions {(height, width)} in {label_path}")
        annotation_image_size = (width, height)
        with Image.open(frame_paths[0]) as first_frame:
            image_size = first_frame.size
        if any(abs(actual - annotated) > 2 for actual, annotated in zip(image_size, annotation_image_size)):
            raise ValueError(
                f"Penn Action image size mismatch for {sequence_id}: "
                f"annotation={annotation_image_size}, image={image_size}"
            )

        return PennActionSequence(
            sequence_id=sequence_id,
            action=action,
            split=split,
            viewpoint=viewpoint,
            frames_dir=frames_dir,
            label_path=label_path,
            frame_paths=frame_paths,
            bbox_xyxy=bbox.astype(np.float32, copy=False),
            visibility=visibility,
            image_size=image_size,
            annotation_image_size=annotation_image_size,
            source_num_frames=source_num_frames,
            dropped_tail_frames=dropped_tail_frames,
        )


def _normalize_action(value: str) -> str:
    return value.strip().lower().replace(" ", "_")


def _as_text(value: object, *, field: str, path: Path) -> str:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"Penn Action field {field!r} must be scalar in {path}, got {array.shape}")
    text = str(array.item()).strip()
    if not text:
        raise ValueError(f"Penn Action field {field!r} is empty in {path}")
    return text


def _normalize_time_major(value: object, *, columns: int, field: str, path: Path) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim == 1 and array.size == columns:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError(f"Penn Action field {field!r} must be rank 2 in {path}, got {array.shape}")
    if array.shape[1] == columns:
        return array
    if array.shape[0] == columns:
        return array.T
    raise ValueError(
        f"Penn Action field {field!r} must have {columns} columns in {path}, got {array.shape}"
    )
