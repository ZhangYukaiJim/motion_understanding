from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np


NTU60_CLASSES = (
    "drink water",
    "eat food",
    "brush teeth",
    "brush hair",
    "drop something",
    "pick up",
    "throw",
    "sit down",
    "stand up",
    "clapping",
    "reading",
    "writing",
    "tear up paper",
    "put on jacket",
    "take off jacket",
    "put on shoe",
    "take off shoe",
    "put on glasses",
    "take off glasses",
    "put on hat/cap",
    "take off hat/cap",
    "cheer (raise arms)",
    "hand waving",
    "kicking the air/something",
    "reach into pocket",
    "hopping",
    "jump up",
    "phone call",
    "play with phone/tablet",
    "type on keyboard",
    "point at something/directions",
    "take a selfie",
    "check time (from watch)",
    "rub two hands",
    "bow (bend forward)",
    "shake head",
    "wipe face",
    "salute",
    "pray with hands together",
    "cross hands in front",
    "sneezing/cough",
    "staggering",
    "falling down",
    "headache",
    "chest pain",
    "back pain",
    "neck pain",
    "nausea/vomiting",
    "fan self",
    "punch/slap someone",
    "kicking someone",
    "pushing someone",
    "pat someone on the back",
    "point at someone",
    "hug each other",
    "giving object",
    "touch someone's pocket",
    "shaking hands",
    "walking towards each other",
    "walking apart from each other",
)

NTU60_SPLIT_PRESETS = {
    "ntu60_55_cs": (11, 12, 20, 27, 57),
    "ntu60_48_cs": (4, 6, 10, 13, 16, 41, 43, 48, 52, 57, 59, 60),
    "ntu60_40_cs": (1, 13, 14, 15, 16, 17, 18, 23, 24, 27, 30, 31, 32, 36, 37, 43, 44, 49, 57, 58),
    "ntu60_30_cs": (
        1, 2, 3, 7, 8, 9, 11, 13, 14, 16, 17, 19, 21, 22, 26,
        27, 28, 32, 33, 34, 40, 43, 46, 48, 49, 52, 53, 56, 59, 60,
    ),
    "ntu60_all_cs": tuple(range(1, 61)),
}

NTU60_CS_TRAIN_SUBJECTS = frozenset(
    {1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38}
)

SAMPLE_RE = re.compile(
    r"^S(?P<setup>\d{3})C(?P<camera>\d{3})P(?P<subject>\d{3})R(?P<repeat>\d{3})A(?P<action>\d{3})$"
)
OFFICIAL_MISSING_SKELETONS_PATH = Path(__file__).with_name(
    "ntu_rgbd_60_missing_skeletons.txt"
)


@dataclass(frozen=True, slots=True)
class NTUSampleId:
    setup: int
    camera: int
    subject: int
    repeat: int
    action: int

    @classmethod
    def parse(cls, value: str) -> "NTUSampleId":
        match = SAMPLE_RE.fullmatch(value)
        if match is None:
            raise ValueError(f"Invalid NTU sample id: {value!r}")
        return cls(**{name: int(raw) for name, raw in match.groupdict().items()})


@dataclass(frozen=True, slots=True)
class NTUSkeletonData:
    positions_3d: np.ndarray
    color_xy: np.ndarray
    tracking_state: np.ndarray
    body_ids: np.ndarray
    valid_bodies: np.ndarray

    @property
    def num_frames(self) -> int:
        return int(self.positions_3d.shape[0])

    def bboxes_xyxy(
        self,
        frame_index: int,
        *,
        image_size: tuple[int, int],
        padding_fraction: float = 0.08,
        min_tracked_joints: int = 4,
    ) -> np.ndarray:
        width, height = image_size
        boxes = []
        for body_index in range(self.color_xy.shape[1]):
            if not self.valid_bodies[frame_index, body_index]:
                continue
            points = self.color_xy[frame_index, body_index]
            tracked = self.tracking_state[frame_index, body_index] > 0
            finite = np.isfinite(points).all(axis=1)
            in_front = (points[:, 0] > 0) & (points[:, 1] > 0)
            valid = tracked & finite & in_front
            if int(valid.sum()) < min_tracked_joints:
                continue
            selected = points[valid]
            x1, y1 = selected.min(axis=0)
            x2, y2 = selected.max(axis=0)
            if x2 <= x1 or y2 <= y1:
                continue
            pad_x = (x2 - x1) * padding_fraction
            pad_y = (y2 - y1) * padding_fraction
            boxes.append(
                [
                    max(0.0, float(x1 - pad_x)),
                    max(0.0, float(y1 - pad_y)),
                    min(float(width), float(x2 + pad_x)),
                    min(float(height), float(y2 + pad_y)),
                ]
            )
        return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


@dataclass(frozen=True, slots=True)
class NTUSequence:
    sequence_id: str
    ids: NTUSampleId
    action: str
    rgb_path: Path
    skeleton_path: Path

    @property
    def split(self) -> str:
        return "train" if self.ids.subject in NTU60_CS_TRAIN_SUBJECTS else "test"

    @property
    def viewpoint(self) -> str:
        return f"camera {self.ids.camera}"

    def load_skeleton(self) -> NTUSkeletonData:
        return load_ntu_skeleton(self.skeleton_path)


class NTURGBDDataset:
    def __init__(self, *, rgb_root: str | Path, skeleton_root: str | Path) -> None:
        self.rgb_root = Path(rgb_root).expanduser().resolve()
        self.skeleton_root = Path(skeleton_root).expanduser().resolve()
        if not self.rgb_root.is_dir():
            raise FileNotFoundError(f"NTU RGB directory not found: {self.rgb_root}")
        if not self.skeleton_root.is_dir():
            raise FileNotFoundError(f"NTU skeleton directory not found: {self.skeleton_root}")

    def iter_sequences(
        self,
        *,
        action_ids: Iterable[int] | None = None,
        split: str | None = None,
    ) -> Iterator[NTUSequence]:
        if split not in {None, "train", "test"}:
            raise ValueError(f"split must be train, test, or None, got {split!r}")
        action_filter = None if action_ids is None else {int(value) for value in action_ids}
        if action_filter is not None:
            unknown = sorted(value for value in action_filter if not 1 <= value <= 60)
            if unknown:
                raise ValueError(f"NTU60 action ids must be in [1, 60], got {unknown}")

        rgb_by_id = {}
        for path in self.rgb_root.rglob("*.avi"):
            stem = path.stem.removesuffix("_rgb")
            if SAMPLE_RE.fullmatch(stem):
                rgb_by_id[stem] = path
        if not rgb_by_id:
            raise FileNotFoundError(f"No NTU RGB AVI files found under {self.rgb_root}")
        for skeleton_path in sorted(self.skeleton_root.rglob("*.skeleton")):
            sequence_id = skeleton_path.stem
            rgb_path = rgb_by_id.get(sequence_id)
            if rgb_path is None:
                continue
            ids = NTUSampleId.parse(sequence_id)
            if ids.setup > 17:
                continue
            if action_filter is not None and ids.action not in action_filter:
                continue
            sequence = NTUSequence(
                sequence_id=sequence_id,
                ids=ids,
                action=NTU60_CLASSES[ids.action - 1],
                rgb_path=rgb_path,
                skeleton_path=skeleton_path,
            )
            if split is not None and sequence.split != split:
                continue
            yield sequence

    def select_sequences(
        self,
        *,
        action_ids: Iterable[int],
        split: str,
        samples_per_class: int,
    ) -> list[NTUSequence]:
        if samples_per_class < 0:
            raise ValueError("samples_per_class must be non-negative; 0 means all")
        normalized_ids = tuple(int(value) for value in action_ids)
        by_action = {action_id: [] for action_id in normalized_ids}
        for sequence in self.iter_sequences(action_ids=normalized_ids, split=split):
            by_action[sequence.ids.action].append(sequence)

        selected = []
        missing = []
        for action_id in normalized_ids:
            candidates = sorted(
                by_action[action_id],
                key=lambda item: (
                    item.ids.setup,
                    item.ids.camera,
                    item.ids.subject,
                    item.ids.repeat,
                ),
            )
            if not candidates:
                missing.append(action_id)
                continue
            selected.extend(candidates if samples_per_class == 0 else candidates[:samples_per_class])
        if missing:
            raise ValueError(f"No paired NTU {split} RGB/skeleton clips found for action ids: {missing}")
        return selected


def action_ids_for_split(split: str) -> tuple[int, ...]:
    try:
        return tuple(NTU60_SPLIT_PRESETS[split])
    except KeyError as exc:
        raise ValueError(f"Unknown NTU60 split {split!r}: {sorted(NTU60_SPLIT_PRESETS)}") from exc


def load_official_missing_skeleton_ids(
    path: str | Path = OFFICIAL_MISSING_SKELETONS_PATH,
) -> frozenset[str]:
    missing_path = Path(path).expanduser().resolve()
    if not missing_path.is_file():
        raise FileNotFoundError(f"NTU missing-skeleton list not found: {missing_path}")
    sequence_ids = {
        line.strip()
        for line in missing_path.read_text(encoding="utf-8").splitlines()
        if SAMPLE_RE.fullmatch(line.strip())
    }
    if not sequence_ids:
        raise ValueError(f"No NTU sequence ids found in missing-skeleton list: {missing_path}")
    return frozenset(sequence_ids)


def load_ntu_skeleton(path: str | Path, *, max_bodies: int = 2) -> NTUSkeletonData:
    if max_bodies < 1:
        raise ValueError("max_bodies must be positive")
    skeleton_path = Path(path)
    lines = skeleton_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Empty NTU skeleton file: {skeleton_path}")
    cursor = 0

    def next_line() -> str:
        nonlocal cursor
        if cursor >= len(lines):
            raise ValueError(f"Unexpected end of NTU skeleton file: {skeleton_path}")
        value = lines[cursor].strip()
        cursor += 1
        return value

    num_frames = int(next_line())
    positions = np.zeros((num_frames, max_bodies, 25, 3), dtype=np.float32)
    color_xy = np.full((num_frames, max_bodies, 25, 2), np.nan, dtype=np.float32)
    tracking_state = np.zeros((num_frames, max_bodies, 25), dtype=np.int8)
    body_ids = np.full((num_frames, max_bodies), -1, dtype=np.int64)
    valid_bodies = np.zeros((num_frames, max_bodies), dtype=bool)

    for frame_index in range(num_frames):
        body_count = int(next_line())
        for body_source_index in range(body_count):
            body_fields = next_line().split()
            if len(body_fields) < 10:
                raise ValueError(
                    f"Expected 10 body fields in {skeleton_path} frame {frame_index}, got {len(body_fields)}"
                )
            joint_count = int(next_line())
            target_index = body_source_index if body_source_index < max_bodies else None
            if target_index is not None:
                body_ids[frame_index, target_index] = int(float(body_fields[0]))
                valid_bodies[frame_index, target_index] = True
            for joint_index in range(joint_count):
                joint_fields = next_line().split()
                if len(joint_fields) < 12:
                    raise ValueError(
                        f"Expected 12 joint fields in {skeleton_path} frame {frame_index}, got {len(joint_fields)}"
                    )
                if target_index is None or joint_index >= 25:
                    continue
                values = [float(value) for value in joint_fields[:11]]
                positions[frame_index, target_index, joint_index] = values[:3]
                color_xy[frame_index, target_index, joint_index] = values[5:7]
                tracking_state[frame_index, target_index, joint_index] = int(float(joint_fields[11]))

    return NTUSkeletonData(
        positions_3d=positions,
        color_xy=color_xy,
        tracking_state=tracking_state,
        body_ids=body_ids,
        valid_bodies=valid_bodies,
    )
