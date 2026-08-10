from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from preprocessing.io.video import VideoFrameReader, VideoMetadata


DEFAULT_CAMERAS = ("cam01", "cam02", "cam03", "cam04")


@dataclass(frozen=True, slots=True)
class EgoExo4DCameraSource:
    take_id: str
    sequence_id: str
    video_id: str
    video_path: Path
    split: str
    metadata: VideoMetadata


class EgoExo4DLocalDataset:
    def __init__(
        self,
        root: str | Path,
        *,
        cameras: tuple[str, ...] = DEFAULT_CAMERAS,
        video_subdir: str = "frame_aligned_videos/downscaled/448",
        require_all_cameras: bool = True,
        split_seed: int = 7,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        take_allowlist: set[str] | None = None,
        max_takes: int | None = None,
        shard_count: int = 1,
        shard_index: int = 0,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.cameras = tuple(cameras)
        self.video_subdir = video_subdir
        self.require_all_cameras = require_all_cameras
        self.split_seed = int(split_seed)
        self.train_ratio = float(train_ratio)
        self.val_ratio = float(val_ratio)
        self.take_allowlist = take_allowlist
        self.max_takes = max_takes
        self.shard_count = int(shard_count)
        self.shard_index = int(shard_index)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Ego-Exo4D takes root not found: {self.root}")
        if not self.cameras or any(camera not in DEFAULT_CAMERAS for camera in self.cameras):
            raise ValueError(f"cameras must be a non-empty subset of {DEFAULT_CAMERAS}")
        if self.train_ratio <= 0 or self.val_ratio < 0 or self.train_ratio + self.val_ratio >= 1:
            raise ValueError("Split ratios must leave a positive test partition")
        if self.shard_count < 1 or not 0 <= self.shard_index < self.shard_count:
            raise ValueError("shard_index must be in [0, shard_count)")

    def iter_sources(self):
        takes = []
        for take_dir in sorted(path for path in self.root.iterdir() if path.is_dir()):
            if self.take_allowlist is not None and take_dir.name not in self.take_allowlist:
                continue
            if stable_take_shard(take_dir.name, self.shard_count) != self.shard_index:
                continue
            video_dir = take_dir / self.video_subdir
            camera_paths = {camera: video_dir / f"{camera}.mp4" for camera in self.cameras}
            available = {camera: path for camera, path in camera_paths.items() if path.is_file()}
            if self.require_all_cameras and len(available) != len(self.cameras):
                continue
            if not available:
                continue
            takes.append((take_dir.name, available))
        if self.max_takes is not None:
            takes = takes[: self.max_takes]
        for take_id, camera_paths in takes:
            split = stable_take_split(
                take_id,
                seed=self.split_seed,
                train_ratio=self.train_ratio,
                val_ratio=self.val_ratio,
            )
            metadata_by_camera = {
                camera: VideoFrameReader(path).metadata for camera, path in camera_paths.items()
            }
            frame_counts = {metadata.frame_count for metadata in metadata_by_camera.values()}
            rounded_fps = {round(metadata.fps, 6) for metadata in metadata_by_camera.values()}
            if len(frame_counts) != 1 or len(rounded_fps) != 1:
                raise ValueError(
                    f"Requested cameras are not frame aligned for take {take_id}: "
                    f"frame_counts={sorted(frame_counts)}, fps={sorted(rounded_fps)}"
                )
            for camera in self.cameras:
                path = camera_paths.get(camera)
                if path is None:
                    continue
                yield EgoExo4DCameraSource(
                    take_id=take_id,
                    sequence_id=take_id,
                    video_id=camera,
                    video_path=path.resolve(),
                    split=split,
                    metadata=metadata_by_camera[camera],
                )


def stable_take_split(take_id: str, *, seed: int, train_ratio: float, val_ratio: float) -> str:
    digest = hashlib.sha256(f"{seed}:{take_id}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    if value < train_ratio:
        return "train"
    if value < train_ratio + val_ratio:
        return "val"
    return "test"


def stable_take_shard(take_id: str, shard_count: int) -> int:
    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    digest = hashlib.sha256(take_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % shard_count


def evenly_spaced_frame_indices(frame_count: int, sample_count: int) -> tuple[int, ...]:
    if frame_count < 1:
        raise ValueError("frame_count must be positive")
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if sample_count >= frame_count:
        return tuple(range(frame_count))
    return tuple(
        min(int((index + 0.5) * frame_count / sample_count), frame_count - 1)
        for index in range(sample_count)
    )
