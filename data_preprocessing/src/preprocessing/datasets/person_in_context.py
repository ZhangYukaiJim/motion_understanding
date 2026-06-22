from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from PIL import Image


DEFAULT_ROOT = Path("/opt/data/person-in-context-sample")
DEFAULT_SEQUENCE_ID = "person_in_context_sample"


@dataclass(frozen=True, slots=True)
class PersonInContextImageSource:
    sequence_id: str
    split: str
    image_id: str
    image_path: Path
    annotation_path: Path | None
    image_size: tuple[int, int]

    @property
    def video_id(self) -> str:
        return f"{self.split}__{self.image_id}"


class PersonInContextDataset:
    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        *,
        splits: tuple[str, ...] = ("train", "val", "test"),
        image_glob: str = "*.jpg",
        sequence_id: str = DEFAULT_SEQUENCE_ID,
        max_images_per_split: int | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"Person in Context root not found: {self.root}")
        self.splits = tuple(split.strip() for split in splits if split.strip())
        if not self.splits:
            raise ValueError("splits must not be empty")
        self.image_glob = image_glob
        self.sequence_id = sequence_id
        self.max_images_per_split = max_images_per_split

    def iter_sources(self) -> Iterator[PersonInContextImageSource]:
        for split in self.splits:
            image_dir = self.root / split / "img"
            if not image_dir.exists():
                raise FileNotFoundError(f"Missing Person in Context image directory: {image_dir}")
            annotation_dir = self.root / split / "ann"
            count = 0
            for image_path in sorted(image_dir.glob(self.image_glob)):
                if not image_path.is_file():
                    continue
                if self.max_images_per_split is not None and count >= self.max_images_per_split:
                    break
                image_size = self._read_image_size(image_path)
                yield PersonInContextImageSource(
                    sequence_id=self.sequence_id,
                    split=split,
                    image_id=image_path.stem,
                    image_path=image_path,
                    annotation_path=self._annotation_path_for_image(annotation_dir, image_path),
                    image_size=image_size,
                )
                count += 1

    @staticmethod
    def _read_image_size(image_path: Path) -> tuple[int, int]:
        with Image.open(image_path) as image:
            image.load()
            width, height = image.size
        return int(width), int(height)

    @staticmethod
    def _annotation_path_for_image(annotation_dir: Path, image_path: Path) -> Path | None:
        if not annotation_dir.exists():
            return None
        candidates = (
            annotation_dir / f"{image_path.name}.json",
            annotation_dir / f"{image_path.stem}.json",
        )
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        return None
