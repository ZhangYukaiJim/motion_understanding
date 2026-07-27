from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightning as L
from torch.utils.data import DataLoader

from .collate import pose_image_collate
from .datasets.pose_image_dataset import PoseImageDataset
from .splits import split_manifest_video_records, split_video_records
from .transforms import build_image_transform
from motion_understanding.utils.io import load_manifest


@dataclass(slots=True)
class PoseImageDataConfig:
    name: str = "panoptic_office1_pose_image"
    manifest_path: str = "/opt/data/panoptic_office1_pose/manifest.json"
    batch_size: int = 8
    num_workers: int = 0
    image_size: int = 224
    background_filename: str = "background.jpg"
    skip_missing_background: bool = False
    load_depth: bool = False
    depth_image_size: int | None = None
    depth_max_meters: float = 10.0
    pose_depth_channels: tuple[str, ...] = ("depth", "mask")
    pose_key: str = "mhr_model_params"
    person_selection: str = "all"
    split_strategy: str = "random"
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2
    seed: int = 0
    pin_memory: bool = True
    persistent_workers: bool = False
    drop_last_train: bool = False
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None
    load_reference_captions: bool = False
    reference_caption_model_key: str | None = None
    load_teacher_embeddings: bool = False
    teacher_embedding_key: str | None = None
    teacher_embedding_strict: bool = True
    teacher_embedding_num_tokens: int | None = None
    teacher_embedding_token_dim: int | None = None


class PoseImageDataModule(L.LightningDataModule):
    def __init__(self, config: PoseImageDataConfig) -> None:
        super().__init__()
        self.config = config
        self.split_records: dict[str, list[dict[str, Any]]] | None = None
        self.train_dataset: PoseImageDataset | None = None
        self.val_dataset: PoseImageDataset | None = None
        self.test_dataset: PoseImageDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        manifest = load_manifest(self.config.manifest_path)
        video_records = list(manifest.get("videos", []))
        if self.config.split_strategy == "random":
            self.split_records = split_video_records(
                video_records,
                train_ratio=self.config.train_ratio,
                val_ratio=self.config.val_ratio,
                test_ratio=self.config.test_ratio,
                seed=self.config.seed,
            )
        elif self.config.split_strategy == "manifest":
            self.split_records = split_manifest_video_records(video_records)
        else:
            raise ValueError(
                f"Unsupported split_strategy {self.config.split_strategy!r}; expected 'random' or 'manifest'"
            )
        if stage in (None, "fit", "validate"):
            self.train_dataset = self.build_dataset_for_split("train", max_samples=self.config.max_train_samples)
            self.val_dataset = self.build_dataset_for_split("val", max_samples=self.config.max_val_samples)
        if stage in (None, "test", "predict"):
            self.test_dataset = self.build_dataset_for_split("test", max_samples=self.config.max_test_samples)

    def build_dataset_for_split(
        self,
        split: str,
        *,
        person_selection: str | None = None,
        load_reference_captions: bool | None = None,
        reference_caption_model_key: str | None = None,
        max_samples: int | None = None,
    ) -> PoseImageDataset:
        if self.split_records is None:
            raise RuntimeError("DataModule split records are unavailable before setup()")
        if split not in self.split_records:
            raise KeyError(f"Unknown dataset split: {split!r}")
        transform = build_image_transform(self.config.image_size)
        resolved_load_reference_captions = (
            self.config.load_reference_captions
            if load_reference_captions is None
            else bool(load_reference_captions)
        )
        resolved_reference_caption_model_key = (
            self.config.reference_caption_model_key
            if reference_caption_model_key is None
            else reference_caption_model_key
        )
        resolved_person_selection = self.config.person_selection if person_selection is None else person_selection
        return PoseImageDataset(
            manifest_path=self.config.manifest_path,
            video_records=self.split_records[split],
            pose_key=self.config.pose_key,
            person_selection=resolved_person_selection,
            image_transform=transform,
            teacher_image_transform=transform,
            background_filename=self.config.background_filename,
            skip_missing_background=self.config.skip_missing_background,
            load_depth=self.config.load_depth,
            depth_image_size=self.config.depth_image_size,
            depth_max_meters=self.config.depth_max_meters,
            pose_depth_channels=self.config.pose_depth_channels,
            load_reference_captions=resolved_load_reference_captions,
            reference_caption_model_key=resolved_reference_caption_model_key,
            load_teacher_embeddings=self.config.load_teacher_embeddings,
            teacher_embedding_key=self.config.teacher_embedding_key,
            teacher_embedding_num_tokens=self.config.teacher_embedding_num_tokens,
            teacher_embedding_token_dim=self.config.teacher_embedding_token_dim,
            max_samples=max_samples,
        )

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("train_dataset has not been set up")
        return self._build_dataloader(self.train_dataset, shuffle=True, drop_last=self.config.drop_last_train)

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("val_dataset has not been set up")
        return self._build_dataloader(self.val_dataset, shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            raise RuntimeError("test_dataset has not been set up")
        return self._build_dataloader(self.test_dataset, shuffle=False, drop_last=False)

    def predict_dataloader(self) -> DataLoader:
        return self.test_dataloader()

    def _build_dataloader(self, dataset: PoseImageDataset, *, shuffle: bool, drop_last: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
            persistent_workers=self.config.persistent_workers and self.config.num_workers > 0,
            drop_last=drop_last,
            collate_fn=pose_image_collate,
        )
