from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "data_preprocessing" / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from motion_understanding.data import PoseImageDataConfig, PoseImageDataModule
from motion_understanding.utils.io import load_manifest
from patch_reference_captions import iter_video_dirs as iter_caption_video_dirs
from prepare_person_in_context_training_set import DEFAULT_CAPTION_PROMPT
from prepare_person_in_context_training_set import build_caption_args as build_person_in_context_caption_args
from prepare_person_in_context_training_set import main as prepare_person_in_context_training_set_main
from prepare_person_in_context_training_set import parse_args as parse_prepare_person_in_context_args
from preprocess_person_in_context import main as preprocess_person_in_context_main
from preprocess_person_in_context import parse_args as parse_preprocess_person_in_context_args
from validate_pose_image_dataset import validate_video_dir
from preprocessing.datasets.person_in_context import PersonInContextDataset
from preprocessing.detectors.sam3d_body import SAM3DBodyWrapper, Sam3DDetectionResult
from preprocessing.pipeline.background import build_mask_fill_background
from preprocessing.pipeline.pose_image_writer import PoseImageFrameWriter, WriterConfig


def _write_rgb(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)


def _write_truncated_jpeg(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> None:
    _write_rgb(path, color, size=size)
    payload = path.read_bytes()
    if len(payload) < 8:
        raise ValueError("Generated JPEG payload was unexpectedly small")
    path.write_bytes(payload[:-3])


def _pose_payload(num_persons: int) -> dict[str, np.ndarray]:
    return {
        "pred_pose_raw": np.zeros((num_persons, 266), dtype=np.float32),
        "body_pose_params": np.zeros((num_persons, 133), dtype=np.float32),
        "hand_pose_params": np.zeros((num_persons, 108), dtype=np.float32),
        "shape_params": np.zeros((num_persons, 45), dtype=np.float32),
        "expr_params": np.zeros((num_persons, 72), dtype=np.float32),
        "scale_params": np.zeros((num_persons, 28), dtype=np.float32),
        "global_rot": np.zeros((num_persons, 3), dtype=np.float32),
        "pred_cam_t": np.zeros((num_persons, 3), dtype=np.float32),
        "pred_keypoints_3d": np.zeros((num_persons, 70, 3), dtype=np.float32),
        "pred_keypoints_2d": np.zeros((num_persons, 70, 2), dtype=np.float32),
        "mhr_model_params": np.zeros((num_persons, 204), dtype=np.float32),
        "bbox": np.zeros((num_persons, 4), dtype=np.float32),
        "focal_length": np.ones((num_persons, 2), dtype=np.float32),
        "pred_vertices": np.zeros((num_persons, 4, 3), dtype=np.float32),
        "pred_joint_coords": np.zeros((num_persons, 70, 3), dtype=np.float32),
        "pred_global_rots": np.zeros((num_persons, 55, 3, 3), dtype=np.float32),
    }


def _write_pose_npz(path: Path, num_persons: int) -> None:
    np.savez_compressed(path, **_pose_payload(num_persons))


def _write_pic_video(
    output_root: Path,
    *,
    include_segmentation_metadata: bool,
) -> Path:
    video_dir = output_root / "person_in_context_sample" / "train__sample"
    frame_dir = video_dir / "frames" / "000001"
    frame_dir.mkdir(parents=True, exist_ok=True)
    _write_rgb(video_dir / "background.jpg", (10, 10, 10))
    _write_rgb(video_dir / "background_omnieraser.jpg", (30, 30, 30))
    _write_rgb(frame_dir / "frame.jpg", (20, 30, 40))
    (frame_dir / "background.jpg").symlink_to("../../background.jpg")
    _write_pose_npz(frame_dir / "mhr_pose.npz", 2)
    (frame_dir / "camera.json").write_text(
        json.dumps(
            {
                "image_size": [32, 32],
                "source": "moge2_estimated_intrinsic",
                "intrinsic": [[50.0, 0.0, 16.0], [0.0, 50.0, 16.0], [0.0, 0.0, 1.0]],
                "focal_length": [50.0, 50.0],
                "predicted_per_person": [
                    {"person_id": 0, "focal_length": [50.0, 50.0]},
                    {"person_id": 1, "focal_length": [50.0, 50.0]},
                ],
            }
        ),
        encoding="utf-8",
    )
    (frame_dir / "detections.json").write_text(
        json.dumps(
            {
                "frame_index": 1,
                "video_uri": "/tmp/sample.jpg",
                "num_persons": 2,
                "persons": [
                    {"person_id": 0, "bbox_xyxy": [1.0, 1.0, 10.0, 10.0], "bbox_score": 0.9},
                    {"person_id": 1, "bbox_xyxy": [12.0, 12.0, 22.0, 22.0], "bbox_score": 0.8},
                ],
            }
        ),
        encoding="utf-8",
    )
    np.savez_compressed(
        frame_dir / "segmentation_masks.npz",
        masks=np.stack(
            [
                np.pad(np.ones((8, 8), dtype=np.uint8), ((1, 23), (1, 23))),
                np.pad(np.ones((8, 8), dtype=np.uint8), ((12, 12), (12, 12))),
            ],
            axis=0,
        ),
        boxes_xyxy=np.array([[1.0, 1.0, 10.0, 10.0], [12.0, 12.0, 22.0, 22.0]], dtype=np.float32),
        scores=np.array([0.9, 0.8], dtype=np.float32),
        source=np.asarray("sam3_matched_to_vitdet_v1"),
        schema_version=np.asarray("segmentation_masks_v1"),
    )
    video_meta = {
        "sequence_id": "person_in_context_sample",
        "video_id": "train__sample",
        "split": "train",
        "video_uri": "/tmp/sample.jpg",
        "annotation_uri": "/tmp/sample.jpg.json",
        "fps": 1.0,
        "resolution": [32, 32],
        "total_frames": 1,
        "background_frame_index": None,
        "inference_start_frame_index": 1,
        "inference_frames_considered": 1,
        "kept_frames": 1,
        "skipped_frames": 0,
        "pipeline_version": "person_in_context_pose_preprocess_v1",
        "camera_pipeline_version": "moge2_intrinsics_v1",
        "background_pipeline_version": "mask_fill_placeholder_v1",
        "background_source": "mask_fill_placeholder",
        "background_is_object_removal": False,
        "training_ready_background": False,
    }
    if include_segmentation_metadata:
        video_meta["segmentation_mask_pipeline_version"] = "sam3_segmentation_masks_v1"
    (video_dir / "video_meta.json").write_text(json.dumps(video_meta), encoding="utf-8")
    return video_dir


def test_person_in_context_dataset_discovers_images_and_annotations(tmp_path: Path):
    root = tmp_path / "pic"
    _write_rgb(root / "train" / "img" / "20004.jpg", (1, 2, 3), size=(12, 10))
    (root / "train" / "ann" / "20004.jpg.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "train" / "ann" / "20004.jpg.json").write_text("{}", encoding="utf-8")
    _write_rgb(root / "val" / "img" / "20349.jpg", (4, 5, 6), size=(8, 6))
    _write_rgb(root / "test" / "img" / "indoor_00092.jpg", (7, 8, 9), size=(5, 4))

    dataset = PersonInContextDataset(root=root)
    sources = list(dataset.iter_sources())

    assert [source.video_id for source in sources] == [
        "train__20004",
        "val__20349",
        "test__indoor_00092",
    ]
    assert sources[0].annotation_path is not None
    assert sources[1].annotation_path is None
    assert sources[0].image_size == (12, 10)


def test_person_in_context_dataset_supports_flat_split_layout_without_annotations(tmp_path: Path):
    root = tmp_path / "pic_full"
    _write_rgb(root / "train" / "10001.jpg", (1, 2, 3), size=(9, 7))
    _write_rgb(root / "val" / "10002.jpg", (4, 5, 6), size=(8, 6))
    _write_rgb(root / "test" / "10003.jpg", (7, 8, 9), size=(5, 4))

    dataset = PersonInContextDataset(root=root, image_subdir=None, annotation_subdir=None)
    sources = list(dataset.iter_sources())

    assert [source.video_id for source in sources] == [
        "train__10001",
        "val__10002",
        "test__10003",
    ]
    assert all(source.annotation_path is None for source in sources)
    assert sources[0].image_size == (9, 7)


def test_person_in_context_dataset_reads_truncated_jpeg(tmp_path: Path):
    root = tmp_path / "pic_full"
    _write_truncated_jpeg(root / "train" / "10001.jpg", (1, 2, 3), size=(11, 13))
    _write_rgb(root / "val" / "10002.jpg", (4, 5, 6), size=(8, 6))
    _write_rgb(root / "test" / "10003.jpg", (7, 8, 9), size=(5, 4))

    dataset = PersonInContextDataset(root=root, image_subdir=None, annotation_subdir=None)
    sources = list(dataset.iter_sources())

    assert [source.video_id for source in sources] == [
        "train__10001",
        "val__10002",
        "test__10003",
    ]
    assert sources[0].image_size == (11, 13)


def test_preprocess_person_in_context_parser_normalizes_optional_subdirs():
    args = parse_preprocess_person_in_context_args(["--image-subdir", "", "--annotation-subdir", "null"])
    assert args.image_subdir is None
    assert args.annotation_subdir is None


def test_prepare_person_in_context_parser_normalizes_optional_subdirs(
    tmp_path: Path,
):
    experiment_config = tmp_path / "experiment.yaml"
    experiment_config.write_text("name: stub\n", encoding="utf-8")

    args = parse_prepare_person_in_context_args(
        [
            "--skip-reference-captions",
            "--experiment-config",
            str(experiment_config),
            "--image-subdir",
            " none ",
            "--annotation-subdir",
            "",
        ]
    )
    assert args.image_subdir is None
    assert args.annotation_subdir is None


def test_build_mask_fill_background_fills_only_masked_pixels():
    frame_rgb = np.full((8, 8, 3), 100, dtype=np.uint8)
    frame_rgb[0, 0] = [10, 20, 30]
    masks = np.zeros((1, 8, 8), dtype=np.uint8)
    masks[:, 2:4, 2:4] = 1

    background = build_mask_fill_background(frame_rgb, masks, fill="black", dilate_pixels=0)

    np.testing.assert_array_equal(background[0, 0], np.array([10, 20, 30], dtype=np.uint8))
    np.testing.assert_array_equal(background[2:4, 2:4], np.zeros((2, 2, 3), dtype=np.uint8))


def test_build_mask_fill_background_validates_shapes():
    with pytest.raises(ValueError, match="frame_rgb must have shape"):
        build_mask_fill_background(np.zeros((8, 8), dtype=np.uint8), np.zeros((1, 8, 8), dtype=np.uint8))
    with pytest.raises(ValueError, match="masks must have shape"):
        build_mask_fill_background(np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((8, 8), dtype=np.uint8))


def test_writer_writes_segmentation_masks(tmp_path: Path):
    writer = PoseImageFrameWriter(tmp_path, config=WriterConfig())
    frame_dir = tmp_path / "seq" / "vid" / "frames" / "000001"
    frame_dir.mkdir(parents=True)

    output_path = writer.write_segmentation_masks(
        frame_dir,
        masks=np.ones((2, 8, 8), dtype=np.uint8),
        boxes_xyxy=np.array([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 2.0, 2.0]], dtype=np.float32),
        scores=np.array([0.9, 0.8], dtype=np.float32),
        source="sam3_matched_to_vitdet_v1",
    )

    with np.load(output_path, allow_pickle=False) as payload:
        assert sorted(payload.files) == ["boxes_xyxy", "masks", "schema_version", "scores", "source"]
        assert payload["masks"].shape == (2, 8, 8)
        assert payload["boxes_xyxy"].shape == (2, 4)
        assert payload["scores"].shape == (2,)
        assert str(payload["schema_version"]) == "segmentation_masks_v1"


def test_validator_accepts_optional_segmentation_masks(tmp_path: Path):
    video_dir = _write_pic_video(tmp_path, include_segmentation_metadata=True)
    summary = validate_video_dir(video_dir)
    assert summary["checked_frames"] == 1
    assert summary["background_filename"] == "background.jpg"


def test_validator_does_not_require_segmentation_masks_for_existing_layout(tmp_path: Path):
    video_dir = _write_pic_video(tmp_path, include_segmentation_metadata=False)
    (video_dir / "frames" / "000001" / "segmentation_masks.npz").unlink()
    summary = validate_video_dir(video_dir)
    assert summary["checked_frames"] == 1


def test_validator_accepts_alternate_video_level_background(tmp_path: Path):
    video_dir = _write_pic_video(tmp_path, include_segmentation_metadata=False)

    summary = validate_video_dir(video_dir, background_filename="background_omnieraser.jpg")

    assert summary["checked_frames"] == 1
    assert summary["background_filename"] == "background_omnieraser.jpg"
    assert summary["background_path"].endswith("background_omnieraser.jpg")


def test_validator_rejects_unsafe_background_filename(tmp_path: Path):
    video_dir = _write_pic_video(tmp_path, include_segmentation_metadata=False)

    with pytest.raises(ValueError, match="background_filename"):
        validate_video_dir(video_dir, background_filename="../background.jpg")


def test_manifest_split_strategy_groups_records(sample_pose_dataset: Path):
    manifest = load_manifest(sample_pose_dataset)
    for split, record in zip(("train", "val", "test"), manifest["videos"], strict=True):
        record["split"] = split
    sample_pose_dataset.write_text(json.dumps(manifest), encoding="utf-8")

    datamodule = PoseImageDataModule(
        PoseImageDataConfig(
            manifest_path=str(sample_pose_dataset),
            image_size=32,
            split_strategy="manifest",
        )
    )
    datamodule.setup("fit")

    assert datamodule.split_records is not None
    assert [len(datamodule.split_records[key]) for key in ("train", "val", "test")] == [1, 1, 1]
    assert len(datamodule.train_dataset) > 0
    assert len(datamodule.val_dataset) > 0


def test_sam3d_wrapper_requires_moge_for_estimated_intrinsics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    checkpoint_root = tmp_path / "checkpoints"
    (checkpoint_root / "assets").mkdir(parents=True)
    (checkpoint_root / "model.ckpt").write_bytes(b"ckpt")
    (checkpoint_root / "model_config.yaml").write_text("model: stub\n", encoding="utf-8")
    (checkpoint_root / "assets" / "mhr_model.pt").write_bytes(b"mhr")

    wrapper = SAM3DBodyWrapper(
        checkpoint_root=checkpoint_root,
        detector_name="stub",
        use_fov_estimator=True,
        require_estimated_intrinsic=True,
    )
    monkeypatch.setattr(wrapper, "_load_estimator", lambda: SimpleNamespace(process_one_image=lambda *args, **kwargs: []))

    def raise_missing_moge(*args, **kwargs):
        raise RuntimeError(
            "MoGe2 is required for person-in-context preprocessing because heuristic intrinsics are disabled. "
            "Install the `moge` package in the preprocessing environment."
        )

    monkeypatch.setattr(wrapper, "_build_fov_estimator", raise_missing_moge)

    with pytest.raises(RuntimeError, match="MoGe2 is required"):
        wrapper.process_image(np.zeros((8, 8, 3), dtype=np.uint8), intrinsic=None)


def test_preprocess_person_in_context_script_writes_schema_compatible_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    input_root = tmp_path / "pic"
    output_root = tmp_path / "out"
    checkpoint_root = tmp_path / "checkpoints"
    sam3_checkpoint = tmp_path / "sam3"
    _write_rgb(input_root / "train" / "img" / "sample.jpg", (120, 100, 80))
    (input_root / "train" / "ann").mkdir(parents=True, exist_ok=True)
    (input_root / "train" / "ann" / "sample.jpg.json").write_text("{}", encoding="utf-8")
    checkpoint_root.mkdir(parents=True)
    sam3_checkpoint.mkdir(parents=True)

    class StubDetector:
        def __init__(self, *args, **kwargs):
            pass

        def estimate_intrinsic(self, frame_rgb: np.ndarray) -> np.ndarray:
            return np.array([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        def process_image(self, frame_rgb: np.ndarray, **kwargs) -> list[Sam3DDetectionResult]:
            detections: list[Sam3DDetectionResult] = []
            for person_id, (bbox, mask_slice, score) in enumerate(
                [
                    (np.array([2.0, 2.0, 12.0, 12.0], dtype=np.float32), (slice(2, 12), slice(2, 12)), 0.95),
                    (np.array([14.0, 14.0, 24.0, 24.0], dtype=np.float32), (slice(14, 24), slice(14, 24)), 0.85),
                ]
            ):
                mask = np.zeros((32, 32), dtype=np.uint8)
                mask[mask_slice] = 1
                payload = _pose_payload(1)
                output = {key: value[0] for key, value in payload.items()}
                output["bbox"] = bbox
                output["focal_length"] = np.array([40.0, 40.0], dtype=np.float32)
                output["mask"] = mask
                output["bbox_score"] = score
                output["mask_score"] = score
                detections.append(Sam3DDetectionResult(person_id=person_id, output=output))
            return detections

        stack_pose_arrays = staticmethod(SAM3DBodyWrapper.stack_pose_arrays)
        build_detection_record = staticmethod(SAM3DBodyWrapper.build_detection_record)
        build_camera_block = staticmethod(SAM3DBodyWrapper.build_camera_block)
        stack_masks = staticmethod(SAM3DBodyWrapper.stack_masks)

    monkeypatch.setattr("preprocess_person_in_context.SAM3DBodyWrapper", StubDetector)

    exit_code = preprocess_person_in_context_main(
        [
            "--input-root",
            str(input_root),
            "--output-root",
            str(output_root),
            "--checkpoint-root",
            str(checkpoint_root),
            "--sam3-checkpoint",
            str(sam3_checkpoint),
            "--splits",
            "train",
            "--max-images-per-split",
            "1",
        ]
    )

    assert exit_code == 0
    video_dir = output_root / "person_in_context_sample" / "train__sample"
    frame_dir = video_dir / "frames" / "000001"
    assert (output_root / "manifest.json").exists()
    assert (video_dir / "background.jpg").exists()
    assert (frame_dir / "frame.jpg").exists()
    assert (frame_dir / "background.jpg").is_symlink()
    assert (frame_dir / "mhr_pose.npz").exists()
    assert (frame_dir / "camera.json").exists()
    assert (frame_dir / "detections.json").exists()
    assert (frame_dir / "segmentation_masks.npz").exists()

    manifest = load_manifest(output_root / "manifest.json")
    assert manifest["videos"][0]["split"] == "train"
    assert manifest["training_ready_background"] is False

    with (video_dir / "video_meta.json").open("r", encoding="utf-8") as handle:
        video_meta = json.load(handle)
    assert video_meta["background_source"] == "mask_fill_placeholder"
    assert video_meta["camera_pipeline_version"] == "moge2_intrinsics_v1"


def test_preprocess_person_in_context_script_handles_truncated_jpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    input_root = tmp_path / "pic"
    output_root = tmp_path / "out"
    checkpoint_root = tmp_path / "checkpoints"
    sam3_checkpoint = tmp_path / "sam3"
    _write_truncated_jpeg(input_root / "train" / "img" / "sample.jpg", (120, 100, 80))
    (input_root / "train" / "ann").mkdir(parents=True, exist_ok=True)
    (input_root / "train" / "ann" / "sample.jpg.json").write_text("{}", encoding="utf-8")
    checkpoint_root.mkdir(parents=True)
    sam3_checkpoint.mkdir(parents=True)

    class StubDetector:
        def __init__(self, *args, **kwargs):
            pass

        def estimate_intrinsic(self, frame_rgb: np.ndarray) -> np.ndarray:
            return np.array([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        def process_image(self, frame_rgb: np.ndarray, **kwargs) -> list[Sam3DDetectionResult]:
            detections: list[Sam3DDetectionResult] = []
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[2:12, 2:12] = 1
            payload = _pose_payload(1)
            output = {key: value[0] for key, value in payload.items()}
            output["bbox"] = np.array([2.0, 2.0, 12.0, 12.0], dtype=np.float32)
            output["focal_length"] = np.array([40.0, 40.0], dtype=np.float32)
            output["mask"] = mask
            output["bbox_score"] = 0.95
            output["mask_score"] = 0.95
            detections.append(Sam3DDetectionResult(person_id=0, output=output))
            return detections

        stack_pose_arrays = staticmethod(SAM3DBodyWrapper.stack_pose_arrays)
        build_detection_record = staticmethod(SAM3DBodyWrapper.build_detection_record)
        build_camera_block = staticmethod(SAM3DBodyWrapper.build_camera_block)
        stack_masks = staticmethod(SAM3DBodyWrapper.stack_masks)

    monkeypatch.setattr("preprocess_person_in_context.SAM3DBodyWrapper", StubDetector)

    exit_code = preprocess_person_in_context_main(
        [
            "--input-root",
            str(input_root),
            "--output-root",
            str(output_root),
            "--checkpoint-root",
            str(checkpoint_root),
            "--sam3-checkpoint",
            str(sam3_checkpoint),
            "--splits",
            "train",
            "--max-images-per-split",
            "1",
        ]
    )

    assert exit_code == 0
    frame_dir = output_root / "person_in_context_sample" / "train__sample" / "frames" / "000001"
    assert (frame_dir / "frame.jpg").exists()
    assert (frame_dir / "segmentation_masks.npz").exists()


def test_patch_reference_captions_split_filtering_uses_manifest_and_video_meta(tmp_path: Path):
    output_root = tmp_path / "pic_pose"
    sequence_dir = output_root / "person_in_context_sample"
    output_root.mkdir(parents=True, exist_ok=True)

    videos = [
        ("train", "train__one"),
        ("val", "val__one"),
        ("test", "test__one"),
    ]
    manifest_videos = []
    for split, video_id in videos:
        video_dir = sequence_dir / video_id
        frame_dir = video_dir / "frames" / "000001"
        frame_dir.mkdir(parents=True, exist_ok=True)
        _write_rgb(video_dir / "background.jpg", (1, 1, 1))
        _write_rgb(frame_dir / "frame.jpg", (2, 2, 2))
        (frame_dir / "background.jpg").symlink_to("../../background.jpg")
        _write_pose_npz(frame_dir / "mhr_pose.npz", 1)
        (frame_dir / "camera.json").write_text(
            json.dumps(
                {
                    "image_size": [32, 32],
                    "source": "fixture",
                    "intrinsic": [[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]],
                    "predicted_per_person": [{"person_id": 0, "focal_length": [40.0, 40.0]}],
                }
            ),
            encoding="utf-8",
        )
        (frame_dir / "detections.json").write_text(
            json.dumps(
                {
                    "frame_index": 1,
                    "video_uri": f"/tmp/{video_id}.jpg",
                    "num_persons": 1,
                    "persons": [{"person_id": 0, "bbox_xyxy": [0.0, 0.0, 10.0, 10.0], "bbox_score": 0.9}],
                }
            ),
            encoding="utf-8",
        )
        video_meta = {
            "sequence_id": "person_in_context_sample",
            "video_id": video_id,
            "split": split,
            "video_uri": f"/tmp/{video_id}.jpg",
            "annotation_uri": None,
            "fps": 1.0,
            "resolution": [32, 32],
            "total_frames": 1,
            "background_frame_index": None,
            "inference_start_frame_index": 1,
            "inference_frames_considered": 1,
            "kept_frames": 1,
            "skipped_frames": 0,
            "pipeline_version": "person_in_context_pose_preprocess_v1",
            "segmentation_mask_pipeline_version": "sam3_segmentation_masks_v1",
            "camera_pipeline_version": "moge2_intrinsics_v1",
            "background_pipeline_version": "mask_fill_placeholder_v1",
            "background_source": "mask_fill_placeholder",
            "background_is_object_removal": False,
            "training_ready_background": False,
        }
        (video_dir / "video_meta.json").write_text(json.dumps(video_meta), encoding="utf-8")
        manifest_videos.append(video_meta)

    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "output_root": str(output_root),
                "pipeline_version": "person_in_context_pose_preprocess_v1",
                "updated_at": "2026-01-01T00:00:00+00:00",
                "videos": manifest_videos,
            }
        ),
        encoding="utf-8",
    )

    filtered = list(iter_caption_video_dirs(output_root, None, None, splits=("val", "test")))
    assert [path.name for path in filtered] == ["val__one", "test__one"]

    filtered_single = list(
        iter_caption_video_dirs(
            output_root,
            "person_in_context_sample",
            "val__one",
            splits=("val",),
        )
    )
    assert [path.name for path in filtered_single] == ["val__one"]

    filtered_out_single = list(
        iter_caption_video_dirs(
            output_root,
            "person_in_context_sample",
            "train__one",
            splits=("val",),
        )
    )
    assert filtered_out_single == []


def test_prepare_person_in_context_training_set_orchestrates_stages_and_defaults_caption_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    input_root = tmp_path / "pic"
    output_root = tmp_path / "out"
    checkpoint_root = tmp_path / "checkpoints"
    sam3_checkpoint = tmp_path / "sam3"
    experiment_config = tmp_path / "experiment.yaml"
    vlm_config = tmp_path / "vlm.yaml"

    input_root.mkdir(parents=True)
    output_root.mkdir(parents=True)
    checkpoint_root.mkdir(parents=True)
    sam3_checkpoint.mkdir(parents=True)
    experiment_config.write_text("name: stub\n", encoding="utf-8")
    vlm_config.write_text("name: stub\n", encoding="utf-8")
    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "output_root": str(output_root),
                "updated_at": "2026-01-01T00:00:00+00:00",
                "videos": [
                    {"sequence_id": "person_in_context_sample", "video_id": "train__a", "split": "train"},
                    {"sequence_id": "person_in_context_sample", "video_id": "val__a", "split": "val"},
                    {"sequence_id": "person_in_context_sample", "video_id": "test__a", "split": "test"},
                ],
            }
        ),
        encoding="utf-8",
    )

    stage_calls: list[tuple[str, object]] = []

    def stub_preprocess(args):
        stage_calls.append(("preprocess", args))
        return 0

    def stub_depth(args):
        stage_calls.append(("depth", args))
        return 0

    def stub_teacher(args):
        stage_calls.append(("teacher_embeddings", args))
        return 0

    def stub_captions(args):
        stage_calls.append(("reference_captions", args))
        return 0

    def stub_validate(argv):
        stage_calls.append(("validate", list(argv)))
        return 0

    monkeypatch.setattr("prepare_person_in_context_training_set.run_preprocess", stub_preprocess)
    monkeypatch.setattr("prepare_person_in_context_training_set.run_depth_patch", stub_depth)
    monkeypatch.setattr("prepare_person_in_context_training_set.run_teacher_embedding_patch", stub_teacher)
    monkeypatch.setattr("prepare_person_in_context_training_set.run_reference_caption_patch", stub_captions)
    monkeypatch.setattr("prepare_person_in_context_training_set.validate_dataset_main", stub_validate)

    exit_code = prepare_person_in_context_training_set_main(
        [
            "--input-root",
            str(input_root),
            "--output-root",
            str(output_root),
            "--checkpoint-root",
            str(checkpoint_root),
            "--sam3-checkpoint",
            str(sam3_checkpoint),
            "--experiment-config",
            str(experiment_config),
            "--vlm-config",
            str(vlm_config),
        ]
    )

    assert exit_code == 0
    assert [name for name, _payload in stage_calls] == [
        "preprocess",
        "depth",
        "teacher_embeddings",
        "reference_captions",
        "validate",
    ]
    caption_args = stage_calls[3][1]
    assert caption_args.splits == "val,test"
    assert caption_args.device is None or caption_args.device == "cuda"
    assert caption_args.prompt == DEFAULT_CAPTION_PROMPT
    assert caption_args.prompt_file is None
    preprocess_args = stage_calls[0][1]
    assert preprocess_args.image_subdir == "img"
    assert preprocess_args.annotation_subdir == "ann"
    validate_argv = stage_calls[4][1]
    assert validate_argv == ["--output-root", str(output_root), "--sequence-id", "person_in_context_sample"]

    summary = json.loads(capsys.readouterr().out.strip())
    assert summary["stages_ran"] == [
        "preprocess",
        "depth",
        "teacher_embeddings",
        "reference_captions",
        "validate",
    ]
    assert summary["caption_splits"] == ["val", "test"]
    assert summary["split_video_counts"] == {"train": 1, "val": 1, "test": 1}


def test_prepare_person_in_context_training_set_forwards_optional_subdirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    input_root = tmp_path / "pic"
    output_root = tmp_path / "out"
    checkpoint_root = tmp_path / "checkpoints"
    sam3_checkpoint = tmp_path / "sam3"
    experiment_config = tmp_path / "experiment.yaml"

    input_root.mkdir(parents=True)
    output_root.mkdir(parents=True)
    checkpoint_root.mkdir(parents=True)
    sam3_checkpoint.mkdir(parents=True)
    experiment_config.write_text("name: stub\n", encoding="utf-8")
    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "output_root": str(output_root),
                "updated_at": "2026-01-01T00:00:00+00:00",
                "videos": [{"sequence_id": "person_in_context_sample", "video_id": "train__a", "split": "train"}],
            }
        ),
        encoding="utf-8",
    )

    stage_calls: list[tuple[str, object]] = []

    def stub_preprocess(args):
        stage_calls.append(("preprocess", args))
        return 0

    monkeypatch.setattr("prepare_person_in_context_training_set.run_preprocess", stub_preprocess)
    monkeypatch.setattr("prepare_person_in_context_training_set.run_depth_patch", lambda args: 0)
    monkeypatch.setattr("prepare_person_in_context_training_set.run_teacher_embedding_patch", lambda args: 0)
    monkeypatch.setattr("prepare_person_in_context_training_set.validate_dataset_main", lambda argv: 0)

    exit_code = prepare_person_in_context_training_set_main(
        [
            "--input-root",
            str(input_root),
            "--output-root",
            str(output_root),
            "--checkpoint-root",
            str(checkpoint_root),
            "--sam3-checkpoint",
            str(sam3_checkpoint),
            "--experiment-config",
            str(experiment_config),
            "--skip-reference-captions",
            "--splits",
            "train",
            "--image-subdir",
            "none",
            "--annotation-subdir",
            "",
        ]
    )

    assert exit_code == 0
    preprocess_args = stage_calls[0][1]
    assert preprocess_args.image_subdir is None
    assert preprocess_args.annotation_subdir is None
    assert json.loads(capsys.readouterr().out.strip())["stages_ran"] == [
        "preprocess",
        "depth",
        "teacher_embeddings",
        "validate",
    ]


def test_prepare_person_in_context_caption_prompt_overrides(tmp_path: Path):
    explicit_args = parse_prepare_person_in_context_args(
        [
            "--skip-teacher-embeddings",
            "--skip-reference-captions",
            "--caption-prompt",
            "explicit prompt",
        ]
    )
    explicit_caption_args = build_person_in_context_caption_args(explicit_args)
    assert explicit_caption_args.prompt == "explicit prompt"
    assert explicit_caption_args.prompt_file is None

    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("prompt from file", encoding="utf-8")
    file_args = parse_prepare_person_in_context_args(
        [
            "--skip-teacher-embeddings",
            "--skip-reference-captions",
            "--caption-prompt-file",
            str(prompt_file),
        ]
    )
    file_caption_args = build_person_in_context_caption_args(file_args)
    assert file_caption_args.prompt is None
    assert file_caption_args.prompt_file == prompt_file


def test_prepare_person_in_context_training_set_requires_stage_specific_args():
    with pytest.raises(SystemExit):
        prepare_person_in_context_training_set_main(["--skip-teacher-embeddings"])

    with pytest.raises(SystemExit):
        prepare_person_in_context_training_set_main(["--skip-reference-captions"])

    with pytest.raises(SystemExit):
        prepare_person_in_context_training_set_main(
            [
                "--skip-teacher-embeddings",
                "--skip-reference-captions",
                "--caption-splits",
                "val,,test",
            ]
        )


def test_person_in_context_depth_configs_match_expected_keys():
    data_config_path = REPO_ROOT / "configs" / "data" / "person_in_context_pose_depth_image_384.yaml"
    experiment_config_path = REPO_ROOT / "configs" / "experiment" / "person_in_context_pose_depth_gated_query_decoder_so400m_v1.yaml"

    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    experiment_config = yaml.safe_load(experiment_config_path.read_text(encoding="utf-8"))

    assert data_config["load_depth"] is True
    assert data_config["load_teacher_embeddings"] is True
    assert data_config["teacher_embedding_key"] == "google__siglip-so400m-patch14-384"
    assert data_config["reference_caption_model_key"] == "google/gemma-3-4b-it__google/siglip-so400m-patch14-384"
    assert experiment_config["data"]["config"] == "configs/data/person_in_context_pose_depth_image_384.yaml"
    assert experiment_config["caption_eval"]["train_validation"]["enabled"] is False


def test_person_in_context_experiment_configs_use_holistic_caption_prompt():
    config_paths = [
        REPO_ROOT / "configs" / "experiment" / "person_in_context_pose_depth_gated_query_decoder_so400m_v1.yaml",
        REPO_ROOT / "configs" / "experiment" / "person_in_context_full_pose_depth_gated_query_decoder_so400m_v1.yaml",
    ]

    for config_path in config_paths:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert config["caption_eval"]["prompt"] == DEFAULT_CAPTION_PROMPT
