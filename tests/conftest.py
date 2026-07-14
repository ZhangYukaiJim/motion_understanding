from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
PREPROCESSING_SRC_ROOT = REPO_ROOT / "data_preprocessing" / "src"
for candidate in (SRC_ROOT, PREPROCESSING_SRC_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import numpy as np
import pytest
from PIL import Image

from motion_understanding.data.teacher_embeddings import save_teacher_embedding

TEACHER_EMBEDDING_KEY = "google__siglip-so400m-patch14-384"


def _write_rgb(path: Path, color: tuple[int, int, int]) -> None:
    Image.new("RGB", (32, 32), color=color).save(path)


@pytest.fixture()
def sample_pose_dataset(tmp_path: Path) -> Path:
    output_root = tmp_path / "pose_dataset"
    sequence_dir = output_root / "170915_office1"
    video_specs = [
        ("kinect_50_01", "trainish"),
        ("kinect_50_02", "valish"),
        ("kinect_50_03", "testish"),
    ]
    manifest_videos = []
    for video_id, _ in video_specs:
        video_dir = sequence_dir / video_id
        frames_dir = video_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        _write_rgb(video_dir / "background.jpg", (0, 0, 0))
        _write_rgb(video_dir / "background_omnieraser.jpg", (255, 0, 0))
        for frame_index in (1, 2):
            frame_dir = frames_dir / f"{frame_index:06d}"
            frame_dir.mkdir(parents=True, exist_ok=True)
            _write_rgb(frame_dir / "frame.jpg", (frame_index * 10, 20, 30))
            (frame_dir / "background.jpg").symlink_to("../../background.jpg")
            np.savez_compressed(
                frame_dir / "mhr_pose.npz",
                pred_pose_raw=np.zeros((1, 266), dtype=np.float32),
                body_pose_params=np.zeros((1, 133), dtype=np.float32),
                hand_pose_params=np.zeros((1, 108), dtype=np.float32),
                shape_params=np.zeros((1, 45), dtype=np.float32),
                expr_params=np.zeros((1, 72), dtype=np.float32),
                scale_params=np.zeros((1, 28), dtype=np.float32),
                global_rot=np.zeros((1, 3), dtype=np.float32),
                pred_cam_t=np.zeros((1, 3), dtype=np.float32),
                pred_keypoints_3d=np.zeros((1, 70, 3), dtype=np.float32),
                pred_keypoints_2d=np.zeros((1, 70, 2), dtype=np.float32),
                pred_vertices=np.array(
                    [[[-0.2, -0.2, 2.0], [0.2, -0.2, 2.0], [0.2, 0.2, 2.0], [-0.2, 0.2, 2.0]]],
                    dtype=np.float32,
                ),
                mhr_model_params=np.zeros((1, 204), dtype=np.float32),
            )
            np.savez_compressed(
                frame_dir / "depth.npz",
                depth=np.full((32, 32), 2.0, dtype=np.float16),
                mask=np.ones((32, 32), dtype=np.uint8),
            )
            (frame_dir / "camera.json").write_text(
                json.dumps(
                    {
                        "image_size": [32, 32],
                        "source": "fixture",
                        "intrinsic": [[1.0, 0.0, 16.0], [0.0, 1.0, 16.0], [0.0, 0.0, 1.0]],
                        "predicted_per_person": [{"person_id": 0, "focal_length": [1.0, 1.0]}],
                    }
                ),
                encoding="utf-8",
            )
            (frame_dir / "detections.json").write_text(
                json.dumps(
                    {
                        "frame_index": frame_index,
                        "video_uri": f"/tmp/{video_id}.mp4",
                        "num_persons": 1,
                        "persons": [{"person_id": 0, "bbox_xyxy": [0.0, 0.0, 10.0, 10.0]}],
                    }
                ),
                encoding="utf-8",
            )
            (frame_dir / "reference_captions.json").write_text(
                json.dumps(
                    {
                        "schema_version": "reference_captions_v1",
                        "frame_index": frame_index,
                        "references": {
                            "google/gemma-3-4b-it__google/siglip-so400m-patch14-384": {
                                "prompt": "Write one concise sentence describing only the person's visible action. No reasoning, no bullet points, no extra commentary.",
                                "captions": [
                                    f"person action reference {video_id} frame {frame_index}",
                                    f"office activity reference {video_id} frame {frame_index}",
                                ],
                                "generation_config": {
                                    "max_new_tokens": 96,
                                    "temperature": 0.0,
                                    "do_sample": False,
                                    "num_captions": 2,
                                },
                                "normalization": "caption_v1",
                                "created_at": "2026-01-01T00:00:00+00:00",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            save_teacher_embedding(
                frame_dir / "precomputed_teacher_embedding" / f"{TEACHER_EMBEDDING_KEY}.npz",
                np.full((4, 8), float(frame_index), dtype=np.float32),
                {
                    "teacher_name": "siglip",
                    "pretrained_model_name": "google/siglip-so400m-patch14-384",
                    "image_size": 32,
                    "num_tokens": 4,
                    "token_dim": 8,
                    "source_image": "frame.jpg",
                },
            )
        (video_dir / "video_meta.json").write_text(
            json.dumps(
                {
                    "sequence_id": "170915_office1",
                    "video_id": video_id,
                    "video_uri": f"/tmp/{video_id}.mp4",
                    "fps": 30.0,
                    "resolution": [32, 32],
                    "total_frames": 3,
                    "background_frame_index": 0,
                    "inference_start_frame_index": 1,
                    "inference_frames_considered": 2,
                    "kept_frames": 2,
                    "skipped_frames": 0,
                    "max_frames": None,
                    "source_sha256": None,
                    "source_sha256_skipped_reason": None,
                    "calibration_path": "/tmp/calibration.json",
                    "pipeline_version": "pose_image_preprocess_v2",
                    "depth_pipeline_version": "pose_depth_v1",
                    "depth_frames": 2,
                    "depth_skipped_frames": 0,
                    "reference_caption_pipeline_version": "reference_caption_v1",
                    "reference_caption_frames": 2,
                    "reference_caption_models": ["google/gemma-3-4b-it__google/siglip-so400m-patch14-384"],
                    "teacher_embedding_pipeline_version": "teacher_embedding_v1",
                    "teacher_embedding_frames": 2,
                    "teacher_embedding_models": [TEACHER_EMBEDDING_KEY],
                    "updated_at": "2026-01-01T00:00:00+00:00",
                }
            ),
            encoding="utf-8",
        )
        manifest_videos.append(json.loads((video_dir / "video_meta.json").read_text(encoding="utf-8")))
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "output_root": str(output_root),
                "pipeline_version": "pose_image_preprocess_v2",
                "depth_pipeline_version": "pose_depth_v1",
                "reference_caption_pipeline_version": "reference_caption_v1",
                "reference_caption_models": ["google/gemma-3-4b-it__google/siglip-so400m-patch14-384"],
                "teacher_embedding_pipeline_version": "teacher_embedding_v1",
                "teacher_embedding_models": [TEACHER_EMBEDDING_KEY],
                "updated_at": "2026-01-01T00:00:00+00:00",
                "videos": manifest_videos,
            }
        ),
        encoding="utf-8",
    )
    return manifest_path
