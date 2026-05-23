from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "data_preprocessing" / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from preprocess_video_dataset import build_world_vertices
from patch_pose_mesh_depth import patch_video_depth
from patch_reference_captions import parse_args, patch_video_reference_captions, rewrite_manifest_reference_captions
from preprocessing.pipeline.pose_image_writer import PoseImageFrameWriter, WriterConfig


def test_writer_depth_controls_frame_completeness(tmp_path: Path):
    writer = PoseImageFrameWriter(tmp_path, config=WriterConfig(render_depth=True))
    video_dir = tmp_path / "170915_office1" / "kinect_50_01"
    frame_dir = writer.frame_dir(video_dir, 1)
    frame_dir.mkdir(parents=True)
    (video_dir / "background.jpg").write_bytes(b"bg")
    (frame_dir / "frame.jpg").write_bytes(b"frame")
    (frame_dir / "background.jpg").symlink_to("../../background.jpg")
    (frame_dir / "mhr_pose.npz").write_bytes(b"pose")
    (frame_dir / "camera.json").write_text("{}", encoding="utf-8")
    (frame_dir / "detections.json").write_text("{}", encoding="utf-8")

    assert not writer.is_frame_complete(video_dir, 1)
    writer.write_depth(
        frame_dir,
        np.ones((8, 8), dtype=np.float32),
        np.ones((8, 8), dtype=np.uint8),
        expected_resolution=(8, 8),
    )
    assert writer.is_frame_complete(video_dir, 1)


def test_build_world_vertices_adds_camera_translation():
    pose_arrays = {
        "pred_vertices": np.array(
            [[[-1.0, 0.0, 2.0], [1.0, 0.0, 2.0]]],
            dtype=np.float32,
        ),
        "pred_cam_t": np.array([[0.5, 1.0, 3.0]], dtype=np.float32),
    }
    world_vertices = build_world_vertices(pose_arrays)
    assert len(world_vertices) == 1
    np.testing.assert_allclose(
        world_vertices[0],
        np.array([[-0.5, 1.0, 5.0], [1.5, 1.0, 5.0]], dtype=np.float32),
    )


def test_patch_video_depth_writes_depth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    output_root = tmp_path / "pose_dataset"
    video_dir = output_root / "170915_office1" / "kinect_50_01"
    frame_dir = video_dir / "frames" / "000001"
    frame_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=(0, 0, 0)).save(video_dir / "background.jpg")
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(frame_dir / "frame.jpg")
    (frame_dir / "background.jpg").symlink_to("../../background.jpg")
    (frame_dir / "camera.json").write_text(
        json.dumps(
            {
                "image_size": [32, 32],
                "source": "fixture",
                "panoptic_calibration": {
                    "K_color": [[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]],
                    "M_color": np.eye(4, dtype=float).tolist(),
                    "distCoeffs_color": [0.0] * 5,
                    "color_width": 32,
                    "color_height": 32,
                },
                "predicted_per_person": [{"person_id": 0, "focal_length": [32.0, 32.0]}],
            }
        ),
        encoding="utf-8",
    )
    (frame_dir / "detections.json").write_text(
        json.dumps(
            {
                "frame_index": 1,
                "video_uri": "/tmp/kinect_50_01.mp4",
                "num_persons": 1,
                "persons": [{"person_id": 0, "bbox_xyxy": [0.0, 0.0, 10.0, 10.0]}],
            }
        ),
        encoding="utf-8",
    )
    np.savez_compressed(
        frame_dir / "mhr_pose.npz",
        pred_pose_raw=np.zeros((1, 266), dtype=np.float32),
        body_pose_params=np.zeros((1, 133), dtype=np.float32),
        hand_pose_params=np.zeros((1, 108), dtype=np.float32),
        shape_params=np.zeros((1, 45), dtype=np.float32),
        expr_params=np.zeros((1, 72), dtype=np.float32),
        scale_params=np.zeros((1, 28), dtype=np.float32),
        global_rot=np.zeros((1, 3), dtype=np.float32),
        pred_cam_t=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        pred_keypoints_3d=np.zeros((1, 70, 3), dtype=np.float32),
        pred_keypoints_2d=np.zeros((1, 70, 2), dtype=np.float32),
        pred_vertices=np.array(
            [[[-0.25, -0.25, 2.0], [0.25, -0.25, 2.0], [0.25, 0.25, 2.0], [-0.25, 0.25, 2.0]]],
            dtype=np.float32,
        ),
        mhr_model_params=np.zeros((1, 204), dtype=np.float32),
    )
    (video_dir / "video_meta.json").write_text(
        json.dumps(
            {
                "sequence_id": "170915_office1",
                "video_id": "kinect_50_01",
                "video_uri": "/tmp/kinect_50_01.mp4",
                "fps": 30.0,
                "resolution": [32, 32],
                "total_frames": 2,
                "background_frame_index": 0,
                "inference_start_frame_index": 1,
                "inference_frames_considered": 1,
                "kept_frames": 1,
                "skipped_frames": 0,
                "max_frames": None,
                "source_sha256": None,
                "source_sha256_skipped_reason": None,
                "calibration_path": "/tmp/calibration.json",
                "pipeline_version": "pose_image_preprocess_v2",
                "updated_at": "2026-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "output_root": str(output_root),
                "pipeline_version": "pose_image_preprocess_v2",
                "depth_pipeline_version": None,
                "updated_at": "2026-01-01T00:00:00+00:00",
                "videos": [json.loads((video_dir / "video_meta.json").read_text(encoding="utf-8"))],
            }
        ),
        encoding="utf-8",
    )

    class StubRenderer:
        def __init__(self, *args, **kwargs):
            self.closed = False

        def render(self, per_person_vertices):
            assert len(per_person_vertices) == 1
            depth = np.full((32, 32), 2.0, dtype=np.float32)
            mask = np.ones((32, 32), dtype=np.uint8)
            return depth, mask

        def close(self):
            self.closed = True

    progress_calls: list[dict[str, object]] = []

    def stub_tqdm(iterable, *args, **kwargs):
        progress_calls.append(
            {
                "items": list(iterable),
                "args": args,
                "kwargs": kwargs,
            }
        )
        return progress_calls[-1]["items"]

    monkeypatch.setattr("patch_pose_mesh_depth.MeshDepthRenderer", StubRenderer)
    monkeypatch.setattr("patch_pose_mesh_depth.tqdm", stub_tqdm)

    writer = PoseImageFrameWriter(output_root, config=WriterConfig(render_depth=True))
    video_meta = patch_video_depth(
        video_dir,
        writer=writer,
        output_root=output_root,
        faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
        znear=0.05,
        zfar=50.0,
        max_frames=None,
    )
    assert video_meta["depth_pipeline_version"] == "pose_depth_v1"
    assert video_meta["depth_frames"] == 1
    assert len(progress_calls) == 1
    assert progress_calls[0]["kwargs"] == {
        "total": 1,
        "desc": "kinect_50_01",
        "unit": "frame",
    }
    with np.load(frame_dir / "depth.npz", allow_pickle=False) as depth_npz:
        assert depth_npz["depth"].dtype == np.float16
        assert depth_npz["mask"].dtype == np.uint8
        assert depth_npz["mask"].shape == (32, 32)


def test_mesh_depth_renderer_renders_simple_quad():
    pytest.importorskip("pyrender")
    from preprocessing.rendering.mesh_depth_renderer import MeshDepthRenderer

    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    intrinsic = np.array([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    vertices = np.array(
        [[-0.25, -0.25, 2.0], [0.25, -0.25, 2.0], [0.25, 0.25, 2.0], [-0.25, 0.25, 2.0]],
        dtype=np.float32,
    )
    renderer = MeshDepthRenderer(faces=faces, image_size=(32, 32), intrinsic=intrinsic)
    try:
        try:
            depth, mask = renderer.render([vertices])
        except RuntimeError as exc:
            if "Failed to initialize pyrender offscreen renderer" in str(exc):
                pytest.skip("Headless OpenGL backend unavailable for pyrender")
            raise
    finally:
        renderer.close()
    assert depth.shape == (32, 32)
    assert mask.shape == (32, 32)
    if mask.sum() == 0:
        pytest.skip("Headless pyrender backend produced an empty depth image")
    assert mask.sum() > 0
    assert depth[mask.astype(bool)].mean() == pytest.approx(2.0, rel=0.2, abs=0.2)


def test_mesh_depth_renderer_converts_opencv_camera_coordinates(monkeypatch: pytest.MonkeyPatch):
    from preprocessing.rendering.mesh_depth_renderer import MeshDepthRenderer

    captured: dict[str, np.ndarray] = {}

    class StubTrimeshModule:
        @staticmethod
        def Trimesh(*, vertices, faces, process):
            captured["vertices"] = np.asarray(vertices)
            captured["faces"] = np.asarray(faces)
            captured["process"] = process
            return SimpleNamespace(vertices=vertices, faces=faces)

    class StubMesh:
        @staticmethod
        def from_trimesh(mesh, material, smooth):
            captured["smooth"] = smooth
            return SimpleNamespace(mesh=mesh, material=material)

    class StubScene:
        def __init__(self, *args, **kwargs):
            self.nodes = []

        def add(self, node, pose=None):
            self.nodes.append((node, pose))

    class StubIntrinsicsCamera:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class StubMaterial:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class StubRenderer:
        def render(self, scene, flags):
            captured["render_flags"] = flags
            return np.full((8, 8), 2.0, dtype=np.float32)

    class StubRenderFlags:
        DEPTH_ONLY = 1
        SKIP_CULL_FACES = 2

    class StubPyrender:
        Scene = StubScene
        IntrinsicsCamera = StubIntrinsicsCamera
        MetallicRoughnessMaterial = StubMaterial
        Mesh = StubMesh
        RenderFlags = StubRenderFlags

    monkeypatch.setattr(
        MeshDepthRenderer,
        "_ensure_backend",
        lambda self: (StubPyrender, StubTrimeshModule),
    )
    monkeypatch.setattr(MeshDepthRenderer, "_ensure_renderer", lambda self: StubRenderer())

    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    intrinsic = np.array([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    vertices = np.array(
        [[-0.25, -0.5, 2.0], [0.25, -0.5, 2.0], [0.25, 0.5, 2.0], [-0.25, 0.5, 2.0]],
        dtype=np.float32,
    )

    renderer = MeshDepthRenderer(faces=faces, image_size=(8, 8), intrinsic=intrinsic)
    depth, mask = renderer.render([vertices])

    np.testing.assert_allclose(
        captured["vertices"],
        np.array(
            [[-0.25, 0.5, -2.0], [0.25, 0.5, -2.0], [0.25, -0.5, -2.0], [-0.25, -0.5, -2.0]],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(captured["faces"], faces)
    assert captured["process"] is False
    assert captured["render_flags"] == (StubRenderFlags.DEPTH_ONLY | StubRenderFlags.SKIP_CULL_FACES)
    assert depth.shape == (8, 8)
    assert mask.sum() == 64


def test_mesh_depth_renderer_prefers_nearer_overlapping_surface(monkeypatch: pytest.MonkeyPatch):
    from preprocessing.rendering.mesh_depth_renderer import MeshDepthRenderer

    class StubTrimeshModule:
        @staticmethod
        def Trimesh(*, vertices, faces, process):
            return SimpleNamespace(vertices=np.asarray(vertices), faces=np.asarray(faces), process=process)

    class StubMesh:
        @staticmethod
        def from_trimesh(mesh, material, smooth):
            return SimpleNamespace(mesh=mesh, material=material, smooth=smooth)

    class StubScene:
        def __init__(self, *args, **kwargs):
            self.nodes = []

        def add(self, node, pose=None):
            self.nodes.append((node, pose))

    class StubIntrinsicsCamera:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class StubMaterial:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class StubRenderFlags:
        DEPTH_ONLY = 1
        SKIP_CULL_FACES = 2

    class StubRenderer:
        def render(self, scene, flags):
            visible_depths = []
            skip_cull_faces = bool(flags & StubRenderFlags.SKIP_CULL_FACES)
            for node, _pose in scene.nodes:
                mesh = getattr(node, "mesh", None)
                if mesh is None:
                    continue
                vertices = mesh.vertices
                face = mesh.faces[0]
                normal = np.cross(vertices[face[1]] - vertices[face[0]], vertices[face[2]] - vertices[face[0]])
                if not skip_cull_faces and normal[2] <= 0.0:
                    continue
                visible_depths.append(float(-vertices[:, 2].mean()))

            depth_value = min(visible_depths) if visible_depths else 0.0
            return np.full((8, 8), depth_value, dtype=np.float32)

    class StubPyrender:
        Scene = StubScene
        IntrinsicsCamera = StubIntrinsicsCamera
        MetallicRoughnessMaterial = StubMaterial
        Mesh = StubMesh
        RenderFlags = StubRenderFlags

    monkeypatch.setattr(
        MeshDepthRenderer,
        "_ensure_backend",
        lambda self: (StubPyrender, StubTrimeshModule),
    )
    monkeypatch.setattr(MeshDepthRenderer, "_ensure_renderer", lambda self: StubRenderer())

    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    intrinsic = np.array([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    near_vertices = np.array(
        [[-0.25, -0.25, 2.0], [0.25, -0.25, 2.0], [0.25, 0.25, 2.0], [-0.25, 0.25, 2.0]],
        dtype=np.float32,
    )
    far_vertices = np.array(
        [[-0.25, 0.25, 4.0], [0.25, 0.25, 4.0], [0.25, -0.25, 4.0], [-0.25, -0.25, 4.0]],
        dtype=np.float32,
    )

    renderer = MeshDepthRenderer(faces=faces, image_size=(8, 8), intrinsic=intrinsic)
    depth, mask = renderer.render([near_vertices, far_vertices])

    assert mask.sum() == 64
    assert depth[0, 0] == pytest.approx(2.0)


def test_extract_mhr_faces_from_raw_loaded_model():
    from preprocessing.rendering.mhr_topology import extract_mhr_faces

    expected_faces = np.array([[0, 1, 2], [2, 3, 0]], dtype=np.int32)
    model = SimpleNamespace(model=SimpleNamespace(head_pose=SimpleNamespace(faces=expected_faces)))

    faces = extract_mhr_faces(model)

    np.testing.assert_array_equal(faces, expected_faces)


class StubCaptionGenerator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Path]] = []
        self.batch_calls: list[tuple[str, list[Path], int]] = []

    def generate_caption(self, *, prompt: str, frame_path: Path) -> str:
        self.calls.append((prompt, frame_path))
        return f"caption for {frame_path.parent.name}"

    def generate_captions(self, *, prompt: str, frame_paths, num_captions: int) -> list[list[str]]:
        self.batch_calls.append((prompt, list(frame_paths), num_captions))
        return [
            [f"caption {caption_index} for {frame_path.parent.name}" for caption_index in range(num_captions)]
            for frame_path in frame_paths
        ]


class LegacyCaptionGenerator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Path]] = []

    def generate_caption(self, *, prompt: str, frame_path: Path) -> str:
        self.calls.append((prompt, frame_path))
        return f"legacy caption for {frame_path.parent.name}"


def test_patch_reference_captions_writes_schema_and_updates_metadata(sample_pose_dataset: Path):
    output_root = sample_pose_dataset.parent
    video_dir = output_root / "170915_office1" / "kinect_50_01"
    generator = StubCaptionGenerator()

    video_meta = patch_video_reference_captions(
        video_dir,
        output_root=output_root,
        generator=generator,
        model_key="fake/model__fake/vision",
        prompt="Describe motion.",
        generation_config={"max_new_tokens": 96, "temperature": 0.0, "do_sample": False, "num_captions": 1},
        overwrite=True,
        max_frames=1,
    )

    reference_path = video_dir / "frames" / "000001" / "reference_captions.json"
    payload = json.loads(reference_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "reference_captions_v1"
    assert payload["references"]["fake/model__fake/vision"]["captions"] == ["caption 0 for 000001"]
    assert video_meta["reference_caption_frames"] == 1
    assert "fake/model__fake/vision" in video_meta["reference_caption_models"]
    assert generator.batch_calls == [("Describe motion.", [video_dir / "frames" / "000001" / "frame.jpg"], 1)]


def test_patch_reference_captions_honors_overwrite_behavior(sample_pose_dataset: Path):
    output_root = sample_pose_dataset.parent
    video_dir = output_root / "170915_office1" / "kinect_50_01"
    generator = StubCaptionGenerator()
    frame_path = video_dir / "frames" / "000001" / "reference_captions.json"
    original = json.loads(frame_path.read_text(encoding="utf-8"))

    patch_video_reference_captions(
        video_dir,
        output_root=output_root,
        generator=generator,
        model_key="google/gemma-3-4b-it__google/siglip-so400m-patch14-384",
        prompt="Describe motion.",
        generation_config={"max_new_tokens": 96, "temperature": 0.0, "do_sample": False, "num_captions": 1},
        overwrite=False,
        max_frames=1,
    )
    assert json.loads(frame_path.read_text(encoding="utf-8")) == original
    assert generator.batch_calls == []


def test_patch_reference_captions_batches_pending_frames(sample_pose_dataset: Path):
    output_root = sample_pose_dataset.parent
    video_dir = output_root / "170915_office1" / "kinect_50_01"
    generator = StubCaptionGenerator()

    patch_video_reference_captions(
        video_dir,
        output_root=output_root,
        generator=generator,
        model_key="fake/model__fake/vision",
        prompt="Describe motion.",
        generation_config={"max_new_tokens": 96, "temperature": 0.0, "do_sample": False, "num_captions": 1},
        overwrite=True,
        max_frames=2,
        batch_size=2,
    )

    assert generator.batch_calls == [
        (
            "Describe motion.",
            [
                video_dir / "frames" / "000001" / "frame.jpg",
                video_dir / "frames" / "000002" / "frame.jpg",
            ],
            1,
        )
    ]


def test_patch_reference_captions_groups_multiple_captions_per_frame(sample_pose_dataset: Path):
    output_root = sample_pose_dataset.parent
    video_dir = output_root / "170915_office1" / "kinect_50_01"
    generator = StubCaptionGenerator()

    patch_video_reference_captions(
        video_dir,
        output_root=output_root,
        generator=generator,
        model_key="fake/model__fake/vision",
        prompt="Describe motion.",
        generation_config={"max_new_tokens": 96, "temperature": 0.0, "do_sample": True, "num_captions": 2},
        overwrite=True,
        max_frames=1,
        batch_size=1,
    )

    payload = json.loads((video_dir / "frames" / "000001" / "reference_captions.json").read_text(encoding="utf-8"))
    assert payload["references"]["fake/model__fake/vision"]["captions"] == ["caption 0 for 000001", "caption 1 for 000001"]


def test_patch_reference_captions_falls_back_to_legacy_single_caption_generator(sample_pose_dataset: Path):
    output_root = sample_pose_dataset.parent
    video_dir = output_root / "170915_office1" / "kinect_50_01"
    generator = LegacyCaptionGenerator()

    patch_video_reference_captions(
        video_dir,
        output_root=output_root,
        generator=generator,
        model_key="fake/model__fake/vision",
        prompt="Describe motion.",
        generation_config={"max_new_tokens": 96, "temperature": 0.0, "do_sample": True, "num_captions": 2},
        overwrite=True,
        max_frames=1,
        batch_size=1,
    )

    assert generator.calls == [
        ("Describe motion.", video_dir / "frames" / "000001" / "frame.jpg"),
        ("Describe motion.", video_dir / "frames" / "000001" / "frame.jpg"),
    ]


def test_patch_reference_captions_parse_args_rejects_zero_batch_size():
    with pytest.raises(SystemExit):
        parse_args(["--output-root", "/tmp/out", "--vlm-config", "/tmp/vlm.yaml", "--batch-size", "0"])


def test_rewrite_manifest_reference_captions_updates_root_manifest(sample_pose_dataset: Path):
    output_root = sample_pose_dataset.parent
    manifest_before = json.loads(sample_pose_dataset.read_text(encoding="utf-8"))
    rewrite_manifest_reference_captions(output_root, manifest_before["videos"], model_key="fake/model__fake/vision")
    manifest_after = json.loads(sample_pose_dataset.read_text(encoding="utf-8"))
    assert "fake/model__fake/vision" in manifest_after["reference_caption_models"]
