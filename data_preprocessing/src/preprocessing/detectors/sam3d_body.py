from __future__ import annotations

import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


REQUIRED_OUTPUT_KEYS = (
    "bbox",
    "focal_length",
    "pred_keypoints_3d",
    "pred_keypoints_2d",
    "pred_vertices",
    "pred_cam_t",
    "pred_pose_raw",
    "global_rot",
    "body_pose_params",
    "hand_pose_params",
    "scale_params",
    "shape_params",
    "expr_params",
    "pred_joint_coords",
    "pred_global_rots",
    "mhr_model_params",
)


@dataclass(frozen=True, slots=True)
class Sam3DCheckpointPaths:
    checkpoint_root: Path
    checkpoint_path: Path
    model_config_path: Path
    mhr_model_path: Path

    @classmethod
    def resolve(cls, checkpoint_root: str | Path) -> "Sam3DCheckpointPaths":
        root = Path(checkpoint_root).expanduser().resolve()
        if root.is_file():
            raise FileNotFoundError(
                f"checkpoint_root must be a directory, got file: {root}"
            )
        if not root.exists():
            raise FileNotFoundError(f"checkpoint_root does not exist: {root}")
        checkpoint_path = root / "model.ckpt"
        model_config_path = root / "model_config.yaml"
        mhr_model_path = root / "assets" / "mhr_model.pt"
        if not mhr_model_path.exists():
            mhr_model_path = root / "mhr_model.pt"
        missing = [
            str(path)
            for path in (checkpoint_path, model_config_path, mhr_model_path)
            if not path.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "Missing required SAM-3D-Body checkpoint files: " + ", ".join(missing)
            )
        return cls(
            checkpoint_root=root,
            checkpoint_path=checkpoint_path,
            model_config_path=model_config_path,
            mhr_model_path=mhr_model_path,
        )


@dataclass(frozen=True, slots=True)
class Sam3DDetectionResult:
    person_id: int
    output: dict[str, np.ndarray | float | int | None]

    @property
    def bbox_xyxy(self) -> np.ndarray:
        return np.asarray(self.output["bbox"], dtype=np.float32)

    @property
    def bbox_score(self) -> float:
        score = self.output.get("bbox_score")
        if score is None:
            return float("nan")
        return float(score)

    @property
    def focal_length(self) -> np.ndarray:
        return np.asarray(self.output["focal_length"], dtype=np.float32)


class SAM3DBodyWrapper:
    """Thin reusable wrapper around SAM-3D-Body inference."""

    def __init__(
        self,
        checkpoint_root: str | Path,
        *,
        repo_root: str | Path | None = None,
        device: str = "cuda",
        detector_name: str = "vitdet",
        detector_path: str | Path | None = None,
        bbox_thr: float = 0.5,
        nms_thr: float = 0.3,
        use_mask: bool = False,
    ) -> None:
        self.checkpoints = Sam3DCheckpointPaths.resolve(checkpoint_root)
        self.repo_root = self._resolve_repo_root(repo_root)
        self.sam3d_root = self.repo_root / "data_preprocessing" / "third_party" / "sam-3d-body"
        if not self.sam3d_root.exists():
            raise FileNotFoundError(
                f"SAM-3D-Body checkout not found: {self.sam3d_root}"
            )
        self.device = device
        self.detector_name = detector_name
        self.detector_path = (
            str(Path(detector_path).expanduser().resolve()) if detector_path is not None else ""
        )
        self.bbox_thr = float(bbox_thr)
        self.nms_thr = float(nms_thr)
        self.use_mask = bool(use_mask)
        self._estimator: Any | None = None

    @staticmethod
    def _resolve_repo_root(repo_root: str | Path | None) -> Path:
        if repo_root is not None:
            return Path(repo_root).expanduser().resolve()
        return Path(__file__).resolve().parents[4]

    def _ensure_import_path(self) -> None:
        sam3d_path = str(self.sam3d_root)
        if sam3d_path not in sys.path:
            sys.path.insert(0, sam3d_path)

    def _load_estimator(self) -> Any:
        if self._estimator is not None:
            return self._estimator

        self._ensure_import_path()
        sam_module = importlib.import_module("sam_3d_body")
        build_models = importlib.import_module("sam_3d_body.build_models")
        detector_module = importlib.import_module("tools.build_detector")

        model, model_cfg = build_models.load_sam_3d_body(
            checkpoint_path=str(self.checkpoints.checkpoint_path),
            device=self.device,
            mhr_path=str(self.checkpoints.mhr_model_path),
        )
        human_detector = detector_module.HumanDetector(
            name=self.detector_name,
            device=self.device,
            path=self.detector_path,
        )
        self._estimator = sam_module.SAM3DBodyEstimator(
            sam_3d_body_model=model,
            model_cfg=model_cfg,
            human_detector=human_detector,
            human_segmentor=None,
            fov_estimator=None,
        )
        return self._estimator

    @staticmethod
    def _normalize_cam_int(intrinsic: np.ndarray | None) -> Any:
        if intrinsic is None:
            return None
        intrinsic_array = np.asarray(intrinsic, dtype=np.float32)
        if intrinsic_array.shape != (3, 3):
            raise ValueError(
                f"Expected intrinsic matrix with shape (3, 3), got {intrinsic_array.shape}"
            )
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "torch is required to pass explicit camera intrinsics to SAM-3D-Body"
            ) from exc
        return torch.from_numpy(intrinsic_array[None, ...])

    @staticmethod
    def _to_numpy(value: Any) -> np.ndarray | None:
        if value is None:
            return None
        if isinstance(value, np.ndarray):
            return value
        return np.asarray(value)

    @staticmethod
    def _normalize_boxes_and_scores(
        boxes: np.ndarray,
        scores: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        boxes_array = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if boxes_array.shape[0] == 0:
            return boxes_array, None if scores is None else np.asarray(scores, dtype=np.float32).reshape(-1)

        order = np.lexsort(
            (boxes_array[:, 3], boxes_array[:, 2], boxes_array[:, 1], boxes_array[:, 0])
        )
        boxes_array = boxes_array[order]
        if scores is None:
            return boxes_array, None
        scores_array = np.asarray(scores, dtype=np.float32).reshape(-1)
        if scores_array.shape[0] != boxes_array.shape[0]:
            raise ValueError(
                f"bbox scores count {scores_array.shape[0]} does not match boxes count {boxes_array.shape[0]}"
            )
        return boxes_array, scores_array[order]

    def _run_vitdet(
        self,
        estimator: Any,
        frame_rgb: np.ndarray,
        *,
        bbox_thr: float,
        nms_thr: float,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        import torch
        import detectron2.data.transforms as T
        import torchvision.ops

        detector = estimator.detector.detector

        img_bgr = frame_rgb[:, :, ::-1].copy()
        height, width = img_bgr.shape[:2]
        image_size = 1024
        transforms = T.ResizeShortestEdge(short_edge_length=image_size, max_size=image_size)
        img_transformed = transforms(T.AugInput(img_bgr)).apply_image(img_bgr)
        img_transformed = torch.as_tensor(img_transformed.astype("float32").transpose(2, 0, 1))
        inputs = {"image": img_transformed, "height": height, "width": width}

        with torch.no_grad():
            det_out = detector([inputs])

        det_instances = det_out[0]["instances"]
        valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > bbox_thr)
        if valid_idx.sum() == 0:
            empty_boxes = np.empty((0, 4), dtype=np.float32)
            empty_scores = np.empty((0,), dtype=np.float32)
            return empty_boxes, empty_scores

        boxes = det_instances.pred_boxes.tensor[valid_idx].detach().cpu().numpy()
        scores = det_instances.scores[valid_idx].detach().cpu().numpy()

        if nms_thr < 1.0 and boxes.shape[0] > 1:
            keep = torchvision.ops.nms(
                torch.as_tensor(boxes, dtype=torch.float32),
                torch.as_tensor(scores, dtype=torch.float32),
                float(nms_thr),
            ).detach().cpu().numpy()
            boxes = boxes[keep]
            scores = scores[keep]

        return self._normalize_boxes_and_scores(boxes, scores)

    @staticmethod
    def stack_pose_arrays(
        detections: list[Sam3DDetectionResult],
    ) -> dict[str, np.ndarray]:
        if not detections:
            raise ValueError("Cannot stack pose arrays for an empty detection list")

        keys = [
            "pred_pose_raw",
            "body_pose_params",
            "hand_pose_params",
            "shape_params",
            "expr_params",
            "scale_params",
            "global_rot",
            "pred_cam_t",
            "pred_keypoints_3d",
            "pred_keypoints_2d",
            "mhr_model_params",
            "bbox",
            "focal_length",
            "pred_vertices",
            "pred_joint_coords",
            "pred_global_rots",
        ]
        stacked: dict[str, np.ndarray] = {}
        for key in keys:
            values = [detection.output.get(key) for detection in detections]
            if any(value is None for value in values):
                continue
            arrays = [np.asarray(value) for value in values]
            if any(array.dtype == np.dtype("O") for array in arrays):
                raise ValueError(f"SAM-3D-Body field {key} produced object arrays")
            stacked[key] = np.stack(arrays, axis=0)
        return stacked

    def process_image(
        self,
        frame_rgb: np.ndarray,
        *,
        intrinsic: np.ndarray | None = None,
        bbox_thr: float | None = None,
        nms_thr: float | None = None,
        use_mask: bool | None = None,
    ) -> list[Sam3DDetectionResult]:
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
            raise ValueError(
                f"Expected RGB image with shape (H, W, 3), got {frame_rgb.shape}"
            )
        if frame_rgb.dtype != np.uint8:
            frame_rgb = frame_rgb.astype(np.uint8, copy=False)

        estimator = self._load_estimator()
        resolved_bbox_thr = float(self.bbox_thr if bbox_thr is None else bbox_thr)
        resolved_nms_thr = float(self.nms_thr if nms_thr is None else nms_thr)
        resolved_use_mask = self.use_mask if use_mask is None else bool(use_mask)
        bbox_scores: np.ndarray | None = None
        process_kwargs: dict[str, Any] = {
            "cam_int": self._normalize_cam_int(intrinsic),
            "bbox_thr": resolved_bbox_thr,
            "nms_thr": resolved_nms_thr,
            "use_mask": resolved_use_mask,
        }

        if self.detector_name == "vitdet":
            boxes, bbox_scores = self._run_vitdet(
                estimator,
                frame_rgb,
                bbox_thr=resolved_bbox_thr,
                nms_thr=resolved_nms_thr,
            )
            if boxes.shape[0] == 0:
                return []
            process_kwargs["bboxes"] = boxes

        outputs = estimator.process_one_image(frame_rgb, **process_kwargs)

        if bbox_scores is not None and len(outputs) != int(bbox_scores.shape[0]):
            raise ValueError(
                f"SAM-3D-Body outputs count {len(outputs)} does not match vitdet boxes {bbox_scores.shape[0]}"
            )

        results: list[Sam3DDetectionResult] = []
        for person_id, raw_output in enumerate(outputs):
            normalized: dict[str, np.ndarray | float | int | None] = {}
            missing = [key for key in REQUIRED_OUTPUT_KEYS if key not in raw_output]
            if missing:
                raise KeyError(
                    f"SAM-3D-Body output for person {person_id} is missing keys: {missing}"
                )
            for key, value in raw_output.items():
                if key == "mask":
                    continue
                if key == "bbox_score":
                    normalized[key] = float(value)
                    continue
                normalized[key] = self._to_numpy(value)
            if bbox_scores is not None:
                normalized["bbox_score"] = float(bbox_scores[person_id])
            results.append(Sam3DDetectionResult(person_id=person_id, output=normalized))
        return results

    @staticmethod
    def build_detection_record(
        detections: list[Sam3DDetectionResult],
        *,
        frame_index: int,
        video_uri: str,
    ) -> dict[str, Any]:
        persons: list[dict[str, Any]] = []
        for detection in detections:
            bbox = detection.bbox_xyxy.astype(float).tolist()
            person: dict[str, Any] = {
                "person_id": detection.person_id,
                "bbox_xyxy": bbox,
            }
            score = detection.output.get("bbox_score")
            if score is not None:
                person["bbox_score"] = float(score)
            persons.append(person)
        return {
            "frame_index": int(frame_index),
            "video_uri": video_uri,
            "num_persons": len(persons),
            "persons": persons,
        }

    @staticmethod
    def build_camera_block(
        detections: list[Sam3DDetectionResult],
        *,
        image_size: tuple[int, int],
        intrinsic: np.ndarray | None = None,
        panoptic_calibration: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        predicted_per_person: list[dict[str, Any]] = []
        for detection in detections:
            focal_length = np.asarray(detection.output["focal_length"], dtype=np.float32)
            predicted_per_person.append(
                {
                    "person_id": detection.person_id,
                    "focal_length": focal_length.astype(float).tolist(),
                }
            )

        focal = None
        if detections:
            focal = np.asarray(detections[0].output["focal_length"], dtype=np.float32)
            if focal.ndim == 0:
                focal = np.array([float(focal), float(focal)], dtype=np.float32)
            elif focal.shape == (1,):
                focal = np.repeat(focal, 2)
        if intrinsic is None and focal is not None:
            width, height = image_size
            intrinsic = np.array(
                [[focal[0], 0.0, width / 2.0], [0.0, focal[-1], height / 2.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
        if intrinsic is not None:
            intrinsic = np.asarray(intrinsic, dtype=np.float32)
            if intrinsic.shape != (3, 3):
                raise ValueError(
                    f"Expected intrinsic matrix with shape (3, 3), got {intrinsic.shape}"
                )
            focal = np.array([intrinsic[0, 0], intrinsic[1, 1]], dtype=np.float32)

        block: dict[str, Any] = {
            "image_size": [int(image_size[0]), int(image_size[1])],
            "source": "sam3d_body_provided_intrinsic" if intrinsic is not None else "sam3d_body_predicted",
            "predicted_per_person": predicted_per_person,
        }
        if intrinsic is not None:
            block["intrinsic"] = intrinsic.astype(float).tolist()
            block["focal_length"] = focal.astype(float).tolist()
        if panoptic_calibration is not None:
            block["panoptic_calibration"] = json.loads(json.dumps(panoptic_calibration))
        return block
