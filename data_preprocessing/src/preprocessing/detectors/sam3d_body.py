from __future__ import annotations

import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image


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

    @property
    def mask(self) -> np.ndarray | None:
        value = self.output.get("mask")
        if value is None:
            return None
        return np.asarray(value)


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
        segmentor_name: str | None = None,
        segmentor_path: str | Path | None = None,
        mask_match_iou_thresh: float = 0.1,
        missing_mask_policy: str = "skip_person",
        segmentor_score_threshold: float = 0.5,
        use_fov_estimator: bool = False,
        fov_estimator_name: str = "moge2",
        fov_estimator_path: str | Path | None = None,
        require_estimated_intrinsic: bool = False,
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
        self.segmentor_name = segmentor_name
        self.segmentor_path = self._normalize_optional_path(segmentor_path)
        self.mask_match_iou_thresh = float(mask_match_iou_thresh)
        self.missing_mask_policy = missing_mask_policy
        self.segmentor_score_threshold = float(segmentor_score_threshold)
        self.use_fov_estimator = bool(use_fov_estimator)
        self.fov_estimator_name = fov_estimator_name
        self.fov_estimator_path = self._normalize_optional_path(fov_estimator_path)
        self.require_estimated_intrinsic = bool(require_estimated_intrinsic)
        if self.missing_mask_policy not in {"skip_person", "error"}:
            raise ValueError(
                "missing_mask_policy must be 'skip_person' or 'error', "
                f"got {self.missing_mask_policy!r}"
            )
        if not 0.0 <= self.segmentor_score_threshold <= 1.0:
            raise ValueError(
                f"segmentor_score_threshold must be in [0, 1], got {self.segmentor_score_threshold}"
            )
        self._estimator: Any | None = None
        self._human_segmentor: Any | None = None
        self._fov_estimator: Any | None = None

    @staticmethod
    def _resolve_repo_root(repo_root: str | Path | None) -> Path:
        if repo_root is not None:
            return Path(repo_root).expanduser().resolve()
        return Path(__file__).resolve().parents[4]

    def _ensure_import_path(self) -> None:
        sam3d_path = str(self.sam3d_root)
        if sam3d_path not in sys.path:
            sys.path.insert(0, sam3d_path)

    @staticmethod
    def _normalize_optional_path(path: str | Path | None) -> str:
        if path is None:
            return ""
        return str(Path(path).expanduser().resolve())

    def _build_human_segmentor(self) -> Any | None:
        if not self.use_mask or not self.segmentor_name:
            return None
        if self._human_segmentor is not None:
            return self._human_segmentor

        self._ensure_import_path()
        try:
            sam_builder = importlib.import_module("tools.build_sam")
            self._human_segmentor = sam_builder.HumanSegmentor(
                name=self.segmentor_name,
                device=self.device,
                path=self.segmentor_path,
            )
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"Failed to import SAM segmentor dependencies for {self.segmentor_name!r}: {exc}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize SAM segmentor {self.segmentor_name!r}: {exc}") from exc
        return self._human_segmentor

    def _build_fov_estimator(self) -> Any | None:
        if not self.use_fov_estimator:
            return None
        if self._fov_estimator is not None:
            return self._fov_estimator

        self._ensure_import_path()
        try:
            fov_builder = importlib.import_module("tools.build_fov_estimator")
            self._fov_estimator = fov_builder.FOVEstimator(
                name=self.fov_estimator_name,
                device=self.device,
                path=self.fov_estimator_path,
            )
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.startswith("moge"):
                raise RuntimeError(
                    "MoGe2 is required for person-in-context preprocessing because heuristic intrinsics are disabled. "
                    "Install the `moge` package in the preprocessing environment."
                ) from exc
            raise RuntimeError(
                f"Failed to import FOV estimator dependencies for {self.fov_estimator_name!r}: {exc}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize FOV estimator {self.fov_estimator_name!r}: {exc}"
            ) from exc
        return self._fov_estimator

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
        human_detector = None
        if self.detector_name not in {"", "none"}:
            human_detector = detector_module.HumanDetector(
                name=self.detector_name,
                device=self.device,
                path=self.detector_path,
            )
        human_segmentor = self._build_human_segmentor()
        fov_estimator = self._build_fov_estimator()
        self._estimator = sam_module.SAM3DBodyEstimator(
            sam_3d_body_model=model,
            model_cfg=model_cfg,
            human_detector=human_detector,
            human_segmentor=human_segmentor,
            fov_estimator=fov_estimator,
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
        if hasattr(value, "detach") and hasattr(value, "cpu"):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def estimate_intrinsic(self, frame_rgb: np.ndarray) -> np.ndarray:
        if not self.use_fov_estimator:
            raise RuntimeError(
                "MoGe2 is required for person-in-context preprocessing because heuristic intrinsics are disabled. "
                "Initialize SAM3DBodyWrapper with use_fov_estimator=True."
            )
        try:
            estimator = self._build_fov_estimator()
            if estimator is None:
                raise RuntimeError("FOV estimator was not initialized")
            cam_int = estimator.get_cam_intrinsics(frame_rgb)
        except ModuleNotFoundError as exc:
            if (exc.name and exc.name.startswith("moge")) or "moge" in str(exc).lower():
                raise RuntimeError(
                    "MoGe2 is required for person-in-context preprocessing because heuristic intrinsics are disabled. "
                    "Install the `moge` package in the preprocessing environment."
                ) from exc
            raise

        intrinsic = self._to_numpy(cam_int)
        if intrinsic is None:
            raise RuntimeError("FOV estimator returned no intrinsics")
        if intrinsic.shape == (1, 3, 3):
            intrinsic = intrinsic[0]
        if intrinsic.shape != (3, 3):
            raise ValueError(
                f"Expected estimated intrinsic matrix with shape (3, 3), got {intrinsic.shape}"
            )
        return np.asarray(intrinsic, dtype=np.float32)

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
    def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
        if boxes_a.size == 0 or boxes_b.size == 0:
            return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

        xa1, ya1, xa2, ya2 = boxes_a[:, 0], boxes_a[:, 1], boxes_a[:, 2], boxes_a[:, 3]
        xb1, yb1, xb2, yb2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

        inter_x1 = np.maximum(xa1[:, None], xb1[None, :])
        inter_y1 = np.maximum(ya1[:, None], yb1[None, :])
        inter_x2 = np.minimum(xa2[:, None], xb2[None, :])
        inter_y2 = np.minimum(ya2[:, None], yb2[None, :])

        inter_w = np.clip(inter_x2 - inter_x1, a_min=0.0, a_max=None)
        inter_h = np.clip(inter_y2 - inter_y1, a_min=0.0, a_max=None)
        inter_area = inter_w * inter_h

        area_a = np.clip(xa2 - xa1, a_min=0.0, a_max=None) * np.clip(ya2 - ya1, a_min=0.0, a_max=None)
        area_b = np.clip(xb2 - xb1, a_min=0.0, a_max=None) * np.clip(yb2 - yb1, a_min=0.0, a_max=None)
        union = area_a[:, None] + area_b[None, :] - inter_area
        return np.where(union > 0.0, inter_area / union, 0.0).astype(np.float32)

    def _run_sam3_segmentor(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.segmentor_name != "sam3":
            raise NotImplementedError(
                "Explicit mask matching is currently implemented only for segmentor_name='sam3'"
            )
        segmentor = self._build_human_segmentor()
        if segmentor is None:
            raise RuntimeError("SAM3 segmentor is required when use_mask=True")

        image = Image.fromarray(frame_rgb.astype(np.uint8, copy=False), mode="RGB")
        predictor = segmentor.sam
        inference_state = predictor.set_image(image)
        output = predictor.set_text_prompt(state=inference_state, prompt="person")

        masks = self._to_numpy(output.get("masks"))
        boxes = self._to_numpy(output.get("boxes"))
        scores = self._to_numpy(output.get("scores"))
        if masks is None or boxes is None or scores is None:
            raise RuntimeError("SAM3 segmentor did not return masks, boxes, and scores")

        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        masks = np.asarray(masks)
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        elif masks.ndim == 4 and masks.shape[-1] == 1:
            masks = masks[..., 0]
        if masks.ndim != 3:
            raise ValueError(f"SAM3 masks must have rank 3 after squeeze, got {masks.shape}")

        confident = scores > self.segmentor_score_threshold
        if confident.shape[0] != boxes.shape[0] or confident.shape[0] != masks.shape[0]:
            raise ValueError(
                "SAM3 output counts do not align: "
                f"masks={masks.shape[0]}, boxes={boxes.shape[0]}, scores={scores.shape[0]}"
            )
        return (
            boxes[confident],
            (masks[confident] > 0).astype(np.uint8),
            scores[confident],
        )

    def predict_person_masks(self, frame_rgb: np.ndarray) -> dict[str, np.ndarray]:
        """Return confident raw SAM3 person masks before VitDet matching."""
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image with shape (H, W, 3), got {frame_rgb.shape}")
        if frame_rgb.dtype != np.uint8:
            frame_rgb = frame_rgb.astype(np.uint8, copy=False)
        boxes, masks, scores = self._run_sam3_segmentor(frame_rgb)
        union_mask = (
            np.any(masks > 0, axis=0).astype(np.uint8)
            if masks.shape[0] > 0
            else np.zeros(frame_rgb.shape[:2], dtype=np.uint8)
        )
        return {
            "masks": masks.astype(np.uint8, copy=False),
            "union_mask": union_mask,
            "boxes_xyxy": boxes.astype(np.float32, copy=False),
            "scores": scores.astype(np.float32, copy=False),
        }

    def _match_sam3_masks_to_boxes(
        self,
        frame_rgb: np.ndarray,
        vitdet_boxes: np.ndarray,
        vitdet_scores: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
        sam_boxes, sam_masks, sam_scores = self._run_sam3_segmentor(frame_rgb)
        if sam_boxes.shape[0] == 0:
            if self.missing_mask_policy == "error":
                raise RuntimeError("SAM3 produced no person masks for the current image")
            empty_boxes = np.empty((0, 4), dtype=np.float32)
            empty_scores = None if vitdet_scores is None else np.empty((0,), dtype=np.float32)
            empty_masks = np.empty((0, frame_rgb.shape[0], frame_rgb.shape[1]), dtype=np.uint8)
            return empty_boxes, empty_scores, empty_masks, np.empty((0,), dtype=np.float32)

        ious = self._compute_iou_matrix(vitdet_boxes, sam_boxes)
        used_sam: set[int] = set()
        kept_box_indices: list[int] = []
        kept_masks: list[np.ndarray] = []
        kept_mask_scores: list[float] = []

        for vitdet_index in range(vitdet_boxes.shape[0]):
            best_index = -1
            best_iou = -1.0
            for sam_index in range(sam_boxes.shape[0]):
                if sam_index in used_sam:
                    continue
                iou = float(ious[vitdet_index, sam_index])
                if iou > best_iou:
                    best_iou = iou
                    best_index = sam_index
            if best_index < 0 or best_iou < self.mask_match_iou_thresh:
                if self.missing_mask_policy == "error":
                    raise RuntimeError(
                        f"No SAM3 mask matched VitDet box {vitdet_index} above IoU threshold {self.mask_match_iou_thresh}"
                    )
                continue
            used_sam.add(best_index)
            kept_box_indices.append(vitdet_index)
            kept_masks.append(sam_masks[best_index].astype(np.uint8, copy=False))
            kept_mask_scores.append(float(sam_scores[best_index]))

        if not kept_box_indices:
            empty_boxes = np.empty((0, 4), dtype=np.float32)
            empty_scores = None if vitdet_scores is None else np.empty((0,), dtype=np.float32)
            empty_masks = np.empty((0, frame_rgb.shape[0], frame_rgb.shape[1]), dtype=np.uint8)
            return empty_boxes, empty_scores, empty_masks, np.empty((0,), dtype=np.float32)

        filtered_boxes = vitdet_boxes[np.asarray(kept_box_indices, dtype=np.int64)]
        filtered_scores = None
        if vitdet_scores is not None:
            filtered_scores = vitdet_scores[np.asarray(kept_box_indices, dtype=np.int64)]
        return (
            np.asarray(filtered_boxes, dtype=np.float32),
            filtered_scores,
            np.stack(kept_masks, axis=0).astype(np.uint8, copy=False),
            np.asarray(kept_mask_scores, dtype=np.float32),
        )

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

    @staticmethod
    def stack_masks(
        detections: list[Sam3DDetectionResult],
        *,
        image_size: tuple[int, int],
    ) -> dict[str, np.ndarray]:
        if not detections:
            raise ValueError("Cannot stack masks for an empty detection list")

        width, height = image_size
        masks: list[np.ndarray] = []
        boxes_xyxy: list[np.ndarray] = []
        scores: list[float] = []
        for detection in detections:
            mask = detection.mask
            if mask is None:
                raise KeyError(f"Detection {detection.person_id} is missing mask output")
            mask_array = np.asarray(mask)
            if mask_array.ndim == 3 and mask_array.shape[-1] == 1:
                mask_array = mask_array[..., 0]
            if mask_array.shape != (height, width):
                raise ValueError(
                    f"Detection mask for person {detection.person_id} must have shape {(height, width)}, got {mask_array.shape}"
                )
            masks.append((mask_array > 0).astype(np.uint8))
            boxes_xyxy.append(detection.bbox_xyxy.astype(np.float32))
            score = detection.output.get("mask_score", detection.output.get("bbox_score"))
            scores.append(float("nan") if score is None else float(score))
        return {
            "masks": np.stack(masks, axis=0).astype(np.uint8, copy=False),
            "boxes_xyxy": np.stack(boxes_xyxy, axis=0).astype(np.float32, copy=False),
            "scores": np.asarray(scores, dtype=np.float32),
        }

    def process_image(
        self,
        frame_rgb: np.ndarray,
        *,
        intrinsic: np.ndarray | None = None,
        bboxes_xyxy: np.ndarray | None = None,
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
        resolved_intrinsic = intrinsic
        if resolved_intrinsic is None and (self.require_estimated_intrinsic or self.use_fov_estimator):
            resolved_intrinsic = self.estimate_intrinsic(frame_rgb)
        elif resolved_intrinsic is None and self.require_estimated_intrinsic:
            raise RuntimeError(
                "Estimated intrinsics were required but no explicit intrinsic was provided and no FOV estimator is configured"
            )

        bbox_scores: np.ndarray | None = None
        mask_scores: np.ndarray | None = None
        process_kwargs: dict[str, Any] = {
            "cam_int": self._normalize_cam_int(resolved_intrinsic),
            "bbox_thr": resolved_bbox_thr,
            "nms_thr": resolved_nms_thr,
            "use_mask": resolved_use_mask,
        }

        if bboxes_xyxy is not None:
            boxes = np.asarray(bboxes_xyxy, dtype=np.float32).reshape(-1, 4)
            if boxes.shape[0] == 0:
                return []
            if not np.isfinite(boxes).all():
                raise ValueError("bboxes_xyxy must contain only finite values")
            if np.any(boxes[:, 2] <= boxes[:, 0]) or np.any(boxes[:, 3] <= boxes[:, 1]):
                raise ValueError(f"bboxes_xyxy must contain positive-area boxes, got {boxes.tolist()}")
            height, width = frame_rgb.shape[:2]
            boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0.0, float(width))
            boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0.0, float(height))
            if np.any(boxes[:, 2] <= boxes[:, 0]) or np.any(boxes[:, 3] <= boxes[:, 1]):
                raise ValueError(
                    "bboxes_xyxy must overlap the image with positive area after clipping, "
                    f"got {boxes.tolist()}"
                )
            bbox_scores = np.ones((boxes.shape[0],), dtype=np.float32)
            if resolved_use_mask:
                boxes, bbox_scores, matched_masks, mask_scores = self._match_sam3_masks_to_boxes(
                    frame_rgb,
                    boxes,
                    bbox_scores,
                )
                if boxes.shape[0] == 0:
                    return []
                process_kwargs["masks"] = matched_masks
            process_kwargs["bboxes"] = boxes
        elif self.detector_name == "vitdet":
            boxes, bbox_scores = self._run_vitdet(
                estimator,
                frame_rgb,
                bbox_thr=resolved_bbox_thr,
                nms_thr=resolved_nms_thr,
            )
            if boxes.shape[0] == 0:
                return []
            if resolved_use_mask:
                boxes, bbox_scores, matched_masks, mask_scores = self._match_sam3_masks_to_boxes(
                    frame_rgb,
                    boxes,
                    bbox_scores,
                )
                if boxes.shape[0] == 0:
                    return []
                process_kwargs["masks"] = matched_masks
            process_kwargs["bboxes"] = boxes

        outputs = estimator.process_one_image(frame_rgb, **process_kwargs)

        if bbox_scores is not None and len(outputs) != int(bbox_scores.shape[0]):
            raise ValueError(
                f"SAM-3D-Body outputs count {len(outputs)} does not match input boxes {bbox_scores.shape[0]}"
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
                if key == "bbox_score":
                    normalized[key] = float(value)
                    continue
                numpy_value = self._to_numpy(value)
                if key == "mask" and numpy_value is not None:
                    if numpy_value.ndim == 3 and numpy_value.shape[-1] == 1:
                        numpy_value = numpy_value[..., 0]
                    numpy_value = (numpy_value > 0).astype(np.uint8)
                normalized[key] = numpy_value
            if bbox_scores is not None:
                normalized["bbox_score"] = float(bbox_scores[person_id])
            if mask_scores is not None:
                normalized["mask_score"] = float(mask_scores[person_id])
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
        source: str | None = None,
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
            "source": (
                source
                if source is not None
                else ("sam3d_body_provided_intrinsic" if intrinsic is not None else "sam3d_body_predicted")
            ),
            "predicted_per_person": predicted_per_person,
        }
        if intrinsic is not None:
            block["intrinsic"] = intrinsic.astype(float).tolist()
            block["focal_length"] = focal.astype(float).tolist()
        if panoptic_calibration is not None:
            block["panoptic_calibration"] = json.loads(json.dumps(panoptic_calibration))
        return block
