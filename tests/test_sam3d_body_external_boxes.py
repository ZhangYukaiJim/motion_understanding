from __future__ import annotations

import numpy as np
import pytest

from preprocessing.detectors.sam3d_body import REQUIRED_OUTPUT_KEYS, SAM3DBodyWrapper


def _fake_output() -> dict[str, np.ndarray]:
    output = {key: np.zeros((1,), dtype=np.float32) for key in REQUIRED_OUTPUT_KEYS}
    output["bbox"] = np.array([1.0, 2.0, 10.0, 12.0], dtype=np.float32)
    output["focal_length"] = np.array([100.0, 100.0], dtype=np.float32)
    output["pred_cam_t"] = np.zeros((3,), dtype=np.float32)
    output["pred_vertices"] = np.zeros((4, 3), dtype=np.float32)
    return output


def test_process_image_uses_external_boxes_without_running_vitdet() -> None:
    captured: dict[str, object] = {}

    class StubEstimator:
        def process_one_image(self, frame_rgb, **kwargs):
            captured["frame_shape"] = frame_rgb.shape
            captured["kwargs"] = kwargs
            return [_fake_output()]

    wrapper = object.__new__(SAM3DBodyWrapper)
    wrapper.bbox_thr = 0.5
    wrapper.nms_thr = 0.3
    wrapper.use_mask = False
    wrapper.detector_name = "vitdet"
    wrapper.require_estimated_intrinsic = False
    wrapper.use_fov_estimator = False
    wrapper._load_estimator = lambda: StubEstimator()
    wrapper._run_vitdet = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("VitDet must not run when external boxes are provided")
    )

    detections = wrapper.process_image(
        np.zeros((20, 30, 3), dtype=np.uint8),
        bboxes_xyxy=np.array([[-2.0, 2.0, 40.0, 18.0]], dtype=np.float32),
    )

    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    np.testing.assert_allclose(kwargs["bboxes"], np.array([[0.0, 2.0, 30.0, 18.0]], dtype=np.float32))
    assert len(detections) == 1
    assert detections[0].bbox_score == 1.0


def test_process_image_rejects_external_box_outside_image() -> None:
    wrapper = object.__new__(SAM3DBodyWrapper)
    wrapper.bbox_thr = 0.5
    wrapper.nms_thr = 0.3
    wrapper.use_mask = False
    wrapper.detector_name = "none"
    wrapper.require_estimated_intrinsic = False
    wrapper.use_fov_estimator = False
    wrapper._load_estimator = lambda: object()

    with pytest.raises(ValueError, match="positive area after clipping"):
        wrapper.process_image(
            np.zeros((20, 30, 3), dtype=np.uint8),
            bboxes_xyxy=np.array([[35.0, 2.0, 40.0, 18.0]], dtype=np.float32),
        )
