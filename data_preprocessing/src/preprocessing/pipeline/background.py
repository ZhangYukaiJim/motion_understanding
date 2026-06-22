from __future__ import annotations

import cv2
import numpy as np


def build_mask_fill_background(
    frame_rgb: np.ndarray,
    masks: np.ndarray,
    *,
    fill: str = "median",
    dilate_pixels: int = 8,
) -> np.ndarray:
    if not isinstance(frame_rgb, np.ndarray):
        raise TypeError("frame_rgb must be a numpy.ndarray")
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(f"frame_rgb must have shape (H, W, 3), got {frame_rgb.shape}")
    if frame_rgb.dtype != np.uint8:
        raise ValueError(f"frame_rgb must have dtype uint8, got {frame_rgb.dtype}")

    mask_array = np.asarray(masks)
    if mask_array.ndim != 3:
        raise ValueError(f"masks must have shape (P, H, W), got {mask_array.shape}")
    height, width = frame_rgb.shape[:2]
    if mask_array.shape[1:] != (height, width):
        raise ValueError(
            f"masks must match frame resolution {(height, width)}, got {mask_array.shape[1:]}"
        )

    if mask_array.dtype == np.bool_:
        binary_masks = mask_array
    else:
        unique_values = np.unique(mask_array)
        if np.setdiff1d(unique_values, np.array([0, 1], dtype=unique_values.dtype)).size > 0:
            raise ValueError(f"masks must be binary, got values {unique_values.tolist()}")
        binary_masks = mask_array.astype(bool, copy=False)

    combined_mask = np.any(binary_masks, axis=0)
    if dilate_pixels > 0 and np.any(combined_mask):
        kernel_size = 2 * int(dilate_pixels) + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        combined_mask = cv2.dilate(combined_mask.astype(np.uint8), kernel, iterations=1).astype(bool)

    background = frame_rgb.copy()
    if not np.any(combined_mask):
        return background

    fill_mode = fill.strip().lower()
    if fill_mode == "median":
        replacement = _median_fill(frame_rgb, combined_mask)
        background[combined_mask] = replacement
        return background
    if fill_mode == "black":
        background[combined_mask] = 0
        return background
    if fill_mode == "blur":
        blurred = cv2.GaussianBlur(frame_rgb, ksize=(0, 0), sigmaX=5.0)
        background[combined_mask] = blurred[combined_mask]
        return background
    raise ValueError(f"Unsupported background fill mode: {fill!r}")


def _median_fill(frame_rgb: np.ndarray, combined_mask: np.ndarray) -> np.ndarray:
    visible_pixels = frame_rgb[~combined_mask]
    if visible_pixels.size == 0:
        visible_pixels = frame_rgb.reshape(-1, 3)
    median_rgb = np.median(visible_pixels, axis=0)
    return np.asarray(np.round(median_rgb), dtype=np.uint8)
