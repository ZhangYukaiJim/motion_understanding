# Dataset

The training dataset consumes the existing `/opt/data/panoptic_office1_pose/` layout produced by preprocessing.

Per sample, the dataset reads:

- `background.jpg`
- `frame.jpg`
- `mhr_pose.npz`
- `depth.npz` when `load_depth: true`
- `camera.json`
- `detections.json`

The default pose field is `mhr_model_params`, loaded from the `.npz` file with `np.load(...)['mhr_model_params']`.

When depth loading is enabled, the dataset also emits:

- `depth_image`: raw depth map as `[1, H, W]`
- `depth_mask`: body coverage mask as `[1, H, W]`
- `pose_depth_image`: model-ready stacked channels, by default `[normalized_depth, mask]` with shape `[2, H, W]`

`normalized_depth` is clamped to `depth_max_meters`, divided by that maximum, and masked so uncovered pixels stay at zero.
