# Dataset

The training dataset consumes the existing `/opt/data/panoptic_office1_pose/` layout produced by preprocessing.

Per sample, the dataset reads:

- `background.jpg`
- `frame.jpg`
- `mhr_pose.npz`
- `camera.json`
- `detections.json`

The default pose field is `mhr_model_params`, loaded from the `.npz` file with `np.load(...)["mhr_model_params"]`.
