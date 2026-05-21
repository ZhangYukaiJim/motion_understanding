# Inference

`src/motion_understanding/inference/vlm_bridge.py` provides the runtime swap utility. It replaces a host model's `vision_model`, `vision_tower`, or `vision_encoder` with a wrapper that calls the student on `(scene_image, pose)` for vector baselines or `(scene_image, pose_depth_image)` for pose-depth students, then returns a Hugging Face-style `BaseModelOutputWithPooling`.

This keeps the student aligned with common VLM vision-tower APIs while remaining lightweight for the scaffold stage.

For pose-depth students, runtime inference must provide a `depth.npz` input or an already prepared `pose_depth_image` tensor. `scripts/predict.py` exposes this through `--depth-npz`.

Offline caption evaluation in `scripts/test.py --eval-mode caption` reuses the same `StudentVisionTower` and `TeacherVisionTower` bridge path. Native reference-caption generation instead uses the host VLM without any bridge swap and writes `reference_captions.json` artifacts into each frame directory.
