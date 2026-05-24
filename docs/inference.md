# Inference

`src/motion_understanding/inference/vlm_bridge.py` provides the runtime swap utility. It replaces a host model's `vision_model`, `vision_tower`, or `vision_encoder` with a wrapper that calls the student on `(scene_image, pose)` for vector baselines or `(scene_image, pose_depth_image)` for pose-depth students, then returns a Hugging Face-style `BaseModelOutputWithPooling`.

This keeps the student aligned with common VLM vision-tower APIs while remaining lightweight for the scaffold stage.

For pose-depth students, runtime inference must provide a `depth.npz` input or an already prepared `pose_depth_image` tensor. `scripts/predict.py` exposes this through `--depth-npz`.

Offline caption evaluation in `scripts/test.py --eval-mode caption` reuses the same `StudentVisionTower` and `TeacherVisionTower` bridge path. Native reference-caption generation instead uses the host VLM without any bridge swap and writes `reference_captions.json` artifacts into each frame directory.

`scripts/predict.py` now exposes both single-sample embedding prediction and single-sample caption generation:

```bash
uv run python scripts/predict.py \
  --config configs/experiment/pose_image_distillation_v1.yaml \
  --scene-image /path/to/background.jpg \
  --pose-npz /path/to/mhr_pose.npz
```

The default `--predict-mode embedding` keeps the previous shape output:

```json
{
  "predict_mode": "embedding",
  "last_hidden_state_shape": [1, 729, 1152],
  "pooler_output_shape": [1, 1152]
}
```

For end-to-end caption generation with the real VLM host, use:

```bash
uv run python scripts/predict.py \
  --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml \
  --checkpoint outputs/.../last.ckpt \
  --scene-image /opt/data/.../background.jpg \
  --pose-npz /opt/data/.../mhr_pose.npz \
  --depth-npz /opt/data/.../depth.npz \
  --predict-mode caption \
  --caption-mode student_swap \
  --eval-device cuda \
  --vlm-device auto
```

Caption mode supports:

- `--caption-mode student_swap`: use the student bridge and default `--host-image` to `--scene-image`
- `--caption-mode native`: bypass the bridge and caption `--host-image` directly
- `--prompt`: override the experiment caption prompt for a single request
- `--output`: save the JSON result to disk in addition to printing it

Device semantics intentionally match `scripts/test.py`:

- `--eval-device` controls student and tensor placement
- `--vlm-device` controls the host VLM Transformers placement
- deprecated `--device` aliases only to `--eval-device`
