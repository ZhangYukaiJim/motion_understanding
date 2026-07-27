# Inference

`src/motion_understanding/inference/vlm_bridge.py` provides the runtime swap utility. It replaces a host model's `vision_model`, `vision_tower`, or `vision_encoder` with a wrapper that calls the student on `(scene_image, pose)` for vector baselines or `(scene_image, pose_depth_image)` for pose-depth students, then returns a Hugging Face-style `BaseModelOutputWithPooling`.

This keeps the student aligned with common VLM vision-tower APIs while remaining lightweight for the scaffold stage.

For pose-depth students, runtime inference must provide a `depth.npz` input or an already prepared `pose_depth_image` tensor. `scripts/predict.py` exposes this through `--depth-npz`.

Offline caption evaluation in `scripts/test.py --eval-mode caption` reuses the same `StudentVisionTower` and `TeacherVisionTower` bridge path. For `native`, `teacher_swap`, and `student_swap`, it forces `person_selection: primary` so each retained frame contributes exactly one record and `--max-samples` counts frames rather than person instances. Native reference-caption generation instead uses the host VLM without any bridge swap and writes `reference_captions.json` artifacts into each frame directory.

Training-time caption evaluation in `scripts/train.py` reuses the same evaluator stack through a validation callback. When `caption_eval.train_validation.enabled: true`, the callback rebuilds the validation split with `person_selection: primary` and `load_reference_captions=True`, selects its fixed subset from those frame representatives, logs aggregate metrics under `val_caption/...`, and optionally writes per-epoch JSONL and metrics JSON artifacts. The regular validation dataset and default `val/loss` checkpoint monitor remain unchanged.

For scored dataset evaluation, the experiment `caption_eval.prompt` is the generation prompt and must match the stored reference prompt exactly after `.strip()`. Missing or mismatched prompts fail before host generation so captions from different pseudo-reference tasks are not silently compared. `primary` retains `person_index: 0`; vector-pose students therefore provide only the primary pose even when a holistic prompt asks about all visible people.

Embedding validation frequency is controlled separately by Lightning trainer config. In the current default trainer config, `check_val_every_n_epoch: null` and `val_check_interval: 500` make the standard validation loop run every 500 training batches.

`scripts/predict.py` now exposes embedding prediction, single-sample caption generation, and multi-frame video caption generation:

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

Single-sample input requirements are mode-dependent:

- `--predict-mode embedding` requires `--scene-image` and `--pose-npz`
- `--predict-mode caption --caption-mode student_swap` requires `--scene-image` and `--pose-npz`
- `--predict-mode caption --caption-mode native` requires `--host-image` or falls back to `--scene-image`

Native video-caption uses the original preprocessed `frame.jpg` images from a `frames/` directory:

```bash
uv run python scripts/predict.py \
  --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml \
  --predict-mode video-caption \
  --caption-mode native \
  --frames-dir /opt/data/panoptic_office1_pose/170915_office1/kinect_50_07/frames \
  --frame-glob "*/frame.jpg" \
  --start-frame 1190 \
  --max-frames 16 \
  --frame-stride 1 \
  --vlm-device auto \
  --prompt "Describe the person's action across these frames in one short sentence."
```

Expected frame layout:

```text
/opt/data/panoptic_office1_pose/170915_office1/kinect_50_07/frames/
├── 001197/frame.jpg
├── 001198/frame.jpg
└── ...
```

Frame selection semantics:

- `frames_dir.glob(frame_glob)` discovers candidate images
- numeric parent directory names determine frame order when available
- `--start-frame` keeps frames with `frame_index >= start_frame`
- `--frame-stride` applies over the filtered sorted frame list, not the raw frame ids
- `--max-frames 16` is the recommended initial cap based on the local Gemma3 validation

Student-swap video-caption uses one Gemma3 prompt with one image placeholder per selected frame. The placeholder images come from each frame directory's `background.jpg`, while the patched student bridge supplies the actual image features derived from per-frame motion artifacts:

```bash
uv run python scripts/predict.py \
  --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml \
  --checkpoint outputs/.../last.ckpt \
  --predict-mode video-caption \
  --caption-mode student_swap \
  --frames-dir /opt/data/panoptic_office1_pose/170915_office1/kinect_50_07/frames \
  --frame-glob "*/frame.jpg" \
  --start-frame 1190 \
  --max-frames 16 \
  --frame-stride 1 \
  --eval-device cuda \
  --vlm-device auto \
  --prompt "Describe the person's action across these frames in one short sentence."
```

For each selected frame directory, `student_swap` expects:

- `background.jpg`
- `mhr_pose.npz`
- `depth.npz` only when the loaded student requires pose-depth inputs

The output JSON records `placeholder_image_paths`, `pose_npz_paths`, and `depth_npz_paths` so the exact runtime inputs are inspectable after a demo run.

Current limitation: multi-frame `teacher_swap` remains unsupported.

Device semantics intentionally match `scripts/test.py`:

- `--eval-device` controls student and tensor placement, and only affects `student_swap`
- `--vlm-device` controls the host VLM Transformers placement for both native and student-swap
- deprecated `--device` aliases only to `--eval-device`

For training-time caption evaluation, the analogous config fields live under `caption_eval.train_validation`:

- `vlm_device`: optional override for host VLM placement during validation caption eval
- `bertscore_device`: optional override for BERTScore placement
- `max_samples`, `every_n_epochs`, `every_n_train_steps`, and `batch_size`: primary cost controls

To run caption validation by fixed training-step interval instead of epoch interval, set:

```yaml
caption_eval:
  train_validation:
    enabled: true
    every_n_epochs: null
    every_n_train_steps: 500
```

When using step-based caption eval, include `${global_step}` in `output_path` and `metrics_path` so repeated runs within the same epoch do not overwrite earlier artifacts.

This callback runs only on global zero in the current implementation, so distributed runs should treat the logged `val_caption/...` metrics as auxiliary monitoring rather than synchronized validation metrics.
