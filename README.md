# motion_understanding

## Project Goal

This repository is now an ML research scaffold for scene-grounded motion understanding. The baseline student takes `(background_image, pose_vector)`, and the pose-depth variants take `(background_image, depth.npz)` rendered pose channels. Both are trained to match the frozen VLM vision-tower embedding that would have been produced from the original `frame.jpg` containing the person.

## Key Idea

During training, the student sees the static scene background plus either a flattened pose vector or a rendered pose-depth image and is supervised against a frozen teacher vision encoder. At inference time, the student can replace the VLM vision tower so downstream multimodal reasoning uses a person-aware embedding without requiring the original foreground image.

```text
background.jpg + mhr_pose.npz
          | 
          v
  pose-image student encoder  --------------------------.
          |                                             |
          v                                             |
  student image-token embedding                         |
                                                        v
frame.jpg --> frozen VLM vision tower --> teacher tokens
```

## Repo Layout

```text
motion_understanding/
├── configs/
├── scripts/
├── src/motion_understanding/
├── tests/
├── data_preprocessing/
└── docs/
```

## Environment

- Python: `3.12`
- Dependency manager: `uv`
- Training scaffold: `uv sync`
- Preprocessing stack: `uv sync --extra preprocessing`
- Caption evaluation metrics: `uv sync --extra eval`
- Full environment: `uv sync --all-extras`

## Datasets

Preprocessing is complete for `/opt/data/panoptic_office1_pose`. The training scaffold reads that layout directly through `src/motion_understanding/data/datasets/pose_image_dataset.py`.

An additional schema-compatible preprocessing path now exists for `/opt/data/person-in-context-sample`, written to `/opt/data/person_in_context_pose`. Those outputs preserve native train/val/test splits through manifest metadata and currently use placeholder mask-fill `background.jpg` files until object removal is integrated.

Preprocessing commands, validation rules, and output schema are documented in `data_preprocessing/README.md`.

Teacher vision tokens can be precomputed as frame-level artifacts under `precomputed_teacher_embedding/`. When `data.load_teacher_embeddings: true`, train/validation/test use those cached `teacher_tokens` strictly and skip online teacher loading.

Training datasets read student scene images from `data.background_filename`, which defaults to `background.jpg`. The full Person-in-Context config sets `background_filename: "background_omnieraser.jpg"` and `skip_missing_background: true` so the student sees OmniEraser backgrounds where available while samples without that file are omitted. Teacher targets and cached teacher tokens remain tied to `frame.jpg`.

## Training

```bash
uv run python scripts/train.py --config configs/experiment/pose_image_distillation_v1.yaml
uv run python scripts/train.py --config configs/experiment/pose_depth_gated_query_decoder_v1.yaml
uv run python scripts/train.py --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml
uv run python scripts/train.py --config configs/experiment/pose_depth_cross_attention_query_decoder_v1.yaml
```

Fast dev run:

```bash
uv run python scripts/train.py --fast-dev-run --config configs/experiment/pose_image_distillation_v1.yaml
uv run python scripts/train.py --fast-dev-run --config configs/experiment/pose_depth_gated_query_decoder_v1.yaml
uv run python scripts/train.py --fast-dev-run --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml
uv run python scripts/train.py --fast-dev-run --config configs/experiment/pose_depth_cross_attention_query_decoder_v1.yaml
```

Precompute teacher tokens before enabling cached-token mode:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/patch_teacher_embeddings.py \
  --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml \
  --output-root /opt/data/panoptic_office1_pose
```

Optional training-time caption evaluation can run during validation on a fixed subset without changing the main checkpoint monitor. Enable `caption_eval.train_validation.enabled: true` in an experiment config to log `val_caption/...` metrics such as `val_caption/rouge_l`, `val_caption/bleu`, and `val_caption/bertscore_f1`. The dedicated caption-eval dataset always uses `person_selection: primary`, so its subset and `max_samples` count retained frames even when the regular training and embedding datasets use `person_selection: all`.

The default trainer config now runs embedding validation by fixed training-step interval through Lightning's `val_check_interval`. The current `configs/trainer/default.yaml` uses:

- `check_val_every_n_epoch: null`
- `val_check_interval: 500`

This means `val/loss` and the other embedding validation metrics run every 500 training batches instead of only once per epoch.

Training-time caption-eval defaults:

- disabled by default
- fixed validation subset with `max_samples: 64`
- metrics: `rouge_l`, `bleu`, `bertscore`
- checkpointing still monitors `val/loss`
- per-epoch JSONL and metrics JSON artifacts are written unless `save_outputs: false`

Use `caption_eval.train_validation.every_n_epochs`, `max_samples`, `batch_size`, and `vlm_device` to control runtime and memory cost when the real host VLM is large.

For step-based caption validation, use `caption_eval.train_validation.every_n_train_steps` and set `every_n_epochs: null`. The default experiment config uses step-based caption eval with output file names that include `${global_step}` so multiple evaluations in the same epoch do not overwrite each other.

## Evaluation / Inference

```bash
uv run python scripts/test.py --config configs/experiment/pose_image_distillation_v1.yaml --eval-mode embedding --split test
uv run python scripts/test.py --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml --checkpoint outputs/.../last.ckpt --eval-mode caption --split test
uv run python scripts/test.py --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml --checkpoint outputs/.../last.ckpt --eval-mode caption --split test --batch-size 8
uv run python scripts/render_caption_demo.py --caption-jsonl outputs/eval/..._val_caption_eval.jsonl --metrics-json outputs/eval/..._val_caption_metrics.json --checkpoint outputs/.../checkpoints/last.ckpt --output-dir outputs/..._caption_samples
uv run python scripts/predict.py --config configs/experiment/pose_image_distillation_v1.yaml --scene-image /path/to/background.jpg --pose-npz /path/to/mhr_pose.npz
uv run python scripts/predict.py --config configs/experiment/pose_depth_gated_query_decoder_v1.yaml --scene-image /path/to/background.jpg --pose-npz /path/to/mhr_pose.npz --depth-npz /path/to/depth.npz
uv run python scripts/predict.py --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml --checkpoint outputs/.../last.ckpt --scene-image /path/to/background.jpg --pose-npz /path/to/mhr_pose.npz --depth-npz /path/to/depth.npz --predict-mode caption --eval-device cuda --vlm-device auto
uv run python scripts/predict.py --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml --predict-mode video-caption --caption-mode native --frames-dir /opt/data/panoptic_office1_pose/170915_office1/kinect_50_07/frames --frame-glob "*/frame.jpg" --start-frame 1190 --max-frames 16 --frame-stride 1 --vlm-device auto --prompt "Describe the person's action across these frames in one short sentence."
uv run python scripts/predict.py --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml --checkpoint outputs/.../last.ckpt --predict-mode video-caption --caption-mode student_swap --frames-dir /opt/data/panoptic_office1_pose/170915_office1/kinect_50_07/frames --frame-glob "*/frame.jpg" --start-frame 1190 --max-frames 16 --frame-stride 1 --eval-device cuda --vlm-device auto --prompt "Describe the person's action across these frames in one short sentence."
```

Penn Action native-VLM mesh ablation demo:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/run_penn_action_mesh_demo.py --stage all
uv run --extra preprocessing python data_preprocessing/scripts/run_penn_action_vlm_sweep.py --stage all
```

This compares original RGB, a neutral-gray shaded MHR mesh over RGB, and the same mesh without a scene background.
The second command runs the resumable model/prompt sweep with Gemma 3 4B, Gemma 3 12B, and Qwen3.8 27B.
See `data_preprocessing/README.md` for the dataset download, Ollama setup, prompt profiles, staged execution,
and smoke-run commands. The current 30-clip result snapshot is in `docs/penn_action_vlm_sweep.md`.

NTU RGB+D 60 MHR and SkeletonLLM DrAction demo/benchmark:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py --stage all
```

This uses the NTU60 `48/12` zero-shot action split under the official cross-subject protocol and compares original
RGB, neutral-gray MHR overlay, MHR-only, and the released pretrained DrAction renderer. The final jointly trained
SkeletonLLM checkpoint is not public, so the DrAction condition is evaluated by the same Qwen3.8 27B setup as the
other visual inputs. See `data_preprocessing/README.md` for authenticated downloading, extraction, smoke runs, and
the exact output layout.

Reference pseudo-captions are generated into preprocessing artifacts first:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/patch_reference_captions.py \
  --output-root /opt/data/panoptic_office1_pose \
  --vlm-config configs/vlm/gemma3_4b_siglip_so400m.yaml \
  --batch-size 8
```

`scripts/predict.py` now supports three inference modes:

- `--predict-mode embedding`: student-only embedding shape output. Requires `--scene-image` and `--pose-npz`.
- `--predict-mode caption`: single-sample caption generation. `--caption-mode student_swap` requires `--scene-image` and `--pose-npz`; `--caption-mode native` captions `--host-image` directly and falls back to `--scene-image` when present.
- `--predict-mode video-caption`: multi-frame Gemma3 captioning over a preprocessed `frames/` directory. `--caption-mode native` consumes the original per-frame `frame.jpg` images. `--caption-mode student_swap` consumes the configured background filename, `mhr_pose.npz`, and optional `depth.npz`, then uses those background images as Gemma3 placeholders while replacing the image features with student outputs. `--checkpoint` is required for `video-caption --caption-mode student_swap`.

The current video-caption target layout is:

```text
/opt/data/panoptic_office1_pose/170915_office1/kinect_50_07/
├── background.jpg
├── video_meta.json
└── frames/
    ├── 001197/
    │   ├── frame.jpg
    │   ├── background.jpg
    │   ├── mhr_pose.npz
    │   └── depth.npz
    └── ...
```

Point `--frames-dir` at the `frames/` directory. `--start-frame` filters by numeric parent frame directory, such as `001197 -> 1197`, `--frame-stride` is applied over the filtered sorted frame list, and `--max-frames 16` is the recommended initial cap based on the local Gemma3 experiment.

Video-caption mode details:

- `--caption-mode native` reads only the selected `frame.jpg` images.
- `--caption-mode student_swap` reads `--background-filename` from each selected frame directory or video directory, then `mhr_pose.npz` and optional `depth.npz` from each frame directory. If omitted, `--background-filename` defaults to `data.background_filename` from the experiment config, then `background.jpg`.
- `--eval-device` applies only to student execution and prepared runtime tensors for student-swap.
- `--vlm-device` applies only to the Gemma3 host placement.
- `--max-frames 16` remains the recommended first cap for both native and student-swap validation because memory grows with the number of image placeholders.

Current limitation: multi-frame `teacher_swap` is still unsupported in `scripts/predict.py`.

`scripts/test.py --eval-mode caption` performs offline dataset-level caption evaluation for `native`, `teacher_swap`, or `student_swap` modes, writes per-sample JSONL outputs, and saves aggregate ROUGE-L, BLEU, and optional BERTScore summaries against stored pseudo-reference captions. All three modes evaluate one `person_index: 0` representative per retained frame, regardless of the training `person_selection`; `--max-samples` therefore counts frames rather than person instances. Use `--batch-size N` to evaluate multiple frames per VLM generation call when memory allows. The experiment `caption_eval.prompt` is authoritative and must match each stored reference prompt exactly after trimming surrounding whitespace; evaluation fails before generation when a reference prompt is missing or mismatched. The default artifact names are `outputs/eval/${experiment_name}_${split}_captions.jsonl` and `outputs/eval/${experiment_name}_${split}_caption_metrics.json` unless overridden with `--caption-output` and `--metrics-output`.

`scripts/train.py` can optionally reuse the same caption-eval stack at validation epoch end. That path builds a dedicated frame-level validation dataset with `load_reference_captions=True`, selects the configured fixed subset after frame representatives are established, logs aggregate metrics under `val_caption/...`, writes similarly named JSONL and metrics JSON files under `outputs/eval/`, and does not change the default `ModelCheckpoint(monitor="val/loss")` behavior.

Current limitation: `primary` retains `person_index: 0`. Pose-depth frame inputs can still represent the full rendered frame, but vector-pose students provide only the primary person's pose while being evaluated with a holistic activity prompt.

When `caption_eval.train_validation.every_n_train_steps` is set, the same callback can also run during training at fixed global-step intervals. Those step-triggered caption metrics still use the `val_caption/...` namespace because they are evaluated on the validation subset.

`scripts/render_caption_demo.py` turns those already-generated caption JSONL/metrics files into a standalone static demo directory with `index.html`, copied frame/background assets, rendered depth PNGs, and per-sample prediction JSON files. It does not run VLM inference or caption metrics; pass `--overwrite` when replacing an existing non-empty demo directory.

Both caption entrypoints split device semantics the same way:

- `--eval-device` controls student and tensor placement.
- `--vlm-device` controls the VLM host Transformers device or device map.
- Deprecated `--device` is only an alias for `--eval-device`.

## Static Mesh Appearance

The isolated static-mesh experiment trains a shared surface-color MLP through
frozen Qwen3.5-9B. It does not change the student-token scaffold or SkeletonLLM.
The current run uses physical GPU 0.

```bash
/data/yzhanghe/venvs/mesh-appearance/bin/python scripts/run_mesh_appearance_pipeline.py --precision bf16
/data/yzhanghe/venvs/mesh-appearance/bin/python scripts/render_mesh_appearance_report.py --watch
```

See `docs/mesh_static_appearance_run.md` for the pinned environment, audited
960/240 train/validation split, resumption, and evaluation gates. Outputs are
separate under `/data/yzhanghe/ntu_mesh_static_qwen35_v1`.

## Tests

```bash
uv run pytest -q tests
```

## Status

- Stage A: preprocessing complete on Panoptic office1
- Stage B: runnable distillation scaffold with Lightning, dataset reader, teacher registry, and inference swap utilities
- Stage C: real student/teacher experimentation and scaling
