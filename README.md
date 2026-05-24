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

Preprocessing commands, validation rules, and output schema are documented in `data_preprocessing/README.md`.

Teacher vision tokens can be precomputed as frame-level artifacts under `precomputed_teacher_embedding/`. When `data.load_teacher_embeddings: true`, train/validation/test use those cached `teacher_tokens` strictly and skip online teacher loading.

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

## Evaluation / Inference

```bash
uv run python scripts/test.py --config configs/experiment/pose_image_distillation_v1.yaml --eval-mode embedding --split test
uv run python scripts/test.py --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml --checkpoint outputs/.../last.ckpt --eval-mode caption --split test
uv run python scripts/test.py --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml --checkpoint outputs/.../last.ckpt --eval-mode caption --split test --batch-size 8
uv run python scripts/predict.py --config configs/experiment/pose_image_distillation_v1.yaml --scene-image /path/to/background.jpg --pose-npz /path/to/mhr_pose.npz
uv run python scripts/predict.py --config configs/experiment/pose_depth_gated_query_decoder_v1.yaml --scene-image /path/to/background.jpg --pose-npz /path/to/mhr_pose.npz --depth-npz /path/to/depth.npz
uv run python scripts/predict.py --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml --checkpoint outputs/.../last.ckpt --scene-image /path/to/background.jpg --pose-npz /path/to/mhr_pose.npz --depth-npz /path/to/depth.npz --predict-mode caption --eval-device cuda --vlm-device auto
```

Reference pseudo-captions are generated into preprocessing artifacts first:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/patch_reference_captions.py \
  --output-root /opt/data/panoptic_office1_pose \
  --vlm-config configs/vlm/gemma3_4b_siglip_so400m.yaml \
  --batch-size 8
```

`scripts/predict.py` now supports two single-sample modes. The default `--predict-mode embedding` preserves the previous shape-only output for the student vision swap. `--predict-mode caption` calls the configured Gemma3 host for one sample and supports `--caption-mode student_swap` to reuse the student bridge path or `--caption-mode native` to caption a real host image directly.

`scripts/test.py --eval-mode caption` performs offline dataset-level caption evaluation for `native`, `teacher_swap`, or `student_swap` modes, writes per-sample JSONL outputs, and saves aggregate ROUGE-L, BLEU, and optional BERTScore summaries against stored pseudo-reference captions. Use `--batch-size N` to evaluate multiple samples per VLM generation call when memory allows.

Both caption entrypoints split device semantics the same way:

- `--eval-device` controls student and tensor placement.
- `--vlm-device` controls the VLM host Transformers device or device map.
- Deprecated `--device` is only an alias for `--eval-device`.

## Tests

```bash
uv run pytest -q tests
```

## Status

- Stage A: preprocessing complete on Panoptic office1
- Stage B: runnable distillation scaffold with Lightning, dataset reader, teacher registry, and inference swap utilities
- Stage C: real student/teacher experimentation and scaling
