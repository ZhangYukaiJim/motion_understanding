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
- Full environment: `uv sync --all-extras`

## Datasets

Preprocessing is complete for `/opt/data/panoptic_office1_pose`. The training scaffold reads that layout directly through `src/motion_understanding/data/datasets/pose_image_dataset.py`.

Preprocessing commands, validation rules, and output schema are documented in `data_preprocessing/README.md`.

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

## Evaluation / Inference

```bash
uv run python scripts/test.py --config configs/experiment/pose_image_distillation_v1.yaml
uv run python scripts/predict.py --config configs/experiment/pose_image_distillation_v1.yaml --scene-image /path/to/background.jpg --pose-npz /path/to/mhr_pose.npz
uv run python scripts/predict.py --config configs/experiment/pose_depth_gated_query_decoder_v1.yaml --scene-image /path/to/background.jpg --pose-npz /path/to/mhr_pose.npz --depth-npz /path/to/depth.npz
uv run python scripts/eval_vlm.py --config configs/eval/gemma3_end2end_student.yaml --mode student_swap
```

`scripts/eval_vlm.py` is a dedicated qualitative/end-to-end evaluation path. It keeps training separate and writes JSONL records containing the prompt, model response, selected vision-source mode (`native`, `teacher_swap`, or `student_swap`), and per-sample metadata. The Gemma3 host uses the real Hugging Face multimodal stack and raises an error if that backend cannot be loaded.

## Tests

```bash
uv run pytest -q tests
```

## Status

- Stage A: preprocessing complete on Panoptic office1
- Stage B: runnable distillation scaffold with Lightning, dataset reader, teacher registry, and inference swap utilities
- Stage C: real student/teacher experimentation and scaling
