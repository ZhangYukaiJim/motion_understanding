# AGENTS.md

## 1. Project Description

This repository is for a research project on scene-grounded human motion understanding through distillation from a frozen VLM vision tower.

Preferred training framework:
- PyTorch Lightning

Current scope:
- Input: `background.jpg + mhr_pose.npz`
- Student: pose-image encoder that predicts VLM-compatible image tokens
- Teacher: frozen, pluggable VLM vision encoder
- Inference: swap the student into the VLM vision path

Out of scope for the scaffold stage:
- Large-scale architecture search
- End-to-end VLM finetuning
- Changing the preprocessing output schema under `/opt/data/panoptic_office1_pose`

## 2. Python Environment

Current repo signals:
- Python requirement: `==3.12.*`
- Workspace tooling: `uv` with checked-in `uv.lock`
- Preferred training stack: PyTorch Lightning
- Preprocessing dependencies live behind the `preprocessing` extra

Recommended environment workflow:
- sync training dependencies: `uv sync`
- sync preprocessing dependencies: `uv sync --extra preprocessing`
- sync everything: `uv sync --all-extras`
- run one-off commands: `uv run <command>`
- verify Python version: `uv run python --version`
- run repo tests: `uv run pytest -q tests`

Current pinned interpreter range:
- Python `3.12.x`

## 3. File Structure

```text
motion_understanding/
├── README.md
├── AGENTS.md
├── pyproject.toml
├── .python-version
├── configs/
│   ├── config.yaml
│   ├── data/
│   ├── model/
│   ├── trainer/
│   └── experiment/
├── scripts/
│   ├── train.py
│   ├── test.py
│   ├── predict.py
│   ├── visualize.py
│   └── precompute_teacher_embeddings.py
├── src/
│   └── motion_understanding/
│       ├── data/
│       ├── models/
│       ├── lightning/
│       ├── losses/
│       ├── metrics/
│       ├── inference/
│       ├── visualization/
│       └── utils/
├── tests/
├── docs/
└── data_preprocessing/
    ├── README.md
    ├── scripts/
    ├── src/preprocessing/
    └── third_party/
```

## 4. Documentation

Primary documentation:
- `README.md` is the top-level source of truth for the training scaffold
- `data_preprocessing/README.md` is the source of truth for preprocessing commands and output validation
- `docs/` contains short ML-focused notes on training, dataset schema, teacher registration, and inference swapping

Documentation expectations:
- Keep the README aligned with the implemented scope
- Document teacher assumptions explicitly when adding new VLM backends
- Keep preprocessing docs decoupled from training docs

## 5. Git

Working guidance:
- Keep changes small and scoped
- Avoid destructive history edits unless explicitly requested
- Do not amend commits unless explicitly requested
- Do not revert unrelated user changes
- Prefer clear commit messages that describe the actual change

## 6. Engineering Principle

Default principles for this repository:
- Fail fast on abnormal inputs
- Keep the teacher interface pluggable
- Keep preprocessing decoupled from training
- Preserve VLM API parity in the inference swap module
- Prefer a clear runnable baseline over premature architectural complexity
- Keep pure model code separate from PyTorch Lightning orchestration

When in doubt, choose the simplest design that keeps the experiment reproducible and easy to falsify.
