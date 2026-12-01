# motion_understanding

Research code for scene-grounded human motion understanding with vision-language models (VLMs). The current investigation asks how token dropping and merging can reduce the cost of processing extracted human mesh videos while preserving motion information. The existing distillation track asks whether a scene background and a person's 3D pose can produce tokens that preserve the action information in the original RGB image.

The repository contains three related research tracks:

- **Visual-token distillation:** train a background-and-pose student against a frozen vision teacher, then swap the student into a VLM's vision path for caption generation.
- **Rendered-motion experiments:** evaluate human meshes and scene backgrounds with VLMs, learn mesh appearance through a frozen Qwen model, and support an isolated SkeletonLLM training workflow.
- **Mesh-video token efficiency:** inspect native Gemma 3 and Qwen3.5 vision attention and test mesh-preserving token dropping. Five-clip performance and the original 3,291-clip NTU held-out test accuracy comparison are complete. The four-condition comparison also includes background merging and tight per-frame crops; the measured quality/cost trade-offs are recorded below.

## Mesh-video token efficiency

The first probe uses a four-second, 12-frame gray NTU mesh display sequence copied from d2. `scripts/export_first_vision_layer.py` copies only pretrained vision inputs and block zero from sharded checkpoints; `scripts/visualize_mesh_token_attention.py` measures attention with bounded query chunks. `scripts/build_mesh_attention_view.py` produces a comparison with frame, head, and query-group controls. The outputs include native-resolution probability maps, a static figure, and checkpoint/input hashes.

Native Gemma 3 4B uses a `64 × 64` grid at 896px, independently for each frame. Qwen3.5-9B uses `16 × 16 × 2` spatiotemporal patches and spatial attention within each two-frame group. The initial clip produces a `20 × 36` grid per group. These maps precede the models' built-in pooling/merging and the language model; they are not text-conditioned action explanations. Attention on background locations is visible, so attention rank alone does not establish safe pruning.

See [the probe protocol, reproduction commands, and next experiment](docs/mesh_token_attention_20261009.md). The diagnostic runs in the main environment without loading language-model weights or requiring the isolated mesh renderer.

The [October 10 token-drop trial](docs/mesh_token_drop_20261010.md) uses the historical NTU Direct prompt on five fixed clips. Removing pure background merger groups before Qwen's first vision layer reduced visual language tokens by 92.81%. Both conditions were correct on 3/5 clips, with one prediction improved and one worsened. It is an HF BF16 diagnostic, separate from the historical Ollama Q4_K_M result of 73.96% on 3,291 clips.

The [matched performance measurement](docs/mesh_token_drop_performance_20261010.md) on those same five clips used two RTX 4090 D GPUs, batch one, and 64 fixed output tokens. Counted arithmetic FLOPs fell 82.31%, model throughput increased 1.27×, and the sum of per-GPU peak allocated memory fell 4.49%. Cached decoding remained about 41.6 tokens/s. These are warm HF BF16 measurements; the note defines the FLOP scope, memory convention, and EOS-stopping comparison.

The [complete NTU comparison](docs/ntu_mesh_token_drop_full_20261011.md) preserved the original 48/12 held-out actions, cross-subject test split, 3,291 clips, and Direct prompt. HF BF16 accuracy fell **68.43% → 61.26%** using the unchanged JSON parser, with 165 improvements and 401 regressions. An independent exact-label-field metric, separating evidence-format failures, fell **69.04% → 63.32%**. All 6,582 classifications are saved; no extra clip exclusions were made. The historical Ollama Q4_K_M 73.96% remains a separate reference.

The [four-condition follow-up](docs/ntu_mesh_token_conditions_20261011.md) is complete on the same 3,291 clips. Background groups merged into one visual language token per frame scored **51.50%** primary / **53.45%** exact-label accuracy; tight independent frame crops scored **70.86%** / **71.47%**, improving primary accuracy by **2.43 pp** over full. Fresh matched five-clip performance gave merge **81.83% fewer FLOPs and 1.27× model throughput**, and crop **37.03% fewer FLOPs and 1.12× model throughput**. Including the current CPU cropping/processor/H2D path, crop throughput was **5.48% lower** than full. This merging condition uses mask-based pooling and ToMe-style proportional vision attention; other merging rules remain untested.

The [fresh full/crop model-size repeat](docs/ntu_mesh_crop_repeat_20261011.md) completed with **19,746 new responses** on the same 3,291 clips per model. **9B exactly reproduced 68.43% → 70.86% (+2.43 pp)**, including every previous decoded response. Crop lowered primary accuracy for **4B: 66.94% → 64.21% (−2.73 pp)** and **2B: 54.60% → 45.85% (−8.75 pp)**. The secondary exact-label metric agrees on all three directions. 2B produces more off-list inflected labels with crops (198 → 688), so its score loss includes label-adherence failures. All checkpoints use pinned HF BF16 Direct inference; these compare complete VLMs, whose vision towers also differ.

The [full/drop input-length sweep](docs/ntu_mesh_token_length_20261012.md) completed on the same five clips at **4, 8, 12, 24, 48, 96 input frames**, with 300 measured requests and 120 warmups. With fixed 64-token output, Qwen3.5-9B model throughput speedup grows **1.08× → 1.17× → 1.27× → 1.59× → 2.20× → 3.22×**. At 96 frames, full/drop process **15.07 / 48.57 frames/s**; including processor/H2D, speedup is **2.55×**. Inputs above twelve frames repeat the original mesh frames consecutively to control length and foreground fraction; this measures input-length scaling, not natural long-video accuracy. The note links annotated figures, CSV, source hashes and exact native parity receipts.

The [progressive ToMe implementation](docs/ntu_mesh_tome_20261013.md) uses similarity-driven merging after attention in every Qwen3.5-9B vision block, complete native 2×2 groups, weighted pooling and proportional attention. Loading and deterministic-pooling fixes passed real native gates in the [single-GPU restart](docs/ntu_mesh_tome_restart_20261015.md). The [ToMe-only trial](docs/ntu_mesh_tome_two_gpu_20261015.md) completed **13,164 fresh classifications** over all 3,291 clips and four budgets, with 200 timed requests, 80 warmups and 40 untimed FLOP passes using the historical two-GPU model placement. Primary accuracy for **r=1/2/4/6 is 68.19% / 67.09% / 66.18% / 55.48%**. Relative to full, r=1 loses 0.24 pp but is 6.84% slower; r=4 reduces estimated FLOPs 48.38% and increases model throughput 5.49%, losing 2.25 pp; r=6 increases throughput 15.43%, losing 12.94 pp. Summed peak allocated memory stays near or above full. Crop still has the highest accuracy (70.86%). Verified historical full/drop/crop/background-pooling results provide the references; these are measurements across sessions, not a fresh baseline repeat. Real native parity and complete coverage audits passed; the report records the driver change from 580.173.02 to 580.178.04.

The [background attention-sink investigation](docs/ntu_mesh_attention_sink_20261021.md) completed screening, native attention probes and full-test confirmation; the final coverage/provenance audit passed. Keeping four original background groups per frame at calibrated later-layer hotspots (**Deep4**) raises primary accuracy **61.26% → 62.63%** and exact-label accuracy **63.32% → 65.69%**, retaining 89.14% fewer visual tokens than full. Equal-budget random anchors score **61.38% / 63.99%**. On the independent 3,171-clip confirmation, Deep4's primary gain over random is +1.17 pp with a descriptive paired-clip 95% interval of −0.06 to +2.43 pp; superiority to random remains uncertain. Fixed hotspots receive 35.32% of block-17 mesh-query attention, supporting background sinks without establishing that their removal explains the full accuracy gap. Crop remains best at 70.86%; a separate processor audit found 5.14× more mesh-containing groups after cropping, so foreground resolution is another possible contributor. This trial measures accuracy and attention, without new FLOP/throughput/memory measurements; verified historical baselines are reused.

The [Deep8/16/32 follow-up](docs/ntu_mesh_deep_sink_budgets_20261022.md) completed **10,233 fresh responses**, including all 3,291 clips for each larger per-frame background budget and 360 exact-matching full/drop/Deep4 controls. With the same frozen ranking, primary accuracy is **62.96% / 64.87% / 65.85%** and exact-label accuracy **66.36% / 66.48% / 67.61%**. Deep32 improves primary accuracy **4.59 pp** over drop while keeping **73.58% fewer visual tokens than full**; it remains 2.58 pp below full and 5.01 pp below crop. The final coverage/provenance audit under `/data/shared/ntu_mesh_attention_sink_20261022/deep_budget_v1/report/` passed. Larger-budget matched-random controls and new performance measurements were not included, so the gain does not isolate sink specificity or establish speed gains.

## Visual-token distillation

During training, the frozen teacher reads `frame.jpg`, while the student reads the configured background image plus either `mhr_pose.npz` or rendered depth and body-mask channels from `depth.npz`. The student predicts the teacher's image-token grid. At inference, the student can supply those tokens to the VLM without feeding the original foreground image into its vision encoder; pose extraction and background preparation remain separate preprocessing steps.

```text
original frame.jpg ──> frozen vision teacher ──> target image tokens
                                                     │
                                              embedding loss
                                                     │
background + pose/depth ──> student ──> predicted image tokens
                                               │
                                      VLM vision-path swap
                                               │
                                      activity description
```

Implemented students:

| Architecture | Pose representation | Visual-token construction |
| --- | --- | --- |
| `vector_mlp` | Flattened pose vector, normally 204 values | Image encoder, pose MLP, and token fusion |
| `pose_depth_gated_query_decoder` | Normalized depth and body mask | Separate patch encoders, aligned gated fusion, and learnable query decoder |
| `pose_depth_cross_attention_query_decoder` | Normalized depth and body mask | Separate patch encoders, cross-attention fusion, and learnable query decoder |
| `siglip_pose_residual_adapter` | Patch-aligned depth and body mask | Pretrained SigLIP background tokens plus pose-conditioned residual corrections |

SigLIP base configurations use 224px images and `196 × 768` tokens. SO400M configurations use 384px images and `729 × 1152` tokens. The Gemma 3 bridge resizes swapped token grids to the native host grid before projection; native Gemma 3 uses 896px and 4,096 vision tokens. The teacher registry supports SigLIP, CLIP, and an explicit random teacher for smoke checks, with `encode_image(...) -> [B, N, D]`.

The residual-adapter track has two stages: first freeze the entire student SigLIP tower and train the pose/adapters; then initialize from a stage-1 checkpoint and fine-tune its top three encoder blocks at a lower learning rate. The supervision teacher remains frozen. See [the architecture overview](docs/overview.md) and [teacher interface](docs/teachers.md).

## Environment

The main environment targets Linux x86_64, Python `3.12.x`, and PyTorch Lightning. Dependencies are managed by `uv` with a checked-in `uv.lock`; PyTorch and Torchvision use the CUDA 12.4 wheel index. `torchdata==0.11.0` supports stateful mesh-training loaders.

| Environment | Install command |
| --- | --- |
| Training | `uv sync --locked` |
| Training and development tools | `uv sync --locked --extra dev` |
| Caption metrics | `uv sync --locked --extra eval` |
| Preprocessing | `uv sync --locked --extra preprocessing` |
| Complete main development environment | `uv sync --locked --all-extras` |

From the repository root:

```bash
uv sync --locked --all-extras
uv run --no-sync python --version
uv run --no-sync python scripts/train.py --help
uv run --no-sync pytest -q tests
```

`uv` creates `.venv` with Python 3.12 even if the shell's default Python differs. Use `uv run --no-sync <command>` with the installed environment, or `source .venv/bin/activate`.

GPU execution requires a compatible NVIDIA driver. Detectron2 also needs a C++ compiler and CUDA toolkit to build its native GPU extension. Compiler troubleshooting, headless EGL settings, and the deliberate `iopath==0.1.10` override are documented in the [preprocessing environment guide](data_preprocessing/README.md#environment).

The SAM-3D-Body packaging shim currently contains absolute symlinks to `/home/yzhanghe/MmMvHPE/third_party/sam-3d-body`; those sources must exist or the links must be adjusted on another host. Mesh appearance and SkeletonLLM use separate historical environments with additional dependencies; `--all-extras` installs the declared main environment, not those isolated runtimes.

## Data and preprocessing

The student dataset reader consumes manifest-based pose-image artifacts. Supported preprocessing sources include Panoptic office1, Person-in-Context, and an EgoExo4D mini subset. Penn Action and NTU RGB+D have separate video/action benchmark workflows.

| Frame artifact | Use |
| --- | --- |
| `frame.jpg` | Original RGB image for teacher targets and native VLM evaluation |
| Configured background image | Student scene input; defaults to `background.jpg` |
| `mhr_pose.npz` | Pose parameters and mesh information; default vector field is `mhr_model_params` |
| `camera.json`, `detections.json` | Camera and person metadata |
| `depth.npz` | Rendered body depth and mask when `load_depth: true` |
| `precomputed_teacher_embedding/<teacher_key>.npz` | Optional frame-level cached teacher tokens |
| `reference_captions.json` | Optional native-VLM pseudo-reference captions |

Pose-depth inputs normally stack normalized depth and coverage mask as `[2, H, W]`. With `data.load_teacher_embeddings: true`, training skips online teacher loading and requires matching cached tokens; missing or incompatible targets fail instead of falling back. Multiple person samples from a frame share its teacher target.

`data.background_filename` selects the scene image. Full Person-in-Context experiments use `background_omnieraser.jpg` and skip frames where it is missing; teacher targets remain tied to `frame.jpg`. Manifest splits are preserved by the Person-in-Context and EgoExo4D configs.

Datasets, cached targets, and pretrained checkpoints are external assets. Absolute paths in configs record the original research host and must be checked before a run. `/opt/data/panoptic_office1_pose` is referenced by Panoptic configs but is absent in this checkout's environment as of October 6, 2026.

See [the dataset contract](docs/dataset.md) and [preprocessing commands and validation](data_preprocessing/README.md). Teacher precomputation is implemented by `data_preprocessing/scripts/patch_teacher_embeddings.py`; reference generation is implemented by `data_preprocessing/scripts/patch_reference_captions.py`.

## Training

Always pass an existing experiment config explicitly. The default in `scripts/train.py`, `scripts/test.py`, and `scripts/predict.py` still names a historical experiment that is no longer checked in; `configs/config.yaml` also retains that old experiment name.

Representative checked-in configurations:

| Experiment config under `configs/experiment/` | Purpose |
| --- | --- |
| `pose_depth_cross_attention_query_decoder_v1.yaml` | Panoptic, SigLIP base, cross-attention student |
| `pose_depth_gated_query_decoder_so400m_v1.yaml` | Panoptic, SO400M gated student and Gemma 3 caption evaluation |
| `person_in_context_full_pose_depth_gated_query_decoder_so400m_v1.yaml` | Full Person-in-Context gated student |
| `person_in_context_full_siglip_pose_residual_adapter_so400m_v1.yaml` | Residual-adapter stage 1 |
| `person_in_context_full_siglip_pose_residual_adapter_so400m_v2.yaml` | Residual-adapter stage 2 with top-three-block fine-tuning |
| `egoexo4d_dynamic_mini_siglip_pose_residual_so400m_v1.yaml` | EgoExo4D mini residual-adapter experiment |

After preparing the config's dataset and model assets:

```bash
uv run --no-sync python scripts/train.py \
  --config configs/experiment/pose_depth_cross_attention_query_decoder_v1.yaml \
  --fast-dev-run --devices 1

uv run --no-sync python scripts/train.py \
  --config configs/experiment/person_in_context_full_siglip_pose_residual_adapter_so400m_v1.yaml \
  --devices 1

uv run --no-sync python scripts/train.py \
  --config configs/experiment/person_in_context_full_siglip_pose_residual_adapter_so400m_v2.yaml \
  --devices 1 --init-checkpoint /path/to/stage1.ckpt \
  --test-after-train --test-ckpt best
```

`--init-checkpoint` initializes student weights and starts a new optimization run. Pure model code is separate from Lightning orchestration. The embedding objective combines configurable MSE, cosine, and Smooth L1 terms; foreground-mask weighting is available for pose-depth experiments.

Checkpoint selection follows the trainer config: the query-decoder default monitors `val/loss`, while residual-adapter configs monitor global `val/mse`. The default trainer validates every 500 training batches; the adapter trainers validate by epoch. CSV logging is always configured, with optional W&B logging that defaults to offline when no online mode or API key is supplied.

Training-time caption evaluation is controlled by `caption_eval.train_validation`, runs on a fixed frame-level validation subset, and logs `val_caption/...` separately from embedding checkpoint selection. The Panoptic SO400M gated config enables it every 50 steps on up to 320 frames; the Person-in-Context residual-adapter configs disable it. Step-triggered artifact names include the global step to avoid overwrites.

## Evaluation and inference

Embedding evaluation reports MSE and cosine similarity. Caption evaluation reports ROUGE-L, BLEU, and optional BERTScore against stored VLM-generated references; these are pseudo-references rather than human ground truth.

Examples below use placeholder checkpoint, image, and dataset paths:

```bash
uv run --no-sync python scripts/test.py \
  --config configs/experiment/person_in_context_full_siglip_pose_residual_adapter_so400m_v2.yaml \
  --checkpoint /path/to/stage2.ckpt --eval-mode embedding --split test

uv run --no-sync python scripts/test.py \
  --config configs/experiment/person_in_context_full_siglip_pose_residual_adapter_so400m_v2.yaml \
  --checkpoint /path/to/stage2.ckpt --eval-mode caption --split test --batch-size 4

uv run --no-sync python scripts/predict.py \
  --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml \
  --checkpoint /path/to/student.ckpt --predict-mode caption \
  --scene-image /path/to/background.jpg --pose-npz /path/to/mhr_pose.npz \
  --depth-npz /path/to/depth.npz --eval-device cuda --vlm-device auto

uv run --no-sync python scripts/predict.py \
  --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml \
  --checkpoint /path/to/student.ckpt --predict-mode video-caption --caption-mode student_swap \
  --frames-dir /path/to/video/frames --max-frames 16 --vlm-device auto
```

The Gemma 3 host supports `native`, `teacher_swap`, and `student_swap` for dataset-level single-frame evaluation. `scripts/predict.py` supports `embedding`, `caption`, and `video-caption`; its caption modes are `native` and `student_swap`. Video student-swap requires a checkpoint and consumes per-frame pose/depth artifacts. Multi-frame teacher-swap is unsupported.

Caption evaluation retains `person_index: 0` once per frame, so `--max-samples` counts frames even when training uses all person instances. Depth inputs can cover all rendered bodies, while vector inputs represent the selected person. The evaluation prompt must match the stored reference prompt after trimming whitespace; mismatches fail before generation.

`--eval-device` controls student/tensor placement and the evaluation path; `--vlm-device` controls the host VLM's placement or device map. Deprecated `--device` is an alias for `--eval-device`. Native background controls are available through `--native-image-source background` and `configs/experiment/egoexo4d_dynamic_mini_native_masked_eval.yaml`.

`scripts/render_caption_demo.py` renders existing caption JSONL and metrics files into a static HTML report with copied assets. It does not run inference. `scripts/score_caption_jsonl.py` and `scripts/compare_caption_runs.py` support rescoring and comparison. See [inference details](docs/inference.md).

## Rendered-motion research

These workflows have separate configs, data contracts, outputs, and experiment notes:

| Workflow | Main entrypoints | Documentation |
| --- | --- | --- |
| Penn Action RGB/mesh and model/prompt comparisons | `data_preprocessing/scripts/run_penn_action_mesh_demo.py`, `data_preprocessing/scripts/run_penn_action_vlm_sweep.py` | [30-clip pilot results](docs/penn_action_vlm_sweep.md) |
| NTU60 MHR and released DrAction evaluation | `data_preprocessing/scripts/run_ntu_rgbd_demo.py` | [Demo/protocol](docs/ntu_rgbd_mhr_draction_demo.md), [completed baseline](docs/ntu_baseline_20260908.md) |
| MM-Fi SMPL mesh motion captions | `scripts/demo_mmfi_mesh_caption.py`, `scripts/compare_mmfi_mesh_captions.py` | [Pickle schema and original demo](docs/mmfi_mesh_caption_demo_20261027.md), [concise prediction/GT comparison](docs/mmfi_concise_pred_gt_20261102.md) |
| NTU background controls and SkeletonLLM stages | `data_preprocessing/scripts/run_ntu_extensions.py`, `scripts/run_skeletonllm_reproduction.py`, `scripts/run_skeletonllm_teacher.py` | [Extensions](docs/ntu_extensions_20260910.md), [local Qwen teacher](docs/skeletonllm_qwen_teacher.md) |
| Shared static mesh appearance with frozen Qwen3.5-9B | `scripts/run_mesh_appearance_pipeline.py`, `scripts/render_mesh_appearance_report.py` | [Static appearance run](docs/mesh_static_appearance_run.md) |
| Appearance diagnostics, temporal encodings, RGB-feature distillation, and camera-view sweeps | `scripts/run_mesh_accuracy.py`, `scripts/train_mesh_distillation.py`, `scripts/run_mesh_phase1_extended.py`, `scripts/run_mesh_phase2_instances.py`, `scripts/run_mesh_camera_view_sweep.py` | [Accuracy round](docs/mesh_accuracy_v2_run.md), [extended overfit protocol](docs/mesh_phase1_extended_run.md) |

The appearance experiments differentiate rendered colors through a frozen Qwen model while retaining fixed mesh geometry. Per-clip color tables are training-capacity diagnostics; their fitting accuracy does not establish generalization. GPU rasterization uses additional `nvdiffrast`/toolchain dependencies in an isolated environment documented by the run notes.

SkeletonLLM has a separate four-stage workflow, with renderer/temporal components and later LoRA training. Its local Qwen rationale teacher is an explicitly recorded variant of the paper's GPT-4o supervision. Released DrAction+Qwen, the full SkeletonLLM workflow, and the main token student must be reported separately. Historical environment paths such as `/data/yzhanghe/venvs/mesh-appearance` are absent on this host; consult the notes and adapt configs before attempting those workflows.

## Recorded results and status

Research results below are dated snapshots from the checked-in notes, not a report of currently running jobs:

| Evaluation | Recorded outcome |
| --- | --- |
| Penn Action, September 3, 2026; 30 clips, three visual conditions | Best tested local Qwen27B reasoning + text-example profile: 73/90 predictions correct, including 19/30 mesh-only. This is a small pilot. |
| NTU60, September 8, 2026; 48/12 action split and cross-subject test subjects | Gray MHR mesh + local Qwen: 2,465/3,291 (74.9012%); released DrAction + Qwen: 1,351/3,291 (41.0514%). Full RGB and RGB-overlay conditions were deferred. |
| Mesh appearance round, September 21, 2026 | Closed without a repeatable validation improvement: the combined RGB objective gained +1.67 percentage points in seed 0 and +0.00 in seed 1. Pose-conditioned phase 3 was not launched, and no new official held-out-action test inference was run for this round. |
| Follow-up protocol, September 22, 2026 | Extended matched-prompt overfit and camera-view tools are implemented. Their presence does not establish completed runs or a held-out accuracy gain. |

The NTU baseline uses 12 synchronized frames, a local Ollama `qwen3.8:27b` deployment tag, and condition-specific reasoning/text-example prompts. That tag is a local model name. Its results do not measure the main distilled token student or the jointly trained SkeletonLLM checkpoint. Preserve the [archived baseline](docs/ntu_baseline_20260908.md) when starting new experiments.

The September 21 notes record SkeletonLLM as manually paused; examples in documentation do not authorize resuming it. The main distillation and caption pipelines are implemented, but demonstrating that background-and-pose tokens preserve native RGB action understanding remains the research goal.

## Verification and known limitations

The October 6, 2026 environment setup installed Python 3.12.12, PyTorch 2.6.0+cu124, Lightning 2.6.1, Transformers 5.8.1, and all main extras. Imports, computations on both RTX 4090 D GPUs, Detectron2 CUDA ROIAlign, and NVIDIA EGL offscreen rendering were verified. The test snapshot was **412 passed, 2 skipped, 3 failed**.

The three failures are in `tests/test_video_caption_demo_html.py` and `tests/test_video_caption_demo_static_mesh_overlay.py`, which depend on existing ignored `.tmp/video_caption_demo_*` files whose HTML/runner lack the expected static-mesh-overlay condition. Those artifacts are not supplied by a clean checkout. An explicit GPU-renderer test is opt-in through `MESH_GPU_TEST=1` and needs the isolated renderer dependencies.

Dataset and checkpoint paths, SAM-3D-Body source links, historical CLI defaults, and isolated experiment environments require checking on a new host. Caption metrics use pseudo-reference text; pilot results, training-only diagnostics, and full protocol evaluations have distinct scopes.

## Repository map

```text
motion_understanding/
├── README.md, AGENTS.md, pyproject.toml, uv.lock, .python-version
├── configs/                     # data, model, trainer, experiment, VLM, eval, preprocessing
├── scripts/                     # training, inference, evaluation, reports, experiment orchestration
├── src/motion_understanding/
│   ├── data/                    # pose-image datasets, teacher caches, mesh sequences/motion
│   ├── models/                  # token students, teachers, mesh appearance, frozen Qwen helpers
│   ├── lightning/               # training/evaluation modules and caption callbacks
│   ├── losses/, metrics/        # embedding objectives and metrics
│   ├── inference/, evaluation/  # vision swaps, Gemma 3 host, caption evaluation
│   ├── rendering/               # fixed and temporal mesh-color rendering
│   └── visualization/, utils/
├── tests/
├── docs/                        # architecture, contracts, protocols, dated research notes
└── data_preprocessing/
    ├── README.md
    ├── scripts/
    ├── src/preprocessing/
    └── third_party/sam-3d-body/  # local packaging shim and source symlinks
```
