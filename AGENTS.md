# AGENTS.md

## 1. Project and current scope

This repository studies scene-grounded human motion understanding with VLMs. The current pivot investigates token dropping/merging for extracted human mesh videos. PyTorch Lightning is the preferred training framework. There are three related research tracks with separate experiment contracts:

- Visual-token distillation: a student reads the configured scene background plus a pose vector or rendered pose-depth/mask channels and predicts tokens from a frozen teacher reading the original `frame.jpg`. The student can replace the host VLM's vision path.
- Rendered-motion research: Penn Action/NTU action benchmarks, background controls, differentiable mesh-appearance training through frozen Qwen, temporal appearance and RGB-feature diagnostics, and an isolated SkeletonLLM workflow.
- Mesh-video token efficiency: native first-vision-layer attention diagnostics for Gemma 3 4B and Qwen3.5-9B (`docs/mesh_token_attention_20261009.md`). The five-clip Qwen Direct drop trial (`docs/mesh_token_drop_20261010.md`) completed: 3/5 correct for full and dropped inputs, one improvement and one regression, 92.81% fewer visual language tokens. Matched warm batch-one performance (`docs/mesh_token_drop_performance_20261010.md`) completed: with 64 output tokens, 82.31% fewer counted FLOPs, 1.27× model throughput, and 4.49% lower summed per-GPU peak allocated memory. The complete 3,291-clip held-out NTU comparison (`docs/ntu_mesh_token_drop_full_20261011.md`) also completed: JSON-parser accuracy 68.43% → 61.26%; independent exact-label-field accuracy 69.04% → 63.32%. The four-condition follow-up (`docs/ntu_mesh_token_conditions_20261011.md`) completed: per-frame background merging scored 51.50% primary / 53.45% exact-label accuracy; tight frame crops scored 70.86% / 71.47%. Fresh matched performance found merge 81.83% fewer FLOPs and 1.27× model throughput, crop 37.03% fewer FLOPs and 1.12× model throughput; crop including its CPU preprocessing was 5.48% slower than full. Other merging/pruning rules remain follow-ups.

The fresh full/crop model-size repeat (`docs/ntu_mesh_crop_repeat_20261011.md`) completed with 19,746 new responses: 9B exactly reproduced 68.43% → 70.86% (+2.43 pp), 4B scored 66.94% → 64.21% (−2.73 pp), and 2B scored 54.60% → 45.85% (−8.75 pp). All 6,582 previous 9B decoded responses match; previous crop IDs also match, while previous full IDs were not saved. 2B off-list label variants increased from 198 to 688; preserve this adherence diagnostic separately from both established accuracy metrics. Greedy repeats check reproducibility rather than independent stochastic-run evidence. Official smaller checkpoints also change the vision tower; do not attribute results solely to language-model size.

The full/drop input-length performance sweep (`docs/ntu_mesh_token_length_20261012.md`) completed at 4/8/12/24/48/96 images on the same five clips: fixed-64 model throughput speedup 1.08×/1.17×/1.27×/1.59×/2.20×/3.22×; at 96 images, 15.07 → 48.57 frames/s and 2.55× including processor/H2D. It has 300 measured requests and 120 warmups. Above twelve images, consecutive repeated source frames control length and foreground fraction; this is not a natural long-video or accuracy experiment. Keep frames/s, videos/s and relative speedup distinct.

Progressive ToMe (`docs/ntu_mesh_tome_20261013.md`) is implemented for Qwen3.5-9B as a frame-local native 2×2-group adaptation: K-based bipartite matching after each attention residual, mass-weighted slot pooling before MLP, proportional vision attention and original-position centroids. After loading and repeatability fixes (`docs/ntu_mesh_tome_restart_20261015.md`), single-GPU v3 passed native gates and a full pilot timing/profile workload, then was intentionally stopped at the user's request. The completed ToMe-only trial (`docs/ntu_mesh_tome_two_gpu_20261015.md`, `configs/eval/ntu_mesh_tome_two_gpu_20261015.json`) used the historical two-GPU device map for fresh ToMe performance and disjoint single-GPU accuracy partitions afterward: 13,164 fresh responses cover all 3,291 clips at r=1/2/4/6; primary accuracy is 68.19% / 67.09% / 66.18% / 55.48%, and secondary exact-label accuracy is 68.98% / 68.25% / 67.61% / 57.00%. All 200 timed requests, 80 warmups and 40 untimed FLOP passes completed. Relative to full, r=1 loses 0.24 pp with 6.84% lower model throughput; r=4 reduces estimated FLOPs 48.38% and raises throughput 5.49%, losing 2.25 pp; r=6 raises throughput 15.43%, losing 12.94 pp. Summed peak allocated memory stays near or above full. Historical full/drop/crop/background-pooling accuracy and two-GPU performance are reused with strict provenance and contract/coverage/hardware checks. This is a comparison across sessions, not a fresh baseline repeat. Real native/zero-merge/custom-attention gates, final coverage/mass/hash audits and 59 focused CPU tests passed. Driver 580.178.04 differs from historical 580.173.02 and must remain explicit in comparison provenance. Final artifacts are under `/data/shared/ntu_mesh_tome_20261015/two_gpu_tome_only_v2/report/`; check completion and validation markers before describing runtime state. Preserve deterministic CUDA scatter sums for feature/position pooling. Keep failed/superseded roots separate; do not substitute their partial records or present background-mask pooling as progressive ToMe.

Implemented token-student architectures are `vector_mlp`, `pose_depth_gated_query_decoder`, `pose_depth_cross_attention_query_decoder`, and `siglip_pose_residual_adapter`. SigLIP base uses 196 tokens of width 768 at 224px; SO400M uses 729 tokens of width 1152 at 384px. The teacher registry includes SigLIP, CLIP, and explicit random smoke teachers. Gemma 3 is the implemented host for student/teacher vision swaps.

Residual-adapter stage 1 freezes the student SigLIP tower; stage 2 fine-tunes its top three blocks at a lower learning rate. The distillation teacher stays frozen in both stages. Mesh appearance changes rendered colors with fixed geometry and frozen Qwen. SkeletonLLM's later LoRA stages belong to its separate workflow; do not apply them to the main token student implicitly.

Distinguish the 384px SO400M distillation teacher from native Gemma 3's 896px, 4,096-token vision tower. Qwen3.5 video tokens contain two input frames; first-layer attention has separate spatial segments per temporal patch. Preserve its merger-block token order when projecting heatmaps. Native pooling/merging and downstream action accuracy must be accounted for before claiming token-efficiency gains.

Default task boundaries:

- Preserve existing preprocessing schemas and their consumers.
- Keep architecture changes and experiment launches within the requested scope.
- Broad architecture search and end-to-end VLM fine-tuning are outside the main distillation workflow unless explicitly requested.
- Preserve historical benchmarks, checkpoints, source snapshots, and report scopes when adding experiments.

The background attention-sink investigation (`docs/ntu_mesh_attention_sink_20261021.md`, `configs/eval/ntu_mesh_attention_sink_20261021.json`) completed 120 screening clips across sixteen fresh conditions, 24 native diagnostic clips and focused Deep4/random confirmation on the remaining 3,171 clips. The final audit and completion markers under `/data/shared/ntu_mesh_attention_sink_20261021/run_v3/confirmation_focused_v1/report/` passed; all 240 fresh full/drop control responses matched historical responses. Full-test primary/exact-label accuracy is **62.63%/65.69% for Deep4**, **61.38%/63.99% for matched Random4**, versus historical drop **61.26%/63.32%**. Deep4 adds four original unpooled background groups per frame, keeping original positions and 89.14% fewer visual tokens than full. Its +1.37 pp primary recovery remains below full/crop. Independent confirmation gains are +1.36 pp versus drop (descriptive paired-clip 95% interval +0.06 to +2.65 pp) and +1.17 pp versus random (−0.06 to +2.43 pp); subject/camera dependence is not modeled, and superiority to random remains uncertain. Fixed Deep4 positions 9/4/125/35 capture 35.32% of native block-17 mesh-query attention; first-layer-selected anchors capture only 1.61% there. Do not claim sink removal alone causes the accuracy gap or that native maps measure post-pruning vision distributions. The superseded four-condition confirmation has only 27 clips per worker and must not contribute its partial records; late-drop controls remain 120-clip diagnostics. Native crop auditing found 5.14× more mesh-containing groups on the same 24 clips, so foreground resolution is another possible contributor. Keep malformed-JSON failures separate from exact-label accuracy. Historical baselines are reused with provenance; current driver 580.178.04 differs from original 580.173.02. No new FLOP/throughput/memory benchmark was performed; shared diagnostic elapsed times are not throughput.

The requested Deep8/16/32 follow-up (`docs/ntu_mesh_deep_sink_budgets_20261022.md`, `configs/eval/ntu_mesh_deep_sink_budgets_20261022.json`) completed under `/data/shared/ntu_mesh_attention_sink_20261022/deep_budget_v1`; completion and final audit markers were verified on October 27. All three prespecified budgets cover all 3,291 original clips, with **10,233 fresh responses** including 360 exact-matching full/drop/Deep4 controls and identical Deep4 IDs/anchors. Full-test primary accuracy is **62.96% / 64.87% / 65.85%** and exact-label accuracy **66.36% / 66.48% / 67.61%**, with mean LM visual tokens **282.67 / 378.67 / 570.67**. Deep32 gains **4.59 pp** over drop with **73.58% fewer visual tokens than full**, remaining **2.58 pp below full** and **5.01 pp below crop**. Preserve the exact Deep4 calibration and nested, original, unpooled per-frame background groups. No winner selection or new matched-random conditions; larger-budget results cannot isolate sink specificity from token count. Remaining-clip Deep8/16/32 primary accuracy is **63.04% / 64.84% / 65.82%**; the paired Deep8-minus-Deep4 95% interval includes zero, while Deep16/32 gains are larger. These descriptive clip statistics do not model subject/camera dependence or constitute a new untouched test population. Real native parity passed in all four workers; final complete coverage, raw-response, source/frame hash and per-frame budget audits passed. The focused CPU set including vision-attention checks passed 52 tests. Native full-input attention on the same 24 calibration clips puts Deep8/16/32's retained block-17 mass at 50.31%/53.00%/54.79%; this does not measure post-pruning distributions. Check saved markers rather than relaunching completed jobs, and preserve frozen inference sources. No new FLOP/throughput/memory measurements.

## 2. Environment and dependencies

The main project requires Python `==3.12.*` and targets Linux x86_64. Use `uv`, `.python-version`, and the checked-in `uv.lock`. PyTorch/Torchvision use the CUDA 12.4 wheel index. `torchdata==0.11.0` is declared for stateful mesh-training loaders.

Recommended commands from the repository root:

```bash
uv sync --locked                                  # training
uv sync --locked --extra dev                      # training and test/lint tools
uv sync --locked --extra eval                     # caption metrics
uv sync --locked --extra preprocessing            # preprocessing stack
uv sync --locked --all-extras                     # complete main development environment
uv run --no-sync python --version
uv run --no-sync pytest -q tests
```

Use `uv run --no-sync <command>` after syncing the needed extras, or activate `.venv`. Do not rely on the shell's default Python or install into the active Conda environment unintentionally. When dependencies change, update `pyproject.toml` and `uv.lock` together without upgrading unrelated packages.

Native preprocessing build and rendering details are in `data_preprocessing/README.md`. Detectron2 requires a C++ compiler and CUDA toolkit for GPU builds. The deliberate `iopath==0.1.10` override satisfies SAM3 but produces a known Detectron2 version-constraint warning in `uv pip check`; do not silently remove it.

`data_preprocessing/third_party/sam-3d-body` is a packaging shim whose source symlinks currently resolve into `/home/yzhanghe/MmMvHPE/third_party/sam-3d-body`. Check those links on another host. Mesh appearance and SkeletonLLM have isolated historical environments with extra renderer/model dependencies; do not downgrade or treat the main `.venv` as interchangeable with them.

## 3. Repository map and entrypoints

```text
motion_understanding/
├── README.md, AGENTS.md, pyproject.toml, uv.lock, .python-version
├── configs/
│   ├── data/, model/, trainer/, experiment/
│   └── vlm/, eval/, preprocessing/
├── scripts/
│   ├── train.py, test.py, predict.py, visualize.py
│   ├── render_caption_demo.py, score_caption_jsonl.py, compare_caption_runs.py
│   ├── train_mesh_appearance.py, train_mesh_distillation.py
│   └── run_*, evaluate_*, audit_*, render_*, recovery/archival helpers
├── src/motion_understanding/
│   ├── data/, models/, lightning/, losses/, metrics/
│   ├── inference/, evaluation/, rendering/
│   └── visualization/, utils/
├── tests/
├── docs/
└── data_preprocessing/
    ├── README.md, scripts/, src/preprocessing/
    └── third_party/sam-3d-body/
```

Teacher-token precomputation is `data_preprocessing/scripts/patch_teacher_embeddings.py`; reference-caption generation is `data_preprocessing/scripts/patch_reference_captions.py`. There is no `scripts/precompute_teacher_embeddings.py`.

Always pass an existing experiment file through `--config` for training, testing, and prediction. Their default still references a removed historical baseline, and `configs/config.yaml` retains that name. Relevant checked-in experiments include:

- `configs/experiment/pose_depth_cross_attention_query_decoder_v1.yaml`
- `configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml`
- `configs/experiment/person_in_context_full_siglip_pose_residual_adapter_so400m_v1.yaml`
- `configs/experiment/person_in_context_full_siglip_pose_residual_adapter_so400m_v2.yaml`
- `configs/experiment/egoexo4d_dynamic_mini_siglip_pose_residual_so400m_v1.yaml`
- `configs/experiment/ntu_mesh_static_qwen35.yaml` for the separate appearance pipeline

Historical absolute dataset, checkpoint, output, and interpreter paths are not evidence that those assets exist here. `/opt/data/panoptic_office1_pose` and the historical `/data/yzhanghe/venvs/mesh-appearance` runtime were absent during the October 6, 2026 setup. Check the applicable config and assets before running GPU work.

## 4. Data, training, and inference contracts

- The main reader uses manifest-based frame artifacts: background, `frame.jpg`, `mhr_pose.npz`, camera/detections metadata, and optional depth, teacher-token caches, and reference captions.
- Preserve native manifest splits and frame/person identities. Full Person-in-Context configs select `background_omnieraser.jpg` and skip missing backgrounds; teacher targets remain associated with `frame.jpg`.
- Pose-depth inputs normally contain normalized depth and mask as `[2, H, W]`. Validate dimensions, masks, and token-grid compatibility explicitly.
- Cached teacher tokens are frame-level and shared by person instances. With cached mode enabled, missing or mismatched targets must fail; do not introduce silent online/random fallback.
- Real teacher-loading failures must surface unless a random fallback is explicitly configured for a smoke run.
- Keep pure model code separate from Lightning training/evaluation orchestration.
- Embedding loss supports MSE, cosine, Smooth L1, and foreground weighting. Respect each trainer's checkpoint monitor: query-decoder defaults use `val/loss`; residual-adapter configs use global `val/mse`.
- Training caption evaluation is config-driven and separate from embedding checkpoint selection. The SO400M Panoptic gated config enables step-based captions; Person-in-Context residual-adapter configs disable them.
- Caption evaluation uses VLM-generated pseudo-reference captions, not human annotations. Preserve model keys, prompt text, and normalization provenance. Evaluation/reference prompts must match after trimming surrounding whitespace.
- Caption evaluation retains one `person_index: 0` representative per frame; sample limits count frames. Do not treat all-person training instances as independent caption-evaluation frames.
- Preserve Hugging Face output/API parity in `inference/vlm_bridge.py` and host integrations. Dataset-level Gemma 3 evaluation supports native, teacher-swap, and student-swap; video prediction supports native and student-swap. Multi-frame teacher-swap remains unsupported.
- Keep `--eval-device` and `--vlm-device` semantics separate. `--device` is a deprecated alias for evaluation placement.
- `--init-checkpoint` initializes student weights for a new run; it does not restore optimizer/trainer state. Mesh resume paths use their own stateful-loader/checkpoint contracts.

## 5. Research provenance and recorded status

Consult dated notes and actual completion markers before describing a run as active or complete. Checked-in scripts and historical commands do not establish current runtime state.

- `docs/ntu_baseline_20260908.md` records the completed 3,291-clip NTU60 48/12 cross-subject benchmark: gray MHR+local Qwen 74.9012%, released DrAction+Qwen 41.0514%. RGB/overlay full evaluations were deferred. Preserve the original roots and archives; use a new output root for new experiments.
- Released DrAction+Qwen, a completed full SkeletonLLM model, and the distilled token student are distinct conditions. Do not present one as another's reproduction/result. `qwen3.8:27b` is a local deployment tag.
- `docs/mesh_accuracy_v2_run.md` records the September 21 round's closure without a repeatable validation gain. Extended overfit protocols and camera-view tooling are follow-ups; do not infer their completion or generalization from code alone.
- Per-clip appearance tables and tiny-set overfit measurements are diagnostic controls. Keep training-only, validation, pilot/demo, and official held-out results separate.
- Preserve fixed sampling, action/subject splits, prompt/parser definitions, Gray parity, geometry/topology, source/config hashes, and resume contracts. Changes to a benchmark contract require a separately recorded trial/output.
- The dated notes record SkeletonLLM as manually paused. Do not resume it without an explicit user instruction. Check existing GPU use and pipeline locks before an authorized launch; preserve unrelated jobs.
- The local Qwen rationale teacher is a separate supervision variant from the paper's GPT-4o teacher. Keep paid-teacher gates intact and use the applicable workflow's explicit authorization/configuration.

## 6. Verification

Run checks appropriate to the change. The complete main test suite includes preprocessing helpers and needs the required extras. Use existing focused tests where possible; separate optional real-GPU/model checks from CPU tests and do not download large assets merely to validate a documentation change.

The October 6, 2026 environment verification recorded 412 passed, 2 skipped, and 3 failures. The failing tests are in `tests/test_video_caption_demo_html.py` and `tests/test_video_caption_demo_static_mesh_overlay.py`; they read ignored `.tmp/video_caption_demo_*` reports/runner files and expect a static-mesh-overlay condition missing from those local artifacts. A clean checkout does not provide those files. Do not mask those failures or rewrite unrelated experiment artifacts to make a test run appear clean. The opt-in renderer check uses `MESH_GPU_TEST=1` and needs the isolated GPU dependencies.

For documentation-only changes, verify referenced files, explicit CLI flags/config loading, and `git diff --check`; rerun the full suite only when new concerns justify it. Never claim a benchmark or training run passed based solely on unit tests.

For mesh-token attention, run `tests/test_vision_attention.py`. The real checkpoint probe also compares Q/K/V with native model dispatch and checks attention normalization. Preserve native-resolution maps and hashes; the interactive display downsamples Gemma maps and quantizes values, so use the saved NPZ for quantitative analysis. The current silhouette heuristic requires lossless gray-mesh-on-black frames.

For Qwen token dropping, also run `tests/test_qwen_mesh_token_drop.py`. Keep complete native 2×2 merger groups containing any mesh pixel, and preserve original vision/LM spatial coordinates and all text tokens. The measured Direct trial uses twelve separate images, not paired native-video frames. Keep HF BF16 results separate from historical Ollama Q4_K_M. Verify real all-keep vision/logit/generation parity before interpreting a new pruning path.

For performance, run `tests/test_qwen_mesh_token_drop_performance.py`. Keep fixed-output and EOS-stopping throughput separate; token one comes from prefill, so N outputs require N−1 cached calls. FLOPs are an arithmetic estimate, including GQA-aware dense SDPA and basic recurrence operations, with the documented kernel exclusions. Count FLOPs in separate untimed passes. Summed per-GPU allocated peaks include weights and are not simultaneous totals or allocator-reserved memory.

For input-length sweeps, also run `tests/test_qwen_mesh_length_benchmark.py`. Use `scripts/benchmark_ntu_mesh_token_lengths.py` and audit/export with `scripts/plot_ntu_mesh_token_lengths.py`. Require complete unique warmup/measured pairs, historical and current source hashes, native all-keep feature/logit/fixed-output parity and matching timed IDs. Preserve repetition/sampling provenance and verify longer-input token counts scale with repeated frames. Descriptive paired-workload bootstrap intervals do not establish population confidence or independent-run reproducibility. Keep GPU model throughput separate from processor/H2D-inclusive throughput.

For full NTU accuracy, run `tests/test_ntu_mesh_token_drop_evaluation.py`. Preserve all 3,291 original official-valid clips from the 48/12 cross-subject held-out test manifest. Its 198 black mesh frames span 46 clips; remove their visual tokens but retain frame boundary text and original positions, with no extra clip exclusions or background anchors. Verify complete, nonoverlapping worker coverage before reporting full-test accuracy; invalid answers remain in the denominator.

Keep the full trial's primary JSON parser separate from its secondary exact-label-field metric. The latter accepts an unambiguous quoted allowed label when evidence JSON is malformed; it does not repair responses, guess labels from prose, or retry inference. The original rendered mesh can touch image borders: validate inventory/hashes instead of applying the five-clip reader's border heuristic to the whole test set.

For the four-condition extension, run `tests/test_qwen_mesh_token_conditions.py` and `tests/test_ntu_mesh_token_condition_evaluation.py` with the previous focused checks. Background merge pools native 2×2 group slots separately before vision block zero, retains every foreground group, uses mean source positions and proportional vision attention, and yields one background LM token per frame; do not describe this as the full progressive ToMe algorithm. Crops use the tight union of all nonzero original pixels per frame and native variable-size resizing. Preserve original all-black frames in crop and one background group in merge. Reuse verified full/drop outputs with provenance; validate all four unique records per original clip, independent crop boxes, original frame hashes and conserved merge token mass. Keep model throughput separate from throughput including CPU crop/processor/H2D.

For fresh full/crop model-size repeats, also run `tests/test_ntu_mesh_crop_repeat_evaluation.py`. Use `scripts/prepare_qwen_mesh_checkpoint.py` for pinned checkpoints/manifests and `scripts/evaluate_ntu_mesh_crop_repeat.py` for fresh pairs; do not reuse old 9B inference when a repeat is requested. Require all 3,291 original clips per model, exact native real-checkpoint parity, independent crop boxes and original frame hashes. Keep checkpoint, input, prompt, generation, runtime and code provenance explicit. Raw off-list-label counts do not normalize synonyms, repair responses or create an alternate accuracy. Distinguish clip-level statistics, descriptive subject bootstrap and per-action effects.

For progressive ToMe, also run `tests/test_qwen_mesh_tome.py` and `tests/test_ntu_mesh_tome_evaluation.py` with the existing drop/condition/performance checks. Preserve frame isolation, four native slot identities, all original group membership and mass, progressive after-attention/before-MLP placement and both vision/LM positional centroids. r counts groups per layer, with a half-current-groups cap. Require real native zero-merge feature/logit/EOS and fixed64 parity plus native custom-attention/K-metric parity. Source mass is conserved; surviving destination anchors do not represent dropped mesh information. The active ToMe-only two-GPU trial reuses the completed baseline accuracy and performance with immutable hashes and complete coverage/contract checks, and freshly evaluates four ToMe budgets. Performance must match the historical two-GPU device map, runtime, hardware and measurement conventions; distinguish historical references from fresh ToMe. The superseded single-GPU trial required fresh baselines and selected-GPU-only CUDA calls; do not apply its placement contract to the new two-GPU trial. Audit unique complete worker and warmup/measured/profile coverage, matching profiled IDs and immutable source snapshots. Accuracy partitions are distinct from GPU IDs and must finish on one available GPU without waiting for a second. CPU-staged loading must preserve complete checkpoint weights and BF16 inference; record the loading receipt. With overlap enabled, accuracy may run on the other GPU during performance, then both GPUs can run disjoint accuracy partitions; never share the selected performance GPU between concurrent stages. The queue preserves external jobs; never report pending measurements as results.

## 7. Documentation and Git

Primary documentation:

- `README.md`: project scope, main environment, supported workflows, recorded results, and known limitations.
- `data_preprocessing/README.md`: preprocessing commands, native build/rendering requirements, and output validation.
- `docs/overview.md`, `docs/dataset.md`, `docs/teachers.md`, `docs/inference.md`: architecture and interface contracts.
- Dated notes in `docs/`: experiment protocols, provenance, result scopes, and historical status.

Keep preprocessing and training documentation decoupled. Document teacher/host assumptions when adding a backend, check that example files exist, and distinguish implemented capabilities from measured results. Keep historical notes as historical evidence instead of converting them into launch instructions.

Keep changes small and scoped. Avoid destructive history edits, do not amend commits unless explicitly requested, do not revert unrelated user changes, and use commit messages describing the actual change. Prefer the simplest reproducible implementation that makes the experiment easy to falsify.
