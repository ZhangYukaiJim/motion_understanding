# Static mesh appearance with frozen Qwen3.5-9B

Date: 2026-09-16. Status: implementation plan, not an implemented experiment.
Code snapshot before this plan: `ba50f5a` on `codex/ntu-skeletonllm-demo`.
The snapshot passed CPU tests (290 passed, 1 skipped). Push was attempted but
blocked by missing GitHub HTTPS authentication. This document does not start,
reschedule, or modify the existing GPU 1 experiments.

## 1. Question and fixed scope

Can one shared, learned body-surface color field improve action recognition on
the NTU60 48/12 cross-subject protocol, while mesh geometry and Qwen stay fixed?

- Input: the existing kind of camera-aligned MHR meshes, all people, 12 ordered
  frames per clip, black background, no RGB objects or scene context.
- Trainable: only a small static surface-color MLP, shared across all clips,
  frames, people, subjects, and action classes.
- Frozen: mesh positions, topology, cameras, lighting, visibility, opacity,
  Qwen vision encoder, multimodal projector, and language model.
- No Gaussian representation, pose-conditioned colors, velocities, temporal
  network, LoRA, teacher rationales, or generated CoT targets in v1.
- Fixed template coordinates index colors; they do not change the camera view.
- Do not alter the original gray-mesh, SkeletonLLM, or student-token experiments.

## 2. Existing code and reuse boundaries

Use the NTU parser, split constants, official missing-skeleton list, skeleton
boxes, SAM-3D-Body wrapper, and MHR topology extraction from the preprocessing
package. In particular:

- `/home/yzhanghe/motion_understanding/data_preprocessing/src/preprocessing/datasets/ntu_rgbd.py`
- `/home/yzhanghe/motion_understanding/data_preprocessing/src/preprocessing/rendering/mhr_topology.py`
- `/home/yzhanghe/motion_understanding/data_preprocessing/scripts/run_ntu_rgbd_demo.py`

The existing `_prepare_sequence` also invokes DrAction to obtain frame indices.
Do not copy that GPU dependency into mesh-training preparation. Extract/reuse
the deterministic sampling rule without loading the DrAction model, and test
it against existing manifest indices. Keep existing evaluation caches read-only.

The existing `MeshRgbRenderer` uses pyrender/NumPy/uint8. Keep it unchanged for
historical results; it is not the differentiable training path. Also do not
reuse `PoseImageDistillLightningModule._target_tokens`: its `no_grad()` block
is appropriate for embedding targets, not for this objective.

Reuse benchmark parsing, summaries, atomic writes, and fingerprint conventions
from the NTU scripts. Keep the new experiment's configuration and output root
separate, rather than changing the immutable extension-suite config.

Local inspection found Transformers 5.8.1, PyTorch 2.6.0+cu124, and Lightning
2.6.1. The installed Transformers contains `Qwen3_5ForConditionalGeneration`,
with pixel/grid inputs and a Qwen3VLProcessor mapping. This is not evidence
that the requested checkpoint, required kernels, or backward path are ready.
Official model metadata could not be retrieved in this session. P0 below must
verify and pin the actual checkpoint and processor before training.

## 3. Model and loss

Let `x_i` be vertex i's coordinate in one fixed neutral MHR template. Normalize
it once with one global scale; never use the current posed vertices or a
different person's shape as the color-network input.

```text
fixed template coordinates [V, 3]
    -> MLP: 3 -> 64 -> 64 -> 3, SiLU hidden activations
    -> sigmoid -> shared vertex RGB [V, 3]
    -> fixed per-frame surface interpolation and shading
    -> differentiable image preprocessing
    -> frozen Qwen3.5-9B
    -> action-label token loss
```

Initialize the last layer to reproduce `(0.62, 0.65, 0.68)` everywhere, using
zero output weights and a logit-gray bias. Verify that earlier layers start
receiving gradients after the output layer's first updates. No vertex-ID,
subject-ID, clip-ID, action-ID, or per-person embedding is learned.

Proposed initial objective:

```text
loss = action_token_cross_entropy
     + 1e-3 * mean_over_edges(||color_i - color_j||^2)
     + 1e-4 * mean_over_vertices(||color_i - initial_gray||^2)
```

These coefficients are initial pilot settings, not established optima. Log
the unweighted and weighted components. Tune only on training-domain validation.
Supervise the action-name tokens and terminal EOS; mask input, image, and other
prompt tokens. Check causal label shifting explicitly. Do not create explanation
targets or optimize only the vision encoder's output as a surrogate objective.

## 4. Data contract and preparation

Source pool: the 32,070 audited SkeletonLLM MQA records restricted to the 48 seen
classes and official training subjects. These records provide IDs and labels,
not a ready-made MHR training cache. Audit RGB availability before scheduling
mesh extraction; missing AVI files require licensed-data preparation first.

Pilot target:

- Training: 20 clips per seen class, approximately 960 clips.
- Validation: 5 clips per seen class, approximately 240 clips, using a fixed
  disjoint subset of official training subjects, chosen before fitting.
- Preserve class coverage and spread samples across camera/setup/repetition.
  Record chosen subject IDs and random seed in immutable manifests. Fail on
  infeasible quotas; do not silently substitute official test subjects.
- Never use the 3,291 official held-out evaluation clips, their images, or their
  labels to fit colors, select checkpoints, or choose hyperparameters.

Create explicit paired RGB/skeleton inventory rather than relying solely on an
iterator that skips unmatched files. Apply the official exclusion list, check
RGB/skeleton frame alignment, and persist every exclusion with its reason.
All cameras of a sequence remain in the same subject split. Check no sequence
ID overlap with validation or the official evaluation manifest.

Each selected clip stores, per sampled frame:

- All people: `pred_vertices`, `pred_cam_t`, and a shared verified topology.
- Camera intrinsic, source image dimensions, source frame index, frame count,
  FPS/timestamp, tracked body IDs where available, and extraction status.
- Source/checkpoint/code hashes and the deterministic sampling policy.

Reuse `mhr_pose.npz` plus metadata semantics; do not change the Panoptic schema.
Export the neutral template and faces once with checksums. Validate vertex
count/order against every cached person rather than hard-coding the one observed
18,439-vertex sample. Pose extraction runs offline, never in a training worker.

Missing-person policy must be explicit. Recognized empty/no-tracked-person
frames reproduce the baseline black-frame behavior; corrupt poses, unexpected
NaNs, mismatched person counts, or invalid cameras are errors, not silent drops.
Report these counts by split. Every visual condition uses the identical frame
and person set, including difficult two-person examples.

## 5. Differentiable rendering and image preprocessing

Because only colors change, rasterization need not participate in autograd.
Use a tested rasterizer, initially nvdiffrast subject to environment validation,
to precompute triangle indices, barycentric weights, coverage, and fixed light
terms for each frame. Rasterize all people into one depth buffer so mutual
occlusion is handled jointly. Share the same color field across people.

At training time, gather the visible triangle's vertex colors, interpolate
with the cached weights, apply fixed smooth-normal shading/tone mapping, and
composite over black, entirely in torch. Opacity and visibility stay fixed.
Use a documented supersampling/downsampling rule for antialiasing; cache or
recompute its geometry-only terms. Do not imply identical shading to pyrender.

Choose effective raster dimensions from a fixed Qwen image-pixel budget while
preserving source aspect ratio and field of view. Scale camera intrinsics
accordingly; never center/crop each person independently or stretch to a square.
Initial budget: at most 448*448 pixels per frame, subject to P0/P2 validation.
Record actual dimensions and visual-token count, not merely this upper bound.

First audit the installed torch-based image processor's gradient behavior.
Reuse it if it preserves autograd; otherwise implement only the necessary torch
resize/normalize/patch packing operations and compare against the pinned
processor. Text tokens and geometry-dependent grid metadata may be cached;
rendered pixels, vision embeddings, and their gradients may not be detached.
Validate image-placeholder count/order, `image_grid_thw`, multimodal token-type
IDs, position handling, patch merge order, and twelve-image semantics. Do not
switch from ordered images to native video inputs without a separate experiment.

No PIL/NumPy conversion, uint8 quantization, detach, or `inference_mode` is
allowed in the differentiable pixel path. PNG/video export is evaluation-only.
Compare float rendering to the exported 8-bit path before interpreting transfer
results. Measure raster-cache size and I/O on 32 clips before building all caches;
use versioned per-clip cache files and bounded workers, not a huge dense RAM load.

## 6. Frozen Qwen integration and memory gate

Use the actual Qwen3.5-9B multimodal checkpoint, with pinned revision, tokenizer,
processor, chat template, and weight precision. Match its identity to the local
Ollama model as far as metadata allows; a shared display name is not proof of
identical weights. Keep remote-code execution off unless explicitly justified.

The wrapper exposes a tensor-based action loss and evaluation generation. Set
every backbone parameter to `requires_grad=False` and keep dropout disabled,
but retain autograd through vision, projector, and language decoder. Do not
use the old Ollama HTTP client as a training backend.

Start with microbatch 1 and gradient accumulation 4. Try BF16 with bounded visual
tokens, `use_cache=False`, and non-reentrant activation checkpointing. Verify
checkpointing actually executes with the frozen/eval-mode backbone. If full
sequence logits dominate memory, add an answer-position-only logits path only
after testing loss and gradient equivalence on a tiny fixture.

A 9B backbone with twelve-image backward on a 24 GiB GPU is a feasibility gate,
not an assumption. First test one frame, then the full twelve-frame input. If
BF16 does not fit, test a separately identified frozen 4-bit training backend
with BF16 compute and validated pixel gradients. This is not automatically the
same quantization as Ollama Q4_K_M. Do not silently reduce frames, change model,
or occupy GPU 0 to make a run fit. Stop and report options if the fixed target
remains infeasible. Do not upgrade the running shared environment in place;
pin a separate Python 3.12 environment if dependency changes are needed.

## 7. Training protocol

- Training prompt: generic mesh-only explanation, chronological images, the 48
  seen candidate labels, and a direct action-name response. No few-shot examples
  or native thinking. Do not reuse hard-coded held-out-class examples or the
  benchmark's twelve-class discrimination guide in training.
- Warmup check: 16-32 training clips, up to 100 optimizer steps; verify finite
  loss, nonzero pixel/color gradients, changing colors, and unchanged VLM weights.
  Improvement in training likelihood is a plumbing check, not a test result.
- Pilot defaults: AdamW, learning rate 1e-3, weight decay 0, microbatch 1,
  accumulation 4, max 1,000 optimizer steps, clipping 1.0, seed 0.
- Evaluate training-domain validation and save every 100 optimizer steps. Select
  by fixed-prompt validation exact-match accuracy, breaking ties by label NLL;
  do not select using the official twelve held-out classes.
- Fix the setup before official evaluation. Report seen-class validation and
  unseen-class test separately; seen-class validation is not a proxy guarantee
  of transfer to unseen actions. A pseudo-unseen split within the 48 classes is
  a later diagnostic, not a reason to tune on the actual twelve test classes.
- A follow-on multi-seed or larger-data run is a separate, predeclared experiment,
  not adaptive searching against official test scores.

Use a dedicated Lightning module and datamodule. Keep pure appearance, rendering,
and Qwen interface code outside Lightning. Optimizer contains only color-network
parameters. Save adapter-only model state plus optimizer, scheduler, scaler,
RNG, sampler/trainer state, and pinned-backbone metadata for resumption; do not
write the frozen 9B weights every 100 steps. Implement and test an explicit strict
loader for this format rather than hiding missing keys with global `strict=False`.

## 8. Fair evaluation and demo

Evaluate the same 3,291 clips and exact saved twelve-frame indices. Required
conditions: historical gray, new-renderer gray, and learned static appearance.
Add a fixed body-part-color control using a validated topology/part mapping; if
that mapping is unavailable, mark it pending rather than inventing anatomy.

Use Direct as the primary profile and existing textual Few-shot as secondary.
The old condition prompt explicitly describes gray meshes. Define one shared,
color-neutral mesh explanation for all new-renderer conditions, hold all other
instructions/candidate ordering/generation settings fixed, and rerun the matched
gray control. Historical scores are references, not matched new-prompt baselines.
The inherited few-shot/discrimination guidance must remain visible in the report;
do not label that evaluation strict prompt-free zero-shot recognition.

Two separately labeled backend comparisons:

1. White-box Qwen backend: new gray vs learned color, same weights, precision,
   processor, prompt, and decoding. Establish the learning effect here.
2. Existing Ollama Qwen3.5:9b: export both matched conditions identically and run
   the existing evaluation harness. Establish whether the appearance transfers
   to the deployment backend. Do not compare a new BF16 score only against an
   old Q4 score and attribute the difference to color.

Reuse exact-label parsing and unparsed-count reporting. Save per-clip predictions,
label confidence/NLL where available, confusion matrices, per-class accuracy,
latency, peak memory, prompt, model digest/revision, render/checkpoint hashes,
and all sampling metadata. Report paired accuracy deltas and a confidence interval
that accounts for repeated camera views/subjects; do not imply every video is an
independent trial. Record partial runs as partial, without changing denominators.

The separate report/demo retains condition checkboxes, synchronized playback,
prompts and few-shot examples, per-clip predictions, and explicit trained/untrained
labels. Include a static color-map preview, checkpoint/training-subset identity,
and links to historical reports. Never overwrite those reports or their assets.

## 9. Proposed implementation files

All entries below are proposed additions unless noted; they do not exist yet.
Paths are relative to `/home/yzhanghe/motion_understanding` in this file tree.

```text
configs/experiment/ntu_mesh_static_qwen35.yaml
configs/eval/ntu_mesh_static_qwen35.yaml
data_preprocessing/scripts/prepare_ntu_mesh_training.py
data_preprocessing/scripts/cache_ntu_mesh_raster.py
data_preprocessing/templates/ntu_mesh_appearance.html
src/motion_understanding/data/datasets/ntu_mesh_sequence.py
src/motion_understanding/data/ntu_mesh_datamodule.py
src/motion_understanding/models/mesh_appearance.py
src/motion_understanding/models/frozen_qwen_action.py
src/motion_understanding/rendering/__init__.py
src/motion_understanding/rendering/fixed_mesh.py
src/motion_understanding/lightning/mesh_appearance_module.py
scripts/train_mesh_appearance.py
scripts/evaluate_mesh_appearance.py
scripts/render_mesh_appearance_report.py
tests/test_ntu_mesh_training_data.py
tests/test_mesh_appearance.py
tests/test_fixed_mesh_rendering.py
tests/test_qwen_action_inputs.py
tests/test_mesh_appearance_training.py
tests/test_mesh_appearance_evaluation.py
```

No general VLM plugin framework or rewrite of the existing vision-token teacher
registry is needed for one action-loss backend. Extend the top-level README with
the experimental workflow only once runnable; document extraction separately in
the preprocessing README. Keep this plan as the design/provenance reference.

Proposed output root, created only when implementation is authorized:

```text
/data/yzhanghe/ntu_mesh_static_qwen35_v1/
  experiment.json
  manifests/{inventory,train,val,test_ref,exclusions}.json
  topology/{template_vertices,faces}.npz
  poses/<clip>/frames/<frame>/{mhr_pose.npz,metadata.json}
  raster/<clip>.npz
  runs/<config_hash>/checkpoints/
  runs/<config_hash>/metrics.jsonl
  renders/<checkpoint_hash>/<condition>/<clip>/
  benchmark/<backend>/<profile>/<condition>/predictions.jsonl
  report/index.html
```

Persist configuration/code/checkpoint/data fingerprints. Resume must reject mixed
contracts and duplicate IDs. Use atomic completion markers and repair only a
truncated final JSONL record. A completed pilot is not a completed full benchmark.

## 10. Milestones and acceptance tests

| Phase | Deliverable | Gate before proceeding |
| --- | --- | --- |
| P0 | Pinned model/environment, small synthetic pixel-loss probe | One-frame then twelve-frame backward fits; finite nonzero input gradients; frozen backbone; measured memory/step time |
| P1 | Audited inventory, 960/240 manifests, initially 32 real mesh clips | No official-test leakage; topology/camera/frame checks; extraction throughput and storage estimate |
| P2 | Gray-initialized MLP and fixed-geometry color renderer | Gray initialization, camera/occlusion checks, shared colors, finite-difference color gradients, processor parity |
| P3 | Lightning training and resumption | Tiny-set learning check; only appearance changes; interrupted/resumed run matches control within documented tolerance |
| P4 | Completed pilot with validation-selected checkpoint | Full manifests processed or explicitly failed; stable losses; fixed evaluation configuration |
| P5 | Paired official evaluation and separate demo | All expected IDs per condition; exact matched settings; predictions/prompts visible; old outputs unchanged |

Implement CPU unit tests with tiny meshes and a fake differentiable VLM before
real GPU smoke tests. Numerical rendering tests cover empty frames, two-person
occlusion, non-square cameras, and finite-difference gradients. Processor tests
cover all twelve images and text-token alignment. Tests also reject label/subject
leakage, unknown cache contracts, zero gradients, and non-finite values.

Report checks use browser screenshots at desktop/mobile sizes and verify condition
toggles, all visible videos playing together, prompt displays, and asset loading.
Do not modify the existing report server merely to publish the new report.

## 11. Resource scheduling and decisions

Only physical GPU 1 is available for this work; GPU 0 remains off limits. CPU-only
implementation, tests, manifests, and inventory can proceed independently.
Mesh extraction, raster preparation, Qwen smoke tests, training, and evaluation
must run serially after the current GPU workload releases the device. Use the
shared scheduling boundary and an idle-device check, not just a separate lock
that the existing queue does not know about. No preemption or automatic queue
insertion is authorized by this plan.

Do not promise runtime before P0/P1 measurements. Estimate extraction from clips
and valid person-frames per second, training from measured optimizer-step time
including accumulation/validation/checkpointing, and evaluation from measured
seconds per clip times all requested backend/profile/condition combinations.

The first go/no-go decision is whether frozen Qwen9B supports useful input-image
gradients at twelve frames within available memory. The second is whether the
pilot improves matched validation without pathological high-frequency colors.
Only after these gates should we commit to larger training-data preparation.

This experiment tests a static learned appearance adaptation of the DrAction
idea, not a reproduction of SkeletonLLM's complete architecture or paper result.
