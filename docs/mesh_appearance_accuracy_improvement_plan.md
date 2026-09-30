# Mesh Appearance Accuracy Improvement Plan

Date: 2026-09-17. Status: proposed experiments, not completed results.

## Purpose

This document is an execution plan for improving the mesh-only HAR result. It is
written for an autonomous coding agent. The agent should treat the plan as
adaptive: intermediate results determine which later experiments are worth
running.

The immediate goal is not to make the mesh visually colorful. The goal is to
test whether appearance can carry motion information that improves frozen-VLM
action recognition.

Priority mapping to the discussion: Phase 1 is suggestion 2 (tiny-set overfit),
Phase 2 is suggestion 3 (handcrafted encodings), Phase 3 is suggestion 4
(pose-conditioned colors), and Phase 4 is suggestion 5 (objectives). Phase 0
is limited instrumentation to make these experiments interpretable, not a new
large evaluation sweep. Do not execute every optional variant automatically.
The desired outcome is a reproducible Direct improvement; a well-supported
negative result with a clear stop decision is also an acceptable outcome.

## Current Baseline

The current experiment is `ntu_mesh_static_qwen35_v1`:

- Frozen Qwen3.5-9B BF16.
- Neutral MHR mesh with fixed geometry, camera, lighting and black background.
- Static appearance model: `MLP(canonical_vertex_xyz) -> RGB`, architecture
  `3-64-64-3`, shared by every video and every frame.
- 48 seen action classes for training and validation.
- 12 held-out action classes for the official test benchmark.
- The validation-selected appearance checkpoint is step 100.
- Full Direct test result on 3,291 clips:
  - Gray: `2267/3291 = 68.8848%`.
  - Learned step 100: `2268/3291 = 68.9152%`.
  - Paired difference: `+0.03` percentage points, with bootstrap 95% CI
    approximately `[-0.32, +0.78]` percentage points.
- Step 1000 changes the colors more visibly but has worse validation accuracy
  than step 100.
- Training accuracy was not logged in the original run.

This result should remain immutable. Do not overwrite the current benchmark,
demo, checkpoints, or report.

Interpretation limits: this one run does not establish that every static color
field is ineffective. Nonzero gradients do not prove the entire optimization
pipeline correct. A label change is not by itself evidence of a mere language
bias. Compare matched samples before interpreting loss changes; early and late
minibatch averages can differ because the sampled examples differ. The static
model uses 960 training and 240 validation clips; there is no measured training
accuracy baseline yet. The official test is 12-way, while validation is 48-way,
so their absolute accuracies must not be compared directly.

## Experiment Rules

1. Inspect branch/worktree state and coordinate with the main task before
   creating a branch such as `codex/mesh-appearance-improvements`. Do not change
   the shared main task's active checkout or discard its uncommitted files.
2. Preserve the current baseline output root and report.
3. Use a new output root, for example
   `/data/yzhanghe/ntu_mesh_appearance_v2/<experiment_id>`. Reuse old inputs and
   compatible caches read-only; do not extend or overwrite v1 artifacts.
4. Every result must save:
   - Git commit and dirty-worktree status.
   - Full config and prompt text.
   - Dataset manifest hash.
   - Model path, revision and precision.
   - Random seed.
   - Checkpoint hash.
   - Exact evaluation command.
5. Never kill another user's GPU process. Check GPU ownership before launching.
   Do not assume GPU 0 or GPU 1 is free. Do not pause SkeletonLLM, benchmarks,
   report watchers or other jobs from this plan. Ask for explicit resource
   authorization if unavailable; continue CPU work while blocked. Do not edit
   shared environments, model weights or preprocessing schemas.
6. Do not use `.tmp/**` as an experiment output or stage its existing changes.
7. Change one major factor at a time. Keep Gray and the current static learned
   model as controls in every comparison.
8. Use the following evaluation ladder:
   - A new train-only fixture for pipeline debugging. The old 60-clip demo
     contains official held-out test examples and is not a development set.
   - 240-clip validation set for model selection.
   - Freeze one winning method and the intended seeds before the final
     3,291-clip held-out comparison. Do not repeatedly query test accuracy to
     choose prompts, losses, colors, checkpoints or thresholds.
9. Freeze Qwen and retain the same Direct generation/parser protocol for the
   primary result. No additional RGB, labels, sequence IDs, action-coded NTU
   filenames, captions or dataset metadata may enter the deployed color model.
   Few-shot, CoT, backbone changes and VLM finetuning are outside this plan.
10. A rendering or prompt change requires a matched Gray control under that
    same change. Attribute effects separately; do not reuse the old 68.8848%
    number as a control for a different protocol.

The official test baseline has already been inspected. State this limitation;
it is not a pristine first-use test. Keep future development on train/validation.
If tuning for unseen-action transfer is needed, first define an inner
class-held-out development split within the 48 seen classes. Never promote any
of the official 12 unseen classes into training. An optional same-action
cross-subject diagnostic must have separate manifests and a separate table;
it must not replace the official held-out-action benchmark.

## Phase 0: Diagnostic Evaluation

This phase is required before another long training run.

### Fixed probes

Create an immutable training probe, for example 96 clips selected as two clips
per each of the 48 training classes. Keep the selected IDs fixed across all
checkpoints and variants. Also evaluate the existing 240-clip validation set.

Start with original Direct accuracy. Candidate scoring is optional and runs
first on a small fixed probe: scoring 48 answers can substantially increase
compute. This instrumentation should not delay the Phase 1 diagnostic.

Evaluate Gray, step 100 and step 1000 using exactly the same frames, prompt and
candidate labels.

Report:

- Free-generation exact-match accuracy.
- Candidate-likelihood accuracy, described below.
- Per-class accuracy.
- Number of predictions that changed relative to Gray.
- Correct-to-incorrect and incorrect-to-correct flips.
- Score margin between the top two candidates.

The training probe is diagnostic only. It is not a generalization result.

### Candidate-likelihood evaluation

The current benchmark asks Qwen to generate a label. This can hide useful
changes in token probabilities. Add a second evaluator that scores every
candidate action without free-form generation.

For a video `x`, prompt `p`, and candidate label `c`, compute the teacher's
log-likelihood of the candidate tokens:

```text
score(c | x) = mean_t log P(candidate_token_t | x, p, previous_tokens)
```

Include the end-of-sequence token consistently. Use the mean over candidate
tokens as the predeclared auxiliary score; this reduces the direct length
penalty but does not remove label wording/tokenization bias or guarantee better
accuracy. Also save the unnormalized sum as a diagnostic. Predict the highest
score. Candidate softmax normalization does not change this ranking and does
not produce calibrated probabilities. Never select normalization on test data.

This is an evaluation protocol, not a new prompt asking Qwen to provide numeric
scores. The model's internal token probabilities are used directly.

Do not replace the official free-generation benchmark. Report both metrics.

### Phase 0 decision rules

- If Gray, step 100 and step 1000 have almost identical candidate scores and
  prediction rankings, there is no detectable decision benefit on this probe;
  inspect feature and gradient sensitivity before attributing a cause.
- If candidate-likelihood accuracy improves but free-generation accuracy does
  not, the representation may be useful but the generation/parser protocol is
  hiding it. Keep candidate scoring as a diagnostic and investigate decoding.
- If training probe accuracy improves while validation accuracy drops, the
  current representation is overfitting. Reduce capacity or change the split
  before scaling up.
- If neither metric changes on either probe, proceed to the overfit test before
  designing a larger model.

## Phase 1: Must-Overfit Sanity Test

The first training experiment should be deliberately small and easy to falsify.
Use 16-32 fixed training clips from 4-8 action classes.

Run these controls:

1. Gray, no trainable appearance.
2. One independent low-resolution surface-color map per clip (or per-part RGB,
   then per-vertex RGB if needed), with weak or no regularization. Start from
   Gray, use training clips only, and record the extra parameter count.
3. Optional per-action color maps as a deliberately label-conditioned oracle.
   This requires the ground-truth class and is NOT a deployable model.
4. The current shared coordinate MLP.

Per-clip lookup also uses sample identity and is diagnostic only. Never evaluate
or advertise these oracle tables as held-out HAR improvements. For the first
tiny-set test, fix 4-8 candidate classes and compare all controls on that same
list; separately verify the chosen intervention on the full 48 seen labels.
No oracle outputs or target labels may be used as input features in Phase 3.

The per-clip model is not intended as a final model. It tests whether rendered
colors can influence the frozen Qwen sufficiently to memorize a tiny dataset.

Evaluate with both free generation and candidate likelihood. Save rendered
frames and per-clip scores.

### Phase 1 decision rules

- Aim for at least 90% tiny-set training accuracy or a large, repeatable loss and
  accuracy improvement over the matched Gray baseline. These are diagnostic
  targets, not guarantees: frozen Qwen plus bounded mesh colors may simply lack
  the capacity to memorize arbitrary clips.
- If the per-clip model fails, pause scaling and audit the pipeline. Check actual
  loss directional derivatives, parameter updates and rendered-pixel changes,
  not just gradient existence. Failure alone is not proof of a software bug.
- If the per-clip model overfits but the shared MLP does not, the problem is
  representational capacity or the absence of sample-dependent input.
- If both overfit but validation does not improve, the problem is generalization
  or the training objective. Continue to Phase 2, not to a larger static MLP.
- Do not claim success from training-set memorization.

Suggested first budget: 200 optimizer steps, evaluate every 25 steps, then at
most 500 steps if the curves are still improving. Try learning rates 1e-3 and
1e-2 only as needed, not a large grid. Use two seeds to distinguish a repeatable
effect from one favorable initialization. Track exact gradient-accumulation
semantics; log the mean over all contributing microbatches, not one last clip.

Before blaming capacity, verify pixel -> processor -> frozen vision tower ->
answer loss -> color parameter gradients on a tiny fixture. Central finite
differences should first be checked in FP32 on renderer/loss fixtures; use
multiple perturbation sizes for the BF16 VLM, where tiny changes can be
quantized away. Re-enable training-time gradient checkpointing consistently
after evaluation. Disable dropout/sampling and confirm VLM weights never get
optimizer updates. Freeze random seeds and do not judge a single noisy step.

A synthetic color target only tests renderer/color-network expressivity. It
does not prove the HAR objective can be optimized. If needed, allow one bounded
training-only image-space color perturbation test as a sensitivity control;
do not report it as a mesh-only method or as generalization evidence.

## Phase 2: Handcrafted Dynamic Appearance Baselines

Before training a pose-conditioned network, test whether Qwen can use explicit
motion information encoded as mesh colors. These variants require no new model
training and should be cheap to compare.

Keep the same mesh geometry and render contract. Only the colors change.

Recommended variants:

1. Anatomical-part colors: stable colors for torso, head, arms, hands, legs and
   feet.
2. Left/right colors: distinguish left and right body sides.
3. Velocity magnitude: color vertices by per-frame displacement magnitude.
4. Velocity direction: use signed motion components mapped to RGB.
5. Acceleration magnitude: highlight changes in motion.
6. Temporal color: map early frames to one hue and late frames to another.
7. Motion trail or temporal accumulation: encode recent motion history while
   preserving the current mesh silhouette.

Prioritize only anatomical/left-right, speed and temporal hue first. Direction
and acceleration follow only if the motion preprocessing passes inspection;
trails are optional and change more than color, so report them as a separate
rendering experiment with an appropriate control.

Use documented MHR part/skin-weight mappings when available. If approximated
from canonical coordinates, label the mapping approximate and inspect it. Do
not claim precise hand/finger motion if the fitted poses do not contain it.
Compute velocities using actual sampled-frame time gaps, not consecutive array
indices. Specify camera-relative versus root-relative coordinates, preserve
inter-person relative displacement, and use training-only normalization
statistics. Associate people across frames; array order is not a track ID.
Flag missing detections and exclude invalid differences rather than turning
them into artificial high-speed motion. Use temporal smoothing before testing
acceleration, and do not normalize each frame independently.

The pilot may isolate valid single-person clips for debugging, but model
selection and final reporting must include interaction classes. Track failures
must have a predeclared fallback and cannot silently disappear from accuracy.

Use the same prompt for the first pass. Then test one explicit prompt that tells
Qwen that the colors encode motion, not clothing or objects. Keep prompt effects
separate from encoding effects.

### Phase 2 decision rules

- Promote a handcrafted encoding only if it improves validation accuracy by at
  least 2 percentage points over Gray and the improvement is not concentrated in
  one anomalous class.
- Prefer variants that improve both free-generation and candidate-likelihood
  accuracy.
- If candidate scores improve but generated accuracy does not, first fix the
  decoding/objective mismatch instead of training a more complex color model.
- If no handcrafted encoding helps, cap further blind color searches. This is
  evidence against these encodings under this setup, not proof that all static
  or dynamic coloring is ineffective. Follow the bounded decision tree below.

## Phase 3: Pose-Conditioned Appearance Network

Only start this phase if Phase 1 proves that colors can affect predictions, or
Phase 2 finds a useful handcrafted encoding.

Replace the static field with a function that produces colors per frame:

```text
(canonical_xyz,
 posed_xyz,
 pose_displacement,
 velocity,
 acceleration,
 body_part_id,
 normalized_time)
    -> per-frame vertex RGB residual
```

Start with canonical xyz + root-relative posed xyz + speed + normalized time;
add acceleration, direction and part embeddings in separate ablations.

Recommended first architecture:

- Shared vertex encoder for canonical coordinates and body-part identity.
- Small temporal/frame encoder for normalized time and motion statistics.
- MLP fusion that predicts a residual from the gray color.
- Bounded output such as `gray_logit + alpha * tanh(residual)` to avoid unstable
  saturated colors.
- Start with `alpha` around `0.25-0.5`, then tune on validation.

Do not condition the network on the ground-truth action label. The input must be
available at test time. Avoid an action-specific color lookup table in the final
model.

Implementation gate: the current renderer indexes a single `[V, 3]` color
table, and cached vertex IDs discard person identity with modulo V. It cannot
correctly consume arbitrary `[T, M, V, 3]` colors unchanged. Add an explicitly
versioned dynamic path that gathers colors by frame, stable person/instance
and vertex, plus matching cache metadata. Never reinterpret the old cache or
overwrite it. Test two people with intentionally different colors, temporal
color changes, occlusion, missing people and gradients to the intended entries.
The dynamic path with constant colors must reproduce the Gray/static path.

Run a small pilot on 960 train / 240 validation clips, start with a 200-step
budget, then extend to 1,000 only after a useful trend. Shuffle training
deterministically or use balanced sampling; restore sampler and RNG state when
resuming. Reserve a zero-residual Gray initialization, and inspect spatial and
temporal color variance so a global tint cannot masquerade as motion encoding.

Start with a frame-independent pose-conditioned MLP. Add a temporal convolution
or lightweight temporal transformer only if the frame-independent model cannot
use velocity/acceleration.

Training losses should initially be:

```text
classification/ranking loss
+ small temporal smoothness loss
+ small color magnitude prior
+ optional spatial smoothness loss
```

Do not use a strong gray penalty that suppresses the very signal being learned.

## Phase 4: Better Training Objectives

The original objective optimizes the likelihood of the correct answer tokens,
but evaluation uses free generation. Add objectives in this order.

### 4.1 Candidate ranking loss

For each training clip, score the correct label and sampled incorrect labels.
Encourage:

```text
score(correct) > score(negative) + margin
```

Use all 48 seen labels when affordable; otherwise use hard negatives selected
from the current confusion matrix. Keep the candidate set fixed for validation.

Mine negatives from training data only, not test predictions. Begin with the
positive and 3-7 negatives; audit memory/seconds per step before increasing K.
Do not detach rendered pixels or visual features to reuse them across answers
during training. Any differentiable prefix reuse requires a gradient-parity test.

### 4.2 Candidate cross-entropy

Convert candidate scores into a softmax over the candidate labels and optimize
cross-entropy. Use token-length-normalized scores. This makes the training
objective closer to the evaluation decision.

### 4.3 Frozen RGB teacher distillation

If RGB frames and mesh frames are paired, run the frozen VLM vision tower on
the original RGB and rendered mesh. Add a representation loss between their
normalized visual embeddings or selected visual tokens. Keep the RGB tower
frozen. The appearance/pose network learns to preserve motion-relevant visual
features rather than only the final text answer.

Start with a small distillation weight and report classification-only,
distillation-only and combined ablations.

Do not assume RGB feature matching will help. RGB contains objects, clothing and
background that pose-only inputs cannot recover. Start with person-masked or
person-cropped RGB at matched timestamps, camera and image preprocessing; save
the teacher ROI/visibility rule and apply aligned mesh preprocessing. Do not
compare unmatched patch grids. Use a pooled foreground embedding first (cosine
or normalized L2); spatial token losses are optional after alignment is tested.
Keep the native Gray control separate if cropping changes the input contract.

Cache detached RGB teacher targets offline for training clips only. Validation
targets may be inspected without fitting; never fit on test RGB. The rendered
mesh branch must retain gradients through the frozen vision tower. Keep its
feature interface pluggable. Compare answer-NLL only, NLL + ranking, feature
loss only and NLL + feature loss before combining everything. Choose a small
loss weight from observed gradient magnitudes on training batches and tune on
validation; log each weighted loss separately. RGB is training-only privileged
information and must be explicitly labeled as such in the final report.

## Evaluation and Promotion Criteria

Every serious candidate must be compared against Gray on the same clips.

Minimum report:

- Free-generation accuracy.
- Candidate-likelihood accuracy.
- Per-class accuracy and confusion matrix.
- Paired per-subject bootstrap confidence interval.
- Training-probe accuracy.
- Validation accuracy.
- Held-out-action test accuracy only for promoted variants.
- Color statistics and rendered examples.
- Runtime and GPU memory.

Promotion from validation to the full 3,291-clip test requires:

1. Prefer at least `+2` validation percentage points over Gray, or a smaller gain
   supported by a clearly positive paired confidence interval.
2. Inspect all per-class changes; define a major regression before comparison,
   for example >10 percentage points on validation. Only five clips per class
   are present, so a single changed prediction is 20 points. Do not treat these
   noisy class rates as a statistically decisive veto; inspect clips and use
   macro accuracy, paired changes and a larger development check when needed.
3. Improvement visible under the primary free-generation metric, not only under
   an auxiliary metric.
4. Reproducibility across at least two random seeds when the variant includes
   training.

These are prioritization heuristics, not proof of significance after many
trials. Freeze a single candidate before final testing; aim for +2 test points
and a positive paired subject-bootstrap interval, without guaranteeing either.
Report all selected seeds rather than picking the best test seed.

## Adaptive Decision Tree

```text
Run Phase 0 diagnostics
  |
  +-- Candidate scores unchanged -> run Phase 1 overfit test
  |     |
  |     +-- Cannot overfit -> debug renderer/gradient/objective; stop scaling
  |     +-- Can overfit -> continue to handcrafted dynamic baselines
  |
  +-- Candidate improves but generation does not -> fix scoring/decoding first
  |
  +-- Handcrafted dynamic encoding improves validation -> imitate/fine-tune it
  |     with Phase 3 pose-conditioned network
  |
  +-- Handcrafted encodings fail -> try RGB feature distillation once
        |
        +-- Distillation improves -> combine with pose-conditioned appearance
        +-- Distillation fails -> stop appearance branch and prioritize a token
            or pose-image encoder
```

The agent may modify later phases based on results, but must record the reason,
the metric that triggered the change, and the new hypothesis in an experiment
log.

## Budget and Decision Log

Before GPU work, measure a 10-step pilot and a 20-clip evaluation; report time,
peak memory and projected cost. Do not extrapolate old 1.3-second generation
times to backward passes or 48-candidate scoring. Default first-round cap: 8
unique configurations excluding paired controls and seed repeats, and 24
authorized GPU-hours. Confirm the actual time/GPU budget with the user. Do not
silently extend training or initiate a broad architecture search.

Keep `experiments.jsonl` and a human-readable decision log in the new output
root. Each completed, failed or stopped trial records:

```text
trial_id; hypothesis; changed_factor; parent_control; config/manifest hashes
seed; trainable_parameters; authorized_gpu; steps; wall_time; peak_memory
train_probe_accuracy; validation_accuracy; paired_delta; uncertainty
artifact_paths; failure_reason; decision (continue/change/stop); next_test
```

The agent may reorder or skip optional variants, change learning rate/loss
weights within the recorded budget, and replace a failed hypothesis. It must
record the evidence before launching the next run. Changes to backbone,
dataset/task split, GPU allocation, inference inputs, access credentials or
budget require user approval. Source changes affecting a run require a new
version/contract, not silently resuming an incompatible checkpoint.

Stop when the budget is exhausted, a reproducible candidate is frozen for final
evaluation, or two controlled revisions of the same failed hypothesis show no
useful signal. Feature-token students or VLM finetuning are follow-up proposals,
not automatic tasks authorized by this plan. Never promise an accuracy gain.

## Deliverables

The agent should produce:

- This plan copied into the active experiment log.
- A diagnostic report for Phase 0.
- A must-overfit report for Phase 1.
- A table of handcrafted encoding results for Phase 2.
- Checkpoints and configs for any Phase 3/4 training run.
- A final comparison table against the current Gray and learned static baseline.
- A short conclusion stating whether static appearance, dynamic appearance,
  candidate scoring, or RGB distillation was responsible for any improvement.
