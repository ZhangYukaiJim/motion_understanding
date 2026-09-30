# Mesh Accuracy V2 Execution

## Final Status: September 21, 2026

The adaptive mesh-appearance accuracy plan is complete for this round. Phase 0
diagnostics, Phase 1 capacity tests, Phase 2 handcrafted/prompt comparisons,
and Phase 4 RGB-feature objective tests all have immutable reports under
`/data/yzhanghe/ntu_mesh_appearance_v2/round1`. The fixed candidate-likelihood
diagnostics and CPU appearance audit are also complete.

The final decision is to stop the bounded static/handcrafted appearance branch:
the combined RGB objective improved the training probe in two seeds but did not
reproduce its validation gain (`+1.67pp` in seed 0, `+0.00pp` in seed 1), and
candidate ranking did not improve. Phase 3 pose-conditioned training was not
launched under the plan's adaptive stop rule and full eight-configuration cap.
This is a supported negative result, not a claim that all dynamic appearance
methods are impossible.

Machine-readable closure audit:
`/data/yzhanghe/ntu_mesh_appearance_v2/round1/completion_audit.json`

Final report:
`/data/yzhanghe/ntu_mesh_appearance_v2/round1/final_report.md`

SkeletonLLM remains manually paused and requires an explicit user action to
resume. No new v2 official held-out-action test inference was run.

## Current Status: September 19, 2026, 00:00 HKT

GPU1 memory admission cleared late September 18. The original pinned BF16
backend, without CPU weight offload, completed the instance-aware 20-clip
pilot and Phase 1 full-48 verification. The pilot's 120 outputs shared with
the previous handcrafted implementation match exactly. Speed is 4/20;
Gray/static100/temporal hue are 6/20. This is training-only timing evidence.

Full48 on the same 16 training clips: Gray/static100/static1000 each 6/16;
per-clip seed0, shared seed0 and per-clip seed1 each 7/16. All paired intervals
include zero. Raw-target NLL is 1.042129 for Gray, 0.790436 for per-clip seed0
and 0.797467 for seed1. No 48-candidate exhaustive scoring was requested.
The original eight-label candidate/NLL measurements are now running, followed
by the fixed 96-clip training probe and 240-clip validation Direct evaluations.
SkeletonLLM remains manually paused and will not be resumed automatically.

The detailed older status below is historical. It does not override the
current resource authorization or manual SkeletonLLM hold.

## September 18 Evening Snapshot

The initial-queue descriptions below are historical, not launch instructions.
The user explicitly requires SkeletonLLM to stay manually paused until they
request a resume. `skeletonllm_manual_pause.json` records the hold; the legacy
priority queue now respects it. GPU 0 and external GPU 1 processes are untouched.

Phase 0 is complete. Both per-clip 200-step seeds improved 8-way training Direct
from 10/16 to 12/16; the shared seed0 MLP stayed at 10/16. Seed1 has complete
fixed-set curves and a recovered final evaluation without retraining. See
`/data/yzhanghe/ntu_mesh_appearance_v2/round1/phase1_report.md`. This is diagnostic
memorization, not a deployable improvement. Full-48 verification is pending.

The 20-clip, 48-way handcrafted pilot completed: Gray 6/20, static100 6/20,
static1000 5/20, approximate anatomical bands 3/20, left/right 5/20, temporal
hue 6/20. No method is promoted from this small training-only pilot.

Track-aware speed preprocessing now covers 96 train-probe and 240 validation
clips. NTU body IDs are parsed exactly as integers (not through lossy float).
All detected boxes match source skeleton boxes. Missing detections, ambiguous
matches, first frames and duplicate timestamps have explicit Gray fallback.
Normalization fits only valid training-probe speeds, p95 1.773697 m/s.

`motion_rasters_v2` adds instance IDs but retains original raster fields and
shading verbatim; every clip must pass exact constant-color Gray parity. The
initial attempt to recompute shading failed that stronger check and is preserved
as a stopped attempt, not silently substituted into the benchmark.

The full Phase 2 entry point is `scripts/run_mesh_phase2_instances.py`. It keeps
the original Direct prompt and one explicit encoding prompt in separate trials,
with Gray/static controls under each. CPU/GPU tests and inspection must precede
full evaluation. Existing v1 demo and result paths remain read-only.

As of the latest resource check, GPU 1 has two external processes (627620 and
2396416), leaving about 18 GiB free, below the 22 GiB Qwen admission threshold.
Two bounded BF16 CPU-weight-offload audits did not validate: one hit its memory
cap; the other failed exact generation parity and was stopped. This backend is
not authorized for benchmark results. Small raster/vision-only work can fit,
but full Qwen evaluation awaits sufficient GPU 1 memory. A bounded mesh-only
waiter was started at 19:04 HKT and stopped at 19:23 HKT after the external
allocation remained unchanged; it never entered a GPU job. The intended order
is recorded as Phase 1 full-label verification, then Phase 2 train-probe and
validation Direct evaluation. The waiter allowed only the two observed external
GPU 1 PIDs and never starts or resumes SkeletonLLM. SkeletonLLM will not be
automatically resumed.

The real-input audit completed before the waiter: all 96 train-probe and 240
validation feature/raster pairs passed checksum, contract, shape, track-slot,
timestamp and Gray-parity checks. An actual GPU1 nvdiffrast two-instance
occlusion fixture passed front-instance visibility, empty-frame behavior,
frame/person/channel color isolation and gradient support checks. These are
renderer/data integrity results, not HAR accuracy results. The evaluator now
records the feature/raster contract IDs, topology hash, complete source
provenance, prompt profile, and validates resumed prediction contents before
loading Qwen.

## Historical Setup

Started September 18, 2026, Hong Kong time. Worktree:
`/home/yzhanghe/motion_understanding_mesh_v2`, branch
`codex/mesh-appearance-improvements`. The main demo worktree was not switched.
Its uncommitted non-`.tmp` implementation was copied as the baseline dependency
snapshot. Every GPU trial records its commit, dirty status and source hashes.

Output root: `/data/yzhanghe/ntu_mesh_appearance_v2/round1`.
All v1 datasets, rasters, topology and checkpoints are read-only inputs. No v1
report or result is overwritten. Official test results were previously inspected;
the v2 CLI deliberately has no official-test mode.

The user authorized pausing SkeletonLLM for this plan on September 18. Its full
checkpoint-16000 was verified before terminating only its owned torchrun job.
The pause journal records the original queue resume command. GPU 0 and external
GPU 1 PID 627620 are not stopped. The admission check still requires 22 GiB free.

Initial work is a one-hour diagnostic queue, not the proposed 24 GPU-hour round.
The latter budget and 200-step seed repeats still need confirmation. The queue
restores SkeletonLLM after success, failure or its hard time cap.

## Frozen Fixtures

- Training probe: two deterministic hash-ranked training clips for each of 48
  seen classes, 96 clips total.
- Validation: original 240 seen-class clips; manifest copied without resampling.
- Tiny-set: 16 training clips, two for each of eight classes chosen before
  predictions. Includes one interaction class. Diagnostic identity lookups are
  not deployed or evaluated as generalization methods.
- Timing pilot: 20 fixed training-probe clips, full 48-way Direct prompt.
- Candidate probe: two fixed training clips, all 48 labels. This is a timing and
  probability-sensitivity probe, not an accuracy estimate with useful precision.

## Initial Queue

Run with the isolated source on `PYTHONPATH` and the existing interpreter:

```bash
env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  PYTHONPATH=/home/yzhanghe/motion_understanding_mesh_v2/src \
  /data/yzhanghe/venvs/mesh-appearance/bin/python \
  scripts/mesh_accuracy_priority_queue.py --gpu 1 --allow-gpu-pid 627620
```

Pilot: matched Gray/static100/static1000 Direct on 20 clips; real-VLM central
directional differences at three perturbation sizes; ten optimizer steps each
for per-clip surface tables and the shared MLP; small candidate-scoring probe.
Phase 0: matched three-control free generation on the 96 training and 240
validation clips, provided the remaining one-hour queue budget permits it.

Candidate scores are raw action-name tokens plus EOS under the identical Direct
prompt, scored by teacher forcing. Both mean and sum are saved. Mean is the
predeclared ranking score, not a calibrated probability. The primary exact-match
parser and 192-token generation cap are unchanged. No detached prefix reuse is
used during training. Checkpoint-layer flags are restored after scoring.

The 4x4x4 canonical-space occupied-cell tables are low-resolution diagnostic
surface colors, not anatomical-part labels. They start at Gray and have one
independent table per training clip. Only appearance parameters are optimized.
Gradient-accumulation metrics average every contributing microbatch; the
hash-ranked balanced manifest uses fixed loader order so checkpoint resume is
exact across Lightning/torchdata versions. The probe is already balanced before
loading, so this diagnostic does not depend on a version-sensitive random
sampler.

Inspect `queue_status.json`, `status.json`, `logs/pilot.log`, `logs/phase0.log`,
`pilot_summary.json`, `phase0/*/summary.json`, `phase1/*/COMPLETED.json`,
`experiments.jsonl`, and `directional_probe.json`. A 10-step timing completion is
not a successful 200-step must-overfit result. No Phase 2/3/4 is auto-promoted.

## September 18 Results

Phase 0 completed with all 1,008 train/validation Direct predictions. Results:

| condition | training probe (96) | validation (240) |
| --- | ---: | ---: |
| Gray | 32 (33.33%) | 84 (35.00%) |
| Static step 100 | 33 (34.38%) | 83 (34.58%) |
| Static step 1000 | 28 (29.17%) | 86 (35.83%) |

No method is promoted. Validation contains four subject clusters, and the
paired confidence intervals include zero. These are 48-way results, not
comparable in absolute accuracy to the earlier 12-way official held-out test.
Training-time checkpoint selection used the shorter raw-label prompt; Phase 0
uses benchmark JSON Direct, so checkpoint rankings can differ.

The corrected GPU audit (`audit_mesh_gradient_modes.py`) found identical
same-input train/eval and grad/no-grad forward losses, but still found large
BF16 autograd/finite-difference discrepancies. The CPU real-processor audit
(`audit_mesh_processor_gradients.py`) passed at relative errors below 1e-6 for
both rendering and rendering plus Qwen preprocessing. This narrows the next
numerical audit to the model/precision path; it does not prove an implementation
bug or that BF16 is the cause.

The initial candidate timing probe is format-mismatched: raw label + EOS was
scored under a JSON-output prompt. Preserve the artifact, but do not use its
accuracy for promotion. The evaluator now has a versioned matching protocol,
`json_label_evidence_v1`, which scores a fixed JSON answer with the candidate
label substituted and EOS appended. The original Direct benchmark prompt and
parser remain unchanged. A new `candidate_probe_json_v2` run must be used for
the corrected auxiliary metric; it must not overwrite the old timing probe.

`finish_mesh_gradient_audit.py` took over only the owned scheduler, leaving its
Phase 0 worker uninterrupted, then ran the audit within the original deadline.
SkeletonLLM resumed from checkpoint-16000 and its log confirmed step 16006.
No further mesh GPU jobs are running. The two-hour next window is proposed,
not authorized or queued. Focused tests: 11 passed.

The Phase 2 instance-aware path now has a CPU validation audit and a real GPU
occlusion audit. The CPU audit validated all 336 frozen feature/raster pairs.
The GPU fixture used two overlapping triangles at different depths and verified
that visible instance IDs, rendered channels and autograd support remain
separate, while constant colors reproduce the legacy renderer exactly. The
full HAR evaluation remains pending on GPU1 memory admission.

Before that evaluation, `scripts/evaluate_mesh_phase1_full48.py` is queued to
reuse the completed tiny-set checkpoints on the same 16 clips with the full
48-label action space. It records Direct generation, JSON candidate likelihood
and raw-label generation/NLL measurements; it does not retrain or use official
test clips.

Full report and decision log:
`/data/yzhanghe/ntu_mesh_appearance_v2/round1/phase0_report.md` and
`/data/yzhanghe/ntu_mesh_appearance_v2/round1/decision_log.md`.

Latest Phase 2 integrity artifacts:

- `/data/yzhanghe/ntu_mesh_appearance_v2/round1/audits/phase2_inputs_v1/result.json`
- `/data/yzhanghe/ntu_mesh_appearance_v2/round1/audits/phase2_occlusion_v1/result.json`
