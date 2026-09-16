# NTU60 extension experiments

Update 2026-09-15: the user selected the local `qwen3.8:27b` teacher for Stage 3.
See `skeletonllm_qwen_teacher.md`. A separate teacher selection overrides the
initial GPT-4o plan below without changing the immutable base experiment config.
This is explicitly labeled a local-teacher variant, not the paper's GPT-4o reproduction.

This suite is separate from the completed baseline. See `ntu_baseline_20260908.md` for
the independent, read-only archives. Files under `.tmp` are not part of these changes.

## Experiment matrix

The 3291 official-valid test clips, 12 held-out action labels and cached MHR poses are unchanged.
No prompt tuning is performed on these test results.

Mesh-only: 3 models x 4 prompts (12 runs; the completed Qwen control is imported).

| Model | Backend | Precision / image preprocessing |
| --- | --- | --- |
| Existing `qwen3.8:27b` | Ollama | Existing Q4_K_M weights, native preprocessing, 32768 context |
| `qwen3.5:9b` | Ollama | Q4_K_M, native preprocessing, 32768 context |
| `OpenGVLab/InternVL3-8B` | Original HF `InternVLChatModel` | BF16; 1 x 448px patch per frame, ImageNet normalization |

The requested `qwen3.5:8b` is not an official Ollama tag (HTTP 404 checked 2026-09-10).
The available `qwen3.5:9b` is explicitly labeled 9B everywhere. InternVL revision:
`853e3a797a661694b1b8ece0cb72dc2b23e3dac9`. The two Qwen models' actual digests are
recorded and checked on resume. Model comparison also changes quantization/preprocessing,
so it is not a parameter-count-only ablation.

- `cot_fewshot`: original prompt, 8 **textual** examples, CoT instruction.
- `cot`: remove just the textual examples.
- `fewshot`: remove CoT instruction and disable native thinking, retaining the examples.
- `direct`: remove both.

All four keep the same condition explanation, candidate labels and discrimination guide.
For Qwen, CoT enables native thinking with a 768-token budget; direct output has a 192-token
budget, matching the baseline. InternVL has no separate native thinking channel: its CoT
ablation changes the instruction only, with 192 final tokens throughout. Thus CoT is not
a matched-compute comparison. Fallback requests are logged explicitly. Raw thinking is
not shown in the demo. Textual label examples/discrimination guidance mean this is not a
strict prompt-free zero-shot reproduction.

Two historical clips per condition have no per-record generation configuration; imported
records mark that their generation settings are supported by the historical config at
`e9c5fb7`, not by per-prediction logging. Source shard files are included in the import.

## Background conditions

Four conditions use the existing Qwen27B CoT+few-shot setup:

1. MHR + fixed static background.
2. MHR + dynamic RGB background with people black-masked.
3. Static background alone (scene-only control).
4. Dynamic background alone (includes moving mask silhouettes, not a pure scene-only control).

SAM3 masks are obtained through the existing SAM-3D-Body wrapper's `predict_person_masks`.
All confident person masks are unioned and dilated by 12 source pixels. NTU tracked-person
boxes guard against obvious missed detections; failures stop preparation rather than leaking
an unmasked person. This remains segmentation-based removal, not a guarantee of perfect
human/hand/shadow removal. People not tracked by NTU still contribute their SAM3 masks.

Static: inspect 48 candidates across each clip plus the benchmark's sampled frames. Prefer
a person-free observed frame; otherwise compute a median using **only unmasked observations**.
Require two visible observations per pixel. Uncovered pixels are explicitly recorded and
inpainted with the locally installed OmniEraser base + LoRA, 28 steps, seed 24. Observed
pixels are restored unchanged after inpainting. Static reconstruction is 960px wide, restored
to source size for compositing; this resolution difference is recorded. There is no claim
that 48 sampled candidates exhaustively prove a video contains no empty frame.

Dynamic: use the exact 12 synchronized RGB frames, union/dilate the masks, fill with black.
Re-render the **cached** MHR vertices and intrinsics onto both backgrounds. No MHR refitting.
Background-only conditions test shortcuts from objects/scenes/masks. Static synthesis can
include temporal object traces; generated pixels can hallucinate context. Inspect the demo
and `background.json` provenance before interpreting gains as scene grounding.

## SkeletonLLM reproduction

Original release pinned to `23403c9088dabe85548a4f78ca388d72ebf71fc8`, isolated working copy
under the new output root. Original checkout and released renderer-only baseline are unchanged.

Official four stages: 1 / 1 / 1 / 3 epochs, AdamW LR 2e-5, weight decay .05, warmup .03,
effective batch 2, frozen VLM backbones, LoRA rank 32 in stages 3/4. One physical GPU 1,
microbatch 1 + gradient accumulation 2 replaces reference 2-GPU microbatch 1. Same 12 frames,
448px renders, 10 intermediate samples per bone and NFM. Training subject/action exclusion
audit: 32070 MQA records, 64140 Disc-FT records, 3291 paired evaluation clips.

Explicit corrections and memory adaptations in `scripts/skeletonllm_paper_gru.patch`:

- The released renderer disables temporal GRU; enable it in training and visualization to
  match the full paper variant, not the no-GRU ablation.
- Explicitly initialize new GRU tensors with PyTorch's standard uniform bounds: the HF
  fast-init context otherwise skips GRU initialization. Reject non-finite NFM outputs
  instead of silently replacing them with zeros. The failed diagnostic checkpoint is kept
  separately, never promoted as a trained result.
- Checkpoint each rasterizer invocation, without changing the rendering formula. On one
  training clip the uncheckpointed renderer alone OOMed; checkpointed forward/backward
  used 2.49 GiB peak allocated memory with finite gradients.
- Compute training vocabulary logits only at supervised answer-token positions. Prompt/image
  labels are `-100` in the original loss, so their projections contribute nothing to it.
  This avoids the full sequence x vocabulary float32 allocation; inference is unchanged.

Small deterministic equivalence check: rasterizer outputs and input gradients exactly equal;
selected-token loss differs by <1e-6 and input gradients by <3e-9 (float32 reduction order).
These are memory optimizations, not changes to resolution, frames, model weights or objective.
Full training must additionally pass the real VLM training-step smoke test.

The verified full-model smoke step completed with loss 2.5246, finite gradient norm 31.9452,
and all 20 saved renderer tensors finite. Its two training microbatches took about 10.3 seconds
after data loading (one optimizer step, not a trained benchmark result). This does not by itself
establish long-run stability. Checkpoints are evaluated only after the full required epochs.

Stage 3 needs teacher rationales. The paper uses GPT-4o; no generated rationale dataset ships
with the repository. The runner **stops before paid calls** unless `allow_paid_teacher: true`
or the explicitly approved command sets `SKELETONLLM_ALLOW_PAID_TEACHER=1`, and `OPENAI_API_KEY`
is provided through the environment. Prefer the environment gate for this already initialized
suite: its experiment configuration is immutable. A local Qwen teacher would be
a distinct experimental variant, not a faithful reproduction of the paper's teacher.

Only a completed, merged Stage-4 model is labeled `skeletonllm`. Released DrAction+Qwen stays
separate in both benchmark and demo. Evaluation uses the upstream MQA prompt. The paper
describes exact normalized labels, while its released scorer accepts substring matches;
the import reports exact-match accuracy and the released substring score separately.
Published NTU60 48/12 full-pipeline target: 64.72%, a target rather than our measured result.
Evaluation sampling is pinned to seed 0 per clip to align the 12 rendered frames with the
MHR baseline. Training retains the released stochastic segment sampling. The published
evaluation script does not pin a sampling seed, so this determinism choice is explicit.

The isolated Python 3.12 environment uses transformers 4.42.0, numpy 1.26.4, peft 0.11.1,
accelerate 0.34.2, DeepSpeed 0.17.2, FlashAttention 2.7.4.post1 and shared PyTorch 2.6.0+cu124
from the repo environment. It does not downgrade the training scaffold's transformers.

## Running and inspecting

Configuration: `configs/eval/ntu_rgbd_extensions.yaml`.
Output: `/data/yzhanghe/ntu_rgbd_60_extensions_20260910`.

```bash
uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_extensions.py --stage init
uv run --extra preprocessing python scripts/run_ntu_extension_queue.py --section all
uv run --extra preprocessing python scripts/run_skeletonllm_reproduction.py --stage smoke
```

Queue order: mesh-only model/prompt ablations, background preparation and evaluation, then
SkeletonLLM stages 1 and 2; pause at the teacher authorization gate before stages 3 and 4.
Independent failed ablations do not erase or prevent other ablations. GPU work is serial and
the queue is protected by a file lock. All jobs have separate logs and resumable predictions.
Training resumes from an epoch checkpoint. This is a multi-day workload on one 24GB GPU,
not a promise of same-day results. Inspect `queue_status.json`, `queue_history.jsonl`, per-run
`status.json`, training logs and the benchmark's completed/expected counts.

The report includes models, prompting, condition checkboxes, paired videos, actual prompts,
textual examples, per-clip predictions and pending/completed status. Old report links point
to the read-only archives. Serve locally on port 3013. No inference server or web port from
the previous demo is restarted or replaced.
