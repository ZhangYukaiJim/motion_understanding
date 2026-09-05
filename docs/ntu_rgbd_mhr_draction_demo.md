# NTU RGB+D MHR and DrAction demo

Implementation date: 2026-09-05.

## Experiment contract

- Dataset: NTU RGB+D 60.
- Protocol: official cross-subject test subjects.
- Action split: SkeletonLLM `48/12`, evaluating the 12 held-out action classes.
- Balanced benchmark: 10 clips per class, 120 clips total.
- Visual report: first two selected clips per class, 24 clips total.
- Temporal input: 12 frames per clip, sampled by the upstream DrAction implementation with seed 0.
- Classifier: local Ollama `qwen3.8:27b`, deterministic generation with native thinking.
- Prompt: condition-specific explanation, temporal discrimination guide, eight textual examples, and internal
  chain-of-thought instruction. Raw thinking traces are cached but not displayed.

## Input conditions

| Condition | Source | Objects/background |
|---|---|---|
| Original RGB | Official NTU RGB AVI | Preserved |
| MHR overlay | SAM-3D-Body MHR fitted from RGB using NTU color-joint boxes | Preserved |
| MHR only | Same neutral-gray shaded MHR render | Removed |
| DrAction | Official NTU 25-joint skeleton rendered with released `draction_candidate_01` | Not represented |

RGB, MHR overlay, and MHR-only use the exact frame indices returned by DrAction, so all four videos are temporally
aligned. Two-person NTU actions retain up to two tracked bodies in both the MHR and DrAction conditions.

## SkeletonLLM scope

The upstream checkout is pinned locally at commit `23403c9088dabe85548a4f78ca388d72ebf71fc8`. It ships three
standalone renderer-only checkpoints under `draction_weights/candidates/`; candidate 1 is the default because it
includes NFM and matches the documented 12-frame, 448-pixel inference path.

This demo cannot reproduce the paper's complete SkeletonLLM model without retraining. On 2026-08-06 the author
stated that the final jointly trained checkpoint may have been deleted with an enterprise training workspace and
could not yet be released. The report therefore labels the fourth condition `DrAction + Qwen`, not `SkeletonLLM`.

Paper reference numbers for NTU60 `48/12` are:

- fixed-render InternVL3-8B: 56.28%;
- GPT-4o + DrAction: 43.52%;
- GPT-5.4 + DrAction: 53.18%;
- jointly trained SkeletonLLM: 64.72%.

Those numbers use the complete protocol test set and are not directly comparable with this balanced 120-clip
pilot. They are retained as reference targets in the generated benchmark page.

## Artifacts

The default output root is `/data/yzhanghe/ntu_rgbd_60_demo`.

- `manifest.json`: selected clips, source paths, synchronized frame indices, and DrAction metadata.
- `predictions.jsonl`: resumable per-clip/per-condition model outputs and latencies.
- `summary.json`: overall per-condition accuracy.
- `report/index.html`: synchronized four-video demo with prompts, few-shot examples, evidence, and latency.
- `benchmark/index.html`: overall and per-action comparison.
- `benchmark/per_action.csv`: tabular per-action accuracy.
- `benchmark/summary.json`: confusion counts and machine-readable metrics.
