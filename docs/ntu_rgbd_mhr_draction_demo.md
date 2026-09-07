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

## Pilot results

The completed 120-clip evaluation produced 480 predictions with no unparsed responses:

| Condition | Correct | Accuracy | Mean latency |
|---|---:|---:|---:|
| Original RGB | 112/120 | 93.3% | 13.63 s |
| MHR overlay | 108/120 | 90.0% | 16.30 s |
| MHR only | 99/120 | 82.5% | 15.95 s |
| DrAction + Qwen | 50/120 | 41.7% | 9.33 s |

The dominant ambiguity for the first three conditions is `nausea/vomiting` versus `sneezing/cough`: RGB,
MHR overlay, and MHR-only correctly classified 2/10, 4/10, and 5/10 nausea clips respectively. Removing scene
and object appearance also reduced MHR-only accuracy on `tear up paper` to 3/10 and `walking towards each other`
to 6/10.

DrAction + Qwen reached 10/10 on `brush hair` and `falling down`, but was weak on fine-grained hand/object
actions: 1/10 on `pick up`, 0/10 on `clapping`, 0/10 on `tear up paper`, and 0/10 on `nausea/vomiting`.
Its 41.7% result is close to the paper's 43.52% GPT-4o + DrAction reference despite the different model and
pilot subset, but it remains far below the reported 64.72% jointly trained SkeletonLLM result. This supports the
expected conclusion that the released renderer alone does not reproduce the benefit of jointly adapting the VLM.

## Full protocol benchmark

`configs/eval/ntu_rgbd_full_benchmark.yaml` initially selects all 3,312 `ntu60_48_cs` cross-subject test clips,
with 276 clips for each held-out action. The official NTU list marks 21 of those files as having missing or
incomplete skeletons; they are excluded from all four conditions, leaving 3,291 comparable clips. The output root
is `/data/yzhanghe/ntu_rgbd_60_full_benchmark`, separate from the 120-clip pilot. Preparation and inference both
support two deterministic, resumable shards. The prepare shards must be combined with `--stage merge-prepare`
before VLM inference starts.

For the September 6 overnight run, the full config selects only `mesh_only` and `draction`; RGB and MHR overlay
are deferred. `scripts/continue_ntu_full_benchmark.sh` restricts CUDA to physical GPU 1 and EGL to device 1.
It first fits the remaining MHR clips, retaining both representations from the same preparation pass, then
evaluates **mesh-only before DrAction**. No DrAction classification runs until mesh-only is finished. Existing
complete meshes and matching predictions are reused. Four preparation workers share GPU 1; inference uses one
request at a time because the installed Ollama backend reports that the Qwen35 architecture does not support
parallel requests. Model weights, 12 sampled frames, prompts, 32K context, and generation budgets are unchanged.
If an otherwise valid NTU clip has no tracked color-joint box at an individual sampled frame, mesh-only records
a black missing-observation frame rather than borrowing a box from another time. The frame metadata exposes this
as `mhr_status: missing_no_tracked_color_joints`; DrAction keeps its original synchronized frame.

After preparation, the script serves the report on `127.0.0.1:3012`. During inference,
`benchmark/index.html` refreshes every minute and labels partial metrics with completed/expected counts.
`benchmark/summary.json` includes per-condition `complete` flags. The demo initially labels pending predictions;
it is regenerated when each condition completes. The mesh-only result and combined manifest are preserved under
that run's `mesh_only/completed-benchmark` and `mesh_only/completed-manifest.json` before DrAction inference begins.
That snapshot still labels DrAction as pending; a strict complete report is generated only after both finish.
The 10:00 HKT September 7 target is a best-effort deadline, not a guarantee of full two-condition completion.

Using every official-valid sample removes the pilot's setup/camera/subject selection bias and matches the paper's
action and cross-subject protocol. The released SkeletonLLM evaluation script does not bundle or apply the official
missing-skeleton list, so the generated manifest keeps the exact exclusions visible rather than implying an
undocumented denominator match. The model architectures also remain different: RGB, MHR overlay, MHR-only, and
DrAction are classified by `qwen3.8:27b`, while the paper's 64.72% result uses the jointly trained SkeletonLLM model.

## Artifacts

The default output root is `/data/yzhanghe/ntu_rgbd_60_demo`.

- `manifest.json`: selected clips, source paths, synchronized frame indices, and DrAction metadata.
- `predictions.jsonl` or `predictions.shard-*.jsonl`: resumable per-clip/per-condition model outputs and latencies.
- `summary.json`: overall per-condition accuracy.
- `report/index.html`: synchronized selected-condition demo with prompts, few-shot examples, evidence, and latency.
- `benchmark/index.html`: overall and per-action comparison.
- `benchmark/per_action.csv`: tabular per-action accuracy.
- `benchmark/summary.json`: confusion counts and machine-readable metrics.
