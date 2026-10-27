# Larger fixed background-anchor budgets: Deep8, Deep16 and Deep32

October 22, 2026. Follow-up to the completed
[Deep4 attention-sink investigation](ntu_mesh_attention_sink_20261021.md).
The user requested more retained background groups. All three prespecified
budgets completed every original 3,291 NTU clip, and the final audit passed.
The first 120 clips were diagnostics, without winner selection or early
stopping based on accuracy. Final primary accuracy increases from drop's
**61.26%** to **62.96% / 64.87% / 65.85%** for Deep8/16/32.

## Protocol

- Same pinned Qwen3.5-9B HF BF16/SDPA checkpoint, native processor, twelve
  chronological separate image inputs, unchanged Direct prompt, greedy EOS and
  maximum 192 new tokens. No model training or prompt changes.
- Same NTU60 48/12 held-out actions and original cross-subject test manifest,
  including all-black frames; no extra exclusions.
- Same fixed calibration from native vision blocks 17/26 on the previous 24
  unlabeled diagnostic clips. Do not recalibrate for the larger budgets.
- Deep8/16/32 keep every foreground group plus the first 8/16/32 available pure
  background groups in the frozen ranking, **per frame**. Skip foreground
  positions and fill from the same ranking. Keep original complete 2×2 groups,
  original features and native vision/LM positions; no pooling or mass bias.
- Retention sets are nested: Deep4 ⊆ Deep8 ⊆ Deep16 ⊆ Deep32. Budgets cap at the
  available background count in a frame. Black frames receive their configured
  background anchors rather than being excluded.
- Reuse audited historical full/drop/crop/background-pooling/Deep4/Random4
  predictions. Fresh full/drop/Deep4 controls on the same original 120 clips
  must exactly match historical responses; Deep4 also requires identical
  generated IDs and per-frame anchor indices.
- Run disjoint partitions with one model per GPU. A single available GPU can
  finish both partitions sequentially. Preserve external GPU jobs.
- Keep the primary JSON parser and secondary exact-label-field score separate.
  Invalid answers remain in the denominator; no repairs or retries.
- These budgets have no new matched-random counterparts. An improvement would
  not isolate sink-specific retention from simply retaining more background.
  This follow-up measures accuracy and token counts; shared diagnostic elapsed
  times are not throughput, FLOPs or peak-memory measurements.

Frozen calibration SHA256:
`2087b2368cbe72b6ce20445b9cf64d70ddb5a719af16f365da397124d7756080`.
Its first 32 ranked positions on the native 10×18 group grid are:

```text
9, 4, 125, 35, 14, 90, 157, 36,
5, 0, 179, 55, 143, 154, 1, 106,
57, 169, 77, 27, 42, 95, 138, 26,
150, 102, 84, 113, 137, 59, 89, 25
```

The previous 120-clip split and remaining 3,171 clips are preserved for
descriptive comparisons. All budgets were requested after seeing the earlier
investigation, so this is a follow-up on the same official test set, not a new
untouched test population.

The historical foreground inventory has at least 103 background groups in
every frame, so none of the requested budgets reaches the availability cap.
The final per-frame receipt audit confirms these mean token counts, matching
the values predicted from that inventory. These are token counts, not speed
measurements:

| Condition | Mean LM visual tokens per clip | Reduction from full |
| --- | ---: | ---: |
| Full | 2,160.00 | 0% |
| Drop | 186.67 | 91.36% |
| Deep4 | 234.67 | 89.14% |
| Deep8 | 282.67 | 86.91% |
| Deep16 | 378.67 | 82.47% |
| Deep32 | 570.67 | 73.58% |

## Execution and provenance

A read-only audit of the original 24 native calibration clips, using
`scripts/audit_ntu_deep_sink_attention_budgets.py`, found the following incoming
attention from mesh-containing query groups onto the retained background
positions. Deep4 reproduces the previous diagnostic exactly. These are
**native full-input maps on the calibration clips**, not attention measured
after dropping or an accuracy result:

| Budget | Vision block 17 | Vision block 26 |
| --- | ---: | ---: |
| Deep4 | 35.32% | 15.74% |
| Deep8 | 50.31% | 20.42% |
| Deep16 | 53.00% | 24.97% |
| Deep32 | 54.79% | 30.05% |

Receipts and equal-count random expectations are saved as
`native_attention_budget_audit.json` under the new output root.

Config: `configs/eval/ntu_mesh_deep_sink_budgets_20261022.json`.
Runner: `scripts/run_ntu_deep_sink_budget_sweep.py`.
Output: `/data/shared/ntu_mesh_attention_sink_20261022/deep_budget_v1`.

The coordinator verifies immutable historical audit receipts, complete raw
prediction coverage, frozen code snapshots and the original calibration/maps.
It freezes `request.json`, `config.json`, `selection.json`, `split.json`, runtime
and reference receipts, then launches the screen controls and all three new
conditions. After their audit passes, both disjoint remaining-clip partitions
run all three budgets. Final reporting is automatic.

The historical baseline prediction SHA256 remains
`5ee0a463c67340cf2879acc40ba7c5547aeb40078b1ee7ab6e6ecdc77c1631c5`.
Current Torch `2.6.0+cu124`, Transformers `5.8.1` and native backend bytes must
match the previous sink session. Current driver `580.178.04` differs from the
original full/drop/crop session's `580.173.02`; these references are comparisons
across sessions, not a fresh full-test baseline repeat.

The run started with two idle RTX 4090 D GPUs. Both 60-clip screen partitions
completed and the screen audit passed. All **360** freshly decoded full/drop/
Deep4 control responses match the historical outputs; Deep4 IDs and anchor
indices also match exactly. Both workers passed exact native features/logits/
EOS/historical-response and unit-mass custom-attention gates. Both remaining-clip
workers also passed those gates and completed their disjoint partitions.
`queue_status.json` records `complete`; `report/validation.json` records a
complete full-test audit. There are **10,233 fresh responses**: 9,873 across the
three requested budgets and 360 full/drop/Deep4 controls. Historical results
and failed/superseded roots remain untouched. Completion was verified on
October 27, 2026; do not relaunch the completed experiment.

Completed 120-clip diagnostic scores, kept separate from full-test accuracy:

| Condition | JSON accuracy | Exact-label accuracy | Mean visual tokens |
| --- | ---: | ---: | ---: |
| Full | 65.00% | 65.83% | 2,160 |
| Drop | 60.83% | 61.67% | 182 |
| Crop | 66.67% | 67.50% | 1,362.93 |
| Deep4 | 62.50% | 65.00% | 230 |
| Deep8 | 60.83% | 63.33% | 278 |
| Deep16 | 65.83% | 68.33% | 374 |
| Deep32 | 66.67% | 67.50% | 566 |

Deep8 did not improve primary accuracy on this subset; Deep16/32 did. All
three proceeded to the full trial, as specified before seeing these scores.

## Completed full-test results

All conditions cover the same **3,291 original official-valid clips**. The
new budgets combine disjoint fresh screening and remaining-clip outputs;
full/drop/crop/Deep4 references reuse the audited historical predictions.

| Condition | Primary correct | JSON accuracy | Exact-label accuracy | Mean visual tokens |
| --- | ---: | ---: | ---: | ---: |
| Full | 2,252 | 68.43% | 69.04% | 2,160.00 |
| Drop | 2,016 | 61.26% | 63.32% | 186.67 |
| Crop | 2,332 | 70.86% | 71.47% | 1,374.25 |
| Deep4 | 2,061 | 62.63% | 65.69% | 234.67 |
| Deep8 | 2,072 | 62.96% | 66.36% | 282.67 |
| Deep16 | 2,135 | 64.87% | 66.48% | 378.67 |
| Deep32 | 2,167 | 65.85% | 67.61% | 570.67 |

Deep8/16/32 improve primary accuracy over drop by **1.70 / 3.62 / 4.59 pp**.
Deep32 recovers **64.0%** of the full-versus-drop primary gap while retaining
**73.58% fewer visual tokens than full**, but remains **2.58 pp below full**
and **5.01 pp below crop**. These token reductions do not establish throughput,
FLOP or memory improvements.

The separate remaining-clip comparison on **3,171 clips** gives:

| Condition | JSON accuracy | Exact-label accuracy |
| --- | ---: | ---: |
| Drop | 61.27% | 63.39% |
| Deep4 | 62.63% | 65.72% |
| Deep8 | 63.04% | 66.48% |
| Deep16 | 64.84% | 66.41% |
| Deep32 | 65.82% | 67.61% |

Against Deep4 on these remaining clips, Deep8 changes primary accuracy by
**+0.41 pp**, with descriptive paired-clip bootstrap 95% interval
**[−0.76, +1.58] pp**. Deep16 gains **+2.21 pp**, interval **[+0.91, +3.50] pp**;
Deep32 gains **+3.19 pp**, interval **[+1.89, +4.51] pp**. These statistics do
not model subject/camera dependence. The budgets were requested after earlier
test results, so this comparison is not a new untouched test population.

Formatting remains a separate diagnostic: primary invalid-label counts are
98 for drop, 156 for Deep4, **171 for Deep8**, **75 for Deep16** and **76 for
Deep32**. Preserve both accuracy metrics without repairing malformed JSON.

Larger budgets improve full-test accuracy, with only a small primary gain from
Deep4 to Deep8 despite the large increase in native block-17 attention coverage.
Without new equal-budget random controls, these results cannot attribute the
gain specifically to attention sinks rather than retaining more background
tokens. Cropping's foreground-resolution change remains another plausible
contributor to its higher accuracy.

Final artifacts under the new root:

- `report/report.html`, `report/comparison.csv`, `report/summary.json`
- `report/comparison.png` and `.svg`: accuracy and visual-token curves over
  0/4/8/16/32 retained background groups per frame
- `report/validation.json`: complete unique coverage, raw-response reparsing,
  original frame/hash and code snapshots, real native parity, exact fresh
  controls, nested retention and per-frame token-budget checks

[HTML report](/data/shared/ntu_mesh_attention_sink_20261022/deep_budget_v1/report/report.html)
· [CSV](/data/shared/ntu_mesh_attention_sink_20261022/deep_budget_v1/report/comparison.csv)
· [Figure](/data/shared/ntu_mesh_attention_sink_20261022/deep_budget_v1/report/comparison.png)
· [Final audit](/data/shared/ntu_mesh_attention_sink_20261022/deep_budget_v1/report/validation.json)

Focused CPU validation: **52 passed** across vision attention, sink,
budget-audit, drop, condition, NTU evaluation and performance helper tests
(47 before launch, followed by the five existing vision-attention checks).
Ruff and `git diff --check` passed. Real-model parity passed in both screen
workers and both remaining-clip workers; final complete coverage, raw-response,
source/frame hash and per-frame budget checks passed.
CPU tests alone do not establish experiment results.
