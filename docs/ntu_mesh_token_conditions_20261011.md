# NTU mesh background merging and tight per-frame crops

Completed October 11, 2026: all original 3,291 NTU60 held-out clips, four
conditions and 13,164 raw responses. Tight per-frame crops improved primary
accuracy by 2.43 percentage points; the current background pooling rule lowered
it by 16.92 points. Matched five-clip performance and complete input/coverage
validation also finished. Historical full/drop outputs were reused unchanged;
merge/crop contributed 6,582 newly inferred responses.

## Complete official-test accuracy

| Condition | Primary JSON-parser accuracy | Independent exact-label accuracy | Invalid JSON labels | Visual LM tokens, full test |
| --- | ---: | ---: | ---: | ---: |
| Full | 2252/3291 = 68.4290% | 2272/3291 = 69.0368% | 24 | 7,108,560 |
| Token drop | 2016/3291 = 61.2580% | 2084/3291 = 63.3242% | 98 | 614,346 |
| Background merge | 1695/3291 = 51.5041% | 1759/3291 = 53.4488% | 141 | 653,838 |
| Cropped input | 2332/3291 = 70.8599% | 2352/3291 = 71.4676% | 27 | 4,522,647 |

Relative to full, merge improved 139 clips and worsened 696; crop improved 271
and worsened 191. Every merge/crop output reached EOS within the unchanged
192-token budget. No invalid answers, difficult clips or black frames were
removed. The independent exact-label-field metric uses only unambiguous quoted
allowed label fields; it neither repairs evidence JSON nor scans arbitrary
prose or retries inference. Merge's secondary accuracy also falls substantially,
so its loss is not explained solely by JSON-format failures.

Crop minus full primary accuracy: +2.4309 pp; paired clip-bootstrap 95% interval
[+1.1851, +3.7071] pp; exact McNemar p = 0.0002298. Merge minus full:
-16.9249 pp, interval [-18.5354, -15.2841] pp, p = 7.57e-90. Clip is the
statistical unit; subject/camera correlation is not modeled. These are fixed
held-out results for this renderer/backend/condition, without hyperparameter
search or prompt tuning. The mask-constrained pooling rule is not evidence
against every ToMe-style merging method.

Crop's strongest gain is sneezing/cough (63.04% to 91.30%); nausea/vomiting
increases from 0.73% to 9.09%, but remains poor. Putting on a shoe decreases
from 92.67% to 87.91%. Background merge strongly degrades walking towards each
other (82.05% to 26.74%), putting on a shoe (92.67% to 50.55%) and clapping
(91.21% to 66.67%). The aggregation contains all twelve per-class tables.

## Frozen conditions

Same HF Qwen/Qwen3.5-9B BF16 revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`, SDPA, frozen weights,
original Direct prompt, twelve original chronological image inputs, greedy
EOS-stopping classification with a 192-token budget. Preserve the original
NTU60 48/12 cross-subject held-out test manifest and all 3,291 official-valid
clips. Full/drop raw outputs come from the completed October 10/11 trial;
merge/crop are newly inferred. Historical Ollama Q4_K_M 73.96% remains separate.

1. **Full:** unchanged complete input grids.
2. **Token drop:** unchanged mesh-containing native 2x2 merger groups.
3. **Background merge:** before vision block zero, average all purely background
   groups within each frame, independently for each of the native four subpatch
   slots. This produces one four-slot background group and one background LM
   token after the unchanged Qwen merger. Keep every mesh-containing group,
   including its background boundary pixels. FP32 means pool patch-plus-learned
   positional embeddings and original rotary angles, then cast features back to
   BF16. Each background slot represents N source groups, so all 27 vision
   attention layers add log(N) to its key logits (proportional attention). The
   language model's attention is unchanged. Foreground/text positions stay
   native; the background LM token uses the mean original background M-RoPE
   coordinates and replaces the first background group's sequence slot.
4. **Cropped input:** tight half-open union bbox of all nonzero original RGB pixels
   independently per frame, including antialias pixels and all people; no margin.
   Native processor uses each crop's own dimensions, min_pixels=4096 and
   max_pixels=200704, with native crop-grid spatial positions. No fixed square
   or letterbox is introduced.

Merge is inspired by size-weighted pooling/proportional attention in
[ToMe](https://arxiv.org/abs/2210.09461), but implements mask-constrained one-shot
background aggregation, not progressive similarity-based matching. Qwen's four
raw vision slots per output token remain explicit; “one background token” here
means one visual token passed to the language model per frame.

The original inventory contains 198 all-black frames across 46 clips. Merge
retains one pooled background group in each; crop keeps each original black
image because its foreground bbox is undefined. No clips or boundary text are
excluded. If a frame has no background groups, merge keeps its native inputs.

## Measurement and verification

Performance remeasures **all four** conditions on the original five pilot clips,
two local RTX 4090 D GPUs, batch one, two warmups/five repeats per case, seeded
alternating condition order. Fixed 64 output tokens mean prefill plus 63 cached
steps. A second EOS-stopping measurement captures actual classification costs;
its output lengths differ, so use fixed-64 for matched work. FLOPs are counted
in separate untimed arithmetic passes with the previous operator exclusions.
Memory is summed independent per-GPU allocated peaks including weights; it is
not reserved memory or simultaneous total peak. Include CPU cropping in
preprocess-to-output latency; model throughput excludes preprocessing.

New full-test workers use four disjoint manifest-index-modulo-four partitions,
one independent batch-one GPU replica each. Contracts include code/runtime,
checkpoint/input hashes, original sampled frame indices and baseline output
hash. Original and cropped all-keep real checkpoint checks compare native vision
features, prefill logits and generation. The first original response must match
the saved full baseline. New five-clip responses on single-GPU d2 are compared
against two-GPU local performance responses. Strict resume requires unchanged
contracts; snapshots preserve executed source.

## Entrypoints and artifacts

- `scripts/evaluate_ntu_mesh_token_conditions.py`: new-condition pilot/full workers.
- `scripts/benchmark_ntu_mesh_token_conditions.py`: four-condition performance.
- `scripts/summarize_ntu_mesh_token_conditions.py`: complete coverage validation,
  independent exact-label-field metric, paired statistics and plots/report.
- `tests/test_qwen_mesh_token_conditions.py`: pool mass, blank frames, native
  identity, proportional attention against repeated keys, coordinate and crop
  boundaries.
- `tests/test_ntu_mesh_token_condition_evaluation.py`: complete four-condition
  identity/label/frame-sampling coverage.

Data/output roots remain outside Git. Performance:
`/data/shared/mesh_token_drop_20261010/four_condition_performance_v1/`.
Full accuracy: `conditions_worker_[0-3]_v1` under
`/data/shared/ntu_mesh_token_drop_full_20261010/`; final combined report goes in
`four_conditions_v1/`: `report.html`, `summary.json`, all `predictions.jsonl`,
`comparison.png/svg`, primary/secondary per-class plots, worker receipts and
`validation.json`. Completion requires unique coverage across all four workers.

## Completed five-clip performance

All four conditions were remeasured together. Fixed 64 output tokens:

| Metric, mean of clip medians | Full | Drop | Background merge | Cropped input |
| --- | ---: | ---: | ---: | ---: |
| Arithmetic TFLOPs | 44.149 | 7.811 | 8.020 | 27.801 |
| Model videos/s | 0.477 | 0.608 | 0.607 | 0.533 |
| Including crop/processor/H2D videos/s | 0.455 | 0.572 | 0.571 | 0.430 |
| Prefill completion / ms | 577.8 | 132.1 | 135.3 | 367.4 |
| Sum of per-GPU allocated peaks / GiB | 18.728 | 17.881 | 17.882 | 18.300 |
| Additional peak above resident weights / GiB | 1.200 | 0.354 | 0.355 | 0.773 |

Resident weights occupy 17.527 GiB. Merge versus full: 81.83% fewer counted FLOPs,
1.272x model throughput and 4.51% lower summed allocated peaks. Crop versus full:
37.03% fewer FLOPs, 1.118x model throughput and 2.28% lower summed allocated peaks.
Including the current CPU crop/processor/H2D path, crop throughput is 5.48% lower
than full (0.430 versus 0.455 videos/s). Cropping overhead exceeds the model-time
saving in this implementation. Disk reads/PNG decoding remain excluded.

EOS-stopping model throughput: full 0.584, drop 0.820, merge 0.749, crop
0.731 videos/s; these answers have different output lengths. Fixed-64 remains
the equal-output comparison.

Performance validation checked exactly 80 warmups, 200 measured requests and
40 independent FLOP profiles. All 140 EOS-stopping warmup/measured answers
matched independent saved classifications; the 70 new-condition answers
matched single-GPU d2 outputs. Profiled generated token IDs matched the timed
path. No generated outputs were replaced or repaired.

The original five-clip diagnostic accuracy was full 3/5, drop 3/5, merge 2/5,
crop 4/5. These are diagnostic counts, **not** the official held-out result.

## Reproduction on the prepared assets

Use new output names, check available GPU jobs, and preserve existing archives.
On this host the task-local matching driver libraries avoid the system NVML
version mismatch without changing drivers:

```bash
LD_LIBRARY_PATH=/home/yzhanghe/motion_understanding/.tmp/mesh-token-drop-20261010/nvidia-580.173.02/usr/lib/x86_64-linux-gnu \
uv run --no-sync python scripts/benchmark_ntu_mesh_token_conditions.py \
  --root /data/shared/mesh_token_drop_20261010 \
  --model-path /data/shared/models/Qwen3.5-9B \
  --run-name four_condition_performance_new --warmups 2 --repeats 5

LD_LIBRARY_PATH=/home/yzhanghe/motion_understanding/.tmp/mesh-token-drop-20261010/nvidia-580.173.02/usr/lib/x86_64-linux-gnu \
uv run --no-sync python scripts/evaluate_ntu_mesh_token_conditions.py \
  --root /data/shared/ntu_mesh_token_drop_full_20261010 \
  --pilot-root /data/shared/mesh_token_drop_20261010 \
  --model-path /data/shared/models/Qwen3.5-9B \
  --run-name conditions_worker_0_new --gpu 0 --workers 4 --worker-index 0

uv run --no-sync python scripts/audit_ntu_mesh_token_condition_inputs.py \
  --root /data/shared/ntu_mesh_token_drop_full_20261010
```

Repeat workers on disjoint indices 0 through 3 and available GPUs/hosts. The
remote run uses an isolated source snapshot directory rather than overwriting
its historical repository; copied contracts must agree after normalizing paths.
For single-clip-set preflight, `--pilot` is explicitly scoped to the original
five clips. `--resume` permits only exact-contract continuation.

Once complete, aggregate all four workers with:

```bash
uv run --no-sync python scripts/summarize_ntu_mesh_token_conditions.py \
  --root /data/shared/ntu_mesh_token_drop_full_20261010 \
  --pilot-root /data/shared/mesh_token_drop_20261010 \
  --worker conditions_worker_0_v1 --worker conditions_worker_1_v1 \
  --worker conditions_worker_2_v1 --worker conditions_worker_3_v1
```

Validation uses `tests/test_qwen_mesh_token_conditions.py` and
`tests/test_ntu_mesh_token_condition_evaluation.py` plus the previous attention,
drop, performance and official-split focused tests. All 29 focused tests passed. No full-suite pass is
claimed for this experiment.

The successful v1 performance execution source is preserved in its
`code_snapshots/`, including the measured runner's exact hash. After that run,
the runner gained automatic snapshot archival for future runs; no inference or
measurement arithmetic changed. The v1 snapshots were verified and archived
separately. Use each output contract and its snapshots for exact reproduction.

Independent input audit completed: all 39,492 original PNG hashes passed, and
PIL band-union bounding boxes were saved independently of the NumPy inference
crop implementation. The inventory again contains exactly 198 black frames in
46 clips. Final aggregation compares every executed crop metadata record with
that audit and checks every merged foreground count/token mass against the
original full/drop predictions.

The new merge path also passed a real-checkpoint all-keep identity probe: its
selection was overridden to retain every original token while its real input
pixels stayed unchanged. Vision features were exactly native, prefill-logit
maximum error was 0.0, and generated IDs plus the saved full-baseline response
matched exactly. This tests the no-merge path, not equality between pooled and
full representations. The probe source/hash and receipt are archived.

## Per-action primary accuracy

| Action | N | Full | Drop | Merge | Crop |
| --- | ---: | ---: | ---: | ---: | ---: |
| brush hair | 273 | 95.97% | 90.11% | 90.11% | 93.41% |
| pick up | 275 | 70.18% | 68.73% | 47.27% | 70.18% |
| clapping | 273 | 91.21% | 89.01% | 66.67% | 93.77% |
| tear up paper | 271 | 1.48% | 2.58% | 1.85% | 2.95% |
| put on shoe | 273 | 92.67% | 65.93% | 50.55% | 87.91% |
| sneezing/cough | 276 | 63.04% | 75.36% | 49.64% | 91.30% |
| falling down | 275 | 80.73% | 76.00% | 79.64% | 79.27% |
| nausea/vomiting | 275 | 0.73% | 1.82% | 0.00% | 9.09% |
| pushing someone | 276 | 62.68% | 56.52% | 36.59% | 60.14% |
| touch someone's pocket | 275 | 89.82% | 84.36% | 82.55% | 89.09% |
| walking towards each other | 273 | 82.05% | 45.42% | 26.74% | 84.62% |
| walking apart from each other | 276 | 90.22% | 78.62% | 85.87% | 88.04% |
