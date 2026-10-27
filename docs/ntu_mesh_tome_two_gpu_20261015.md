# ToMe-only comparison with the historical two-GPU benchmarks

October 15, 2026: at the user's request, this supersedes the single-GPU v3
comparison. That queue was stopped intentionally; its snapshots, 70+ completed
eight-condition accuracy pairs and partial timing records remain preserved.
They are not substituted into this trial.

The completed trial's config is `configs/eval/ntu_mesh_tome_two_gpu_20261015.json`, with
output root `/data/shared/ntu_mesh_tome_20261015/two_gpu_tome_only_v2`.

## Completed results

The queue completed on **October 15, 2026 at 07:26 UTC**. Both disjoint accuracy
workers completed all 3,291 clips (1,646 / 1,645), producing **13,164 fresh ToMe
responses**. The comparison includes another 13,164 reused historical baseline
responses. All five performance workloads completed: **80 warmups, 200 measured
requests and 40 separate untimed FLOP passes**. The final validation receipt
confirms unique complete coverage, reparsed responses, original-frame hashes,
source mass/schedules, frozen execution sources and real native parity.

Accuracy below uses the complete NTU60 48/12 held-out-action cross-subject test
set. Cost uses the same five pilot clips, twelve images, batch one and **fixed
64 output tokens**, with one model sharded across two RTX 4090 D GPUs. TFLOPs
are estimated arithmetic per request; throughput is model videos/s. Memory is
the sum of independent per-GPU peak allocated GiB including weights, not a
simultaneous total or reserved memory. Primary JSON-parser accuracy and secondary
exact-label-field accuracy remain separate.

| Condition | JSON accuracy (%) | Exact-label accuracy (%) | TFLOPs | Model videos/s | Throughput / full | Summed peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full (historical) | 68.43 | 69.04 | 44.15 | 0.477 | 1.000× | 18.73 |
| Token drop (historical) | 61.26 | 63.32 | 7.81 | 0.608 | 1.275× | 17.88 |
| Background pooling (historical) | 51.50 | 53.45 | 8.02 | 0.607 | 1.272× | 17.88 |
| Cropped input (historical) | 70.86 | 71.47 | 27.80 | 0.533 | 1.118× | 18.30 |
| ToMe r=1 (fresh) | 68.19 | 68.98 | 38.75 | 0.444 | 0.932× | 19.07 |
| ToMe r=2 (fresh) | 67.09 | 68.25 | 33.39 | 0.462 | 0.970× | 19.00 |
| ToMe r=4 (fresh) | 66.18 | 67.61 | 22.79 | 0.503 | 1.055× | 18.86 |
| ToMe r=6 (fresh) | 55.48 | 57.00 | 12.33 | 0.550 | 1.154× | 18.71 |

Here r is the number of native 2×2 groups merged per layer and frame, subject
to a half-current-groups cap. The four budgets leave 1,836 / 1,512 / 864 / 216
visual language tokens per twelve-image input, compared with 2,160 for full.
This Qwen adaptation preserves all four merger-slot identities and is distinct
from the mask-based background-pooling reference.

ToMe r=1 changes primary accuracy by **−0.24 pp** (eight fewer correct clips),
but model throughput is **6.84% lower** and peak memory **1.85% higher** than
full. r=4 reduces estimated FLOPs **48.38%**, improves model throughput **5.49%**,
and loses **2.25 pp** accuracy; its summed peak memory is **0.73% higher**.
r=6 reduces estimated FLOPs **72.07%** and improves throughput **15.43%**, with
a **12.94 pp** accuracy loss and only **0.08%** lower summed peak memory.
Thus lower arithmetic cost does not translate directly into latency or memory
savings in this implementation. For example, r=1 vision time is 344 ms versus
114 ms for full, offsetting shorter LM prefill (391 ms versus 460 ms). These are
measurements across sessions, so the recorded driver difference below also
limits attribution of small timing differences.

Crop retains the highest measured accuracy and higher model throughput than
ToMe r=4. Including CPU crop/processor/H2D, however, crop processes **0.430
videos/s** versus full **0.455 videos/s** (5.48% slower). The corresponding
inclusive throughput for ToMe r=4 is **0.477 videos/s** (5.00% faster than full).
No ToMe input-length sweep was performed; these results concern twelve images.

Report artifacts under the output root:

- `report/report.html`, `report/comparison.csv`, `report/summary.json`
- `report/comparison.png` / `.svg`, `report/tradeoff.png` / `.svg`
- `report/performance_summary.json`, `report/validation.json`
- `performance/historical_comparability.json`

## Protocol and reuse

Only **ToMe r=1/2/4/6** receives fresh measured inference. Performance uses
the exact historical two-GPU device map: vision, token embedding and language
blocks 0–10 on GPU 0; blocks 11–31, final norm/rotary module and LM head on
GPU 1. This is a single model split across two GPUs, batch one.

The same five original clips, twelve chronological images per clip, pinned
9B BF16 checkpoint, Direct prompt, native resize bounds, fallback DeltaNet
backend, default GPU power limits and SDPA remain fixed. Two warmups and
five repeats in each of fixed64 and Direct-EOS modes yield **80 warmups,
200 measured requests and 40 separate untimed FLOP passes**. Fixed64 is
one prefill plus 63 cached calls. Synchronization covers both GPUs, and memory
is the sum of independent per-GPU allocated peaks including weights; reserved
memory remains separate. Selection, matching, deterministic pooling, vision,
packing, prefill and decode costs are included. CPU preprocessing/H2D-inclusive
throughput is reported separately.

Full/drop/crop/background-pooling performance is reused from
`/data/shared/mesh_token_drop_20261010/four_condition_performance_v1`.
The launcher audits all 320 original reference records, including warmups,
timed repeats and profiles, identical token IDs, both GPU memory arrays,
source snapshots and input/prompt hashes. The old warmup indices -2/-1 and
missing profile repeat index are normalized only in memory for validation;
original artifacts are unchanged. Contracts must match model revision,
precision, device map, runtime versions, backend, repetitions and baseline
preprocessing. GPU UUIDs, model, capacity and power limits must match. The driver changed
from historical **580.173.02** to current **580.178.04**; the config pins the
current version, and `historical_comparability.json` records this difference.
Two-GPU v1 stopped at this driver check before loading or measuring anything.
The new v2 preserves that failed setup and records the known difference.

These are matched-protocol measurements across sessions. Historical baseline
throughput is not a fresh interleaved repeat or independent reproducibility
evidence. Both the reused metrics and their file hashes are labeled explicitly.
The partial single-GPU runs remain separate from this comparison.

After performance, each GPU runs one disjoint **ToMe-only** accuracy partition.
Every condition covers all **3,291** original official NTU60 48/12 held-out-action
cross-subject clips: **13,164 fresh ToMe responses**. The unchanged Direct
prompt, max192 greedy EOS generation, frame hashes, no exclusions, parsers
and source-mass/schedule audit still apply. Baseline accuracy reuses the
completed four-condition full-test results. Primary JSON-parser and secondary
exact-label-field accuracy remain separate.

The deterministic pooling fix and native zero-merge/attention/K-metric gates
from the [restart](ntu_mesh_tome_restart_20261015.md) remain required. A new
immutable snapshot is frozen before launch. Do not describe unit checks or
configuration as completed model measurements.

Verification: **59 focused CPU tests passed**, Ruff and `git diff --check`
passed. The v2 real two-GPU model passed exact native/zero-merge features,
logits, EOS and fixed64 outputs, saved full response, custom attention and
K-metric gates on the first pilot clip. Resident allocated memory matches the
historical split exactly: **7.186592 / 10.340627 GiB**. ToMe-only request
records are saved. The first pilot completed **16 warmups, 40 measured
requests and 8 FLOP profiles** with complete unique coverage, matching output
IDs and verified source mass/schedules. `startup_verification.json` records
this initial audit. All remaining workloads and both full accuracy partitions
subsequently completed; `report/validation.json` records the final audit.

## Outputs and launch

`performance/summary.json` contains fresh ToMe performance only.
`performance/comparison_with_historical.json` adds the audited historical
baseline metrics as soon as performance completes, without waiting for full
accuracy. The final report, CSV and tradeoff figures were exported after both
accuracy partitions and all five performance workloads passed coverage checks.
Live `queue_status.json`, stage `status.json` and `parity.json` take precedence
over this setup note.

```bash
export LD_LIBRARY_PATH="$PWD/.tmp/ntu-crop-repeat-20261011/driver-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
uv run --no-sync python scripts/queue_ntu_mesh_tome.py \
  --config configs/eval/ntu_mesh_tome_two_gpu_20261015.json \
  --reuse-preflight /data/shared/ntu_mesh_tome_20261013/run_v1
```

For an already launched run, inspect its status rather than starting a second
queue. Resume only with the frozen config and `--resume` after checking logs.
