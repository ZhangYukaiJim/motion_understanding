# Qwen3.5-9B full/drop throughput versus input length

This is a controlled input-length performance experiment on the same five NTU
mesh clips used in `mesh_token_drop_performance_20261010.md`. It tests whether
the relative throughput benefit of removing background tokens changes as the
number of input images increases. It does not measure action accuracy.

## Protocol

- Input lengths: **4, 8, 12, 24, 48, 96 frames**. Twelve matches the previous
  Direct setup; the other points cover shorter and longer input sequences.
- The source benchmark stores twelve rendered mesh images per clip. Four/eight
  frames evenly subsample those images, including the endpoints. Twelve uses
  the unchanged sequence. At 24/48/96, each original frame is repeated
  2/4/8 times consecutively, preserving order and the average foreground
  fraction. These are repeated-frame workloads, not additional extracted frames
  or longer natural NTU videos. Input count is not a video duration.
- Use the unchanged Direct prompt, separate-image input API, native per-image
  resizing (`min_pixels=4096`, `max_pixels=200704`), pinned
  `Qwen/Qwen3.5-9B` revision
  `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, HF BF16, SDPA and the original
  two-4090D device map. Each image is duplicated internally for the native
  temporal patch; this is not Qwen's paired native-video input path.
- Full retains all native visual tokens. Drop retains complete native 2×2
  merger groups that contain any mesh pixel before vision block zero. Keep
  original vision and language spatial coordinates and every text token.
- Batch one; fixed **64 greedy output tokens**, continuing past EOS, with
  **63 cached calls**. This matches generation work without comparing variable
  answer lengths. It is not the EOS-stopping action-classification protocol.
- Two warmups and five measured repeats per clip/length/condition. Shuffle
  lengths per clip with seed 0. Alternate condition order within each case,
  using a seeded initial order; consecutive pairs balance first/second order.
- Synchronize both GPUs at each measured phase. Model latency includes
  selection, vision, packing, LM prefill and cached decoding. Also save latency
  including chat template, HF processor and H2D. Both exclude disk/PNG decoding,
  mesh extraction/rendering, model loading, parity and preflight. No FLOP
  profiling occurs during this sweep.
- Aggregate the median of five repeats per clip, then the mean of five clip
  medians. `videos/s = 1 / mean latency`, `frames/s = frame count / mean latency`.
  Relative speedup is drop throughput divided by full throughput; it is the
  same ratio in either unit. Longer inputs can lower videos/s while improving
  frames/s and relative speedup.
- Speedup intervals are a descriptive paired bootstrap over these five
  workloads (10,000 resamples, seed 0). They are not population confidence
  claims for NTU, and GPU repetitions are not new independent videos.
- Per-GPU PyTorch allocated peaks include weights. A sum of independent GPU
  peaks is not simultaneous total memory, nor allocator-reserved memory.
- Preserve ordered source identities/hashes, image dimensions, token counts,
  generation IDs, checkpoint/runtime/device map and executed source snapshots.

## Implementation and validation

`scripts/benchmark_ntu_mesh_token_lengths.py` imports the existing measured
request path instead of modifying the historical benchmark. At 4, 12 and
96 frames, verify real native all-keep vision features, last-position prefill
logits and all 64 greedy IDs. Exercise both longest-input conditions before
the sweep. An initial native-generation check failed in `run_v1`, before any
timing samples were collected; the fixed check uses an empty EOS list, since
`None` lets HF restore the default EOS. Preserve this failed attempt separately
from `run_v2`.

`scripts/plot_ntu_mesh_token_lengths.py` requires a completion marker, audits
all expected warmup/measured pairs with no duplicates, checks unchanged token
inventories and preserved text, recomputes the saved summary, verifies source
frame hashes and checks native parity receipts. It exports CSV and annotated
PNG/SVG/PDF figures, retaining videos/s, frames/s and relative speedup as
distinct views.

Run in the main environment:

```bash
LD_LIBRARY_PATH=/home/yzhanghe/motion_understanding/.tmp/ntu-crop-repeat-20261011/driver-libs \
uv run --no-sync python scripts/benchmark_ntu_mesh_token_lengths.py \
  --source-root /data/shared/mesh_token_drop_20261010 \
  --model-path /data/shared/models/Qwen3.5-9B \
  --output /data/shared/ntu_mesh_token_length_20261012/run_v2 \
  --frames 4 8 12 24 48 96 --warmups 2 --repeats 5

uv run --no-sync python scripts/plot_ntu_mesh_token_lengths.py \
  --root /data/shared/ntu_mesh_token_length_20261012/run_v2

uv run --no-sync python scripts/plot_ntu_mesh_token_lengths.py \
  --root /data/shared/ntu_mesh_token_length_20261012/run_v2 --memory-only

uv run --no-sync pytest -q \
  tests/test_qwen_mesh_length_benchmark.py \
  tests/test_qwen_mesh_token_drop_performance.py \
  tests/test_qwen_mesh_token_drop.py tests/test_vision_attention.py
```

The driver-library path is a task-local NVML compatibility workaround for
monitoring, not a system driver modification. Use a new output directory when
rerunning; do not overwrite the recorded trials.

## Completed results

The sweep completed **300 measured requests and 120 warmups**, with complete,
unique paired coverage for all 30 clip/length cases. All 60 original frame
hashes match the historical five-clip classification inputs. At 4/12/96 frames,
native vision features and prefill logits were exactly equal (zero maximum
logit error), and all 64 greedy IDs matched. Timed all-keep IDs also match those
native receipts. Every request generated 64 tokens with 63 cached calls.
Long-input visual token counts equal 2/4/8 times their twelve-frame counts.

| Input frames | Full videos/s | Drop videos/s | Full frames/s | Drop frames/s | Model speedup | Speedup with processor/H2D |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.577 | 0.622 | 2.31 | 2.49 | **1.08×** | 1.08× |
| 8 | 0.526 | 0.616 | 4.21 | 4.93 | **1.17×** | 1.16× |
| 12 | 0.479 | 0.611 | 5.75 | 7.33 | **1.27×** | 1.26× |
| 24 | 0.373 | 0.594 | 8.95 | 14.26 | **1.59×** | 1.52× |
| 48 | 0.257 | 0.564 | 12.34 | 27.08 | **2.20×** | 1.96× |
| 96 | 0.157 | 0.506 | 15.07 | 48.57 | **3.22×** | 2.55× |

In this measured 4–96-frame range, the relative benefit increases at every
sampled length. The twelve-frame point reproduces the previous 1.27× result.
Request throughput declines with more frames, but drop declines much more
slowly; frame throughput and relative speedup both increase. This distinction
is shown explicitly in the three-panel figure rather than interpreting rising
frames/s as rising completed videos/s.

At twelve frames, full/drop model latency is **2.087 / 1.638 s**; at 96 it is
**6.370 / 1.977 s**. Vision-through-prefill latency rises from **0.579 / 0.133 s**
to **4.713 / 0.475 s**, yielding **9.92×** prefill-pipeline speedup at 96 frames.
The 63 cached steps remain a substantial cost: **1.508 / 1.505 s** at twelve,
and **1.657 / 1.500 s** at 96. This largely fixed decode cost limits gains on
short inputs. Including processor/H2D reduces the 96-frame gain to **2.55×**;
the recorded CPU preprocessing/H2D adds about **0.85 s** in either condition.

At 96 frames, mean full/drop visual language token counts are **17,280 /
1,241.6** (92.81% removed), and language-prefix counts are **17,737 / 1,698.6**.
The maximum sum of independent per-GPU allocated peaks across clips is
**25.794 / 19.744 GiB**, including **17.527 GiB** of resident model weights.
Each individual GPU remained below capacity. The descriptive paired-workload
95% interval for 96-frame model speedup is **3.16–3.28×**.

These results establish input-length scaling for the recorded image-list,
repeated-frame, warm batch-one BF16 workload. They do not establish long-video
action quality, throughput for distinct newly extracted frames, native video
pairing, larger batches, alternative output lengths, cold-start service
performance, or other kernel stacks.

## Peak allocated memory versus input length

The memory figures reuse the completed sweep's recorded peaks; no additional
GPU inference is required. For each clip/length/condition, take the maximum
allocated peak over the five measured repeats separately on each GPU. The
main figure sums those independent GPU peaks within a clip, then takes the
maximum across the five clips. Per-GPU panels instead take the maximum across
clips on that GPU. Exclude warmups from these aggregates.

| Input frames | Full summed peaks (GiB) | Drop summed peaks (GiB) | Reduction |
|---:|---:|---:|---:|
| 4 | 18.04 | 17.76 | 1.58% |
| 8 | 18.37 | 17.80 | 3.10% |
| 12 | 18.72 | 17.89 | 4.46% |
| 24 | 19.72 | 18.16 | 7.91% |
| 48 | 21.74 | 18.68 | 14.07% |
| 96 | 25.79 | 19.74 | 23.45% |

Both curves include the **17.53 GiB** resident model allocation, shown as a
dashed baseline. The 96-frame per-GPU peaks are **11.55 / 14.25 GiB** for full
and **8.93 / 10.81 GiB** for drop. These are PyTorch allocated peaks, including
weights; they are not NVML usage, allocator-reserved memory or simultaneous
summed memory. Do not apply the summed number to a single GPU's capacity.

The `--memory-only` export repeats the original coverage, source-hash,
native/timed parity and summary audits, and checks that summed peaks exactly
match the historical summary. It writes separate memory figures, CSV and an
audit receipt, preserving the throughput exports and their original plot-code
snapshot. The memory export's code is saved separately as
`source_snapshot/plot_ntu_mesh_token_lengths_memory.py`.

## Artifacts and checks

Recorded root: `/data/shared/ntu_mesh_token_length_20261012/run_v2/`.

[Annotated figure](/data/shared/ntu_mesh_token_length_20261012/run_v2/figures/throughput_vs_frames.png),
[compact frame-throughput figure](/data/shared/ntu_mesh_token_length_20261012/run_v2/figures/frame_throughput.png),
[SVG](/data/shared/ntu_mesh_token_length_20261012/run_v2/figures/throughput_vs_frames.svg),
[PDF](/data/shared/ntu_mesh_token_length_20261012/run_v2/figures/throughput_vs_frames.pdf),
[CSV](/data/shared/ntu_mesh_token_length_20261012/run_v2/figures/throughput.csv).

[Peak memory figure](/data/shared/ntu_mesh_token_length_20261012/run_v2/figures/peak_memory_vs_frames.png),
[per-GPU memory panels](/data/shared/ntu_mesh_token_length_20261012/run_v2/figures/peak_memory_per_gpu.png),
[memory SVG](/data/shared/ntu_mesh_token_length_20261012/run_v2/figures/peak_memory_vs_frames.svg),
[memory PDF](/data/shared/ntu_mesh_token_length_20261012/run_v2/figures/peak_memory_vs_frames.pdf),
[memory CSV](/data/shared/ntu_mesh_token_length_20261012/run_v2/figures/peak_memory.csv).

- `contract.json`, `measurements.jsonl`, `summary.json`, `status.json`:
  exact workloads, raw timings and audited aggregates.
- `parity.json`, `preflight.json`, `source_snapshot/`: native checks,
  longest-input preflight and executed code.
- `figures/throughput_vs_frames.{png,svg,pdf}`: request throughput, frame
  throughput and relative benefit, annotated at every sampled input count.
- `figures/frame_throughput.{png,svg,pdf}`: compact two-curve frame-throughput
  figure for slides.
- `figures/throughput.csv`, `figures/validation.json`: full-resolution values
  and completed coverage/hash/parity/conservation audit receipts.
- `figures/peak_memory_vs_frames.{png,svg,pdf}` and
  `figures/peak_memory_per_gpu.{png,svg,pdf}`: summed and per-GPU peak-memory
  curves; `figures/peak_memory.csv` and `figures/peak_memory_validation.json`
  preserve exact values and the memory export's audit/provenance.

The **22 focused tests passed**. Ruff and `git diff --check` passed. Figure
labels and captions were visually inspected; rendering is independent of the
timed GPU runs. The runtime is Torch **2.6.0+cu124**, Transformers **5.8.1**,
NVIDIA driver **580.178.04**, with the same unfused Torch recurrence fallback
as the previous measurements. No GPU clock/power settings were changed.
