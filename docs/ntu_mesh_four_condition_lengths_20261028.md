# Full, Deep32, ToMe r=4 and Crop: throughput versus input frames

October 28, 2026. Extension of the four-condition comparison and the earlier
Full/Drop input-length sweep. The requested graph has input frame count on
the horizontal axis and input frames per second on the vertical axis. The
upper-left legend is sorted by **descending measured throughput at 96 frames**,
matching the curves' right-hand endpoints. The order is determined from data.

## Completed results

All **600 measured requests and 240 warmups** completed across all 30
clip/length cases. Final complete coverage, native parity, frame/grid/crop,
Deep32 anchor, ToMe mass, repeat-ID and source/reference audits passed.
The renderer recomputed the saved summary exactly from the 840 raw records.

| Input frames | Full (frames/s) | Deep32 (ours) | ToMe r=4 | Crop | Deep32 / Full |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2.303 | 2.452 | 2.337 | 2.383 | 1.06× |
| 8 | 4.186 | 4.747 | 4.288 | 4.481 | 1.13× |
| 12 | 5.749 | 6.981 | 6.002 | 6.380 | 1.21× |
| 24 | 8.954 | 12.912 | 9.838 | 10.856 | 1.44× |
| 48 | 12.354 | 22.529 | 14.189 | 16.479 | 1.82× |
| 96 | 15.087 | 34.514 | 18.148 | 22.022 | 2.29× |

Legend order is **Deep32 (ours), Crop, ToMe r=4, Full**, from top to bottom.
The aggregate curves maintain that order at every measured length. At 96
frames, Deep32 reaches **34.5 frames/s**, versus **22.0 / 18.1 / 15.1** for
Crop / ToMe r=4 / Full. Its measured speedup over Full rises from **1.06×**
at four frames to **2.29×** at 96. These workload point estimates do not
establish generalization to natural long videos or independent-run variance.

Artifacts:
[PNG](/data/shared/ntu_mesh_four_condition_lengths_20261028/run_v2_resume/figures/throughput_vs_frames.png),
[SVG](/data/shared/ntu_mesh_four_condition_lengths_20261028/run_v2_resume/figures/throughput_vs_frames.svg),
[PDF](/data/shared/ntu_mesh_four_condition_lengths_20261028/run_v2_resume/figures/throughput_vs_frames.pdf),
[CSV](/data/shared/ntu_mesh_four_condition_lengths_20261028/run_v2_resume/figures/throughput.csv),
[HTML](/data/shared/ntu_mesh_four_condition_lengths_20261028/run_v2_resume/figures/report.html).

## Experiment contract

- All four conditions are measured freshly in matched cases, at **4, 8, 12,
  24, 48 and 96 input images** on each of the same five NTU diagnostic clips.
  Historical timing values are not used to fill new curves.
- Same twelve original lossless mesh renders per clip. Four/eight evenly
  subsample with endpoints; 24/48/96 repeat each original frame 2/4/8 times
  consecutively. This controls input length and foreground fraction, not
  natural video length or action accuracy. No new frame extraction or labels.
- Same pinned HF Qwen3.5-9B BF16/SDPA checkpoint, unchanged Direct prompt,
  separate-image processor with min/max pixels 4096/200704, original two-GPU
  device map on two RTX 4090 D GPUs. This is not native paired-video input.
- Batch one, exactly 64 greedy output tokens with EOS stopping disabled,
  therefore 63 cached calls. Two warmups and five measured repeats per
  clip/length/condition: **600 timed requests and 240 warmups**.
- Shuffle all clip/length cases with seed 0; shuffle an initial four-condition
  order and rotate it across iterations. Preserve the original per-frame
  Deep32 selection, ToMe r=4 algorithm and variable-size tight crops.
- Model time includes token selection, vision, packing, prefill and cached
  decoding. It excludes CPU cropping, processor work and H2D. Inclusive time
  is recorded separately. Both exclude image disk/decoding, loading, native
  parity and preflight work. No FLOP profiling is mixed into this sweep.
- For each clip/length/condition, take the median of five model latencies;
  average those medians across the five clips. `frames/s = N / mean latency`
  and `videos/s = 1 / mean latency`. The figure uses frames/s; both units and
  preprocessing-inclusive rates are exported to CSV. No extrapolated points.
- Torch 2.6.0+cu124, Transformers 5.8.1, no optional fast recurrence kernels,
  driver 580.178.04. Freeze executed sources and reference/input contracts.
  Preserve completed historical benchmarks and the separate twelve-frame
  comparison output root.

## Validation and rendering

Real all-keep feature, logit and native fixed-64 generation parity is required
at 4/12/96 frames. A real zero-merge/custom-attention/K-metric gate also runs.
All four conditions undergo a longest-input preflight before measurement.
Every Full fixed-64 output must match the earlier length sweep, and every
twelve-frame output must match the fresh four-condition reference.

The final audit requires all unique warmup/measured records, original ordered
frame hashes, unchanged text inventory, fixed output work and repeated IDs.
All per-frame native grids and kept-token counts must match the recorded
twelve-frame source when subsampled/repeated. Deep32 anchors retain their
original frame identity after remapping the frame index; crop boxes match
the previously audited boxes. ToMe source mass, assignment and progressive
schedule are checked independently at each length. The renderer recomputes
the summary from raw records and verifies source snapshots, image hashes and
native parity receipts before exporting.

New focused audit/legend/restart tests: **13 passed**. Existing length, performance,
ToMe, sink, condition and attention checks: **52 passed**. Runtime experiment
completion is established by the saved markers, separately from CPU tests.

Runner: `scripts/benchmark_ntu_mesh_four_condition_lengths.py`.
Audits: `src/motion_understanding/inference/qwen_mesh_four_condition_lengths.py`.
Plotter: `scripts/plot_ntu_mesh_four_condition_lengths.py`.

Output root: `/data/shared/ntu_mesh_four_condition_lengths_20261028/run_v2_resume`.
The completed `figures/` contains `throughput_vs_frames.{png,svg,pdf}`,
`throughput.csv`, `report.html`, `plot_source.py` and `validation.json`.

```bash
# Requires both GPUs to be idle; choose a new directory for a new measurement.
uv run --no-sync python scripts/benchmark_ntu_mesh_four_condition_lengths.py \
  --output /data/shared/ntu_mesh_four_condition_lengths_20261028/new_run

# CPU-only rendering of the completed trial; no inference is relaunched.
uv run --no-sync python scripts/plot_ntu_mesh_four_condition_lengths.py \
  --root /data/shared/ntu_mesh_four_condition_lengths_20261028/run_v2_resume

uv run --no-sync pytest -q tests/test_qwen_mesh_four_condition_lengths.py
```

The legend uses the endpoint order because a single static legend cannot
change ordering at each frame count if curves cross. Any crossings remain
visible in the measured curves. The five-clip result is a descriptive workload
benchmark, without a population throughput or accuracy claim.

## GPU interruption and whole-case restart

The original `run_v1` stopped when a new external GPU process appeared.
It retains 506 raw records: 504 across 18 complete four-condition cases plus
two warmups from the next incomplete case. The original failed root and
frozen sources remain untouched. No external process was stopped or changed.

The completed `run_v2_resume` imported only the 18 complete cases after auditing
their coverage, native/source receipts, input contracts and immutable code
snapshots. It discarded the two partial warmups and restarted that case in full.
The runner waited for both GPUs to be idle, then reloaded the exact checkpoint,
reran native and longest-input gates, and finished the remaining 12 cases.
GPU identity, driver, power limits and inference/audit helper hashes must
match across the restart. Only runner orchestration changes; timed inference
helpers are unchanged. Both old and resumed source snapshots and record
provenance are preserved. Monitoring before and after each resumed timed
request prevents saving a request with observed external GPU contention.

These are two measurement periods in the same requested sweep, with all four
conditions completed together within each imported/resumed case. They must
not be described as one uninterrupted session or as reused historical timing.

```bash
uv run --no-sync python scripts/benchmark_ntu_mesh_four_condition_lengths.py \
  --output /data/shared/ntu_mesh_four_condition_lengths_20261028/run_v2_resume \
  --resume-from /data/shared/ntu_mesh_four_condition_lengths_20261028/run_v1 \
  --wait
```

Related: [four-condition accuracy/cost comparison](ntu_mesh_deep32_comparison_20261028.md),
[historical Full/Drop length sweep](ntu_mesh_token_length_20261012.md).
