# Full, Deep32 (ours), ToMe r=4 and Crop

October 28, 2026. Four-panel figure requested for Qwen3.5-9B: primary NTU
JSON accuracy, arithmetic FLOPs, model throughput and allocated GPU peaks.
The figure uses the completed 3,291-clip accuracy evaluations and a new matched
performance session for all four conditions. Historical inference artifacts
are preserved; this is not a new full-test accuracy repeat.

## Completed comparison

All **100 measured requests, 40 warmups and 20 separate FLOP passes**
completed. Final coverage, native parity, historical output, Deep32 anchor,
timed/profiled ID and frozen-source audits passed on all five clips.

| Condition | JSON accuracy | Arithmetic cost (TFLOPs) | Model videos/s | Sum of allocated peaks (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Full | 68.43% | 44.15 | 0.479 | 18.73 |
| Deep32 (ours) | 65.85% | 14.59 | 0.585 | 18.00 |
| ToMe r=4 | 66.18% | 22.79 | 0.501 | 18.86 |
| Crop | 70.86% | 27.80 | 0.534 | 18.30 |

Deep32 uses **66.96% fewer counted FLOPs** than Full and achieves **1.223×**
model throughput, with **3.87% lower** summed allocated peaks and a **2.58 pp**
primary accuracy gap. Compared with ToMe r=4, it uses **36.00% fewer FLOPs**
and achieves **16.78% higher** model throughput, with **0.33 pp lower**
primary accuracy. Both have the same secondary exact-label accuracy, 67.61%.
These are descriptive point comparisons; they do not establish statistical
equivalence or accuracy superiority.

The corresponding CPU crop/processor/H2D-inclusive throughput is
0.454 / 0.548 / 0.474 / 0.427 videos/s for Full / Deep32 / ToMe r=4 / Crop.
The figure plots model throughput, matching the supplied reference figure.

## Measurement contract

- Accuracy: original NTU60 48/12 action split, cross-subject held-out test set,
  all 3,291 official-valid clips; unchanged Direct prompt and primary JSON
  parser. The secondary exact-label-field metric is exported separately.
- Full / Crop accuracy comes from the audited four-condition baseline;
  ToMe r=4 comes from the completed two-GPU ToMe trial; Deep32 comes from the
  completed fixed-background-budget follow-up. The plot records the source
  table paths and hashes for all historical accuracy values.
- Performance: all four conditions measured freshly in the same session on
  the original five diagnostic clips, twelve chronological separate images
  per clip, batch one, exactly 64 output tokens and 63 cached decode calls.
  Two warmups and five measured repeats per condition/clip, with shuffled
  condition order; one separate untimed FLOP pass per condition/clip.
- Same pinned HF Qwen3.5-9B checkpoint, BF16, SDPA and historical two-GPU
  device map on two RTX 4090 D GPUs. Torch 2.6.0+cu124, Transformers 5.8.1,
  driver 580.178.04; no optional fast recurrence kernels, as in prior timing.
  Current source/environment files are frozen in the new output directory.
- Deep32 preserves all foreground groups and 32 original unpooled background
  groups per frame using the unchanged Deep4 calibration. Selection is before
  vision block zero; vision and LM positions remain original. No online sink
  scoring is added to the timed inference path.
- ToMe r=4 uses the existing progressive frame-local group merge and its
  deterministic mass/position pooling. Crop uses the existing tight per-frame
  nonzero-pixel bounding box and native variable-size processor.
- Model throughput is the reciprocal of the mean per-clip median latency.
  It excludes CPU cropping, processor work and H2D. The CSV also exports the
  measured throughput including those operations. Disk I/O/image decoding is
  excluded from both metrics.
- FLOPs use the existing arithmetic mapping, including floating scatter
  additions for ToMe; multiply-add counts as two operations. Normalization,
  activation, softmax, transcendental, indexing and sorting kernels remain
  excluded. Profiling is separate from timing.
- Memory is the mean over clips of summed independent per-GPU allocated
  peaks, including weights, after taking per-clip trial medians. It is not
  reserved memory or a simultaneous combined-device peak. Plot axes start at
  zero, including memory.

## Verification and artifacts

The runner requires real native/zero-merge vision, logit, EOS, fixed-64 and
custom-attention/K-metric parity on every pilot clip. Deep32 must reproduce
the historical full-test per-frame anchors, token counts, EOS responses and
generated IDs. Full/Crop/ToMe fixed-64 sequences must match their saved
sequences; all warmup, measured and profiled IDs must agree. The final audit
checks unique complete coverage, matched output work and unchanged execution
sources. The plotter reproduces the performance summary from raw records
before rendering.

Focused existing tests for sink selection/budgets, ToMe, conditions and
performance: **61 passed**. Ruff and Python compilation checks also passed.
Real runtime gates and completion markers are recorded separately from tests.

Output root:
`/data/shared/ntu_mesh_deep32_comparison_20261028/fixed64_v1`.
Its `report/` contains `comparison.png`, editable `comparison.svg`, vector
`comparison.pdf`, `comparison.csv`, `plot_data.json` and `report.html`.

```bash
# This requires both GPUs to be idle and uses a NEW output directory.
uv run --no-sync python scripts/benchmark_ntu_mesh_deep32_comparison.py \
  --output /data/shared/ntu_mesh_deep32_comparison_20261028/fixed64_new_run

# Rendering the completed run is CPU-only; it does not relaunch inference.
uv run --no-sync python scripts/plot_ntu_mesh_deep32_comparison.py \
  --performance /data/shared/ntu_mesh_deep32_comparison_20261028/fixed64_v1 \
  --output /data/shared/ntu_mesh_deep32_comparison_20261028/fixed64_v1/report
```

This small matched performance workload is not a population-level runtime
estimate. Historical accuracy spans sessions; the original Full/Crop driver
was 580.173.02. All four plotted performance conditions use the current driver
in the same session. The larger-budget accuracy experiment still lacks
matched Random32 controls, so this figure does not isolate sink specificity.

Related notes: [Deep8/16/32](ntu_mesh_deep_sink_budgets_20261022.md),
[ToMe](ntu_mesh_tome_two_gpu_20261015.md),
[Full/Crop baseline](ntu_mesh_token_conditions_20261011.md).
