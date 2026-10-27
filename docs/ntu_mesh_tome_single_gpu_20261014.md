# Single-GPU Qwen3.5-9B ToMe comparison

October 15 update: this run failed during checkpoint loading, before any
measurements. The [restart note](ntu_mesh_tome_restart_20261015.md) records
the memory failure, CPU-staged loading fix and new frozen run using both
GPUs for independent accuracy work while keeping performance on one GPU.
The protocol below remains applicable; its original launch/status is historical.

October 14, 2026: replaces the two-GPU waiting queue before it started model
work. The old `/data/shared/ntu_mesh_tome_20261013/run_v1` configuration, source
snapshots and audit remain preserved. The active trial is
`/data/shared/ntu_mesh_tome_20261014/single_gpu_v1`.

The queue starts as soon as **either GPU 0 or GPU 1** has no compute process
and at most 1,024 MiB used memory for 120 seconds. It polls every 30 seconds.
Every performance condition places the complete BF16 model on that same
selected GPU. Synchronization, peak resets, allocated/reserved memory readings
and resident model memory all use only that GPU. The other GPU's jobs are
preserved. `performance_placement.json` pins the chosen physical GPU for resume.

Accuracy has two fixed, disjoint manifest-index modulo-two partitions, with
GPU IDs assigned separately. One released GPU can complete both partitions
sequentially. A second idle GPU can run the other partition in parallel, but
is never required for completion. Each inference request uses one GPU.
Partially completed partitions retain their recorded placement on resume.

## Conditions and matched measurements

All eight conditions receive **fresh accuracy and performance inference**:

- Full input.
- Mesh-only token drop.
- Historical per-frame background pooling, labeled `background_merge`.
- Tight independent frame crops.
- Progressive group-constrained ToMe, `r=1,2,4,6` groups per layer.

The ToMe algorithm is unchanged from the
[October 13 implementation](ntu_mesh_tome_20261013.md): after each attention
residual and before MLP, similarity-based bipartite matching of complete 2×2
groups, mass-weighted slot pooling, proportional vision attention and original
position centroids. Background pooling is a separate algorithm and condition.

Accuracy preserves all **3,291** official-valid NTU60 48/12 held-out-action
cross-subject clips, the original twelve image frames, Direct prompt, pinned
9B checkpoint, BF16 SDPA, no thinking, greedy EOS stopping and maximum 192
outputs. Eight conditions yield **26,328 new responses**. No historical answers
are substituted. The prior four-condition outputs serve as a provenance and
repeat-agreement reference. Primary JSON-parser and secondary exact-label-field
accuracy remain separate; invalid answers stay in the denominator.

Performance reruns the same five pilot clips with batch one, two warmups and
five repeats per condition and mode: **400 measured requests, 160 warmups and
80 separate FLOP passes**. Fixed64 uses one prefill and 63 cached calls;
Direct EOS throughput is separate. Seeded shuffled condition order and matching
timed/profiled IDs remain required. Model and crop/processor/H2D-inclusive
throughput are separate. FLOP arithmetic and kernel exclusions match the
previous protocol. Five-clip performance is not a full-test average cost.

Peak memory is the selected GPU's PyTorch allocated peak, including weights.
Reserved memory is saved separately. Legacy aggregate JSON/CSV field names
may contain `sum`, but each per-GPU array has exactly one entry in this trial;
its sum is the one GPU's peak. Figures identify it as a single-GPU peak.
Do not mix these throughput/memory measurements with previous two-GPU results.

The real checkpoint gate requires exact native zero-merge features, logits,
EOS and fixed64 generation and custom attention/K-metric parity. Inputs,
code snapshots, budgets, source membership/mass, complete worker coverage,
independent original crop boxes, parser results and selected-GPU placement are
audited before publishing comparison plots. Any failed gate stops the queue.

## Setup status and commands

Focused CPU checks: **50 passed**, Ruff passed, and `git diff --check` passed.
The checkpoint's real single-GPU parity and benchmark metrics remain **pending
GPU availability**; unit tests do not establish those results.

The full input/checkpoint preflight from October 13 is reused with its receipt
hash, unchanged paths, and freshly checked manifest/inventory/contract hashes.
Workers still verify checkpoint files before every model load and original
frame hashes for every clip. The new run freezes its own executable source.

```bash
export LD_LIBRARY_PATH="$PWD/.tmp/ntu-crop-repeat-20261011/driver-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
uv run --no-sync python scripts/queue_ntu_mesh_tome.py \
  --config configs/eval/ntu_mesh_tome_single_gpu_20261014.json \
  --reuse-preflight /data/shared/ntu_mesh_tome_20261013/run_v1
```

The replacement queue is launched in the background. Inspect its live status:

```bash
cat /data/shared/ntu_mesh_tome_20261014/single_gpu_v1/queue_status.json
tail -n 10 /data/shared/ntu_mesh_tome_20261014/single_gpu_v1/queue.log
```

For an interrupted queue, use the new config with `--resume`. A live queue lock
prevents duplicate scheduling. Inspect failed-stage logs before resuming.
Stopping the recorded queue PID terminates only its own workers. Results are
exported to `report/summary.json`, `performance_summary.json`, `comparison.csv`,
`comparison.png/.svg`, `tradeoff.png/.svg` and `report.html` after complete
coverage and all audits pass. Live status and completion markers take precedence
over this setup note.
