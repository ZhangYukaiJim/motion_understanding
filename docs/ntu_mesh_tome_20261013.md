# Qwen3.5-9B progressive ToMe: implementation and queued NTU benchmark

## Status and scope

October 14 update: this original two-GPU queue was stopped while still waiting,
before any model run. Its output root and snapshots are preserved. The active
[single-GPU trial](ntu_mesh_tome_single_gpu_20261014.md) starts on either released
GPU and freshly compares all eight conditions, including background pooling.
The contracts and commands below describe the original October 13 setup;
use the October 14 config and note for the active queue.

October 13, 2026: progressive merging and the reproducible benchmark pipeline
are implemented. The focused CPU checks passed (45 tests). Both local GPUs
were occupied by unrelated jobs during setup; real 9B checkpoint parity,
accuracy, FLOPs, throughput and peak memory are **pending GPU availability**.
Check the live `queue_status.json` and stage completion markers before
describing this trial as running or complete. No ToMe accuracy or speedup has
been measured yet.

The output root is `/data/shared/ntu_mesh_tome_20261013/run_v1`. The queue freezes
source before waiting and launches automatically after the required GPUs have
had no compute processes and at most 1,024 MiB used memory for 120 seconds.
It polls every 30 seconds and preserves existing jobs. Advisory locks prevent
duplicate copies of this queue; they do not provide a system-wide GPU reservation.

## Algorithm

References: [Token Merging, arXiv:2210.09461](https://arxiv.org/abs/2210.09461)
and [facebookresearch/tome](https://github.com/facebookresearch/tome), inspected
at commit `af95e4b1befa172dadccd8c81e223b10090f9579`. Upstream is CC BY-NC 4.0;
this repository uses an independently written implementation of the algorithm,
without importing or vendoring the upstream timm patch.

`src/motion_understanding/inference/qwen_mesh_tome.py` implements an isolated,
inference-only **Qwen 2×2-group-constrained ToMe adaptation**. Qwen concatenates
four native patch slots through a pretrained spatial merger. Matching complete
groups and pooling their corresponding slots preserves that merger. It is an
adaptation of patch-level ToMe and should be labeled accordingly.

At each of the 27 vision blocks:

1. Use the native QKV projection and RoPE/SDPA attention. Compute the matching
   metric from unrotated K, averaged over heads and then four merger slots.
2. After the attention residual, partition groups into even sources and odd
   destinations. Use cosine similarity, each source's best destination, and
   the top `r` source edges. Multiple sources may select one destination.
3. Pool the attention-residual features using source-mass-weighted means,
   separately for all four slots, then run norm2 and MLP on the shorter sequence.
4. Track original membership, destination anchors, source mass and weighted
   original rotary-angle centroids. Subsequent vision attention adds
   `log(source mass)` to key logits. Language attention is unchanged.

Matching and pooling use FP32; hidden features return to BF16. Zero-norm
metrics clamp the denominator at `1e-12`. Similarity ties use stable source
order and the first destination. Equal-size frames share batched matching and
pooling, with no cross-frame edges. Within blocks, order is unmerged sources
then destinations. Before the native merger and LM packing, groups are sorted
by their surviving original destination anchors.

LM visual positions are centroids of all original groups assigned to each
final group. Text, frame-boundary tokens and their native spatial positions
remain intact; cache indices use the shorter prefix. All-black frames also
participate in similarity merging. There is no foreground mask or clip exclusion.
`r=0` delegates to the established full-input path.

The previous `background_merge` condition remains unchanged: that is one-shot,
mask-based background pooling before block zero. Its measured 51.50% accuracy
is **not** a result for this progressive ToMe implementation.

## Planned parameter sweep

`r` counts **groups removed per layer per frame**, capped at half the current
groups. It is not a ratio and does not mean background groups only.

| Condition | r | Final LM visual tokens/frame at 180 initial groups | Reduction |
| --- | ---: | ---: | ---: |
| Full | 0 | 180 | 0% |
| ToMe r=1 | 1 | 153 | 15% |
| ToMe r=2 | 2 | 126 | 30% |
| ToMe r=4 | 4 | 72 | 60% |
| ToMe r=6 | 6 | 18 | 90% |

These are schedule calculations for the original grid, **not measured quality
or cost results**. Actual input grids and every layer's counts are saved and
audited. Smaller grids clamp the schedule and retain at least one group.

## Benchmark contract

- Checkpoint: pinned `Qwen/Qwen3.5-9B`, revision
  `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, HF BF16 SDPA. Historical Ollama
  Q4_K_M 73.96% remains a separate reference.
- Accuracy: all 3,291 original official-valid NTU60 48/12 held-out-action
  cross-subject clips, original twelve separate chronological mesh images,
  exact Direct prompt, thinking disabled, greedy EOS stopping, maximum 192
  outputs. This is the existing image-list setup, not native paired video.
- Four new ToMe conditions produce 13,164 fresh responses. Full/drop/crop
  accuracy reuses verified outputs in the previous `four_conditions_v1`, with
  file hashes, contract matching and real native baseline parity. Original
  primary JSON and secondary exact quoted-label metrics remain separate;
  invalid answers stay in the denominator.
- Performance: fresh full/drop/crop plus four ToMe budgets on the same five
  pilot clips, batch one, original two-GPU model placement, two warmups/five
  measured repeats per condition, clip and output mode. Seeded shuffled order.
  Fixed64 and Direct EOS modes are separate: 350 measured requests, 140 warmups
  and 70 untimed FLOP passes. Fixed64 uses prefill plus 63 cached calls.
- FLOPs: arithmetic estimates in separate TorchDispatch passes; matrix
  multiply-add counts as two, dense-equivalent QK/AV and basic floating
  operations/reductions are counted. Matching matrix products and floating
  scatter additions are included. Norm, transcendental, activation, softmax,
  sorting, integer/index and memory kernels are excluded. Profiled and timed
  generated IDs must match.
- Throughput: model videos/s and decoded-PIL/crop/processor/H2D-inclusive
  videos/s are reported separately. Disk/PNG decoding and mesh preparation
  are excluded. Five-clip performance is not a full-test average cost.
- Memory: mean across clips of median summed independent per-GPU allocated
  peaks, including weights. These are not simultaneous total peaks or reserved
  memory. Raw records retain per-GPU allocated/reserved peaks.

Before performance or accuracy, the real checkpoint probe requires exact
zero-merge native features, logits and fixed64 generated IDs, native EOS
generation, saved full response parity, and native dispatch agreement for the
custom attention/K-metric path. Any failed gate stops the stage. All original
frame hashes and checkpoint shards are checked. Accuracy workers use disjoint
manifest-index modulo-two partitions and save each clip's four responses
atomically. Resume requires the same config, checkpoint and frozen code.

The final summary rejects partial/duplicate coverage, altered parser results,
different source images, incorrect merge schedules or lost source mass.
It exports `report/comparison.csv`, `comparison.png/.svg`,
`tradeoff.png/.svg`, both metric summaries and `report.html` only after all
required stages pass.

## Commands and monitoring

Use the main synced environment. This host currently needs its existing
matching NVML library path; no driver changes are made:

```bash
export LD_LIBRARY_PATH="$PWD/.tmp/ntu-crop-repeat-20261011/driver-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
uv run --no-sync python scripts/queue_ntu_mesh_tome.py \
  --config configs/eval/ntu_mesh_tome_20261013.json
```

The original queue was superseded on October 14. Its historical status is:

```bash
cat /data/shared/ntu_mesh_tome_20261013/run_v1/queue_status.json
tail -n 10 /data/shared/ntu_mesh_tome_20261013/run_v1/queue.log
```

After an interrupted queue, use the same command with `--resume`; a live queue
lock prevents duplicate scheduling. Inspect a failed stage's log before
resuming. To stop the waiting queue or its own children, send SIGTERM to its
recorded queue PID. It never terminates other jobs. Source snapshots remain
immutable even if the workspace changes.

For a separate trial, copy the config and set a new output root. `--prepare-only`
performs the read-only inventory/checkpoint audit and creates the frozen source
without scheduling GPU work. Direct stage entrypoints and full-run summarization:

```bash
uv run --no-sync python scripts/run_ntu_mesh_tome.py --help
uv run --no-sync python scripts/summarize_ntu_mesh_tome.py --help
uv run --no-sync pytest -q tests/test_qwen_mesh_tome.py tests/test_ntu_mesh_tome_evaluation.py
```

CPU tests establish algorithm and bookkeeping behavior. They do not establish
real 9B checkpoint parity, action accuracy, GPU throughput or memory results.
