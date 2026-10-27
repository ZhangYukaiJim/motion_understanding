# ToMe restart after checkpoint-loading failure

Later October 15 update: the user requested ToMe-only measurement with the
historical two-GPU model placement. The single-GPU v3 queue was intentionally
stopped and its partial progress preserved. The active trial and reference
reuse are described in [the two-GPU note](ntu_mesh_tome_two_gpu_20261015.md).
The chronology and verification below describe the superseded restart.

October 15, 2026. The October 14 queue failed during checkpoint loading,
before real parity checks, accuracy inference or performance measurements.
Its source snapshot, failed status and traceback remain preserved at
`/data/shared/ntu_mesh_tome_20261014/single_gpu_v1`.

The traceback came from Transformers 5.8.1 finalizing a Linear weight with
`module.weight.float()`: a temporary 3.79 GiB allocation exceeded GPU 0's
remaining 2.49 GiB. The worker held 17.94 GiB, and an external process held
another 3.06 GiB. This was a model-loading failure; it provides no ToMe
accuracy or performance result.

## Fix and unchanged experimental contract

Single-GPU workers now load and finalize the pinned BF16 checkpoint on CPU,
require no missing/mismatched weights or conversion errors, then move the
complete model to their selected GPU. Only the checkpoint's unused `mtp.*`
keys may be unexpected. The loading receipt is saved in each stage's
`checkpoint_loading.json`. CPU staging is outside all timed requests and
does not change model precision, quantization, weights, prompt or generation.

The October 15 `single_gpu_v2` attempt passed real parity on both GPUs, then
stopped at the second `tome_r4` Direct-EOS warmup because generated IDs
differed. Its three partial accuracy pairs are diagnostic artifacts and are
not reused. Floating CUDA scatter additions in progressive pooling now use
PyTorch's deterministic implementation, including vision features, rotary
centroids and LM position centroids; the caller's global setting is restored
after each sum. This avoids unspecified atomic addition order affecting
subsequent matching. Its cost is included in the ToMe measurements. The
protocol records the deterministic pooling rule, and repeated/timed/profiled
ID equality remains a required gate.

The scheduler can overlap a single-GPU performance stage with an independent
accuracy partition on the other GPU. After performance completes, its GPU
runs the remaining accuracy partition. GPU locks prevent the two workers
from sharing a GPU. All performance conditions remain pinned to one physical
GPU; accuracy partitions remain independent of GPU IDs. A second GPU is
optional for completion. Existing external jobs are preserved.

The [October 14 protocol](ntu_mesh_tome_single_gpu_20261014.md) still defines
all eight conditions, budgets r=1/2/4/6, original 3,291 clips, Direct prompt,
26,328 fresh responses, and 400 measured / 160 warmup / 80 untimed FLOP
requests. Historical answers are used for agreement diagnostics only.

## New run and verification

The new config is `configs/eval/ntu_mesh_tome_single_gpu_20261015.json`;
the frozen run root is `/data/shared/ntu_mesh_tome_20261015/single_gpu_v3`.
An initial October 15 `single_gpu_v1` attempt loaded successfully on both
GPUs but stopped while saving Transformers' set-valued loading receipt.
That receipt is now normalized to JSON lists and covered by regression tests;
the unsuccessful snapshot/logs are preserved separately.
The unchanged full input audit is reused with its original receipt hash;
workers still hash checkpoint files and each clip's original frames.
The idle check uses ten seconds and a ten-second polling interval now that
both GPUs are available.

Focused CPU verification: **54 passed**, including CPU-staged loading,
missing-weight rejection, deterministic pooling and overlapping scheduling
without GPU sharing.
Ruff and `git diff --check` passed. The first real 9B gates passed on **both
GPUs**: exact native/full and zero-merge vision features, logits, EOS and
fixed64 outputs, historical full response, custom attention dispatch and
pre-RoPE K metric. Loading receipts report no missing or mismatched keys or
errors. The v3 run passed these gates afresh on both GPUs. Initial complete
accuracy pairs include all eight conditions, and the performance worker is
saving its request records. These are startup
checks and partial progress, not final accuracy or performance results.

GPU 0 runs the matched performance stage; GPU 1 runs accuracy partition 0.
GPU 0 will take partition 1 after performance completes. Actual completion
markers and parity receipts take precedence over this note.

The first pilot workload completed all **32 warmups, 80 measured requests
and 16 untimed FLOP passes**, with unique complete coverage and matching
generated IDs for all eight conditions in both modes. Its mass/schedule and
single-GPU memory-array checks passed. A read-only startup audit is saved in
`startup_verification.json`. The run advanced to pilot workload two while
accuracy continued saving complete eight-condition pairs. Full-dataset
accuracy and the five-workload performance aggregate remain pending.

```bash
export LD_LIBRARY_PATH="$PWD/.tmp/ntu-crop-repeat-20261011/driver-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
uv run --no-sync python scripts/queue_ntu_mesh_tome.py \
  --config configs/eval/ntu_mesh_tome_single_gpu_20261015.json \
  --reuse-preflight /data/shared/ntu_mesh_tome_20261013/run_v1
```

For the already launched run, inspect status instead of launching a duplicate:

```bash
cat /data/shared/ntu_mesh_tome_20261015/single_gpu_v3/queue_status.json
cat /data/shared/ntu_mesh_tome_20261015/single_gpu_v3/performance/status.json
cat /data/shared/ntu_mesh_tome_20261015/single_gpu_v3/accuracy_worker_0/status.json
```

Use `--resume` only for an interrupted run with unchanged config and snapshot.
