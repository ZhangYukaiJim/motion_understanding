# Matched performance of mesh-preserving Qwen token dropping

October 10, 2026. Completed performance measurement on the same five NTU mesh clips as `mesh_token_drop_20261010.md`. This is a warm, batch-one inference benchmark on two local RTX 4090 D GPUs, with the pinned HF Qwen3.5-9B BF16 checkpoint and the same SDPA/backend/device map used for the classification diagnostic.

## Matched-output results

Each condition generates exactly 64 greedy tokens, continuing past EOS when necessary. This is a workload control, not an additional action-accuracy experiment. Token one comes from prefill; the remaining 63 require cached forwards. Each clip/condition/mode has two warmups and five measurements, in seeded alternating pair order. Report per-clip medians and then their mean across the five clips; throughput is five clips divided by the sum of their median latencies.

| Metric, average per clip | Full | Mesh groups only | Change |
| --- | ---: | ---: | ---: |
| Arithmetic FLOPs estimate | 44.149 TFLOPs | 7.811 TFLOPs | −82.31% |
| Vision FLOPs | 8.084 TFLOPs | 0.558 TFLOPs | −93.10% |
| Language prefill FLOPs | 35.039 TFLOPs | 6.243 TFLOPs | −82.18% |
| Cached decode FLOPs | 1.026 TFLOPs | 1.010 TFLOPs | −1.61% |
| Model time | 2.091 s | 1.645 s | throughput ×1.271 |
| Model throughput | 0.478 videos/s | 0.608 videos/s | +27.08% |
| Throughput including processor/H2D | 0.455 videos/s | 0.572 videos/s | +25.51% |
| Selection + vision + packing + LM prefill | 576.7 ms | 131.8 ms | ×4.375 faster |
| Cached decode throughput | 41.65 tokens/s | 41.63 tokens/s | approximately unchanged |
| Sum of per-GPU peak allocated memory | 18.723 GiB | 17.881 GiB | −4.49%, 0.842 GiB saved |
| Additional peak above resident model | 1.196 GiB | 0.354 GiB | −70.39% |

The resident model occupies 17.527 GiB across the GPUs in both conditions. Weights and cached decode dominate the remaining memory and latency. Removing 92.81% of visual language tokens therefore does not imply the same FLOP, speed, or memory reduction. Text tokens remain, the full patch embedding is still computed before selecting vision groups, and Qwen's cached recurrent/full-attention decode still traverses all language layers.

## Actual Direct completion

Also repeated the original EOS-stopping Direct classification, with a maximum of 192 output tokens. All 50 measured actual responses and all warmup responses exactly matched their saved five-clip classification responses. No accuracy/prompt changes were made.

| Metric | Full | Mesh groups only |
| --- | ---: | ---: |
| Arithmetic FLOPs estimate per clip | 43.892 TFLOPs | 7.529 TFLOPs |
| Model time | 1.709 s | 1.219 s |
| Model throughput | 0.585 videos/s | 0.821 videos/s |
| Throughput including processor/H2D | 0.551 videos/s | 0.754 videos/s |
| Cached decode throughput | 41.65 tokens/s | 41.71 tokens/s |

Model throughput increased ×1.402 for these real answers, but answer lengths differ. Use the fixed-64 ×1.271 result to compare equal output work.

## FLOP and measurement definitions

FLOPs are an operator-level arithmetic estimate from separate `torch.utils.flop_counter.FlopCounterMode` passes; these passes are excluded from latency and memory summaries. A multiply-add counts as two FLOPs. Matrix products, convolution and SDPA's dense-equivalent QK/AV products are counted; causal attention includes the entire square instead of assuming a hardware triangular saving. A GQA-aware SDPA formula fixes PyTorch 2.6's equal-Q/K-head assumption. Basic floating add/subtract/multiply/divide/negate and sum/mean operations are also counted to include the unfused linear-attention recurrence. Fused activations, normalization, softmax, transcendental kernels, integer/index operations and memory traffic are omitted. The result is not an exact GPU instruction count or a measured TFLOP/s utilization figure.

The installed environment lacks FLA/causal-conv1d kernels, so Qwen's DeltaNet uses the Torch implementation, exactly as in the classification trial. Do not generalize these timings to Ollama, fused FLA, another batch size, quantization or hardware. GPU clocks and power settings were unchanged.

Timing starts from twelve already-decoded PIL images. Processor/H2D time includes the chat template, image preprocessing and tensor transfers. Model time includes the occupancy selector, full patch embedding, selected vision blocks/merger, LM input packing, prefill and cached greedy decode. Both GPUs synchronize before input processing and after each model phase. Disk access/PNG decode, mesh extraction/rendering, model loading, all-keep parity and FLOP profiling are excluded. This is sequential batch-one throughput, not maximum batched serving capacity.

Memory means PyTorch **allocated** memory, including weights, fixed inputs, activations and caches. The reported sum combines each GPU's independently observed maximum and is an upper bound on simultaneous total allocation. It is neither `nvidia-smi` occupancy nor allocator-reserved memory. Reserved peaks are retained in raw records; a shared warm allocator pool makes them dependent on previous requests, so they are not used as the main memory comparison.

## Artifacts and reproduction

Successful output: `/data/shared/mesh_token_drop_20261010/performance_v2/`.

- `report.html`, `performance.png`, `performance.svg`: tables and scientific figures.
- `measurements.jsonl`: 40 warmups, 100 measured requests and 20 separate FLOP passes, including per-stage counters, raw timings, generation IDs and per-GPU allocated/reserved peaks.
- `summary.json`, `contract.json`, `status.json`: aggregation, full scope, original prompt/input/model contract, code hashes and completion.

`performance_v1` stopped in its first FLOP pass because the built-in counter did not support Qwen's GQA head counts. Its timings are preserved but excluded from the successful v2 summary.

On this host, use the process-local matching NVIDIA userspace libraries documented in the classification note. This changes no system driver settings:

```bash
LD_LIBRARY_PATH=/home/yzhanghe/motion_understanding/.tmp/mesh-token-drop-20261010/nvidia-580.173.02/usr/lib/x86_64-linux-gnu \
uv run --no-sync python scripts/benchmark_ntu_mesh_token_drop.py \
  --root /data/shared/mesh_token_drop_20261010 \
  --model-path /data/shared/models/Qwen3.5-9B \
  --run-name performance_new --warmups 2 --repeats 5

uv run --no-sync python scripts/render_ntu_token_drop_performance.py \
  --root /data/shared/mesh_token_drop_20261010 --run-name performance_new

uv run --no-sync pytest -q tests/test_qwen_mesh_token_drop_performance.py \
  tests/test_qwen_mesh_token_drop.py tests/test_vision_attention.py
```

The focused checks cover recurrence arithmetic, grouped-query attention, exactly N−1 cached steps, EOS handling and preserved positions, in addition to the existing pruning/native-parity checks. Real Direct responses and profiled token IDs were verified against the measured path.
