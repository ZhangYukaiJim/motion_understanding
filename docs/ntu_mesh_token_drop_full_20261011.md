# Full NTU60 Direct accuracy with mesh-preserving token dropping

Completed October 11, 2026 Hong Kong time: all 3,291 clips and 6,582 classifications. With the unchanged JSON parser, accuracy decreased from 68.4290% to 61.2580% after dropping background token groups. An independent exact-label-field metric decreased from 69.0368% to 63.3242%, so the loss includes action-recognition changes as well as formatting failures. The separate five-clip performance experiment is complete; see `mesh_token_drop_performance_20261010.md`.

## Completed results

| Metric | Full | Dropped | Change |
| --- | ---: | ---: | ---: |
| Primary accuracy: complete JSON parser | 2,252/3,291 = 68.4290% | 2,016/3,291 = 61.2580% | −7.1711 pp |
| Secondary: unambiguous quoted exact label field | 2,272/3,291 = 69.0368% | 2,084/3,291 = 63.3242% | −5.7125 pp |
| Unparsed JSON answers in primary metric | 24 | 98 | +74 |
| Visual language tokens across all clips | 7,108,560 | 614,346 | −91.3577% |

Primary paired outcomes: 1,851 both correct, 874 both wrong, **165 improved and 401 worsened**; 794 labels changed (including unparsed answers). All 3,291 full outputs and 3,290 dropped outputs reached EOS; one dropped output reached the 192-token budget and was retained in the denominator. Every response has an unambiguous allowed quoted label field; the secondary metric does not scan prose, repair JSON or trigger another inference. It separates evidence-JSON formatting from action recognition. Its paired outcomes are 156 improvements and 344 regressions.

Primary per-action accuracy:

| Action | Clips | Full | Dropped | Change |
| --- | ---: | ---: | ---: | ---: |
| brush hair | 273 | 95.97% | 90.11% | -5.86 pp |
| pick up | 275 | 70.18% | 68.73% | -1.45 pp |
| clapping | 273 | 91.21% | 89.01% | -2.20 pp |
| tear up paper | 271 | 1.48% | 2.58% | +1.11 pp |
| put on shoe | 273 | 92.67% | 65.93% | -26.74 pp |
| sneezing/cough | 276 | 63.04% | 75.36% | +12.32 pp |
| falling down | 275 | 80.73% | 76.00% | -4.73 pp |
| nausea/vomiting | 275 | 0.73% | 1.82% | +1.09 pp |
| pushing someone | 276 | 62.68% | 56.52% | -6.16 pp |
| touch someone's pocket | 275 | 89.82% | 84.36% | -5.45 pp |
| walking towards each other | 273 | 82.05% | 45.42% | -36.63 pp |
| walking apart from each other | 276 | 90.22% | 78.62% | -11.59 pp |

The largest primary drops were walking towards each other (−36.63 pp) and putting on a shoe (−26.74 pp). Even after excluding evidence-format failures, they dropped 37.73 pp and 16.48 pp respectively. Sneezing/cough improved; the full baseline already performed poorly on tearing paper and nausea/vomiting. These class differences do not by themselves identify the mechanism of degradation.

The primary paired clip-bootstrap interval for drop minus full is [−8.5384, −5.7733] pp; exact McNemar p = 1.15e−23. Clips are the statistical unit; subject/camera correlations are not modeled. The results establish a loss on this fixed test set, not performance for another renderer/backend or the safety of a different pruning rule.

Historical 73.9593% remains separate. The new HF full baseline is 68.4290%, reflecting a different backend/precision/native preprocessing contract. We did not attribute that difference to any one factor or tune prompts to reproduce the old score.

## Frozen benchmark contract

Use the exact d2 manifest from `/data/yzhanghe/ntu_rgbd_60_full_benchmark/manifest.json`, SHA-256 `8984de516c6d36a29f3f2e26bf549123c8c6564a8ff849b6bc9924461f1d03ee`. Its NTU60 48/12 action partition evaluates cross-subject test clips belonging to held-out action IDs **4, 6, 10, 13, 16, 41, 43, 48, 52, 57, 59, 60**. The original rule excludes 21 missing/incomplete-skeleton clips from 3,312 candidates, leaving **3,291**. No additional exclusions are permitted in this trial.

Historical Direct result: Ollama `qwen3.5:9b`, Q4_K_M, **2,434/3,291 = 73.9593%**. The copied original predictions were checked for exactly the same clip identities and sampled frame indices. Keep this historical quantized result separate from the new paired **HF BF16** conditions.

The new conditions use `Qwen/Qwen3.5-9B` revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, frozen BF16 weights, SDPA, the original Direct prompt, no CoT or few-shot examples, thinking disabled, greedy decoding and a 192-token budget with EOS stopping. Each video supplies its twelve original lossless mesh renders as twelve separate chronological images. Native processor budgets are `min_pixels=4096`, `max_pixels=200704`, as in the five-clip diagnostic. The full model and all input/checkpoint hashes were verified on both hosts.

Both conditions use the same input path within each video. Full retains all groups. Dropped removes entirely black native 2×2 merger groups before vision block zero, preserves every group containing any processor-FP32 nonblack pixel, and retains the original learned position embeddings, vision RoPE, language M-RoPE, text and frame boundary tokens. It does not crop images or introduce background anchor tokens.

## Original black frames and image borders

Source inventory contains **198 completely black mesh frames in 46 clips**, with no entirely black clips. Preserve all 46 clips. For a black frame, the dropped condition has zero visual tokens and a zero-length vision segment; its original start/end boundary text and spatial/time coordinates remain. The full condition still sees the original complete black frame. CPU and real CUDA BF16 SDPA checks verified the zero-length segment path. This extends the five-clip selector's stricter nonempty-frame contract without changing that selector or its recorded source hashes.

Some original meshes legitimately touch the image border. The full reader therefore checks original frame inventory/SHA-256 rather than using the pilot reader's black-border heuristic. The initial worker v1 attempts stopped at that heuristic. Their already complete pairs are preserved in v1 directories and imported into v2 after verifying unchanged model/input/prompt/split/pruning/parser contracts. An import receipt contains the original contract and file hashes. The v1 runner was reconstructed and checked against its recorded SHA-256; both source versions are retained in `code_snapshots/`. The data-reader change does not alter decoded pixels or inference arithmetic.

## Worker placement and completion

Four independent batch-one replicas process disjoint partitions: original manifest index modulo four. Workers 0/1 use local GPUs 0/1; workers 2/3 use d2 GPUs 0/1. Each clip's full and dropped forwards remain on the same GPU. The BF16 model fits one 24-GiB RTX 4090 D; this avoids sequential model sharding for the full accuracy job.

The prior two-GPU five-clip run and single-GPU replicas on both hosts produced exactly the same ten decoded responses. Each worker also verifies native all-keep vision features, prefill logits and generation before processing its new pairs. Imported pilot overlaps are checked again when encountered. FLA/causal-conv1d fast kernels remain absent, matching the original HF environment.

Compute PIDs were checked idle before each launch; unrelated jobs and system settings were preserved. Both hosts have the same NVIDIA kernel/userspace mismatch. Only task-process `LD_LIBRARY_PATH` points to extracted matching 580.173.02 userspace libraries; no driver replacement, reboot or system-wide library change was made. Runtime Torch/Transformers versions match at `2.6.0+cu124` and `5.8.1`.

Workers save an atomic JSON pair for each completed clip and permit strict-contract resume. Invalid output labels count as incorrect. There is no inference retry, prompt tuning or omission of difficult cases. An aggregation requires exactly one full/drop record for every original test clip; worker completion alone is not a completed official result.

## Artifacts and reproduction

Local root: `/data/shared/ntu_mesh_token_drop_full_20261010/`.

```text
source_reference/          original manifest, Direct contracts/predictions, input inventory
source_artifacts/          all 39,492 original mesh PNGs (2,853,272,937 bytes)
source_contract.json       source/checkpoint/prompt provenance
transfer_status.json       completed, all frame checksums passed
blank_frames.json          original black-frame inventory
code_snapshots/            execution versions and unchanged inference core
worker_[0-3]_v1/           initial reader attempt and preserved complete pairs
worker_[0-3]_v2/           continued pairs, import receipts, contracts and status
global_status.json         combined live completion status
paired_full_v1/            complete aggregate, all responses, figures and validation
```

Each remote data root uses a task-local symlink to the original d2 renders. Final worker artifacts are copied back to the local root; remote originals remain. Native source frames, geometry, sampling and official exclusions are unchanged.

Example new worker on this host, after checking applicable GPU use:

```bash
LD_LIBRARY_PATH=/home/yzhanghe/motion_understanding/.tmp/mesh-token-drop-20261010/nvidia-580.173.02/usr/lib/x86_64-linux-gnu \
uv run --no-sync python scripts/evaluate_ntu_mesh_token_drop_full.py \
  --root /data/shared/ntu_mesh_token_drop_full_20261010 \
  --pilot-root /data/shared/mesh_token_drop_20261010 \
  --model-path /data/shared/models/Qwen3.5-9B \
  --run-name worker_0_new --gpu 0 --workers 4 --worker-index 0
```

Repeat for nonoverlapping worker indices and available GPU/host placement. Use a new output name for a new trial. `--resume` requires an identical recorded contract, including code. `--seed-pairs-from` is reserved for reusing completed pairs after a verified data-reader-only fix; it verifies unchanged inference code and records the original execution provenance.

After all four complete worker directories are available locally:

```bash
uv run --no-sync python scripts/summarize_ntu_token_drop_full.py \
  --root /data/shared/ntu_mesh_token_drop_full_20261010 \
  --worker worker_0_v2 --worker worker_1_v2 \
  --worker worker_2_v2 --worker worker_3_v2 --run-name paired_full_v1

uv run --no-sync pytest -q tests/test_ntu_mesh_token_drop_evaluation.py \
  tests/test_qwen_mesh_token_drop_performance.py \
  tests/test_qwen_mesh_token_drop.py tests/test_vision_attention.py
```

Twenty-one focused checks pass, including exact official split constraints, invalid-answer denominators, paired coverage, image-border acceptance, zero-token frames, GQA FLOPs and cached decode budgets. The final report includes micro accuracy, per-action accuracy, correct/wrong pair transitions, label changes and confusion matrices, with separate primary and label-field metrics. Paired bootstrap/McNemar summaries treat clips as the statistical unit and do not model subject/camera correlations.
