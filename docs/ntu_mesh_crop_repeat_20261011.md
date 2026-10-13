# Fresh NTU full/crop repeats across Qwen3.5 model sizes

Completed October 11, 2026: all three requested models and both fresh
conditions cover all 3,291 original official-valid clips, giving **19,746 new
responses**. The 9B crop gain exactly reproduces; it does not transfer to the
smaller checkpoints under the unchanged Direct protocol.

## Complete accuracy

| Model | Full primary JSON-parser accuracy | Crop primary accuracy | Crop − full | Full / crop secondary exact-label accuracy |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 2252/3291 = 68.4290% | 2332/3291 = 70.8599% | +2.4309 pp | 69.0368% / 71.4676% |
| Qwen3.5-4B | 2203/3291 = 66.9401% | 2113/3291 = 64.2054% | −2.7347 pp | 66.9401% / 64.2358% |
| Qwen3.5-2B | 1797/3291 = 54.6035% | 1509/3291 = 45.8523% | −8.7511 pp | 54.6035% / 45.8523% |

All 19,746 outputs reached EOS within the unchanged 192-token cap. No clips or
invalid responses were excluded. Both established parsers agree on the sign of
each model's crop effect.

| Model | Improved / worsened clips | Paired clip-bootstrap 95% CI / pp | Subject-bootstrap 95% CI / pp | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: |
| 9B | 271 / 191 | [+1.1851, +3.7071] | [+1.1183, +3.8864] | 0.0002298 |
| 4B | 217 / 307 | [−4.0717, −1.3674] | [−4.1614, −0.9605] | 0.00009747 |
| 2B | 135 / 423 | [−10.1185, −7.3534] | [−10.0645, −6.6495] | 1.487e−35 |

These are paired results on one fixed test set, without prompt/crop tuning or
multiplicity correction. The subject bootstrap is descriptive and resamples the
twenty subjects with their clips intact.

The 9B repeat matches every previous decoded response and parsed label in both
conditions (6,582/6,582). Every previous crop generated-ID sequence also matches
(3,291/3,291); previous full raw IDs were not recorded. This is reproducibility
of deterministic inference rather than independent random-run evidence.

## Label adherence and action effects

2B's crop loss includes substantially worse adherence to the exact allowed
label list. Its off-list counts are 198 full versus 688 crop. Every such response
has parseable JSON but uses one of two inflected label variants:

| Raw off-list label | Full count | Crop count |
| --- | ---: | ---: |
| `brushing hair` (allowed: `brush hair`) | 187 | 457 |
| `touching someone's pocket` (allowed: `touch someone's pocket`) | 11 | 231 |

These remain incorrect under both established metrics. The audit retains raw
strings and their true-action counts; it does not introduce synonym mapping,
answer repair, alternate accuracy, or inference retries. Therefore the full
−8.75 pp should not be attributed solely to visual motion recognition. Many
off-list labels also name the wrong action. The complete raw-label/true-action
cross-tab is in the summary.

4B has only two off-list `walking` labels in full and nine malformed JSON
responses in crop, so its −2.73 pp is not explained by a comparable label-list
failure. Crop lowers its pick-up accuracy from 88.36% to 69.09%, walking towards
each other from 91.21% to 63.00%, and pushing someone from 51.81% to 41.67%.
It improves falling down from 72.73% to 82.55% and putting on a shoe from 61.90%
to 70.70%. As before, 9B's largest gain is sneezing/cough, 63.04% to 91.30%.
Per-action and per-subject effects are preserved in the complete summary.

## Final report and validation

Output root: `/data/shared/ntu_mesh_crop_repeat_20261011`.

- `summary_v1/report.html`: three-model accuracy chart, paired statistics,
  per-action scores and raw off-list-label diagnostics.
- `summary_v1/summary.json`: both metrics, per-subject results, repeat agreement,
  complete contracts and worker receipts.
- `summary_v1/predictions.jsonl`: all 19,746 newly inferred responses and raw IDs.
- `summary_v1/validation.json`: unique complete coverage, original frame hashes,
  independent crop geometry, unpruned token counts, equal native grids across
  model sizes, exact native parity receipts and reparsing validation.
- `summary_v1/accuracy.png` / `accuracy.svg`: standalone scientific figure.
- `summary_v1/code_snapshots/`: reporting sources and checksums; every worker
  also preserves its executed inference sources, checkpoint manifest and hashes.

Final validation checks all eight completed worker partitions, every original
clip/condition, all original image hashes and independent crop boxes. Native
vision features, prefill logits and generation exactly match the HF API for
both real input conditions on every worker. Processor tensors are identical
across sizes on the real first-clip probe, and native input grids agree on the
entire dataset. Focused checks: 34 passed, Ruff passed, `git diff --check` passed.
The HTML report also passed desktop (1440px) and mobile (390px) rendering
checks with its figure loaded, no page errors and no page-wide overflow.
`summary_v1/presentation_validation.json` records those checks and media hashes.

## Fixed contract

Same NTU60 48/12 action split, cross-subject held-out test, twelve actions
`[4, 6, 10, 13, 16, 41, 43, 48, 52, 57, 59, 60]`, all 3,291 original valid
clips, and twelve original chronological lossless mesh PNGs per clip. Original
manifest SHA256:
`8984de516c6d36a29f3f2e26bf549123c8c6564a8ff849b6bc9924461f1d03ee`.

The original Direct prompt remains verbatim. Native image preprocessing uses
`min_pixels=4096`, `max_pixels=200704`, and each image's independent dimensions.
Thinking is disabled; inference is greedy HF BF16 SDPA, EOS stopping with a
192-output-token cap. Invalid responses remain in the denominator. No additional
exclusions, answer repair, inference retries, or prompt tuning are allowed.
These are twelve separate image inputs, internally duplicated for temporal
patching, rather than paired native video inputs. Historical Ollama Q4_K_M
73.96% is a separate backend reference.

- Full retains the twelve complete original images and native positions.
- Crop takes the tight half-open union bounding box of every nonzero original
  RGB pixel, including all people and antialias pixels, independently per frame.
  There is no margin, common crop, fixed aspect ratio, or added padding.
  The 198 all-black images in 46 clips retain their original dimensions.

| Checkpoint | Pinned HF revision |
| --- | --- |
| Qwen/Qwen3.5-9B | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Qwen/Qwen3.5-4B | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` |

This compares complete official VLM checkpoints. 9B has a 27-block, width-1152
vision tower; 4B and 2B have 24-block, width-1024 vision towers. All use 16-pixel
patches, temporal patch size two, and 2x2 spatial merging. The initial real
processor probe found every input tensor exactly equal across sizes for both
full and crop on the same original clip.

## Reproducibility and statistical scope

A fresh greedy repeat with fixed inputs checks reproducibility, not independent
stochastic-run evidence. Compare raw decoded responses and parsed labels for
both 9B conditions, and generated IDs where the previous run recorded them.
Previous full records do not contain raw generated IDs; never reconstruct or
claim an exact token-ID comparison for those records. Previous crop records do.

Report the unchanged primary JSON-parser accuracy separately from the secondary
unambiguous quoted exact-label-field accuracy. Paired clip-bootstrap intervals
and exact McNemar tests retain the prior accounting. A descriptive paired
subject bootstrap additionally resamples the twenty test subjects with all
their clips intact. The three models share the test set; per-model tests have
no multiplicity correction. Per-action and per-subject effects are retained.

## Implementation and artifacts

- `scripts/prepare_qwen_mesh_checkpoint.py`: pinned checkpoint download, file
  manifests, upstream sizes/LFS SHA256 and complete-shard verification.
- `scripts/evaluate_ntu_mesh_crop_repeat.py`: independent fresh full/crop pairs,
  original frame hashes, strict resume, immutable execution snapshots and real
  native vision/logit/generation parity for both inputs on every worker.
- `scripts/summarize_ntu_mesh_crop_repeat.py`: completed-worker/partition checks,
  independent crop audit and original frame hash checks, reparsing, native-grid
  comparison across sizes, paired statistics and standalone figures/report.
- `tests/test_ntu_mesh_crop_repeat_evaluation.py`: unique pair coverage, invalid
  answer denominators and historical-response/ID comparison accounting.

New output root: `/data/shared/ntu_mesh_crop_repeat_20261011`.
The original source root `/data/shared/ntu_mesh_token_drop_full_20261010` and
its completed four-condition experiment remain intact. 9B uses four disjoint
manifest-index-modulo-four GPU workers across the local host and d2; 4B and 2B
use two modulo-two workers each. Each full/crop pair uses the same batch-one
GPU replica. Smaller runs waited for their assigned 9B workers to release GPUs.

Example worker command from the repository root (after preparing the manifest):

```bash
PYTHONPATH=src uv run --no-sync python scripts/evaluate_ntu_mesh_crop_repeat.py \
  --root /data/shared/ntu_mesh_token_drop_full_20261010 \
  --pilot-root /data/shared/mesh_token_drop_20261010 \
  --output-root /data/shared/ntu_mesh_crop_repeat_20261011 \
  --model-path /data/shared/models/Qwen3.5-4B \
  --model-manifest /data/shared/ntu_mesh_crop_repeat_20261011/model_manifests/4B_manifest.json \
  --run-name 4B_worker_0_v1 --gpu 0 --workers 2 --worker-index 0
```

Each selected GPU must be free of unrelated jobs. The host kernel driver has
changed to 580.178.04, while installed NVML is older. This launch uses a verified,
extracted matching NVML library through task-local `LD_LIBRARY_PATH` for GPU
checks; no system driver/library changes are made. Runtime receipts preserve
host GPU and driver identities.

Accuracy inference is the requested scope. Performance measurements from the
previous four-condition 9B experiment are not new 4B/2B cost measurements.
