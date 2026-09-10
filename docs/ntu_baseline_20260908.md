# Archived NTU60 baseline

The full benchmark completed on 2026-09-08 at 08:42 Asia/Hong_Kong.

| Condition | Correct / valid clips | Accuracy |
| --- | ---: | ---: |
| Neutral-gray shaded MHR mesh only + Qwen | 2465 / 3291 | 74.9012% |
| Released DrAction renderer + Qwen | 1351 / 3291 | 41.0514% |

- Protocol: NTU60 48/12 held-out actions, official cross-subject test subjects.
- Selected: 3312 clips; official missing/incomplete skeleton exclusions: 21.
- All 6582 predictions completed; zero unparsed outputs.
- Model: local Ollama `qwen3.8:27b`, Q4_K_M; 12 synchronized frames, 32768 context.
- Prompt: condition-specific context, discrimination guide, eight textual reference examples,
  internal reasoning instruction and native thinking. No image few-shot examples.
- Generation budgets: 192 final tokens / 768 reasoning tokens; seed 0, temperature 0.
- The DrAction condition is **not** the jointly trained SkeletonLLM checkpoint.
- Full RGB and RGB-overlay conditions were deferred, not evaluated.

Independent read-only snapshots made before the new experiments:

- `/data/yzhanghe/ntu_archives/20260910/full_benchmark`
- `/data/yzhanghe/ntu_archives/20260910/pilot_demo`

Each snapshot includes the original report, report media, benchmark, predictions, manifest,
preparation artifacts and `ARCHIVE.json` containing provenance and SHA-256 checksums of
the result files. Absolute paths in original JSON are intentionally preserved for auditing.
Report assets are self-contained. No files under the repository's `.tmp` are included.

Original live roots remain unchanged:

- `/data/yzhanghe/ntu_rgbd_60_full_benchmark`
- `/data/yzhanghe/ntu_rgbd_60_demo`

New experiments must use `/data/yzhanghe/ntu_rgbd_60_extensions_20260910` or another
new output root, never either baseline root or archive.
