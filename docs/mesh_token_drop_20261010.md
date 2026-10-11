# NTU Direct classification with background-token dropping

October 10, 2026. Completed five-clip paired diagnostic with Qwen3.5-9B. Both conditions classified 3/5 clips correctly, while one prediction improved and another worsened. Visual tokens entering the language model decreased from 10,800 to 776 across the five clips (92.8148% removed). These measurements are not a full benchmark or a measured speedup.

## Source Direct experiment

The d2 reference is `/data/yzhanghe/ntu_rgbd_60_extensions_20260910/runs/qwen3_5_9b__direct__mesh_only`. Its summary reports 2,434/3,291 correct: **73.9593%**. The contract uses twelve chronological mesh images, the twelve held-out action labels, no textual few-shot examples, no CoT instruction, thinking disabled, and a 192-token response budget. The prompt retains its action-discrimination guidance and asks for JSON containing `label` and a short `evidence` sentence.

Historical backend: Ollama `qwen3.5:9b`, GGUF Q4_K_M, model digest `6488c96fa5faab64bb65cbd30d4289e20e6130ef535a93ef9a49f42eda893ea7`. The new experiment uses **HF BF16** to expose internal tokens, with revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. All original model files passed the source download manifest's SHA-256 checks. This changes backend, weight precision, and native preprocessing relative to the historical result; the full and dropped conditions in this trial share all three. It is not a reproduction of the historical 73.96%.

The original Direct prompt is copied verbatim into `direct_prompt.txt` and each run contract. Source frame indices and render geometry are unchanged. Native HF image preprocessing uses `min_pixels=4096`, `max_pixels=200704`; each source 1920×1080 render becomes 576×320, with a 20×36 raw patch grid. Twelve frames are passed as **twelve images**, as in the original experiment. Qwen duplicates each image inside its two-frame patch embedding; these are not six native-video temporal groups.

## Selection and token-removal contract

Five classes were fixed before inspecting predictions: brush hair, pick up, clapping, falling down, and walking towards each other. Within each class, select the minimum SHA-256 of `0:sequence_id` in the unchanged official-valid test manifest. This is a varied diagnostic set, not a random sample representing all twelve classes. The five subjects are 11, 7, 23, 3, and 7. Sixty copied lossless `mesh_only.png` files were verified against their d2 hashes.

For each image, identify a raw token as containing mesh when any FP32 processor pixel is greater than black (`-1 + 1e-6` after 0.5 mean/std normalization). Keep each native **2×2 merger group** if any of its four raw tokens contains mesh. Entirely background groups are removed **before vision block zero**. All 27 vision blocks and the native merger operate on the shorter packed sequences. Remaining language-model image placeholders are shortened accordingly.

This preserves every group with any mesh content, including antialiased edges and either person in multi-person frames. Mixed boundary groups retain their background patches so that the original merger remains well defined. There is no image crop, token-feature averaging replacement, silhouette dilation, or attention-ranking threshold. Original learned positional embeddings and vision RoPE coordinates are gathered before pruning. Surviving language M-RoPE coordinates and all text tokens keep their original values; causal/cache indices use the compact sequence length.

Both conditions use frozen BF16 weights, SDPA, greedy decoding, empty native thinking, and a maximum of 192 generated tokens. No prompt tuning or inference retry was performed. The same custom execution path handles full and sparse inputs. A complete all-keep check on the first real clip established exact native vision-feature parity, zero prefill-logit difference, and identical generated token IDs against native `model.generate`.

## Results

Each full condition has 8,640 raw vision tokens and 2,160 visual language tokens. Dropped counts below are visual language tokens; raw retained counts are four times those values.

| Clip | True action | Full prediction | Dropped prediction | Visual language tokens |
| --- | --- | --- | --- | --- |
| `S002C001P011R001A004` | brush hair | sneezing/cough ✗ | sneezing/cough ✗ | 2,160 → 137 |
| `S008C003P007R002A006` | pick up | put on shoe ✗ | pick up ✓ | 2,160 → 129 |
| `S006C002P023R001A010` | clapping | clapping ✓ | clapping ✓ | 2,160 → 177 |
| `S017C001P003R002A043` | falling down | falling down ✓ | falling down ✓ | 2,160 → 137 |
| `S016C003P007R002A059` | walking towards each other | walking towards each other ✓ | walking apart from each other ✗ | 2,160 → 196 |

Accuracy: **3/5 (60%) for both conditions**. Two labels changed: one corrected and one became incorrect. All ten outputs contained parseable JSON and reached EOS within the generation budget. Four of five full responses were strictly JSON-only; the fifth used a Markdown JSON code fence, which the parser accepted. All five dropped responses were JSON-only. Saved `valid_json` fields mean an extractable JSON object with string `label`/`evidence`, not strict absence of surrounding markup.

The two changes also affected the verbal evidence:

- Pick up, full: “The person bends down to their feet and then returns to a standing position, consistent with the motion of putting on a shoe.” Dropped: “The sequence shows a person bending down, reaching toward the ground, and then returning to an upright posture, consistent with picking up an object.”
- Walking towards, full: “Two figures are shown moving from opposite sides of the frame to meet in the center.” Dropped: “The sequence shows two individuals moving away from each other in opposite directions, with increasing distance between them over time.”

The latter gives an incorrect motion direction despite all mesh groups and their native spatial coordinates surviving. This supports testing spatial/temporal context preservation in a larger controlled experiment. It does not establish which mechanism caused the changed answer. No independent human rating of explanation quality was conducted.

The same five clips' historical Ollama Direct predictions were 4/5 correct, recorded for provenance only. The HF full condition's additional pick-up error illustrates why the new paired results must not be treated as a reproduction of the historical backend.

## Files, reproduction, and verification

Experiment assets:

```text
/data/shared/mesh_token_drop_20261010/
├── source_contract.json          # source manifest, prompt, model identity, selected clips
├── source_frame_hashes.json      # sixty d2 render hashes
├── direct_prompt.txt
├── source_artifacts/             # original lossless renders
├── samples/                     # per-clip metadata and small display videos
└── paired_direct_v2/
    ├── contract.json, status.json
    ├── predictions.jsonl         # ten actual responses, labels, counts, hashes, parity
    ├── summary.json, analysis.json
    ├── token_masks/              # actual raw/merged retention masks
    ├── *_kept_groups.png
    └── report.html               # five videos, kept-group overlays, raw responses
```

`paired_direct_v1` stopped before model loading because the processor exposes normalization settings as tuples; the type-safe comparison was fixed. No predictions were generated there. Preserve the successful v2 results; use a new run name for repetition.

On this host, installed NVIDIA userspace libraries were 580.178.04 while the loaded kernel was 580.173.02. Both default NVML and CUDA failed. The trial used matching 580.173.02 userspace libraries extracted from an Ubuntu package into the task's ignored `.tmp` directory, only through this process's `LD_LIBRARY_PATH`. System libraries, drivers, and other jobs were not changed. Both GPUs were checked idle before loading. The BF16 model was split across GPU 0/1, with no CPU weight offload; the GPUs were released on completion.

Reproduce with the main environment, after checking GPU use. On this host the process-local driver path is still required until its system driver mismatch is resolved:

```bash
LD_LIBRARY_PATH=/home/yzhanghe/motion_understanding/.tmp/mesh-token-drop-20261010/nvidia-580.173.02/usr/lib/x86_64-linux-gnu \
uv run --no-sync python scripts/run_ntu_mesh_token_drop.py \
  --root /data/shared/mesh_token_drop_20261010 \
  --model-path /data/shared/models/Qwen3.5-9B \
  --run-name paired_direct_new --max-pixels 200704

uv run --no-sync python scripts/render_ntu_token_drop_report.py \
  --root /data/shared/mesh_token_drop_20261010 --run-name paired_direct_new

uv run --no-sync pytest -q tests/test_qwen_mesh_token_drop.py tests/test_vision_attention.py
```

Nine focused tests passed. The new tests cover edge-pixel retention, packed merger layout, full-path native vision equivalence, unchanged text/spatial coordinates, and invalid/empty inputs. Real-model parity also passed as described above. The report was checked with all five videos and overlays loaded, at desktop and 360px mobile width, with no browser errors. Source, model, and execution-code hashes are recorded. Per-case raw wall times and memory are saved, but the first full case includes parity checks and warmup, and output lengths differ; this is not a matched latency experiment.

The next useful quality test is a larger fixed subset with sparse background anchors and temporal context controls, alongside the same full-token reference. Preserve the original official benchmark contract and output roots. Five cases do not determine whether dropping is safe across NTU.
