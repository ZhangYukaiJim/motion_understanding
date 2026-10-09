# Mesh-video token dropping/merging: first-layer attention probe

October 9, 2026. This investigation begins with actual pretrained vision attention on a small extracted-mesh video. It does not change the distillation student, existing action benchmarks, mesh appearance checkpoints, or SkeletonLLM workflow.

## Question and measured scope

The user selected the first **vision-encoder** transformer layer and **Qwen3.5-9B** for comparison with Gemma 3. The probe measures attention received by spatial keys, averaging either all query positions or query positions weighted by mesh silhouette coverage. Both models use 16 vision attention heads. There is no CLS query, text prompt, attention rollout, or language-model attention in these maps.

Only the pretrained patch/position embeddings, first-block normalization, Q/K projections, and Qwen rotary encoding are needed. The exporter copies original safetensors bytes for vision inputs and block zero; strict submodule loading and file hashes prevent silent random-weight substitution. No full language model is loaded. Frozen BF16 weights are evaluated on local GPU 0 with TF32 disabled; aggregation uses FP32.

## Sample and provenance

The sample is `S006C003P024R001A010` (NTU, **clapping**), copied from `mtrec-4090d-2-cf`:

```text
/data/yzhanghe/ntu_mesh_static_qwen35_v1/preview/700d1d53dacc/gray/S006C003P024R001A010/
```

Local sample:

```text
/data/shared/mesh_token_attention_20261009/sample/
```

It contains 12 lossless rendered PNGs, `video.webm`, and the source display metadata. The video is a four-second display sequence at 3fps; this timing is not the original NTU capture timeline. Attention uses the PNGs, avoiding video-codec artifacts. The condition is gray, with fixed mesh geometry on black background. The source metadata mentions the appearance pilot's final checkpoint as export provenance, but this gray control does not use learned colors.

The copied video matches its source SHA-256:

```text
8e4a56eeed28a77bd7fa356310c2536c2f6597d05af396f9e91d2349c4552035
```

`sample/source.json` records the remote host, source path, action, display timing, and video identity. Full dataset transfer continues separately; this probe does not depend on its completion.

## Native token contracts

| Property | Gemma 3 4B | Qwen3.5 9B |
| --- | --- | --- |
| Checkpoint | `google/gemma-3-4b-it` | `Qwen/Qwen3.5-9B` |
| Revision | `093f9f388b31de276ce2de164bdc2081324b9767` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Input in this probe | 896×896 per frame; pan-and-scan disabled | 320×576, native video processor; frame sampling disabled |
| Patch | 14×14 pixels, one frame | 16×16 pixels, two frames |
| First-layer grid | 64×64 = 4,096 tokens per frame | 20×36 = 720 tokens per two-frame group |
| Attention boundary | Independent image frames | Independent temporal groups; no keys from another group |
| Spatial token order | Row major | 2×2 merger blocks, then positions within each block |
| Later built-in reduction | 4×4 average pooling to 256 tokens per frame before language projection | 2×2 spatial merger to 180 tokens per temporal group |

Gemma's native tower is distinct from the repo's 384px, 729-token SO400M distillation teacher. Its rectangular sample is resized to a square by the native image processor. Qwen preserves this sample's rectangular resolution; its video pixel budget is explicitly set to 200,704 pixels per frame, multiplied by the frame count for the video processor's total budget. There are six temporal groups. Repeating a Qwen heatmap on its two constituent frames is a display convenience, not independent per-frame attention.

The first-layer maps precede built-in pooling/merging. Raw vision-token counts must not be confused with the tokens passed to the language model. Future pruning changes must handle the native grid, spatial positions, temporal grouping, and projector/merger requirements.

## Attention statistics and display

For attention probabilities `A[head, query, key]`, the all-query view is their arithmetic mean over queries. The mesh-query view weights each query by its silhouette coverage, then divides by total query coverage. The head mean weights all 16 heads equally. Each resulting key distribution sums approximately to one; BF16 softmax probabilities retain native casting before FP32 accumulation.

The silhouette heuristic is `max(R,G,B) > 8` on lossless gray-on-black frames, followed by area resize and patch averaging. Qwen uses mean coverage across its two-frame temporal patch. This heuristic is explicitly scoped to these renders; it is not a general segmentation method for natural RGB or other backgrounds. The runner rejects images with substantial nonblack border/background coverage.

Silhouette mass is the distribution weighted by key-patch mesh coverage. Under uniform attention it equals mean silhouette coverage. Top-20% mass sums the largest `ceil(0.2*N)` native key probabilities. It describes concentration, not action accuracy or the effect of pruning.

Mean measurements across the 12 displayed frames (Qwen groups appear twice):

| Query averaging | Model | Silhouette mass | Uniform silhouette baseline | Highest-attention 20% mass |
| --- | --- | --- | --- | --- |
| All queries | Gemma 3 | 3.00% | 1.33% | 70.16% |
| Mesh-covered queries | Gemma 3 | 5.62% | 1.33% | 77.44% |
| All queries | Qwen3.5 | 11.72% | 1.34% | 42.03% |
| Mesh-covered queries | Qwen3.5 | 10.56% | 1.34% | 45.92% |

The maps show attention on the mesh and on empty background positions. Different native resolutions, positional encodings, and temporal patches limit direct interpretations of the model comparison. Head indices have independent meanings across the two models.

The interactive comparison retains every frame and head. To stay compact, it averages attention density over Gemma's 2×2 display bins, leaving Qwen's grid intact. Log-density is quantized to 8 bits over a fixed range; hover values and display-cell rankings are approximate. The native NPZ maps and numerical metrics remain unquantized FP32. Color represents key probability relative to uniform probability, with a common logarithmic scale clipped above 8×. The ranking view highlights 20% of **display cells**; it does not remove tokens or execute a modified VLM. Its mass readouts come from the full native maps.

## Reproduction

Use the main Python 3.12 environment. The static scientific figure needs Matplotlib, available through the declared preprocessing extras (`uv sync --locked --all-extras` on this host). No renderer or separate mesh-appearance runtime is needed once frames exist.

First export compact model bundles **on a host with the original checkpoints**. Outputs must be new directories:

```bash
uv run --no-sync python scripts/export_first_vision_layer.py \
  --source /path/to/gemma-3-4b-it/snapshot \
  --output /path/to/new/gemma3 \
  --model gemma3 --repo google/gemma-3-4b-it \
  --revision 093f9f388b31de276ce2de164bdc2081324b9767

uv run --no-sync python scripts/export_first_vision_layer.py \
  --source /path/to/Qwen3.5-9B \
  --output /path/to/new/qwen35 \
  --model qwen35 --repo Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a
```

The exporter also works with system Python 3.12 because it uses only the standard library. Transfer the two small bundles to the inference host. The bundles total approximately 77MiB, compared with complete multi-gigabyte VLM checkpoints. They contain no language-model weights and cannot perform caption generation.

On this host, after checking GPU use:

```bash
uv run --no-sync python scripts/visualize_mesh_token_attention.py \
  --frames-dir /data/shared/mesh_token_attention_20261009/sample \
  --gemma-bundle /data/shared/mesh_token_attention_20261009/models/gemma3 \
  --qwen-bundle /data/shared/mesh_token_attention_20261009/models/qwen35 \
  --output /data/shared/mesh_token_attention_20261009/attention_new \
  --device cuda:0 --dtype bf16 --fps 3 --query-chunk 128

uv run --no-sync python scripts/build_mesh_attention_view.py \
  --report-dir /data/shared/mesh_token_attention_20261009/attention_new \
  --frames-dir /data/shared/mesh_token_attention_20261009/sample \
  --output outputs/mesh-token-attention.html \
  --clip S006C003P024R001A010 \
  --caption 'Clapping · 12 sampled gray-mesh frames · 4 s display sequence'
```

The last command produces a visualization fragment with embedded data and no network requests. The primary delivered measurement directory is:

```text
/data/shared/mesh_token_attention_20261009/attention_v3/
├── attention_maps.npz          # [frame, query mode, mean/head, grid_h, grid_w]
├── attention_report.json       # checkpoint, input, code and map hashes; validation
└── attention_comparison.png    # static first/middle/last-frame comparison
```

The probe refuses an existing output directory. Preserve earlier outputs. The viewer checks that its frames and NPZ match the measurement receipt before rendering.

## Verification and next experiment

`tests/test_vision_attention.py` checks chunked summaries against native eager attention, uniform-attention baselines, non-square Qwen token ordering, invalid coverage, and tensor-byte preservation. The real pretrained run matched native Q/K/V tensors exactly for Gemma frame zero and all six Qwen temporal segments. Attention normalization checks passed throughout. Browser checks cover frame/head/query/ranking interactions, state restoration, and widths of 320px, 360px, and 1040px. These checks establish the probe's operation, not recognition quality.

The next experiment should compare attention ranking with silhouette coverage, frame-to-frame motion, and token-feature redundancy on a separately recorded mesh-video subset. Test retaining 100%, 75%, 50%, and 25% against random-selection controls; compare dropping with merging and preserve moving limbs and temporal coverage. Record where reduction occurs: after the first vision layer to save later encoder work, or after native pooling/merging to save language-model context. Treat these as different experiments.

Start with native action outputs as the reference, then measure action accuracy, prompt/parser parity, end-to-end latency, peak memory, and actual downstream token counts. Preserve the existing benchmark splits and output roots. The current maps do not justify skipping that evaluation or reporting an efficiency gain.
