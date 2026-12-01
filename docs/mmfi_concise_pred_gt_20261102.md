# Concise MM-Fi captions with prediction and GT motion — November 2, 2026

Sequences **48, 58, 116** now have short activity-level captions of both predicted
and ground-truth motion, displayed with videos in two columns. The final run is
`/data/shared/mmfi_motion_caption_demo_20261102/general_pred_gt_v2/`; open
`index.html`. Extract `general_pred_gt_v2.zip` from the same parent directory for
a portable demo with all six videos, raw captions, sampled inputs and provenance.

The time/view contract is unchanged from the previous demo: first twelve seconds
`[0, 12)` on the requested 10-FPS playback timeline, with twelve model input images
at `0,1,...,11` seconds (frames `0,10,...,110`). The 180-degree front view, gray
material and dark background are preserved. The original capture FPS is unknown.

## Ground-truth motion

Each requested record has `gt_pose [297,69]`, `gt_global_orient [297,3]`,
`gt_beta [1,10]`, `gt_translation [297,3]`, and `gt_keypoints [297,17,3]`.
The GT meshes are reconstructed with the same local neutral SMPL model as the
prediction. These are **SMPL fits to the exported ground-truth poses**, not captured
ground-truth body surfaces. The exporter's original body-model file is unavailable,
so exact model-file identity remains unverified.

Predicted PNGs are reused without pixel changes. Each GT video uses the prediction's
exact saved camera center, rotation, distance and intrinsics, without independent
camera fitting or per-frame centering. GT frames preserve their own exported
orientation, shape and translation. All GT vertices fit inside the shared camera.
GT pelvis reconstruction errors against exported GT joint zero are at most
`2.4e-7` coordinate units. An independent direct SMPL call on `gt_*` parameters
also matches saved vertices at four frame indices per sequence.

Both caption columns are **VLM outputs**. The right column is not a human-written
reference caption, and differences do not establish caption accuracy.

## Prompt and inference

The new default `general` prompt is:

> These chronological frames show a single motion. Summarize the overall activity
> in one short sentence of 3 to 10 words, like a video title. State what the person
> is doing at the activity level rather than narrating individual movements. Do
> not mention body parts, pose details, appearance, or background. Use only visible
> evidence; do not invent objects or context. If no specific activity is clear,
> use a general motion description. Output only the caption.

Native Qwen3.5-9B inference runs independently on each condition with the same
prompt, checkpoint and generation settings: BF16, SDPA, greedy decoding, thinking
disabled, up to 160 new tokens, and the previous processor pixel limits. The saved
manifest pins revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`; all fifteen
manifest files passed fresh SHA256/size checks. There is no pruning, training,
label hint, example, prior caption, or other condition's caption in the request.
No generated text was shortened or edited afterward.

The old body-part-oriented prompt remains available as `--prompt-style detailed`
in the original rendering and temporal recaptioning scripts. Older reports and
frozen sources remain intact, and their reproduction commands specify that style.

## Final unedited captions

| Sequence | Predicted motion | GT motion (SMPL fit) |
| --- | --- | --- |
| 48 | A person is performing a dance routine. | A person is dancing. |
| 58 | A person is walking and gesturing with their hands. | A person is performing a dance routine. |
| 116 | A person is waving their hand. | A person is standing and moving their arm. |

The final captions contain 4–9 whitespace-delimited words. Some still mention
hands or an arm despite the prompt; they are short overall action descriptions,
and the saved outputs expose that remaining adherence limit. The different labels
for sequence 58 should not be interpreted as a verified action-label distinction.

`general_pred_gt_v1` is a separate, completed prompt pilot with six fresh responses.
Its first process terminated before a checkpoint receipt or any caption outputs;
it resumed from verified saved renders. Its 15-word prompt still produced detailed
body-part language, motivating the stricter final prompt. The final v2 has six
additional fresh responses and reuses exactly the same verified images. No result
from either run is an action-accuracy or performance benchmark.

## Reproduction and validation

From the environment described in the [original demo](mmfi_mesh_caption_demo_20261027.md):

```bash
uv run --no-sync python scripts/compare_mmfi_mesh_captions.py \
  --pickle /path/to/mmfi_test_result.pkl \
  --source /data/shared/mmfi_motion_caption_demo_20261028/front_first12s_1fps_v1 \
  --output /data/shared/mmfi_motion_caption_demo_20261102/new_general_comparison \
  --gpu 0
```

Use a new output root. `--resume-prepared` supports the incomplete render stage
after verifying its saved frame hashes; it refuses a completed comparison.
The side-by-side report has a play/pause-both button per pair and independent
video controls. Compact bundles include the twelve selected PNGs per condition;
all 120 PNGs per condition and GT geometry remain in the full server output.

Eighteen focused tests passed across `tests/test_mmfi_smpl.py` and
`tests/test_mesh_rgb_renderer.py`, including explicit GT selection without fallback,
sampling endpoints and applying the same saved camera without refitting. Ruff,
lock consistency and `git diff --check` passed. Real EGL rendering and six final
native inference requests completed. Saved audits verify copied prediction pixels,
GT reconstruction, frame/input hashes, identical paired cameras, and six decoded
512×512 H.264 videos with 120 frames at 10 FPS and twelve-second duration. Raw
generated token IDs and checkpoint-loading receipts are retained.
