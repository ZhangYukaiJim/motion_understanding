# MM-Fi predicted SMPL motion-caption demo — October 27, 2026

The supplied pose-estimation export can be reconstructed into triangle meshes and
captioned by the local Qwen3.5-9B model. Three sequences completed the complete
rendering/inference path. This is a feasibility demo, not an action-classification
benchmark or a caption-accuracy evaluation.

## Input inspection

Attachment: `mmfi_raw_dual_downsample_300_rectangle_occlusion_test_rdn_p3_test_result.pkl`.
SHA256: `c70dbade8c863c8616260f002f73aec33fa90e7409457701098677cf61a60081`.
The protocol-4 pickle contains a `meta` dictionary and 108 `sequences`, covering
26 action IDs. Each sequence has 297 frames: 32,076 frames in total. All numeric
arrays were checked for finite floating values.

| Field | Shape per sequence | Interpretation |
| --- | --- | --- |
| `predicted_keypoints` | `[297, 17, 3]` | Estimated 3D joints |
| `pred_pose` | `[297, 69]` | SMPL body axis-angle rotations, 23 joints |
| `pred_global_orient` | `[297, 3]` | Root axis-angle rotation |
| `pred_beta` | `[1, 10]` | Shared body shape |
| `pred_translation` | `[297, 3]` | Per-frame translation |
| `gt_*` | Corresponding pose/shape/translation/joint arrays | Comparison data; never used as rendered predictions |

There are no stored vertices, triangle faces, camera intrinsics, or frame-rate
metadata. The export names a neutral SMPL model on another machine. A compatible
local neutral model at `/opt/data/weights/smpl/SMPL_NEUTRAL.pkl` supplies the template,
skinning weights, and topology: **6,890 vertices / 13,776 triangles**. Its hash is
saved, but identity with the exporter's original model file cannot be verified.
The resulting SMPL pelvis agrees with the exported predicted pelvis to within
`2.4e-7` coordinate units on all 891 rendered frames; this is an alignment check,
not a full joint-fit or model-identity guarantee.

The attachment loader permits only the NumPy constructors needed by this schema.
The local body-model loader additionally reads sparse regression weights and an
inert legacy chumpy array state, without importing or running chumpy code.
Neither loader executes arbitrary pickle-specified classes.

## Completed demo

Output: `/data/shared/mmfi_motion_caption_demo_20261027/run_v2/`.
Open `index.html` for the three videos and their captions. A portable 1.5 MB
package is saved at `/data/shared/mmfi_motion_caption_demo_20261027/mmfi_mesh_caption_demo.zip`;
extract it and open `index.html` locally. Each sequence directory
contains `mesh.mp4`, 297 PNG frames, `predicted_geometry.npz`, a contact sheet,
`caption.txt`, and `record.json`. Inspection, rendering and caption contracts,
checkpoint loading/verification receipts, and `demo_complete.json` are saved at
the run root. The separate incomplete `run_v1` was an encoder setup failure and
is not a result.

Selection was fixed before captioning: the first three distinct action IDs in
attachment order, corresponding to sequence indices 0, 1, 2. No fitting-error or
caption-quality selection was applied.

All frames use the **predicted** parameters and one fixed camera transform per
sequence. Source orientations/translations are preserved across frames; no
temporal smoothing or ground-truth substitution is applied. The y-up body is
viewed from source +Z. Rendering is 512×512 shaded gray mesh on a dark background.
The H.264 videos play at an **assumed 30 FPS** (9.9 seconds each); original physical
timing is unknown. A sequence-wide bounding box fits the virtual camera and avoids
per-frame recentering that could erase motion.

Caption inputs are twelve separate images in chronological order, uniformly
sampled at source indices `0,27,54,81,108,135,161,188,215,242,269,296`. This uses the
native multi-image processor, not paired native-video tokens. Action IDs, subject
IDs, fitting errors, and ground-truth data are not supplied to the VLM. Labels
appear only in the report for navigation.

Model: local `Qwen/Qwen3.5-9B`, revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`, BF16, SDPA, one RTX 4090 D.
All files in the model's download manifest were verified against SHA256 and size.
Greedy decoding disables thinking and allows up to 160 new tokens. Images use
the existing 4,096–200,704-pixel processor bounds. The fallback PyTorch DeltaNet
implementation is retained. Runtime details and raw generated token IDs are saved.

Prompt:

> These images are evenly sampled frames from one continuous human motion
> sequence, shown in chronological order. Describe the person's visible movement
> in one or two concise sentences. Focus on what the arms, legs, and torso do over
> time. Describe only motion supported by the images; do not invent objects,
> interactions, or a scene. If the action is unclear, describe the observable
> movement rather than guessing a specific activity.

Unedited model outputs:

- **Index 0, E01/S02/A02:** “The person begins with their arms extended horizontally
  to the sides and then brings them down and across their body before returning
  to the starting position. Throughout the sequence, the torso and legs remain
  relatively stable, with only minor shifts in posture.”
- **Index 1, E01/S02/A21:** “The person begins with their right arm raised, then
  extends it forward and to the side while rotating their torso. They subsequently
  lower their arm and shift their weight, concluding the sequence with a more
  upright posture.”
- **Index 2, E01/S03/A04:** “The person begins in a standing position with their back
  to the viewer, then transitions into a walking motion. As they walk, their arms
  swing forward and backward while their legs move in a coordinated stride, and
  their torso remains relatively upright.”

These are generated descriptions, not verified reference annotations. Sparse
sampling, occlusion from this view, fitted-pose errors, and absent objects/RGB can
affect interpretation. No accuracy percentage is claimed. A supervisor demo can
use these artifacts now; confirming source FPS and the original SMPL model would
improve fidelity before presenting physical timing or metric fit claims.

## Front-view follow-up: sequences 48, 58, 116 at 10 FPS

The requested IDs are the export's original **`seq_number_1based` values**.
They resolve to list indices 1, 2, 9 (not list positions 48, 58, 116):

| Original sequence number | Export list index | Identity |
| --- | --- | --- |
| 48 | 1 | E01/S02/A21 |
| 58 | 2 | E01/S03/A04 |
| 116 | 9 | E01/S05/A08 |

Completed output: `/data/shared/mmfi_motion_caption_demo_20261027/front_10fps_v1/`.
The new `index.html` identifies clips by their original sequence numbers.
The portable package is
`/data/shared/mmfi_motion_caption_demo_20261027/mmfi_mesh_caption_front_10fps.zip`.

The initial demo viewed the backs of these fitted bodies. The follow-up applies
one fixed **180-degree rotation about source Y** around the sequence center before
camera placement, yielding a front view. This is a proper 3D rotation with
determinant +1; it does not mirror the original images or continuously rotate the
body to face the camera. Natural turns in the source motion remain visible.
Geometry exported in `predicted_geometry.npz` remains in the original coordinates;
for sequences 48 and 58, every vertex, joint, face and frame index exactly matches
the earlier demo's reconstruction.

All 297 frames are rendered at 512×512 and encoded at the requested **10 FPS**:
**29.7 seconds per video**, without dropping or interpolating frames. The export's
physical frame rate remains unknown. The same twelve chronological sample indices
and open-ended prompt are used for fresh native Qwen3.5-9B inference on the newly
rendered front views. No prior caption or action label is supplied as model input.

Unedited model outputs:

- **48:** “The person begins with one arm raised, then transitions into a pose where
  both arms are extended forward and slightly upward. The sequence concludes with
  the individual standing upright, hands resting on their hips.”
- **58:** “The person begins in a standing pose with their hands clasped near their
  chest, then transitions into a walking motion. As they walk, their arms swing
  naturally at their sides while their torso remains relatively upright.”
- **116:** “The person begins with their right arm extended horizontally to the
  side, then slowly lowers it down towards their hip. After reaching a resting
  position by their side, they raise the arm back up to the initial extended
  position.”

These are model descriptions, not independently verified action annotations.
The saved final audit confirms all three sequence IDs, source snapshots, rendered
input hashes, videos, captions, and decoded 297-frame/10-FPS video contracts.
Eleven focused tests passed, including original-ID selection and camera rotation
without reflection; Ruff and `git diff --check` passed.

Reproduce into a new output directory:

```bash
uv run --no-sync python scripts/demo_mmfi_mesh_caption.py \
  --pickle /path/to/mmfi_test_result.pkl \
  --output /data/shared/mmfi_motion_caption_demo_20261027/new_front_run \
  --sequence-numbers 48 58 116 --playback-fps 10 --view-yaw-degrees 180 --gpu 0 \
  --prompt-style detailed
```

## October 28 follow-up: first 12 seconds, sampled at 1 FPS

Fresh Qwen3.5-9B inference completed for original sequences **48, 58, 116** using
only the first twelve seconds of their saved 10-FPS front-view videos. Each
request uses exactly twelve PNG images: frames **0, 10, 20, …, 110**, at timestamps
**0, 1, 2, …, 11 seconds**. The interval is `[0, 12)`; frame 120 is excluded.
These times refer to the requested 10-FPS playback timeline because the original
capture FPS was not exported. The prompt, checkpoint, processor and greedy
generation settings are unchanged. Previous captions are not model inputs.

Output: `/data/shared/mmfi_motion_caption_demo_20261028/front_first12s_1fps_v1/`.
Preview videos contain the first 120 original rendered frames at 10 FPS, lasting
exactly twelve seconds. The 180-degree front view and pixel values are preserved
by copying the earlier lossless PNGs; the camera is not refitted. Contact sheets
identify each sampled timestamp and source frame index. Prior reports are intact.

Unedited model outputs:

- **48:** “The person begins with their right arm raised and head tilted back,
  then transitions into a series of poses where they extend their right arm
  forward and to the side while keeping their left arm down. The sequence
  concludes with the individual returning to an upright stance, hands at their
  sides, and head tilted back.”
- **58:** “The person begins in a standing pose with their hands clasped over
  their chest, then transitions into a walking motion. As they walk, their arms
  swing naturally at their sides while their torso remains relatively upright.”
- **116:** “The person performs a repetitive arm-waving motion, extending their
  right arm out to the side and then raising it upwards before returning to the
  starting position. Their left arm remains stationary by their side throughout
  the sequence, while their legs and torso maintain a stable, upright posture.”

The portable package is
`/data/shared/mmfi_motion_caption_demo_20261028/mmfi_mesh_first12s_1fps.zip`.
It includes the three preview videos, captions, all twelve selected PNG inputs per
sequence, contact sheets, source snapshots and audit records. Extract it and open
`index.html`. Model outputs are unverified descriptions, not reference captions.

All 15 checkpoint-manifest files passed a fresh SHA256/size verification. Audits
verified all 360 copied window frames against the source, exact sample indices,
source/code hashes, native generated outputs and all three decoded H.264 video
contracts. Sixteen focused tests passed, including temporal endpoint and rate
validation; Ruff and `git diff --check` passed.

```bash
uv run --no-sync python scripts/recaption_mmfi_mesh_window.py \
  --source /data/shared/mmfi_motion_caption_demo_20261027/front_10fps_v1 \
  --output /data/shared/mmfi_motion_caption_demo_20261028/new_window_run \
  --sequence-numbers 48 58 116 --duration-seconds 12 --sample-fps 1 --gpu 0 \
  --prompt-style detailed
```

## Reproduction

The optional `mesh-demo` extra adds SMPL reconstruction and rendering dependencies
to the main environment; it does not install or download licensed model weights.
Use an existing local SMPL model. `ffmpeg` must have the `libx264` encoder, and
pyrender requires working NVIDIA EGL (or an explicitly configured alternative).
The script selects the system `/usr/bin/ffmpeg` when it supports that encoder and
sets the NVIDIA EGL vendor for its process when the standard vendor file exists.

```bash
uv sync --locked --extra mesh-demo --extra dev --inexact
uv run --no-sync python scripts/demo_mmfi_mesh_caption.py \
  --pickle /path/to/mmfi_test_result.pkl \
  --smpl-model /opt/data/weights/smpl/SMPL_NEUTRAL.pkl \
  --output /data/shared/mmfi_motion_caption_demo_20261027/new_run \
  --sequences 3 --playback-fps 30 --gpu 0 --prompt-style detailed
```

Use a new output directory. `--render-only` skips the VLM; `--caption-existing`
captions saved renders after verifying the attachment and sampled-frame hashes.
`--sequence-indices 0 1 2` selects explicit zero-based list indices. The script
checks that the selected VLM GPU is idle and preserves unrelated GPU jobs.

Verification: nine focused tests passed across `tests/test_mmfi_smpl.py` and
`tests/test_mesh_rgb_renderer.py`; Ruff and lock consistency checks passed. Real
SMPL reconstruction, EGL rendering and native Qwen generation completed. All three
videos were decoded to confirm 297 H.264 frames at 512×512; saved sampled-frame,
geometry, and video hashes were audited. This does not establish benchmark
accuracy or validate unrendered sequences beyond schema/numeric checks.
