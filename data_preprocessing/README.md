# Data Preprocessing

This directory is a self-contained preprocessing subtree. It contains the reusable `preprocessing` package, the preprocessing entrypoint scripts, and the vendored SAM-3D-Body checkout used only for preprocessing.

Its outputs are consumed by `src/motion_understanding/data/datasets/pose_image_dataset.py`.

Dependencies stay behind `--extra preprocessing` so the training-only environment does not need to install the heavy SAM3D and detectron2 stack.

## Purpose

These scripts convert the 10 CMU Panoptic `170915_office1` Kinect color videos in `/data/shared/panoptic-toolbox/170915_office1/kinectVideos/` into a pose-image dataset under `/opt/data/panoptic_office1_pose`.

They also support a schema-compatible Person in Context image source at `/opt/data/person-in-context-sample`, written into `/opt/data/person_in_context_pose` as pseudo-videos with one frame per image.

Frame `0` is treated as the scene background only:

- `background.jpg` is written from frame `0`
- inference starts at `frame_index >= 1`
- frames with zero detections are skipped entirely

Per kept frame the pipeline writes:

- `frame.jpg`
- `background.jpg` as a relative symlink to the video-level background
- `mhr_pose.npz`
- `camera.json`
- `detections.json`
- `depth.npz`
- `reference_captions.json` when patched for caption evaluation

The preprocessing scripts are resumable. A frame directory is skipped when all expected artifacts already exist, unless `--overwrite` is passed.

## Environment

- Python `3.12`
- dependency manager: `uv`
- SAM-3D-Body checkpoints expected under `/opt/data/SAM_3dbody_checkpoints`

Expected checkpoint layout:

```text
/opt/data/SAM_3dbody_checkpoints/
├── model.ckpt
├── model_config.yaml
├── assets/mhr_model.pt
└── mhr_model.pt
```

Install dependencies:

```bash
uv sync --extra preprocessing
```

Use `uv sync --locked --all-extras` to also install the training, evaluation, and test tools from the lockfile. Detectron2 builds a native extension and needs a C++ compiler and, for CUDA support, a CUDA toolkit. The PyTorch wheels provide the CUDA runtime, but not the `nvcc` compiler.

If an active Conda environment supplies incompatible compiler flags or the wrong CUDA toolkit, run the sync with the system compiler and the toolkit at `/usr/local/cuda` (adjust these paths for other hosts):

```bash
env -u CFLAGS -u CXXFLAGS -u CPPFLAGS -u LDFLAGS -u CMAKE_ARGS -u AR -u RANLIB \
  CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDA_HOME=/usr/local/cuda MAX_JOBS=4 \
  uv sync --locked --all-extras
```

The project deliberately overrides `iopath` to `0.1.10` because SAM3 requires `>=0.1.10`. `uv pip check` reports Detectron2's older `<0.1.10` constraint despite this override. Detectron2's native CUDA operation was verified with the overridden version.

For headless rendering on this NVIDIA host, select EGL and the NVIDIA vendor before starting preprocessing:

```bash
export PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
```

Both Mesa and NVIDIA EGL implementations are installed here; the default device selection can fail with `eglInitialize`. Selecting the NVIDIA vendor was verified with an offscreen mesh render. Use this setting only on hosts with that vendor file.

## Commands

Panoptic office1 one-shot entrypoint:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/preprocess_panoptic_office1.py \
    --videos-dir /data/shared/panoptic-toolbox/170915_office1/kinectVideos \
    --calibration /data/shared/panoptic-toolbox/170915_office1/kcalibration_170915_office1.json \
    --output-root /opt/data/panoptic_office1_pose \
    --checkpoint-root /opt/data/SAM_3dbody_checkpoints
```

Generic registered-source driver:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/preprocess_video_dataset.py \
    --source panoptic_kinect_office1 \
    --output-root /opt/data/panoptic_office1_pose
```

Smoke run against a subset of videos and frames:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/preprocess_panoptic_office1.py \
    --video-glob 'kinect_50_0[1-2].mp4' \
    --max-frames 100 \
    --output-root /tmp/panoptic_office1_pose_smoke
```

Standalone validation:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/validate_pose_image_dataset.py \
    --output-root /opt/data/panoptic_office1_pose
```

Person in Context preprocessing:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/preprocess_person_in_context.py \
    --input-root /opt/data/person-in-context-sample \
    --output-root /opt/data/person_in_context_pose \
    --checkpoint-root /opt/data/SAM_3dbody_checkpoints \
    --sam3-checkpoint /opt/data/SAM3_checkpoint
```

Person in Context full PIC 2.0 layout preprocessing:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/preprocess_person_in_context.py \
    --input-root /opt/data/person_in_context_full/extracted/PIC_2.0/image \
    --output-root /opt/data/person_in_context_full_pose \
    --checkpoint-root /opt/data/SAM_3dbody_checkpoints \
    --sam3-checkpoint /opt/data/SAM3_checkpoint \
    --sequence-id person_in_context_full \
    --image-subdir none \
    --annotation-subdir none
```

Person in Context uses MoGe2-estimated intrinsics and will fail fast if `moge` is unavailable. Sync the preprocessing environment from this repo before running the script so the declared MoGe dependency is installed.

Prepare the full Person in Context training set, including post hoc depth maps, teacher embeddings, reference captions, and validation:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/prepare_person_in_context_training_set.py \
    --input-root /opt/data/person-in-context-sample \
    --output-root /opt/data/person_in_context_pose \
    --checkpoint-root /opt/data/SAM_3dbody_checkpoints \
    --sam3-checkpoint /opt/data/SAM3_checkpoint \
    --experiment-config configs/experiment/person_in_context_pose_depth_gated_query_decoder_so400m_v1.yaml \
    --vlm-config configs/vlm/gemma3_4b_siglip_so400m.yaml
```

Prepare the full PIC 2.0 training set with the flat split image layout:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/prepare_person_in_context_training_set.py \
    --input-root /opt/data/person_in_context_full/extracted/PIC_2.0/image \
    --output-root /opt/data/person_in_context_full_pose \
    --checkpoint-root /opt/data/SAM_3dbody_checkpoints \
    --sam3-checkpoint /opt/data/SAM3_checkpoint \
    --sequence-id person_in_context_full \
    --image-subdir none \
    --annotation-subdir none \
    --experiment-config configs/experiment/person_in_context_pose_depth_gated_query_decoder_so400m_v1.yaml \
    --vlm-config configs/vlm/gemma3_4b_siglip_so400m.yaml
```

Person in Context reference generation defaults to this holistic prompt:

> Describe the visible human activity in this image in one or two concise sentences. Account for all people or groups, mentioning their main actions, important interactions, and relevant objects or scene context when clearly visible. State only what can be observed; do not infer identities, intentions, or hidden events.

The references remain native-VLM pseudo-references generated from each foreground `frame.jpg`. To migrate existing full PIC val/test references for the configured model key, overwrite them with the exact prompt:

```bash
CUDA_VISIBLE_DEVICES=1 uv run --extra preprocessing python data_preprocessing/scripts/patch_reference_captions.py \
  --output-root /opt/data/person_in_context_full_pose \
  --sequence-id person_in_context_full \
  --splits val,test \
  --vlm-config configs/vlm/gemma3_4b_siglip_so400m.yaml \
  --prompt "Describe the visible human activity in this image in one or two concise sentences. Account for all people or groups, mentioning their main actions, important interactions, and relevant objects or scene context when clearly visible. State only what can be observed; do not infer identities, intentions, or hidden events." \
  --overwrite \
  --device cuda \
  --batch-size 1
```

Increase `--batch-size` only when GPU memory permits. Existing caption JSONL, aggregate metric files, and rendered demos generated with the previous singular prompt are stale and should not be compared with regenerated frame-level results. Run the equivalent overwrite command for `/opt/data/person_in_context_pose` if the sample PIC dataset is still evaluated.

Patch an existing preprocessed dataset with pose depth maps:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/patch_pose_mesh_depth.py \
    --output-root /opt/data/panoptic_office1_pose \
    --checkpoint-root /opt/data/SAM_3dbody_checkpoints
```

## Penn Action MHR mesh VLM demo

The Penn Action demo compares the same chronological frame samples under three native-VLM inputs:

- original RGB frames;
- a neutral-gray shaded MHR mesh rendered over the original RGB frame;
- the same shaded MHR mesh on a black background.

It runs both an open-ended activity description prompt and a closed-set prompt over all 15 Penn Action labels.
The default pilot selects the two highest-quality test clips per class and samples 16 frames per clip. Penn Action's
provided per-frame person boxes are passed directly to SAM-3D-Body, avoiding an additional person-selection step.

Download and extract the official Penn Action archive so the configured root contains `frames/` and `labels/`:

```bash
mkdir -p /data/yzhanghe/datasets/PennAction
wget -c -O /data/yzhanghe/datasets/PennAction/Penn_Action.tar.gz \
  https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz
tar -xzf /data/yzhanghe/datasets/PennAction/Penn_Action.tar.gz \
  -C /data/yzhanghe/datasets/PennAction
```

Run the resumable stages:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/run_penn_action_mesh_demo.py \
  --stage prepare --mesh-device cuda:0

uv run --extra preprocessing python data_preprocessing/scripts/run_penn_action_mesh_demo.py \
  --stage infer --vlm-device cuda:1

uv run --extra preprocessing python data_preprocessing/scripts/run_penn_action_mesh_demo.py \
  --stage report
```

For a one-clip smoke run, restrict the action and sampling budget:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/run_penn_action_mesh_demo.py \
  --stage prepare --action push_ups --samples-per-class 1 --frames-per-clip 8 --max-clips 1
```

The default output root is `/data/yzhanghe/penn_action_mesh_demo`. It contains the prepared frame artifacts,
`manifest.json`, resumable `predictions.jsonl`, aggregate `summary.json`, and `report/index.html`.

### Model and prompt sweep

`run_penn_action_vlm_sweep.py` reuses the prepared 30-clip manifest and the same 16 chronological frames per
condition. The default sweep compares the Transformers Gemma 3 4B baseline with Ollama-hosted `gemma3:12b` and
`qwen3.8:27b`. Start Ollama on the intended GPU and download the local model weights before running the larger
models:

```bash
CUDA_VISIBLE_DEVICES=1 ollama serve
```

In a second terminal, download the models through that server:

```bash
ollama pull gemma3:12b
ollama pull qwen3.8:27b
```

The prompt profiles are:

- `baseline`: the original closed-set prompt;
- `condition_v1`: explains whether the input is RGB, a rendered person over a real background, or a person-only
  mesh with objects and background removed;
- `condition_v2`: adds action-pair discrimination cues based on temporal pose, orientation, and object evidence;
- `cot`: asks for internal step-by-step comparison before returning the final JSON answer;
- `fewshot`: adds eight concise textual action demonstrations;
- `cot_fewshot`: combines the reasoning and demonstration prompts.

Qwen uses its native thinking mode for the two CoT profiles and stores the returned thinking trace. Gemma 3 does
not expose a separate native thinking channel, so its CoT profiles use only the explicit reasoning instruction.
All generations use deterministic decoding. The JSONL cache key includes model, profile, clip, condition, and
prompt version, so interrupted runs can be resumed without repeating completed predictions.

Run selected ablations and regenerate the report:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/run_penn_action_vlm_sweep.py \
  --stage import-baseline

uv run --extra preprocessing python data_preprocessing/scripts/run_penn_action_vlm_sweep.py \
  --stage run --model gemma3_12b --profile baseline --profile condition_v2 --profile cot --profile fewshot

uv run --extra preprocessing python data_preprocessing/scripts/run_penn_action_vlm_sweep.py \
  --stage run --model qwen3_8_27b --profile baseline --profile condition_v2 --profile cot --profile fewshot

uv run --extra preprocessing python data_preprocessing/scripts/run_penn_action_vlm_sweep.py --stage report
```

Sweep artifacts are written under `/data/yzhanghe/penn_action_mesh_demo/sweep`: `predictions.jsonl` contains raw
responses and optional thinking traces, `summary.json` contains per-condition metrics, and `index.html` compares
accuracy, parse failures, and mean latency. Rows are marked partial until all expected clips are present.

The checked-in Penn Action demo config selects the best current sweep run, `qwen3_8_27b/cot_fewshot` prompt
version 2, when regenerating `report/index.html`. The report validates that all 90 predictions are present and
shows the exact condition-specific prompts, the eight textual few-shot examples, final evidence, and latency next
to the three synchronized videos. It reuses cached sweep predictions and does not rerun VLM inference:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/run_penn_action_mesh_demo.py --stage report
```

## NTU RGB+D 60 MHR and DrAction demo

The NTU demo follows SkeletonLLM's `ntu60_48_cs` setup: the 12 held-out action classes are evaluated on the
official NTU60 cross-subject test subjects. It compares the same 12 temporal samples under four inputs:

- original NTU RGB frames;
- neutral-gray shaded MHR meshes over the RGB background;
- the same MHR meshes on black;
- motion-aware pseudo-images rendered from the official NTU 3D skeletons by SkeletonLLM's released pretrained
  DrAction renderer.

The fourth condition is deliberately named **DrAction**, not the complete SkeletonLLM model. As of August 6,
2026, the upstream authors have released three renderer-only checkpoints but have not recovered/published the final
jointly trained InternVL3-8B + projector/LoRA checkpoint. All four conditions are therefore classified by the same
local `qwen3.8:27b` model with condition-specific CoT and textual few-shot prompts.

Clone the exact upstream source used by the adapter:

```bash
git clone https://github.com/wangzy01/SkeletonLLM.git /data/yzhanghe/repos/SkeletonLLM
git -C /data/yzhanghe/repos/SkeletonLLM checkout 23403c9088dabe85548a4f78ca388d72ebf71fc8
```

The ROSE Lab download requires an approved account. Keep credentials outside the repository and use either
environment variables or an existing Netscape-format cookie jar:

```bash
export ROSE_USERNAME='your-user-name'
export ROSE_PASSWORD='your-password'

uv run python data_preprocessing/scripts/download_ntu_rgbd.py \
  --dataset ntu60 \
  --modality skeleton \
  --modality rgb \
  --output-dir /data/yzhanghe/datasets/NTU_RGBD_60/archives \
  --cookie-file /data/yzhanghe/datasets/NTU_RGBD_60/rose.cookies \
  --parallel-files 17
```

Only the `5.8 GB` skeleton archive and `136 GB` RGB archives are required. Depth and IR are not used. The downloader
authenticates against ROSE Lab, supports byte-range resume, validates each file against the server's declared size,
and can split a single archive into parallel ranges with `--segments-per-file N`.

Extract all completed archives into one searchable root; the dataset reader tolerates the archive's nested folders:

```bash
mkdir -p /data/yzhanghe/datasets/NTU_RGBD_60/extracted
unzip -q /data/yzhanghe/datasets/NTU_RGBD_60/archives/nturgbd_skeletons_s001_to_s017.zip \
  -d /data/yzhanghe/datasets/NTU_RGBD_60/extracted
for archive in /data/yzhanghe/datasets/NTU_RGBD_60/archives/nturgbd_rgb_s*.zip; do
  unzip -q "$archive" -d /data/yzhanghe/datasets/NTU_RGBD_60/extracted
done
```

The default config selects 10 test clips per held-out class (120 clips total) for balanced metrics. The visual demo
shows two clips per class, while `benchmark/` summarizes all 120 clips with overall accuracy, per-action accuracy,
confusion counts, parse failures, and latency.

Run the stages independently so failures are resumable:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py \
  --stage prepare --mesh-device cuda:0 --draction-device cuda:1

CUDA_VISIBLE_DEVICES=1 ollama serve

uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py --stage infer
uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py --stage report
```

To use two GPUs for the VLM stage, start one Ollama server per GPU and shard the deterministic job list. Each shard
writes a separate JSONL cache; the report stage discovers and merges all shard files:

```bash
CUDA_VISIBLE_DEVICES=0 OLLAMA_VULKAN=false OLLAMA_HOST=127.0.0.1:11434 ollama serve
CUDA_VISIBLE_DEVICES=1 OLLAMA_VULKAN=false OLLAMA_HOST=127.0.0.1:11435 ollama serve

uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py \
  --stage infer --shard-count 2 --shard-index 0 --ollama-base-url http://127.0.0.1:11434
uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py \
  --stage infer --shard-count 2 --shard-index 1 --ollama-base-url http://127.0.0.1:11435
```

For the complete SkeletonLLM `ntu60_48_cs` comparison protocol, use
`configs/eval/ntu_rgbd_full_benchmark.yaml`. It initially selects all 3,312 cross-subject test clips: 276 clips for
each of the 12 held-out classes. The benchmark then applies the official NTU missing/incomplete-skeleton list and
excludes its 21 matching clips from every input condition, leaving 3,291 comparable clips. Preparation can also be
sharded across two GPUs. Each process writes clip-level caches and a separate prepare manifest, so either shard can
be resumed independently:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py \
  --config configs/eval/ntu_rgbd_full_benchmark.yaml --stage prepare \
  --shard-count 2 --shard-index 0 --mesh-device cuda:0 --draction-device cuda:0
uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py \
  --config configs/eval/ntu_rgbd_full_benchmark.yaml --stage prepare \
  --shard-count 2 --shard-index 1 --mesh-device cuda:1 --draction-device cuda:1

uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py \
  --config configs/eval/ntu_rgbd_full_benchmark.yaml --stage merge-prepare
```

The full config currently prioritizes `mesh_only` and `draction` only. To keep GPU 0 free, run the single-GPU
coordinator instead of the two-GPU commands above:

```bash
CUDA_VISIBLE_DEVICES=1 OLLAMA_VULKAN=false OLLAMA_LLM_LIBRARY=cuda_v13 \
  OLLAMA_HOST=127.0.0.1:11434 ollama serve

bash scripts/continue_ntu_full_benchmark.sh
```

The coordinator masks CUDA to physical GPU 1 and sets `EGL_DEVICE_ID=1`. It prepares both representations in one
pass, then evaluates **mesh-only first**, followed by DrAction, reusing existing meshes and predictions.
It creates a timestamped log directory, updates
`logs/pipeline.status`, and serves `report/` and the live partial `benchmark/` on port 3012 after preparation.
`--condition draction` also supports renderer-only preparation without loading SAM-3D-Body or decoding RGB.
For manual progress refreshes use `--stage benchmark`; `--stage report --allow-partial` explicitly permits a demo
with pending predictions. A normal `--stage report` still requires every selected condition to be complete.

After merging, run the two inference shards with the Ollama commands above, adding the full benchmark config to
each command. Generate `report/` and `benchmark/` only after both prediction shards finish. The manifest records the
21 excluded sequence ids and the official exclusion policy. The action/subject protocol is comparable with the
paper, but the DrAction condition remains **DrAction + Qwen**, not the jointly trained SkeletonLLM architecture.

For a one-clip end-to-end smoke run, prepare a separate config/output root or temporarily cap selection from the
command line:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py \
  --stage prepare --samples-per-class 1 --max-clips 1
```

The default output root is `/data/yzhanghe/ntu_rgbd_60_demo`:

```text
ntu_rgbd_60_demo/
├── artifacts/
├── manifest.json
├── predictions.jsonl
├── summary.json
├── report/index.html
└── benchmark/
    ├── index.html
    ├── per_action.csv
    └── summary.json
```

### NTU extension suite (2026-09-10)

The completed baseline is preserved in independent read-only archives. The new
`configs/eval/ntu_rgbd_extensions.yaml` suite adds mesh-only model/prompt ablations,
person-free static/dynamic backgrounds, and the four-stage SkeletonLLM reproduction.
All new outputs live under `/data/yzhanghe/ntu_rgbd_60_extensions_20260910`.
See [baseline archive](../docs/ntu_baseline_20260908.md) and
[extension protocol and commands](../docs/ntu_extensions_20260910.md) for model-name
corrections, prompting controls, background provenance, explicit upstream patches,
training verification, and the paid-teacher authorization gate. The old demo outputs
are never overwritten by this suite.

## Ego-Exo4D local dynamic mini dataset

`egoexo4d_cam01_cam04_dynamic_mini_v1` is the first local training/evaluation subset built from downloaded
Ego-Exo4D `downscaled/448` takes. The `mini_v1` name is intentional: it samples exactly four evenly spaced frames
per `cam01`-`cam04` stream. Future dataset versions may increase the per-camera frame budget without changing this
version's manifest or results.

The mini-v1 contract is:

- include only takes with all of `cam01.mp4`, `cam02.mp4`, `cam03.mp4`, and `cam04.mp4`;
- assign train/val/test once per take with a deterministic SHA256 split;
- sample four temporal midpoint frames per camera;
- generate a regular frame-local `background.jpg` for every retained sample;
- black-fill the union of raw SAM3 `person` masks with zero dilation;
- do not create a static or OmniEraser background;
- preserve the full `frame.jpg` for SigLIP teacher targets and native-VLM pseudo-references;
- render fused multi-person `depth.npz` for the pose-depth student.

The default config writes to `/data/yzhanghe/egoexo4d_cam01_cam04_dynamic_mini_v1`:

```bash
source /home/yzhanghe/motion_understanding/.venv/bin/activate

CUDA_VISIBLE_DEVICES=0 python data_preprocessing/scripts/preprocess_egoexo4d_mini.py \
  --config configs/preprocessing/egoexo4d_cam01_cam04_dynamic_mini_v1.yaml \
  --shard-count 2 \
  --shard-index 0

CUDA_VISIBLE_DEVICES=1 python data_preprocessing/scripts/preprocess_egoexo4d_mini.py \
  --config configs/preprocessing/egoexo4d_cam01_cam04_dynamic_mini_v1.yaml \
  --shard-count 2 \
  --shard-index 1

python data_preprocessing/scripts/preprocess_egoexo4d_mini.py \
  --config configs/preprocessing/egoexo4d_cam01_cam04_dynamic_mini_v1.yaml \
  --rebuild-manifest-only

CUDA_VISIBLE_DEVICES=0 python data_preprocessing/scripts/patch_teacher_embeddings.py \
  --config configs/experiment/egoexo4d_dynamic_mini_siglip_pose_residual_so400m_v1.yaml \
  --output-root /data/yzhanghe/egoexo4d_cam01_cam04_dynamic_mini_v1 \
  --device cuda \
  --batch-size 8 \
  --shard-count 2 \
  --shard-index 0 \
  --skip-manifest-rewrite

CUDA_VISIBLE_DEVICES=1 python data_preprocessing/scripts/patch_teacher_embeddings.py \
  --config configs/experiment/egoexo4d_dynamic_mini_siglip_pose_residual_so400m_v1.yaml \
  --output-root /data/yzhanghe/egoexo4d_cam01_cam04_dynamic_mini_v1 \
  --device cuda \
  --batch-size 8 \
  --shard-count 2 \
  --shard-index 1 \
  --skip-manifest-rewrite
```

The activity-caption prompt for full-image references and paired evaluation is:

> Describe the visible human activity in this image in one or two concise sentences. Account for all visible people,
> focusing on their actions, interactions with other people or objects, and relevant scene context. Do not describe
> appearance or infer identity, intent, or events that are not directly visible.

Generate full-image native-VLM references for all held-out test frames with `patch_reference_captions.py --splits
test`. Compare the trained `student_swap` model against the native masked-person baseline with
`configs/experiment/egoexo4d_dynamic_mini_native_masked_eval.yaml`; that baseline selects each frame-local
`background.jpg` through `caption_eval.native_image_source: background`.

Both teacher-token and reference-caption patch scripts support `--shard-count`, `--shard-index`, and
`--skip-manifest-rewrite`. After sharded workers finish, rerun `preprocess_egoexo4d_mini.py
--rebuild-manifest-only` to consolidate per-camera metadata into the root manifest.

Patch an existing preprocessed dataset with native-VLM reference captions:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/patch_reference_captions.py \
    --output-root /opt/data/panoptic_office1_pose \
    --vlm-config configs/vlm/gemma3_4b_siglip_so400m.yaml \
    --batch-size 8
```

Increase `--batch-size` to improve throughput when GPU memory permits, or lower it to `1` for the most conservative memory footprint.

Patch an existing preprocessed dataset with cached teacher embeddings:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/patch_teacher_embeddings.py \
    --config configs/experiment/pose_depth_gated_query_decoder_so400m_v1.yaml \
    --output-root /opt/data/panoptic_office1_pose
```

Validate one video only:

```bash
uv run --extra preprocessing python data_preprocessing/scripts/validate_pose_image_dataset.py \
    --output-root /opt/data/panoptic_office1_pose \
    --sequence-id 170915_office1 \
    --video-id kinect_50_01
```

## Important Flags

- `--device cuda`
- `--overwrite`
- `--max-frames N`
- `--video-glob 'kinect_50_*.mp4'`
- `--bbox-thresh 0.5`
- `--nms-thresh 0.3`
- `--jpeg-quality 95`
- `--checkpoint-root /opt/data/SAM_3dbody_checkpoints`

`--max-frames` limits decoded source frames, including frame `0`. For example, `--max-frames 100` writes background from frame `0` and considers frames `1..99` for inference.

## Output Layout

```text
/opt/data/panoptic_office1_pose/
├── manifest.json
├── _logs/
│   ├── kinect_50_01.jsonl
│   └── ...
└── 170915_office1/
    └── kinect_50_01/
        ├── background.jpg
        ├── video_meta.json
        └── frames/
            ├── 000001/
            │   ├── frame.jpg
            │   ├── background.jpg -> ../../background.jpg
            │   ├── mhr_pose.npz
            │   ├── camera.json
            │   ├── detections.json
            │   ├── depth.npz
            │   ├── reference_captions.json
            │   └── precomputed_teacher_embedding/
            │       └── google__siglip-so400m-patch14-384.npz
            └── ...
```

`video_meta.json` records the source path, FPS, resolution, total source frames, inference window, kept frame count, skipped frame count, pipeline version, and optional source SHA256 when the source file is small enough to hash cheaply.

`manifest.json` is atomically rewritten after each completed video so interrupted runs leave a valid manifest.

For Person in Context, each source image becomes a pseudo-video with:

- `video_id: <split>__<image_stem>`
- a single frame directory `frames/000001/`
- `segmentation_masks.npz` as a preprocessing-only artifact
- `background.jpg` as a mask-fill placeholder, not a final object-removal background

Depth maps, teacher embeddings, and reference captions can be added after the initial source-to-schema conversion by rerunning `prepare_person_in_context_training_set.py` with the relevant stages enabled.

## Reference Captions

`reference_captions.json` stores frame-level pseudo-reference captions generated from the native foreground `frame.jpg` by a frozen VLM. These are not human annotations and are mainly intended for coarse caption evaluation rather than precise language supervision.

The patch script records:

- `schema_version`
- `frame_index`
- `references[model_key].prompt`
- `references[model_key].captions`
- `references[model_key].generation_config`
- `references[model_key].normalization`

Per-video and root metadata also track `reference_caption_frames`, `reference_caption_models`, and `reference_caption_pipeline_version`.

## Teacher Embeddings

`precomputed_teacher_embedding/<teacher_key>.npz` stores frame-level teacher vision tokens generated from `frame.jpg`. The same cached tensor is shared by every person sample from that frame.

Each archive stores:

- `tokens`: rank-2 teacher token array `[num_tokens, token_dim]`
- `teacher_name`
- `pretrained_model_name`
- `image_size`
- `num_tokens`
- `token_dim`
- `source_image`
- `schema_version`

Per-video and root metadata track `teacher_embedding_frames`, `teacher_embedding_models`, and `teacher_embedding_pipeline_version`. Embeddings remain optional unless metadata marks the teacher embedding pipeline complete.

## Pose-Mesh Depth Map

Each kept frame also stores `depth.npz`, a compressed NumPy archive with:

- `depth`: `float16` `(H, W)` depth map in meters. Pixels with no rendered body coverage are `0.0`.
- `mask`: `uint8` `(H, W)` binary visibility mask with `1` where the pose mesh covers the pixel.

Depth is rendered from the original color-camera viewpoint using the Panoptic `K_color` intrinsics. Lens distortion is intentionally ignored so the render stays aligned with the existing raw `frame.jpg` / `background.jpg` pipeline and with the intrinsics passed into SAM-3D-Body.

Rendering uses `pyrender` offscreen. On headless GPU hosts, set `PYOPENGL_PLATFORM=egl`. If EGL is unavailable, install and use an OSMesa backend instead.

## Logging

Each processed video writes structured JSONL logs under `<output_root>/_logs/<video_id>.jsonl`.

Logged events include:

- video start and finish
- background creation
- skipped complete frames during resume
- skipped frames with zero detections
- per-frame failures with traceback text
- post-write validation success

## Validation Checks

The validator performs lightweight self-checks:

- `background.jpg` exists, decodes, and matches the recorded resolution
- each frame directory contains the expected files
- `background.jpg` inside each frame directory is a relative symlink whose target exists
- `mhr_pose.npz` loads and contains the documented pose keys
- `camera.json` parses and matches the frame resolution
- `video_meta.json` counts match the actual on-disk frame directories
- `reference_captions.json` is required only when `reference_caption_pipeline_version` is present in metadata
- `precomputed_teacher_embedding/<teacher_key>.npz` is required only when `teacher_embedding_pipeline_version` is present in metadata
- `segmentation_masks.npz` is required only when `segmentation_mask_pipeline_version` is present in metadata

## Notes

- The Panoptic-specific CLI and the generic CLI both call `SAM3DBodyWrapper.process_image(..., intrinsic=K_color, bbox_thr=0.5, nms_thr=0.3, use_mask=False)` unless overridden by flags.
- The Person in Context CLI calls `SAM3DBodyWrapper` with `use_mask=True`, a SAM3 segmentor, and MoGe2 intrinsics. Its `background.jpg` outputs are placeholders and metadata marks them as not training-ready.
- The canonical generic source key is `panoptic_kinect_office1`. Compatibility aliases are also accepted by the script.

## NTU Static Appearance Preparation

The appearance experiment prepares seen-class training meshes independently of
the completed NTU test caches and the Panoptic preprocessing schema.

```bash
/data/yzhanghe/venvs/mesh-appearance/bin/python data_preprocessing/scripts/prepare_ntu_mesh_training.py --stage inventory
/data/yzhanghe/venvs/mesh-appearance/bin/python data_preprocessing/scripts/prepare_ntu_mesh_training.py --stage prepare
/data/yzhanghe/venvs/mesh-appearance/bin/python data_preprocessing/scripts/cache_ntu_mesh_raster.py
```

The configuration `configs/experiment/ntu_mesh_static_qwen35.yaml` selects physical
GPU 0. Inventory is CPU-only; pose extraction and rasterization require the GPU
lease. Each clip saves twelve synchronized all-person MHR observations and sparse
fixed-visibility interpolation data. Do not run preparation concurrently with the
appearance training worker. The serial pipeline handles this ordering.
See `docs/mesh_static_appearance_run.md` for the complete workflow and provenance.
