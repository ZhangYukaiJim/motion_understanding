# Extended Phase 1: Matched-Prompt Overfit

Authorized September 22, 2026. This experiment extends the frozen 16-training-clip,
eight-class Phase 1 fixture to 2000 optimizer steps. It does not evaluate the
official test set and never resumes SkeletonLLM.

## Trials

- Per-clip surface-color tables, seed 1, LR 0.001 on physical GPU 1.
- Per-clip surface-color tables, seed 1, LR 0.01 on physical GPU 0.
- Per-clip per-vertex color table, seed 1, LR 0.01, added after the grid runs.
- Both start from gray with identical fixed seeded traversal, not from an old
  checkpoint. AdamW, no weight decay, accumulation 4, gradient clipping 1.0.
- Frozen Qwen3.5-9B BF16; original geometry, shading and processor settings.
- Evaluate all 16 clips every 100 optimizer steps. Display checkpoints at
  200, 500, 1000, 1500 and 2000 steps. Do not select the best checkpoint.
- Both training and evaluation call `action_prompt(labels)`. Generation uses
  greedy decoding, thinking disabled, no demonstrations, at most 32 new tokens.
- Accuracy requires exactly a candidate action name, ignoring only case and
  surrounding whitespace. JSON responses are not accepted by this new metric.
- NLL is the mean target-token cross entropy including EOS. RGB-change metrics
  include a foreground-only RMS excluding black-background pixels.

These are identity-conditioned capacity controls, not deployable classifiers or
evidence of generalization. Compare each trial to its own matched gray baseline.
The previous JSON-prompt results and reports remain untouched.

## Commands

Worktree: `/home/yzhanghe/motion_understanding_mesh_v2`.
Environment: `/data/yzhanghe/venvs/mesh-appearance/bin/python`.
Output: `/data/yzhanghe/ntu_mesh_appearance_v2/round1/phase1_extended_20260922`.

```bash
export PYTHONPATH=/home/yzhanghe/motion_understanding_mesh_v2/src
/data/yzhanghe/venvs/mesh-appearance/bin/python scripts/run_mesh_phase1_extended.py \
  --gpu 1 --learning-rate 0.001 --steps 2000 \
  --output /data/yzhanghe/ntu_mesh_appearance_v2/round1/phase1_extended_20260922
```

Use GPU 0 and LR 0.01 for the other trial. `--resume` restores optimizer, RNG and
stateful dataloader state from the last saved checkpoint; the source/config/data
contract must match. Run admission requires an idle GPU and at least 22 GiB free.
The default invocation wall-time cap is six hours.

HTML/media rendering is CPU-only. The report checks prompt, manifest, checkpoint
step and contract identities before exporting videos. Videos use lossless VP9
RGB, quantized to 8-bit; PNG posters are also included. Install the isolated
report codec helper when system FFmpeg is absent:

```bash
uv pip install --target /data/yzhanghe/ntu_mesh_appearance_v2/round1/phase1_extended_20260922/report_tools imageio-ffmpeg==0.6.0
export PYTHONPATH=/home/yzhanghe/motion_understanding_mesh_v2/src:/data/yzhanghe/ntu_mesh_appearance_v2/round1/phase1_extended_20260922/report_tools
/data/yzhanghe/venvs/mesh-appearance/bin/python scripts/render_mesh_phase1_extended_report.py \
  --root /data/yzhanghe/ntu_mesh_appearance_v2/round1/phase1_extended_20260922
```

The report can be regenerated during training, but it is marked incomplete until
both final evaluations and completion markers exist. An HTTP server rooted at
the output directory serves `/report/index.html`; the active server uses port
8769 on loopback only. Older report servers are not changed.
