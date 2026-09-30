# Static mesh appearance run

## Color audit, 2026-09-17
## Full Direct priority, 2026-09-17

The user requested that SkeletonLLM pause again so the complete matched Direct
evaluation can finish first. Session `mesh_full_direct_gpu1` runs the existing
checkpoint-safe supervisor with `--workload full-direct --checkpoint-step 9500`.
It waits for all model, optimizer, RNG and trainer checkpoint files before
terminating only our torchrun launcher. GPU 0 and other users' jobs are untouched.
The original training queue is restarted after evaluation, including on failure.

`scripts/run_mesh_appearance_full_direct.py` evaluates all 3,291 held-out clips
in the original manifest, gray and learned, Direct only. No new training or
Few-shot inference is included. It reuses valid raster caches and the same
validation-selected `best-100.ckpt`, with frozen BF16 Qwen3.5-9B. Results are
resumable under `benchmark/8e42ccc0fecd/test/direct`; the completed 60-clip
demo remains under `benchmark/8e42ccc0fecd/demo60` with `active_demo.json`
unchanged. The report has a scope selector so their media/results do not mix.

Inspect `full_direct_job.json`, `active_evaluation.json`, `pipeline_status.json`,
`priority_handoff.json` and `logs/full_direct_gpu1.log` in the mesh output root.
The previous handoff journal is archived under `handoffs/`. The eventual resumed
training queue log is
`/data/yzhanghe/ntu_rgbd_60_extensions_20260910/logs/queue-after-mesh-full-direct-20260917.log`.

Budget at scheduling: approximately 3-4 hours after GPU admission, based on the
60-clip Direct throughput and remaining raster work, not including resource waits.
This is an estimate, not a completed full-benchmark result. CPU regression tests
after the new worker and report isolation: 318 passed, 2 skipped.


The 60-clip demo completed: Direct gray/learned both 44/60; Few-shot gray 44/60
and learned 46/60. The latter paired subject-bootstrap interval includes zero;
these subset results do not establish a reliable improvement.

The displayed learned condition uses validation-selected step 100, not final
step 1000. Validation accuracy was 93/240 at step 100 versus 89/240 at step 1000.
Average vertex RGB change from gray is 3.328/255 at step 100 and 19.919/255 at
step 1000. For the audited first demo clip, foreground rendered-pixel mean
absolute differences are 2.610/255 and 15.028/255 respectively. Body-surface
spatial RGB standard deviations at step 100 are only 0.00064-0.00121.

The actual gray/learned video hashes differ; exported PNG pixels match the
corresponding CPU checkpoint render within one intensity level. All six color
parameter tensors have optimizer updates and nonzero momentum. The weighted
gray penalty is 1.76e-8 at step 100, so it is not a substantial loss term here.
An isolated synthetic-target probe fits broad colors with the same MLP; it is
not an HAR experiment or a replacement trained checkpoint. The architecture
is not hard-constrained to near-gray colors. Run `scripts/diagnose_mesh_appearance.py`
on CPU to reproduce `appearance_diagnostics.json` and the report's enlarged
gray / selected / final / amplified-difference panels. Final images are labeled
diagnostic-only and do not replace the preselected evaluation condition.

## Priority handoff, 2026-09-17

The 1,000-step pilot completed at 01:07 Hong Kong time on September 17. The
following full-test raster stage stopped at the GPU admission check because
GPU 0 was occupied. Training and its checkpoints were not interrupted.

At the user's request, SkeletonLLM stage 2 on GPU 1 was preempted only after
`checkpoint-9000` contained model shards, DeepSpeed optimizer/model state, RNG
state, and trainer state. The `mesh_priority_gpu1` tmux session now runs
`scripts/preempt_for_mesh_demo.py`: the 60-clip appearance demo runs first,
then the original `run_ntu_extension_queue.py --section training` queue is
restarted from its latest saved checkpoint, including if demo evaluation fails.
The other user's already-resident GPU 1 process was allowlisted by PID and is
not stopped. A minimum 22 GiB of free GPU memory is required before demo launch.

Demo selection is fixed before inference: 12 held-out classes, 5 clips/class,
hash-ranked with subject round-robin selection, seed 0. The original 3,291-clip
manifest and full evaluation namespace are unchanged. Both gray and learned
appearance use the same 60 clips, with Direct first and Few-shot second.
Results live under `benchmark/<checkpoint>/demo60/<profile>`, explicitly marked
as a small demo subset. The checkpoint remains validation-selected `best-100`.
Inspect `priority_handoff.json`, `active_demo.json`, `logs/demo_gpu1.log`, and
the report on port 3014. The original queue's resumed output is logged to
`/data/yzhanghe/ntu_rgbd_60_extensions_20260910/logs/queue-after-mesh-demo-20260917.log`.

Initial implementation started 2026-09-16 on physical GPU **0**, as authorized
for training. The September 17 priority handoff above supersedes the original
evaluation scheduling. Existing model configurations, Ollama settings, and
historical benchmark artifacts remain unchanged.

## Scope and artifacts

- Configuration: `configs/experiment/ntu_mesh_static_qwen35.yaml`.
- Output root: `/data/yzhanghe/ntu_mesh_static_qwen35_v1`.
- Python: `/data/yzhanghe/venvs/mesh-appearance/bin/python`.
- Qwen3.5-9B revision: `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
- Local model: `/data/yzhanghe/models/Qwen3.5-9B`; all four weight shards
  verified against the official LFS SHA-256 values. Download metadata is saved.
- Full frozen BF16 Qwen; only a static 3-64-64-3 surface RGB MLP is optimized.
- Neutral MHR template, camera, pose geometry, lights and opacity remain fixed.
- No CoT/rationale generation, LoRA, Gaussian model, or pose-conditioned colors.
- The data audit found 32,070 paired eligible seen-class training clips. Pilot
  manifests contain 960 train and 240 validation clips, with validation subjects
  4, 14, 27 and 35 excluded from training. No official held-out clips are fitted.

The initial rendering contract is 12 frames, 576x320 pixels, 2x supersampling,
black background, ambient .35 and head-on diffuse .65. The image processor keeps
the same dimensions (multiples of 32), corresponding to 180 merged visual tokens
per image. This is a new renderer, not a claim of pyrender pixel parity. The paired
gray control uses exactly the same renderer and color-neutral prompt.

## Verification before launch

- GPU 0 camera projection and two-person depth-buffer tests passed.
- Color interpolation passed finite-difference gradient checking.
- Selected answer-token loss/gradients matched the full masked loss fixture.
- Exact frame-sampling fixture matched the recorded 116-frame baseline clip.
- Interrupted/resumed Lightning training matched the uninterrupted CPU fixture.
- Qwen BF16 backward with 1 and 12 frames produced finite, nonzero pixel gradients
  and no backbone gradients. Twelve-frame peak allocated memory was 19.37 GiB;
  the first twelve-frame test took 17.71 seconds including initial kernel work.
  This is not a measured steady-state pilot step time.
- 32 training clips and their raster caches were prepared before launch;
  approximately 82 MB of poses and 56 MB of sparse raster data.
- The real 100-step, 32-clip warmup completed on GPU 0. Gradients and losses
  remained finite; peak allocated training memory was 21.316 GiB. It saved
  `runs/warmup/final.ckpt` and `runs/warmup/COMPLETED.json`.
- Full CPU regression suite after priority scheduling: 307 passed, 2 skipped. The real GPU raster and
  Qwen-backward checks above were executed separately, before the queue began.
- Browser checks passed at 1440x1000 and 390x844, including nonblank preview,
  profile/condition selection, playback, and preserving playback on refresh.
- The full 1,200-clip pilot cache and 1,000-step training run are complete.
  Full held-out evaluation remains separate from the prioritized demo subset.

The environment adds nvdiffrast 0.4.0 (revision
`253ac4fcea7de5f396371124af597e6cc957bfae`), ninja 1.13.2, FLA/fla-core 0.3.2,
and torchdata 0.11.0, reusing the repo's PyTorch 2.6.0+cu124, Transformers 5.8.1
and Lightning 2.6.1. An optional causal-conv1d wheel failed ABI validation and was
removed; PyTorch convolution is used. Bitsandbytes 0.50.2 is available in this
isolated environment but unused by the verified BF16 run. No shared dependency
upgrade was performed.

## Running and resuming

From `/home/yzhanghe/motion_understanding`:

```bash
/data/yzhanghe/venvs/mesh-appearance/bin/python \
  scripts/run_mesh_appearance_pipeline.py --precision bf16
```

The worker is protected by a pipeline lock; each GPU stage also requires GPU 0
to be idle and holds a GPU lease. It never kills an existing GPU process.
The current worker runs in tmux session `mesh_appearance_gpu0`; do not start a
second copy while it is active. After a server restart, the command above resumes
completed caches and the latest compatible training checkpoint.

The CPU-only report updater runs in `mesh_appearance_report`, and the separate
loopback HTTP server runs in `mesh_appearance_http` on port 3014.

Queue: audited inventory -> 32-clip caches -> 100-step plumbing warmup -> full
1,200-clip cache -> fresh 1,000-step pilot -> validation-selected checkpoint ->
paired gray/learned official evaluation with Direct and textual Few-shot prompts.
The pilot starts from gray, not from the warmup checkpoint. Warmup is diagnostic,
not a benchmark result or a claim of generalization.

The pipeline stops on failed stages. Training uses a stateful dataloader, restores
optimizer/data/RNG state, and refuses changed code/config/data contracts. Only
appearance tensors enter model checkpoints, not the 9B frozen backbone. Step
checkpoints are written every 100 optimizer steps; the pilot also retains its
best validation checkpoint. Existing checkpoints/reports are not overwritten.

Inspect `pipeline_status.json`, `pipeline_error.json` if present, `logs/*.log`,
`runs/warmup/status.json`, and `runs/pilot/status.json`. A completed warmup is not
a completed pilot, and partial evaluation counts are reported explicitly.

## Report and remaining gates

```bash
/data/yzhanghe/venvs/mesh-appearance/bin/python \
  scripts/render_mesh_appearance_report.py --watch
```

Serve only the new output root on a separate port. The report contains training
state, matched benchmark results when available, condition toggles, synchronized
videos, and exact prompts/textual examples. The old reports remain unchanged.

Current report: `http://127.0.0.1:3014/report/index.html`. Forward remote port
3014 in VS Code when connecting from another machine. Only the new experiment's
output directory is exposed, not the repository or other dataset directories.

The implemented automatic queue evaluates the differentiable BF16 backend. The
separate Ollama deployment-transfer experiment and the fixed anatomical-part
color control are not yet implemented; neither may use GPU 1's active server.
They are not silently included in this run. The current primary hypothesis is
the matched gray-versus-learned BF16 comparison.

The full pilot includes training-domain validation and checkpoint selection.
The 60-clip demo is a separate held-out subset, not the completed 3,291-clip
benchmark. Neither training loss nor subset performance establishes an
improvement on the full official test set.
