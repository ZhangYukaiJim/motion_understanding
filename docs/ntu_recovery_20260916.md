# Recovery after server reboot

On 2026-09-16 the server was restarted and the experiment's tmux sessions were
absent. Investigation found that SkeletonLLM Stage 1 had already finished all
16,035 optimizer steps on 2026-09-15, before the reboot. Final model shards,
trainer state and metrics were saved by 17:20 Hong Kong time. NCCL teardown later
aborted the process, preventing the runner from writing its completion marker.
Stage 2 had not started. This was not a loss of partially trained Stage-2 progress.

`scripts/recover_skeletonllm_stage.py` checked the completed step/epoch counts,
final metrics, full shard index, all 705 tensors for finite values, and SHA-256
equality of all four final shards against `checkpoint-16035`. No weights were
modified. After successful validation it saved `stage1/recovery_audit.json` and
added an explicitly recovered `stage1/COMPLETED.json` marker. The original failed
queue history and training logs remain intact.

The training runner now executes upstream through
`scripts/skeletonllm_train_entrypoint.py`, which explicitly destroys the process
group before interpreter shutdown. A real one-GPU NCCL collective/exit test passed.
This does not guarantee immunity to unrelated CUDA/NCCL hangs. The pinned upstream
training source, optimizer settings and learning objective are unchanged.

Future stages save checkpoints every **500 optimizer steps**, retaining two,
instead of waiting for epoch completion. Existing Stage-1 training arguments are
not rewritten when its completed stage is skipped. Save frequency and the cleanup
entrypoint are recorded in `skeletonllm/provenance.json` under `execution`.

Restored tmux sessions:

- `ntu_extensions_queue`: `--section training`, physical GPU 1 only. Skips Stage 1
  and runs Stage 2, the selected local Qwen27B teacher, then later training/evaluation.
- `ntu_extensions_report`: loopback port 3013, new extension report.
- `ntu_report_server`: loopback port 3012, completed original full benchmark.
- `ntu_smoke_server`: loopback port 3011, original pilot demo.
- `ollama_qwen`: loopback port 11434, server restricted to physical GPU 1;
  starts without loading a model while student training runs.

Stage 2 was verified to advance beyond its first optimizer steps on 2026-09-16
around 10:33 Hong Kong time with finite loss and gradient norms. The recovery queue
log is `logs/queue-recovery-20260916.log` under the extension output root.

The background pipeline had independently failed earlier because SAM3 missed a
tracked person in `S002C003P010R002A004`, frame 0. It was not blindly restarted or
silently marked complete. Completed mesh-only ablations were not rerun, and old
baseline/demo results were not overwritten. Services remain tmux-managed, not
automatically restarted by systemd after a future host reboot.
