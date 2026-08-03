# Overview

The current scaffold trains a pose-image student against a frozen teacher vision tower. The baseline student consumes the scene background and a flattened pose vector, then emits a token grid aligned with the teacher's image embedding space.

The repository also includes pose-depth query-decoder students. Those models encode RGB scene patches and rendered pose-depth patches from `depth.npz`, fuse the two token streams, and decode learnable query tokens that match the teacher token grid.

Two pose-depth training tracks now exist:

- `pose_depth_gated_query_decoder_v1`: SigLIP base alignment at `224 x 224`, `196` tokens, `768` channels
- `pose_depth_gated_query_decoder_so400m_v1`: SigLIP SO400M alignment at `384 x 384`, `729` tokens, `1152` channels for Gemma3 SO400M swap evaluation

The default experiment is intentionally small and fast. It is a wiring baseline, not a final architecture claim.

## SigLIP pose residual adapter

`siglip_pose_residual_adapter_so400m` reuses the pretrained
`google/siglip-so400m-patch14-384` vision tower for the person-erased scene instead of learning both visual streams
from scratch. A patch-aligned pose-depth encoder and zero-initialized residual adapters predict corrections to the
pretrained background tokens. The model returns the native `729 x 1152` SigLIP token grid directly and does not use
the learnable query decoder.

The Person-in-Context experiment uses one sample per frame, a depth-mask-weighted embedding objective, and two-stage
optimization:

```bash
WANDB_MODE=online WANDB_PROJECT=motion_understanding uv run python scripts/train.py \
  --config configs/experiment/person_in_context_full_siglip_pose_residual_adapter_so400m_v1.yaml \
  --devices 1

WANDB_MODE=online WANDB_PROJECT=motion_understanding uv run python scripts/train.py \
  --config configs/experiment/person_in_context_full_siglip_pose_residual_adapter_so400m_v2.yaml \
  --devices 1 \
  --init-checkpoint outputs/person_in_context_full_siglip_pose_residual_adapter_so400m_v1/person_in_context_full_siglip_pose_residual_adapter_so400m_v1/version_1/checkpoints/epoch=007-step=012552.ckpt \
  --test-after-train \
  --test-ckpt best
```

Stage 1 freezes the full SigLIP tower and trains only the pose/residual path. Stage 2 starts from the best stage-1
checkpoint and fine-tunes the top three SigLIP encoder blocks at a lower learning rate. Checkpoints are selected by
the unchanged global `val/mse`; foreground-weighted MSE is used only as the optimization objective.

The repo workflow is intentionally concise:

- `scripts/train.py`: embedding distillation training
- `scripts/test.py --eval-mode embedding`: split-level embedding evaluation
- `scripts/test.py --eval-mode caption`: offline dataset-level caption evaluation against stored pseudo-reference captions
- `scripts/predict.py`: single-sample prediction and demo path
