# Overview

The current scaffold trains a pose-image student against a frozen teacher vision tower. The baseline student consumes the scene background and a flattened pose vector, then emits a token grid aligned with the teacher's image embedding space.

The repository also includes pose-depth query-decoder students. Those models encode RGB scene patches and rendered pose-depth patches from `depth.npz`, fuse the two token streams, and decode learnable query tokens that match the teacher token grid.

Two pose-depth training tracks now exist:

- `pose_depth_gated_query_decoder_v1`: SigLIP base alignment at `224 x 224`, `196` tokens, `768` channels
- `pose_depth_gated_query_decoder_so400m_v1`: SigLIP SO400M alignment at `384 x 384`, `729` tokens, `1152` channels for Gemma3 SO400M swap evaluation

The default experiment is intentionally small and fast. It is a wiring baseline, not a final architecture claim.

The repo workflow is intentionally concise:

- `scripts/train.py`: embedding distillation training
- `scripts/test.py --eval-mode embedding`: split-level embedding evaluation
- `scripts/test.py --eval-mode caption`: offline dataset-level caption evaluation against stored pseudo-reference captions
- `scripts/predict.py`: single-sample prediction and demo path
