# Overview

The current scaffold trains a pose-image student against a frozen teacher vision tower. The baseline student consumes the scene background and a flattened pose vector, then emits a token grid aligned with the teacher's image embedding space.

The repository also includes pose-depth query-decoder students. Those models encode RGB scene patches and rendered pose-depth patches from `depth.npz`, fuse the two token streams, and decode learnable query tokens that match the teacher token grid.

The default experiment is intentionally small and fast. It is a wiring baseline, not a final architecture claim.
