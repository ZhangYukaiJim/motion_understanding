# Overview

The current scaffold trains a pose-image student against a frozen teacher vision tower. The student consumes the scene background and a flattened pose vector, then emits a token grid aligned with the teacher's image embedding space.

The default experiment is intentionally small and fast. It is a wiring baseline, not a final architecture claim.
