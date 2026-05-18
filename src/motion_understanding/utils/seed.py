from __future__ import annotations

import lightning as L


def seed_everything(seed: int) -> None:
    L.seed_everything(seed, workers=True)
