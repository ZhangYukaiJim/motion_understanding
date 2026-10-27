"""Fixed later-layer background sink positions from unlabeled native diagnostics."""

from __future__ import annotations

import torch

from .qwen_mesh_token_drop import MeshTokenSelection


def calibrated_selection(dense, method, calibration):
    budgets = {
        "deep1": 1,
        "deep4": 4,
        "deep8": 8,
        "deep16": 16,
        "deep32": 32,
        "deep4_mass": 4,
    }
    if method not in budgets:
        raise ValueError("Unknown calibrated sink intervention")
    budget = budgets[method]
    n_calibrated = calibration["groups_per_frame"]
    ranked = calibration["ranked_indices"]
    if len(ranked) != n_calibrated or sorted(ranked) != list(range(n_calibrated)):
        raise ValueError("Calibration ranking must be a permutation of the grid")
    keep = dense.group_mesh.clone()
    weights = torch.ones_like(keep, dtype=torch.float32)
    offset, rows = 0, []
    for frame, length in enumerate(dense.raw_lengths):
        n = length // 4
        if n != calibration["groups_per_frame"]:
            raise ValueError("Calibrated anchor grid differs")
        bg = ~dense.group_mesh[offset : offset + n]
        # Skip any position occupied by the mesh in this new frame. No model
        # response or label influences positions; fill from the frozen ranking.
        background_count = int(bg.sum())
        order = torch.tensor(
            calibration["ranked_indices"], device=keep.device, dtype=torch.long
        )
        selected = order[bg[order]][: min(budget, background_count)]
        chosen = selected.tolist()
        if len(chosen) != min(budget, background_count):
            raise ValueError("Calibration ranking does not cover the grid")
        keep[offset + selected] = True
        if method.endswith("_mass") and len(chosen):
            weights[offset + selected] = background_count / len(chosen)
        rows.append(
            {
                "frame": frame,
                "background_total": background_count,
                "retained_background_indices": sorted(chosen),
            }
        )
        offset += n
    patches = keep.repeat_interleave(4)
    plan = MeshTokenSelection(
        patches,
        keep,
        dense.raw_lengths,
        [int(p.sum()) for p in patches.split(dense.raw_lengths)],
        dense.group_mesh,
    )
    return plan, weights[keep].repeat_interleave(4), rows
