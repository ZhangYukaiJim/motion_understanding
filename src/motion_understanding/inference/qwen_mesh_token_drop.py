"""Experimental Qwen3.5 background-token removal with native spatial positions.

For image-list inputs, select complete native 2x2 merger groups before vision
block zero. Preserve every group that contains any nonblack rendered pixel.
Language prompt tokens and surviving M-RoPE coordinates are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class MeshTokenSelection:
    patch_keep: torch.Tensor
    merged_keep: torch.Tensor
    raw_lengths: list[int]
    kept_lengths: list[int]
    group_mesh: torch.Tensor

    def counts(self):
        return {
            "vision_tokens_full": sum(self.raw_lengths),
            "vision_tokens_kept": sum(self.kept_lengths),
            "language_visual_tokens_full": self.merged_keep.numel(),
            "language_visual_tokens_kept": int(self.merged_keep.sum()),
            "frame_vision_tokens_full": self.raw_lengths,
            "frame_vision_tokens_kept": self.kept_lengths,
            "mesh_groups_omitted": int((self.group_mesh & ~self.merged_keep).sum()),
        }


def select_mesh_groups(
    pixels: torch.Tensor,
    grid: torch.Tensor,
    *,
    merge: int = 2,
    channels: int = 3,
    temporal: int = 2,
    patch: int = 16,
    drop: bool = True,
) -> MeshTokenSelection:
    """Nonblack content test on processor pixels in native merger-block order.

    Requires [0.5]*3 mean/std normalization and lossless gray-on-black renders.
    A threshold above -1 by 1e-6 preserves antialiased nonblack boundary pixels.
    """
    if pixels.ndim != 2 or pixels.shape[1] != channels * temporal * patch**2:
        raise ValueError("Pixel patch shape does not match the Qwen vision config")
    if grid.ndim != 2 or grid.shape[1] != 3 or (grid <= 0).any():
        raise ValueError("Expected positive temporal/height/width grids")
    if (grid[:, 1:] % merge).any():
        raise ValueError("Spatial grid must contain complete merge groups")
    if (
        not torch.isfinite(pixels).all()
        or pixels.min() < -1.00001
        or pixels.max() > 1.00001
    ):
        raise ValueError("Expected finite Qwen-normalized RGB pixels in [-1,1]")
    lengths = [int(h * w) for t, h, w in grid.tolist() for _ in range(t)]
    if sum(lengths) != pixels.shape[0]:
        raise ValueError("Pixel/grid token inventory mismatch")
    group_size = merge**2
    foreground = pixels.amax(-1) > -1 + 1e-6
    group_mesh = foreground.reshape(-1, group_size).any(-1)
    merged_keep = group_mesh if drop else torch.ones_like(group_mesh)
    patch_keep = merged_keep.repeat_interleave(group_size)
    kept_lengths = [int(part.sum()) for part in patch_keep.split(lengths)]
    if any(length == 0 for length in kept_lengths):
        raise ValueError("A frame would lose every visual token; check mesh renders")
    return MeshTokenSelection(
        patch_keep, merged_keep, lengths, kept_lengths, group_mesh
    )


@torch.inference_mode()
def selected_vision_features(vision, pixels, grid, selection: MeshTokenSelection):
    """Native embedding/position/blocks/merger, with packed foreground groups."""
    if getattr(vision.config, "deepstack_visual_indexes", []):
        raise ValueError("This isolated probe does not implement DeepStack pruning")
    hidden = vision.patch_embed(pixels) + vision.fast_pos_embed_interpolate(grid)
    rotary = vision.rot_pos_emb(grid)
    keep = selection.patch_keep.to(hidden.device)
    hidden, rotary = hidden[keep], rotary[keep]
    rotary = torch.cat((rotary, rotary), dim=-1)
    positions = (rotary.cos(), rotary.sin())
    lengths = torch.tensor(
        selection.kept_lengths, device=hidden.device, dtype=torch.int32
    )
    boundaries = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    for block in vision.blocks:
        hidden = block(hidden, cu_seqlens=boundaries, position_embeddings=positions)
    result = vision.merger(hidden)
    if len(result) != int(selection.merged_keep.sum()):
        raise ValueError("Selected merger output count is inconsistent")
    return result


@torch.inference_mode()
def build_selected_language_input(
    model, inputs: dict, features: torch.Tensor, selection: MeshTokenSelection
):
    ids, grid = inputs["input_ids"], inputs["image_grid_thw"]
    if ids.shape[0] != 1 or inputs["attention_mask"].min() != 1:
        raise ValueError("This bounded experiment requires one unpadded sample")
    locations = (ids[0] == model.config.image_token_id).nonzero().flatten()
    if len(locations) != selection.merged_keep.numel():
        raise ValueError("Image placeholder inventory differs from native grid")
    keep = torch.ones(ids.shape[1], device=ids.device, dtype=torch.bool)
    keep[locations] = selection.merged_keep.to(ids.device)
    positions, _ = model.model.get_rope_index(
        ids,
        inputs["mm_token_type_ids"],
        image_grid_thw=grid,
        attention_mask=inputs["attention_mask"],
    )
    spatial = positions[:, :, keep]
    retained = ids[:, keep]
    text_positions = torch.arange(retained.shape[1], device=ids.device)[None, None]
    all_positions = torch.cat((text_positions, spatial), dim=0)
    embeds = model.get_input_embeddings()(retained)
    features = features.to(embeds.device, embeds.dtype)
    placeholders = (retained == model.config.image_token_id)[..., None].expand_as(
        embeds
    )
    if embeds[placeholders].numel() != features.numel():
        raise ValueError("Retained placeholders do not match features")
    embeds = embeds.masked_scatter(placeholders, features)
    # Text before/after image spans retains native absolute M-RoPE coordinates.
    # Causal cache positions use the physically shortened sequence length.
    next_spatial_position = int(positions.max()) + 1
    return (
        {
            "inputs_embeds": embeds,
            "position_ids": all_positions,
            "attention_mask": torch.ones_like(retained),
        },
        next_spatial_position,
        keep,
    )


@torch.inference_mode()
def greedy_from_embeds(
    model, prepared: dict, next_spatial_position: int, *, max_new_tokens: int = 192
):
    """Greedy cached decoding with explicit native spatial and compact cache positions."""
    if max_new_tokens < 1:
        raise ValueError("Generation budget must be positive")
    output = model(**prepared, use_cache=True, logits_to_keep=1, return_dict=True)
    first_logits = output.logits[:, -1].detach().clone()
    length = prepared["inputs_embeds"].shape[1]
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    generated = []
    for step in range(max_new_tokens):
        token = output.logits[:, -1].argmax(-1, keepdim=True)
        generated.append(int(token))
        if int(token) in eos_ids:
            break
        position = torch.full(
            (4, 1, 1),
            next_spatial_position + step,
            device=token.device,
            dtype=torch.long,
        )
        position[0] = length + step
        output = model(
            input_ids=token,
            position_ids=position,
            attention_mask=torch.ones(
                (1, length + step + 1), device=token.device, dtype=torch.long
            ),
            past_key_values=output.past_key_values,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
    return generated, first_logits
