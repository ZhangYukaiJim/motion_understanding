"""Mask-constrained background pooling and native per-image mesh crops.

Pooling occurs before vision block zero, independently per image. Four native
merger slots are averaged separately, producing one background LM token after
the unchanged 2x2 merger. Vision attention uses ToMe's log(token-size) bias;
the hybrid recurrent language model and its weights remain unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .ntu_mesh_token_drop_evaluation import select_test_mesh_groups
from .qwen_mesh_token_drop import (
    MeshTokenSelection,
    build_selected_language_input,
    selected_vision_features,
)


CONDITIONS = ("full", "mesh_only_tokens", "background_merge", "cropped_input")
NEW_CONDITIONS = CONDITIONS[2:]
PROTOCOL = {
    "background_merge": {
        "stage": "before vision block zero, independently per image",
        "foreground": "all original native 2x2 groups containing any FP32 nonblack processor pixel",
        "background": "one native merger group per frame with background; four slot-wise FP32 means of patch-plus-position embeddings, cast back to BF16",
        "positions": "mean original vision rotary angles per slot; mean original LM spatial coordinates across background groups; original text/foreground positions",
        "attention": "vision SDPA logits + log(number of source groups) per background slot; no language-model attention modification",
        "order": "background replaces the first background group; all foreground groups retain order",
        "black_frames": "one pooled background group; no exclusions",
        "scope": "mask-constrained one-shot pooling inspired by ToMe, not its progressive similarity matching",
    },
    "cropped_input": {
        "bbox": "tight half-open union bounding box of all nonzero RGB pixels in each original lossless PNG; no margin",
        "resize": "native Qwen processor independently per image, min_pixels=4096/max_pixels=200704; no fixed dimensions or padding",
        "positions": "native positions for each new crop grid",
        "black_frames": "no foreground bbox exists: preserve the original black image; no exclusions",
    },
}


def crop_mesh_images(images):
    """Crop the union of all people, including antialias pixels and image borders."""
    result, metadata = [], []
    for image in images:
        array = np.asarray(image.convert("RGB"))
        ys, xs = np.nonzero(array.max(axis=-1) > 0)
        blank = not len(xs)
        box = (
            (0, 0, image.width, image.height)
            if blank
            else (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        )
        cropped = image.crop(box)
        result.append(cropped)
        metadata.append(
            {
                "bbox_xyxy": box,
                "source_size": image.size,
                "crop_size": cropped.size,
                "blank": blank,
            }
        )
    return result, metadata


@dataclass
class BackgroundMergeSelection:
    selection: MeshTokenSelection
    sources: list[torch.Tensor]
    anchors: list[int]
    sizes: torch.Tensor

    def counts(self):
        counts = self.selection.counts()
        counts.update(
            background_groups_per_frame=[len(source) for source in self.sources],
            background_tokens_per_frame=[
                int(len(source) > 0) for source in self.sources
            ],
            vision_token_mass=int(self.sizes.sum()),
        )
        return counts


def select_background_merge(pixels, grid, **kwargs):
    dense = select_test_mesh_groups(pixels, grid, drop=False, **kwargs)
    group_size = kwargs.get("merge", 2) ** 2
    keep = dense.group_mesh.clone()
    sources, anchors = [], []
    offset = 0
    for length in dense.raw_lengths:
        background = (
            ~dense.group_mesh[offset : offset + length // group_size]
        ).nonzero().flatten() + offset
        anchor = int(background[0]) if len(background) else -1
        if anchor >= 0:
            keep[anchor] = True
        sources.append(background)
        anchors.append(anchor)
        offset += length // group_size
    patches = keep.repeat_interleave(group_size)
    lengths = [int(segment.sum()) for segment in patches.split(dense.raw_lengths)]
    selection = MeshTokenSelection(
        patches, keep, dense.raw_lengths, lengths, dense.group_mesh
    )
    group_sizes = torch.ones_like(keep, dtype=torch.float32)
    for source, anchor in zip(sources, anchors):
        if anchor >= 0:
            group_sizes[anchor] = len(source)
    return BackgroundMergeSelection(
        selection, sources, anchors, group_sizes[keep].repeat_interleave(group_size)
    )


def pool_groups(values, plan):
    """Pool slot-wise in native merger order; preserve all foreground values."""
    group_size = plan.selection.patch_keep.numel() // plan.selection.merged_keep.numel()
    grouped = values.reshape(-1, group_size, *values.shape[1:]).clone()
    for source, anchor in zip(plan.sources, plan.anchors):
        if anchor >= 0 and len(source) > 1:
            grouped[anchor] = grouped[source].float().mean(0).to(values.dtype)
    return grouped[plan.selection.merged_keep.to(values.device)].reshape(
        -1, *values.shape[1:]
    )


def proportional_vision_attention(attn, hidden, positions, lengths, sizes):
    """Native QKV/rotary/SDPA/projection with a broadcast log-size key bias."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision

    q, k, v = (
        attn.qkv(hidden)
        .reshape(len(hidden), 3, attn.num_heads, -1)
        .permute(1, 0, 2, 3)
        .unbind(0)
    )
    q, k = apply_rotary_pos_emb_vision(q, k, *positions)
    splits = [
        torch.split(t.transpose(0, 1).unsqueeze(0), lengths, dim=2) for t in (q, k, v)
    ]
    outputs = []
    for q_part, k_part, v_part, size in zip(*splits, sizes.split(lengths)):
        bias = size.log().to(q.dtype)[None, None, None, :]
        output = F.scaled_dot_product_attention(
            q_part, k_part, v_part, attn_mask=bias, dropout_p=0.0, scale=attn.scaling
        )
        outputs.append(output.transpose(1, 2))
    return attn.proj(torch.cat(outputs, dim=1).reshape(len(hidden), -1).contiguous())


@torch.inference_mode()
def merged_vision_features(vision, pixels, grid, plan):
    if getattr(vision.config, "deepstack_visual_indexes", []):
        raise ValueError("This experiment does not implement DeepStack")
    if not (plan.sizes > 1).any():
        return selected_vision_features(vision, pixels, grid, plan.selection)
    hidden = pool_groups(
        vision.patch_embed(pixels) + vision.fast_pos_embed_interpolate(grid), plan
    )
    angles = pool_groups(vision.rot_pos_emb(grid), plan)
    angles = torch.cat((angles, angles), dim=-1)
    positions = (angles.cos(), angles.sin())
    for block in vision.blocks:
        hidden = hidden + proportional_vision_attention(
            block.attn,
            block.norm1(hidden),
            positions,
            plan.selection.kept_lengths,
            plan.sizes,
        )
        hidden = hidden + block.mlp(block.norm2(hidden))
    return vision.merger(hidden)


@torch.inference_mode()
def build_merged_language_input(model, inputs, features, plan):
    prepared, next_position, keep = build_selected_language_input(
        model, inputs, features, plan.selection
    )
    native, _ = model.model.get_rope_index(
        inputs["input_ids"],
        inputs["mm_token_type_ids"],
        image_grid_thw=inputs["image_grid_thw"],
        attention_mask=inputs["attention_mask"],
    )
    original_visual = (
        (inputs["input_ids"][0] == model.config.image_token_id).nonzero().flatten()
    )
    # One centroid coordinate triplet per pooled background group. Text and
    # foreground retain the original absolute coordinates; cache index is compact.
    visual_positions = native[:, 0, original_visual].float().clone()
    for source, anchor in zip(plan.sources, plan.anchors):
        if anchor >= 0 and len(source) > 1:
            visual_positions[:, anchor] = visual_positions[
                :, source.to(visual_positions.device)
            ].mean(-1)
    positions = prepared["position_ids"].float().clone()
    retained_visual = (
        (inputs["input_ids"][0, keep] == model.config.image_token_id)
        .nonzero()
        .flatten()
    )
    positions[1:, 0, retained_visual] = visual_positions[
        :, plan.selection.merged_keep.to(visual_positions.device)
    ]
    prepared["position_ids"] = positions
    return prepared, next_position, keep


def prepare_condition(vision, pixels, grid, condition):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    kwargs = dict(
        merge=vision.spatial_merge_size,
        channels=vision.config.in_channels,
        temporal=vision.config.temporal_patch_size,
        patch=vision.config.patch_size,
    )
    if condition == "background_merge":
        return select_background_merge(pixels, grid, **kwargs)
    return select_test_mesh_groups(
        pixels, grid, drop=condition == "mesh_only_tokens", **kwargs
    )


def condition_vision_features(vision, pixels, grid, plan):
    if isinstance(plan, BackgroundMergeSelection):
        return merged_vision_features(vision, pixels, grid, plan)
    return selected_vision_features(vision, pixels, grid, plan)


def condition_language_input(model, inputs, features, plan):
    if isinstance(plan, BackgroundMergeSelection):
        return build_merged_language_input(model, inputs, features, plan)
    return build_selected_language_input(model, inputs, features, plan)
