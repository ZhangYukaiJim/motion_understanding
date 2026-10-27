"""Inference-only, frame-local, native-merger-group ToMe for Qwen3.5.

Algorithm reference: Bolya et al., Token Merging (arXiv:2210.09461), and
facebookresearch/tome at af95e4b1befa172dadccd8c81e223b10090f9579.
This independently implemented adaptation matches whole 2x2 groups, rather
than individual patches, so Qwen's pretrained four-slot merger is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from .qwen_mesh_token_conditions import (
    condition_language_input,
    condition_vision_features,
    prepare_condition,
)
from .qwen_mesh_token_drop import MeshTokenSelection, build_selected_language_input


DEFAULT_BUDGETS = (1, 2, 4, 6)
BASELINES = ("full", "mesh_only_tokens", "cropped_input")
PROTOCOL = {
    "algorithm": "progressive frame-local 2x2-group-constrained ToMe adaptation",
    "reference": "https://arxiv.org/abs/2210.09461",
    "upstream_revision": "af95e4b1befa172dadccd8c81e223b10090f9579",
    "stage": "after each attention residual, before norm2/MLP",
    "metric": "FP32 cosine of unrotated K averaged over heads then four group slots",
    "matching": "even source / odd destination; each source chooses best destination; top r edges; stable source-order ties, first destination ties; norm clamped at 1e-12",
    "r": "constant absolute number of groups removed per layer per frame, capped at floor(current groups/2)",
    "pooling": "source-mass-weighted FP32 means, separately per native merger slot; hidden features cast back to model dtype",
    "pooling_reproducibility": "deterministic CUDA scatter additions for features, rotary angles and LM position centroids; restore prior PyTorch setting after each sum",
    "attention": "log(source group mass) key bias from block one onward; no LM attention modification",
    "positions": "mass-weighted original vision angles per slot and LM spatial centroids; original text M-RoPE; compact causal cache indices",
    "order": "ToMe unmerged sources then destinations within blocks; final sort by original surviving destination anchors before native merger and LM packing",
    "frames": "no cross-frame merging, no foreground masks, no exclusions, including all-black images",
    "zero": "r=0 delegates to existing exact native full-input path",
    "scope": "Qwen3.5 image-list inference only; no DeepStack or training patch",
}


def _scatter_add(source, dim, index, values):
    # CUDA's default floating scatter uses atomic additions with unspecified
    # order. Tiny differences can change later matching and greedy generation.
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        return source.scatter_add(dim, index, values)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def conditions(budgets=DEFAULT_BUDGETS):
    if (
        not budgets
        or len(set(budgets)) != len(budgets)
        or any(type(r) is not int or r < 1 for r in budgets)
    ):
        raise ValueError("Require unique positive integer ToMe budgets")
    return (*BASELINES, *(f"tome_r{r}" for r in budgets))


@dataclass
class Matching:
    """Old-to-new group mapping, in ToMe's unmerged-source/destination order."""

    mapping: torch.Tensor  # [batch, old groups]
    retained: torch.Tensor  # old indices representing new groups

    def sum(self, values):
        shape = (values.shape[0], self.retained.shape[1], *values.shape[2:])
        index = self.mapping.reshape(*self.mapping.shape, *([1] * (values.ndim - 2)))
        index = index.expand_as(values)
        return _scatter_add(values.new_zeros(shape), 1, index, values)

    def mean(self, values, masses, new_masses):
        weights = masses.reshape(*masses.shape, *([1] * (values.ndim - 2)))
        divisor = new_masses.reshape(*new_masses.shape, *([1] * (values.ndim - 2)))
        return (self.sum(values.float() * weights) / divisor).to(values.dtype)


@torch.no_grad()
def bipartite_matching(metric, r):
    """Balanced many-to-one cosine matching, with deterministic tie ordering."""
    if metric.ndim != 3 or type(r) is not int or r < 0 or metric.shape[1] < 1:
        raise ValueError("Expected [batch, positive groups, channels], r >= 0")
    batch, count, _ = metric.shape
    removed = min(r, count // 2)
    identity = torch.arange(count, device=metric.device).expand(batch, -1)
    if not removed:
        return Matching(identity, identity)
    normalized = F.normalize(metric.float(), dim=-1, eps=1e-12)
    scores = normalized[:, ::2] @ normalized[:, 1::2].transpose(-1, -2)
    best, target = scores.max(-1)
    order = best.argsort(dim=-1, descending=True, stable=True)
    sources, unmerged = order[:, :removed], order[:, removed:]
    destination_count = count // 2
    unmerged_count = unmerged.shape[1]
    mapping = torch.empty_like(identity)
    mapping[:, 1::2] = (
        torch.arange(destination_count, device=metric.device) + unmerged_count
    )
    even_mapping = mapping[:, ::2]
    even_mapping.scatter_(
        1,
        unmerged,
        torch.arange(unmerged_count, device=metric.device).expand(batch, -1),
    )
    even_mapping.scatter_(1, sources, target.gather(1, sources) + unmerged_count)
    retained = torch.cat((2 * unmerged, identity[:, 1::2]), dim=1)
    return Matching(mapping, retained)


@dataclass
class FrameState:
    angles: torch.Tensor  # [1, current groups, four slots, rotary channels]
    masses: torch.Tensor  # [1, current groups]
    anchors: torch.Tensor  # [1, current groups], original group indices
    assignment: torch.Tensor  # [1, original groups], current group index

    def merge(self, hidden, metric, r):
        match = bipartite_matching(metric, r)
        masses = match.sum(self.masses)
        hidden = match.mean(hidden, self.masses, masses)
        self.angles = match.mean(self.angles, self.masses, masses)
        self.anchors = self.anchors.gather(1, match.retained)
        self.assignment = match.mapping.gather(1, self.assignment)
        self.masses = masses
        return hidden

    def sort(self, hidden):
        order = self.anchors.argsort(1)
        inverse = torch.empty_like(order).scatter_(
            1, order, torch.arange(order.shape[1], device=order.device)[None]
        )
        self.assignment = inverse.gather(1, self.assignment)
        self.anchors = self.anchors.gather(1, order)
        self.masses = self.masses.gather(1, order)
        self.angles = self.angles.gather(
            1, order[..., None, None].expand_as(self.angles)
        )
        return hidden.gather(1, order[..., None, None].expand_as(hidden))


@dataclass
class ToMePlan:
    dense: MeshTokenSelection
    r: int
    frames: list[FrameState] = field(default_factory=list)
    selection: MeshTokenSelection | None = None
    layer_groups: list[list[int]] = field(default_factory=list)

    def counts(self):
        if self.selection is None:
            raise ValueError("ToMe plan has not passed through vision")
        counts = self.selection.counts()
        counts.pop(
            "mesh_groups_omitted"
        )  # Anchors are representatives, not dropped information.
        counts.update(
            tome_r=self.r,
            frame_groups_after_each_layer=self.layer_groups,
            source_groups_conserved=True,
            frame_group_mass=[int(f.masses.sum()) for f in self.frames],
            frame_source_assignment=[f.assignment[0].tolist() for f in self.frames],
            frame_final_anchors=[f.anchors[0].tolist() for f in self.frames],
            frame_final_group_masses=[f.masses[0].tolist() for f in self.frames],
            vision_token_mass=sum(int(f.masses.sum()) * 4 for f in self.frames),
        )
        return counts


def prepare_tome(vision, pixels, grid, r):
    if type(r) is not int or r < 0:
        raise ValueError("r must be a nonnegative integer group budget")
    if vision.spatial_merge_size != 2 or (grid[:, 0] != 1).any():
        raise ValueError(
            "This experiment supports native 2x2 groups and separate images"
        )
    if getattr(vision.config, "deepstack_visual_indexes", []):
        raise ValueError("DeepStack is not implemented")
    return ToMePlan(prepare_condition(vision, pixels, grid, "full"), r)


def _attention(attn, hidden, angles, lengths, frames, proportional):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision

    q, k, v = (
        attn.qkv(hidden)
        .reshape(len(hidden), 3, attn.num_heads, -1)
        .permute(1, 0, 2, 3)
        .unbind(0)
    )
    metric = k.float().mean(1).reshape(-1, 4, attn.head_dim).mean(1)
    angles = torch.cat((angles, angles), -1)
    q, k = apply_rotary_pos_emb_vision(q, k, angles.cos(), angles.sin())
    splits = [
        tensor.transpose(0, 1)[None].split(lengths, dim=2) for tensor in (q, k, v)
    ]
    outputs = []
    for qp, kp, vp, frame in zip(*splits, frames):
        bias = (
            frame.masses.flatten()
            .repeat_interleave(4)
            .log()
            .to(q.dtype)[None, None, None]
            if proportional
            else None
        )
        outputs.append(
            F.scaled_dot_product_attention(
                qp, kp, vp, attn_mask=bias, dropout_p=0.0, scale=attn.scaling
            ).transpose(1, 2)
        )
    return attn.proj(
        torch.cat(outputs, 1).reshape(len(hidden), -1).contiguous()
    ), metric


def _merge_frames(hidden, metric, frames, lengths, r):
    """Batch matching/pooling of equal grids without allowing cross-frame edges."""
    buckets = {}
    for index, frame in enumerate(frames):
        buckets.setdefault((frame.masses.numel(), frame.assignment.numel()), []).append(
            index
        )
    hidden_parts = hidden.split(lengths)
    key_parts = metric.split([n // 4 for n in lengths])
    result = [None] * len(frames)
    for indices in buckets.values():
        batched = FrameState(
            *[
                torch.cat([getattr(frames[i], name) for i in indices])
                for name in ("angles", "masses", "anchors", "assignment")
            ]
        )
        values = torch.stack(
            [hidden_parts[i].reshape(-1, 4, hidden.shape[-1]) for i in indices]
        )
        keys = torch.stack([key_parts[i] for i in indices])
        merged = batched.merge(values, keys, r)
        for slot, index in enumerate(indices):
            for name in ("angles", "masses", "anchors", "assignment"):
                setattr(frames[index], name, getattr(batched, name)[slot : slot + 1])
            result[index] = merged[slot].flatten(0, 1)
    return torch.cat(result)


@torch.inference_mode()
def tome_vision_features(vision, pixels, grid, plan):
    if plan.frames:
        raise ValueError("Prepare a fresh ToMe plan for every request")
    hidden = vision.patch_embed(pixels) + vision.fast_pos_embed_interpolate(grid)
    rotary = vision.rot_pos_emb(grid)
    for part in rotary.split(plan.dense.raw_lengths):
        count = len(part) // 4
        indices = torch.arange(count, device=hidden.device)[None]
        plan.frames.append(
            FrameState(
                part.reshape(1, count, 4, -1),
                torch.ones(1, count, device=hidden.device),
                indices,
                indices,
            )
        )
    if plan.r == 0:
        plan.selection = plan.dense
        plan.layer_groups = [
            [f.masses.numel() for f in plan.frames] for _ in vision.blocks
        ]
        return condition_vision_features(vision, pixels, grid, plan.dense)
    for layer, block in enumerate(vision.blocks):
        lengths = [f.masses.numel() * 4 for f in plan.frames]
        angles = torch.cat([f.angles.flatten(0, 2) for f in plan.frames])
        attended, metric = _attention(
            block.attn, block.norm1(hidden), angles, lengths, plan.frames, layer > 0
        )
        hidden = hidden + attended
        hidden = _merge_frames(hidden, metric, plan.frames, lengths, plan.r)
        plan.layer_groups.append([f.masses.numel() for f in plan.frames])
        hidden = hidden + block.mlp(block.norm2(hidden))
    lengths = [f.masses.numel() * 4 for f in plan.frames]
    hidden = torch.cat(
        [
            f.sort(h.reshape(1, -1, 4, h.shape[-1])).flatten(0, 2)
            for h, f in zip(hidden.split(lengths), plan.frames)
        ]
    )
    keep = torch.zeros_like(plan.dense.merged_keep)
    offset = 0
    for frame, length in zip(plan.frames, plan.dense.raw_lengths):
        keep[offset + frame.anchors.flatten()] = True
        offset += length // 4
    plan.selection = MeshTokenSelection(
        keep.repeat_interleave(4),
        keep,
        plan.dense.raw_lengths,
        lengths,
        plan.dense.group_mesh,
    )
    return vision.merger(hidden)


@torch.inference_mode()
def tome_language_input(model, inputs, features, plan):
    if plan.selection is None:
        raise ValueError("Vision must finish before language packing")
    prepared, next_position, keep = build_selected_language_input(
        model, inputs, features, plan.selection
    )
    if plan.r == 0:
        return prepared, next_position, keep
    native, _ = model.model.get_rope_index(
        inputs["input_ids"],
        inputs["mm_token_type_ids"],
        image_grid_thw=inputs["image_grid_thw"],
        attention_mask=inputs["attention_mask"],
    )
    visual = inputs["input_ids"][0] == model.config.image_token_id
    centroids = []
    for original, frame in zip(
        native[:, 0, visual].T.split([n // 4 for n in plan.dense.raw_lengths]),
        plan.frames,
    ):
        original = original.to(frame.masses.device).float()
        pooled = _scatter_add(
            original.new_zeros(frame.masses.numel(), 3),
            0,
            frame.assignment.flatten()[:, None].expand_as(original),
            original,
        )
        centroids.append((pooled / frame.masses.flatten()[:, None]).to(native.device))
    positions = prepared["position_ids"].float()
    positions[1:, 0, visual[keep]] = torch.cat(centroids).T
    prepared["position_ids"] = positions
    return prepared, next_position, keep


class ToMeAdapter:
    """Local adapter for generic benchmark requests; no model monkeypatching."""

    @staticmethod
    def prepare(vision, pixels, grid, condition):
        if condition.startswith("tome_r"):
            return prepare_tome(
                vision, pixels, grid, int(condition.removeprefix("tome_r"))
            )
        return prepare_condition(vision, pixels, grid, condition)

    @staticmethod
    def vision(vision, pixels, grid, plan):
        return (
            tome_vision_features(vision, pixels, grid, plan)
            if isinstance(plan, ToMePlan)
            else condition_vision_features(vision, pixels, grid, plan)
        )

    @staticmethod
    def language(model, inputs, features, plan):
        return (
            tome_language_input(model, inputs, features, plan)
            if isinstance(plan, ToMePlan)
            else condition_language_input(model, inputs, features, plan)
        )


def tome_flop_mapping():
    """Count floating scatter additions too; integer matching/indexing excluded."""
    from .qwen_mesh_token_drop_performance import arithmetic_flop_mapping

    def scatter(source, dim, index, values, *, out_val):
        return values.numel() if values.is_floating_point() else 0

    scatter._get_raw = True
    return {**arithmetic_flop_mapping(), torch.ops.aten.scatter_add: scatter}
