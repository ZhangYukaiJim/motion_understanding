"""Isolated background-anchor interventions; historical drop remains unchanged."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from .qwen_mesh_token_drop import MeshTokenSelection, selected_vision_features


METHODS = {
    "first1": ("first", 1, False),
    "first4": ("first", 4, False),
    "random4": ("random", 4, False),
    "sink4": ("sink", 4, False),
    "sink16": ("sink", 16, False),
    "sink4_mass": ("sink", 4, True),
    "late_mesh": ("none", 0, False),
    "late_sink4": ("sink", 4, False),
}

PROTOCOL = {
    "stage": "before vision block zero unless prefixed late_; late_ runs the complete native encoder and prunes only merged LM features",
    "anchors": "original complete 2x2 background groups, never pooled or moved; foreground and all text positions preserved",
    "sink_score": "native block-zero foreground-group queries, FP32 softmax of rotated BF16 Q/K, mean heads/queries, sum four key slots",
    "blank_queries": "all queries when the original frame is entirely black",
    "random": "SHA256 sequence/frame seed; NumPy PCG64, no label or response use",
    "mass": "vision-only log(background group count / retained background group count) key bias on each retained background slot; representative values are unmodified, so this is a multiplicity approximation, not exact attention preservation",
    "language": "unmodified hybrid Qwen LM; original surviving M-RoPE and text tokens, compact cache indices",
}


def selection_with_anchors(dense, method, scores=None, *, sequence_id=""):
    if method not in METHODS:
        raise ValueError(f"Unknown sink intervention: {method}")
    policy, budget, mass = METHODS[method]
    keep = dense.group_mesh.clone()
    sizes = torch.ones_like(keep, dtype=torch.float32)
    offset = 0
    receipt = []
    for frame, length in enumerate(dense.raw_lengths):
        n = length // 4
        background = (~dense.group_mesh[offset : offset + n]).nonzero().flatten()
        k = min(budget, len(background))
        if policy == "sink" and k:
            if scores is None or scores.shape != keep.shape:
                raise ValueError("Native first-layer score inventory differs")
            rank = torch.argsort(
                scores[offset + background], descending=True, stable=True
            )
            chosen = background[rank[:k]]
        elif policy == "random" and k:
            seed = int.from_bytes(
                hashlib.sha256(
                    f"{sequence_id}:{frame}:sink-control-v1".encode()
                ).digest()[:8],
                "little",
            )
            indices = np.random.default_rng(seed).choice(
                len(background), size=k, replace=False
            )
            chosen = background[torch.as_tensor(indices, device=background.device)]
        else:
            chosen = background[:k]
        keep[offset + chosen] = True
        if mass and k:
            sizes[offset + chosen] = len(background) / k
        receipt.append(
            {
                "frame": frame,
                "background_total": len(background),
                "retained_background_indices": sorted(chosen.tolist()),
            }
        )
        offset += n
    patches = keep.repeat_interleave(4)
    lengths = [int(x.sum()) for x in patches.split(dense.raw_lengths)]
    plan = MeshTokenSelection(
        patches, keep, dense.raw_lengths, lengths, dense.group_mesh
    )
    if (dense.group_mesh & ~keep).any():
        raise ValueError("A foreground group was removed")
    return plan, sizes[keep].repeat_interleave(4), receipt


@torch.inference_mode()
def anchor_vision_features(vision, pixels, grid, plan, sizes=None):
    if sizes is None or not (sizes > 1).any():
        return selected_vision_features(vision, pixels, grid, plan)
    hidden = (vision.patch_embed(pixels) + vision.fast_pos_embed_interpolate(grid))[
        plan.patch_keep
    ]
    angles = vision.rot_pos_emb(grid)[plan.patch_keep]
    angles = torch.cat((angles, angles), -1)
    positions = (angles.cos(), angles.sin())
    for block in vision.blocks:
        hidden = hidden + mass_attention(
            block.attn, block.norm1(hidden), positions, plan.kept_lengths, sizes
        )
        hidden = hidden + block.mlp(block.norm2(hidden))
    return vision.merger(hidden)


def mass_attention(attn, hidden, positions, lengths, sizes):
    """Native SDPA with multiplicity bias; unity uses native mask=None dispatch."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision

    q, k, v = (
        attn.qkv(hidden)
        .reshape(len(hidden), 3, attn.num_heads, -1)
        .permute(1, 0, 2, 3)
        .unbind(0)
    )
    q, k = apply_rotary_pos_emb_vision(q, k, *positions)
    splits = [x.transpose(0, 1)[None].split(lengths, dim=2) for x in (q, k, v)]
    outputs = []
    for qp, kp, vp, size in zip(*splits, sizes.split(lengths)):
        bias = (
            None
            if bool((size == 1).all())
            else size.log().to(q.dtype)[None, None, None, :]
        )
        outputs.append(
            F.scaled_dot_product_attention(
                qp, kp, vp, attn_mask=bias, dropout_p=0.0, scale=attn.scaling
            ).transpose(1, 2)
        )
    return attn.proj(torch.cat(outputs, dim=1).reshape(len(hidden), -1).contiguous())


def received_attention(q, k, foreground, *, scale, chunk=64):
    """[heads,tokens,width] -> group score, head diagnostics (no dense NxN save)."""
    query_indices = foreground.nonzero().flatten()
    if not len(query_indices):
        query_indices = torch.arange(q.shape[1], device=q.device)
    total = torch.zeros(q.shape[:2], dtype=torch.float32, device=q.device)
    for part in query_indices.split(chunk):
        probs = (q[:, part].float() @ k.float().transpose(-1, -2) * scale).softmax(-1)
        total += probs.sum(1)
    per_head = total / len(query_indices)
    score = per_head.mean(0).reshape(-1, 4).sum(-1)
    return score, per_head.reshape(q.shape[0], -1, 4).sum(-1)


class VisionSinkProbe:
    """Read-only hooks use the exact normalized hidden input and rotary positions."""

    def __init__(self, vision, dense, layers=(0,)):
        self.vision, self.dense, self.layers = vision, dense, layers
        self.handles, self.scores, self.rows = [], {}, []

    def __enter__(self):
        for layer in self.layers:
            self.handles.append(
                self.vision.blocks[layer].attn.register_forward_pre_hook(
                    self._hook(layer), with_kwargs=True
                )
            )
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()

    def _hook(self, layer):
        def capture(attn, args, kwargs):
            from transformers.models.qwen3_5.modeling_qwen3_5 import (
                apply_rotary_pos_emb_vision,
            )

            hidden = args[0] if args else kwargs["hidden_states"]
            q, k, _ = (
                attn.qkv(hidden)
                .reshape(len(hidden), 3, attn.num_heads, -1)
                .permute(1, 0, 2, 3)
                .unbind(0)
            )
            q, k = apply_rotary_pos_emb_vision(q, k, *kwargs["position_embeddings"])
            offset, score_parts = 0, []
            for frame, length in enumerate(self.dense.raw_lengths):
                mesh = self.dense.group_mesh[offset // 4 : (offset + length) // 4]
                score, heads = received_attention(
                    q[offset : offset + length].transpose(0, 1),
                    k[offset : offset + length].transpose(0, 1),
                    mesh.repeat_interleave(4),
                    scale=attn.scaling,
                )
                bg = (~mesh).nonzero().flatten()
                rank = bg[torch.argsort(score[bg], descending=True, stable=True)]
                top = rank[: min(4, len(rank))]
                bg_mass = float(score[bg].sum())
                uniform_mass = min(4, len(bg)) / len(mesh)
                self.rows.append(
                    {
                        "layer": layer,
                        "frame": frame,
                        "groups": len(mesh),
                        "foreground_groups": int(mesh.sum()),
                        "background_mass_from_mesh_queries": bg_mass,
                        "top4_background_mass": float(score[top].sum()),
                        "top4_uniform_mass": uniform_mass,
                        "top4_background_indices": top.tolist(),
                        "per_head_top4_background_mass": heads[:, top].sum(-1).tolist(),
                        "normalization_max_error": float(
                            (heads.sum(-1) - 1).abs().max()
                        ),
                        "blank": not bool(mesh.any()),
                    }
                )
                score_parts.append(score)
                offset += length
            self.scores[layer] = torch.cat(score_parts)

        return capture


@torch.inference_mode()
def first_layer_sink_scores(vision, pixels, grid, dense):
    hidden = vision.blocks[0].norm1(
        vision.patch_embed(pixels) + vision.fast_pos_embed_interpolate(grid)
    )
    angles = vision.rot_pos_emb(grid)
    angles = torch.cat((angles, angles), -1)
    probe = VisionSinkProbe(vision, dense)
    probe._hook(0)(
        vision.blocks[0].attn,
        (hidden,),
        {"position_embeddings": (angles.cos(), angles.sin())},
    )
    return probe.scores[0], probe.rows


class LanguageSinkProbe:
    """Last 16 prompt queries in full-attention LM blocks; excludes DeltaNet."""

    def __init__(self, model, retained_ids, group_mesh):
        self.model, self.ids, self.mesh = model, retained_ids, group_mesh
        self.rows, self.handles = [], []

    def __enter__(self):
        for layer in self.model.model.language_model.layers:
            if hasattr(layer, "self_attn"):
                self.handles.append(
                    layer.self_attn.register_forward_pre_hook(
                        self.capture, with_kwargs=True
                    )
                )
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()

    def capture(self, attn, args, kwargs):
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

        hidden = args[0] if args else kwargs["hidden_states"]
        b, n, _ = hidden.shape
        q, _ = torch.chunk(attn.q_proj(hidden).view(b, n, -1, attn.head_dim * 2), 2, -1)
        q = attn.q_norm(q).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(hidden).view(b, n, -1, attn.head_dim)).transpose(
            1, 2
        )
        q, k = apply_rotary_pos_emb(q, k, *kwargs["position_embeddings"])
        k = k.repeat_interleave(attn.num_key_value_groups, dim=1)
        count = min(16, n)
        logits = q[:, :, -count:].float() @ k.float().transpose(-1, -2) * attn.scaling
        causal = (
            torch.arange(n, device=q.device)[None, :]
            > torch.arange(n - count, n, device=q.device)[:, None]
        )
        probs = logits.masked_fill(causal, float("-inf")).softmax(-1).mean((0, 2))
        visual = (self.ids[0] == self.model.config.image_token_id).nonzero().flatten()
        if len(visual) != len(self.mesh):
            raise ValueError("LM attention/visual token inventory differs")
        bg = visual[~self.mesh]
        rank = bg[torch.argsort(probs.mean(0)[bg], descending=True, stable=True)]
        self.rows.append(
            {
                "layer": attn.layer_idx,
                "queries": count,
                "tokens": n,
                "background_tokens": len(bg),
                "foreground_tokens": int(self.mesh.sum()),
                "background_attention_mass": float(probs[:, bg].sum(-1).mean()),
                "foreground_attention_mass": float(
                    probs[:, visual[self.mesh]].sum(-1).mean()
                ),
                "top4_background_mass": float(probs[:, rank[:4]].sum(-1).mean()),
                "top4_background_positions": rank[:4].tolist(),
                "first_token_mass": float(probs[:, 0].mean()),
                "per_head_background_mass": probs[:, bg].sum(-1).tolist(),
            }
        )
