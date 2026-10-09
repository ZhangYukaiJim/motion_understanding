"""First-layer attention probes using the VLM's own pretrained vision weights.

Only attention's ancestors are evaluated. No language model, later vision
layers, learned pruning, or random teacher is involved.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def spatial_order(height: int, width: int, merge: int = 1) -> np.ndarray:
    """Native token index -> raster index, including Qwen's merger-block order."""
    if min(height, width, merge) < 1 or height % merge or width % merge:
        raise ValueError("Grid must contain complete spatial merge blocks")
    return (np.arange(height * width).reshape(height // merge, merge, width // merge, merge)
            .transpose(0, 2, 1, 3).reshape(-1))


def rasterize_tokens(values: np.ndarray, height: int, width: int, merge: int = 1) -> np.ndarray:
    if values.shape[-1] != height * width:
        raise ValueError("Token count does not match spatial grid")
    raster = np.empty_like(values)
    raster[..., spatial_order(height, width, merge)] = values
    return raster.reshape(*values.shape[:-1], height, width)


@torch.inference_mode()
def summarize_attention(query: torch.Tensor, key: torch.Tensor, foreground: torch.Tensor,
                        *, chunk: int = 128) -> tuple[torch.Tensor, dict]:
    """Return [all/mesh queries, head, key] distributions without saving Q x K.

    The multiplication, scaling and softmax match HF eager attention, including
    its cast back to the model dtype. Accumulation is FP32. A mesh query is
    weighted by silhouette coverage of its patch (mean over a temporal pair).
    """
    if query.ndim != 3 or key.shape != query.shape or chunk < 1:
        raise ValueError("Expected matching [heads, tokens, head_dim] Q and K")
    heads, tokens, dim = query.shape
    if foreground.shape != (tokens,) or not torch.isfinite(foreground).all():
        raise ValueError("Foreground weights must align with key/query tokens")
    if not torch.all((foreground >= 0) & (foreground <= 1)) or foreground.sum() <= 0:
        raise ValueError("Foreground coverage must be in [0,1] and nonempty")
    incoming = torch.zeros((2, heads, tokens), device=query.device, dtype=torch.float32)
    entropy = torch.zeros((2, heads), device=query.device, dtype=torch.float32)
    maximum_row_error = 0.0
    fg = foreground.to(query.device, torch.float32)
    for start in range(0, tokens, chunk):
        weights = ((query[:, start:start + chunk] @ key.transpose(-1, -2)) * dim ** -0.5)
        weights = weights.softmax(-1, dtype=torch.float32).to(query.dtype).float()
        if not torch.isfinite(weights).all():
            raise ValueError("Nonfinite attention probabilities")
        maximum_row_error = max(maximum_row_error, float((weights.sum(-1) - 1).abs().max()))
        mesh_weights = fg[start:start + chunk]
        incoming[0] += weights.sum(1)
        incoming[1] += (weights * mesh_weights[None, :, None]).sum(1)
        row_entropy = -(weights * weights.clamp_min(1e-30).log()).sum(-1)
        entropy[0] += row_entropy.sum(1)
        entropy[1] += (row_entropy * mesh_weights[None]).sum(1)
    denominator = torch.stack((fg.new_tensor(tokens), fg.sum()))[:, None]
    incoming /= denominator[..., None]
    entropy /= denominator
    tolerance = 0.003 if query.dtype in (torch.bfloat16, torch.float16) else 1e-5
    if maximum_row_error > tolerance or not torch.allclose(
            incoming.sum(-1), torch.ones_like(entropy), atol=tolerance, rtol=0):
        raise ValueError("Attention normalization check failed")
    return incoming.cpu(), {
        "max_row_sum_error": maximum_row_error,
        "mean_query_entropy_over_log_n": (entropy / np.log(tokens)).cpu().tolist(),
        "silhouette_fraction": float(fg.mean()),
        "silhouette_weighted_attention_mass": (incoming.to(fg.device) * fg).sum(-1).cpu().tolist(),
    }


def load_bundle(folder: Path) -> tuple[dict, dict, dict]:
    from safetensors.torch import load_file
    from motion_understanding.utils.mesh_experiment import file_hash

    receipt = json.loads((folder / "export.json").read_text())
    for name, digest in receipt["files"].items():
        if file_hash(folder / name) != digest:
            raise ValueError(f"Export checksum mismatch: {name}")
    state = load_file(folder / "first_layer.safetensors")
    if set(state) != set(receipt["tensors"]):
        raise ValueError("Export tensor inventory mismatch")
    return json.loads((folder / "config.json").read_text()), state, receipt


def load_submodule(module: nn.Module, state: dict, prefix: str, device: str, dtype: torch.dtype):
    selected = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    module.load_state_dict(selected, strict=True)
    return module.to(device=device, dtype=dtype).eval().requires_grad_(False)


class GemmaFirstLayer(nn.Module):
    def __init__(self, folder: Path, device: str, dtype: torch.dtype):
        super().__init__()
        from transformers import SiglipVisionConfig
        from transformers.models.siglip.modeling_siglip import SiglipVisionEmbeddings, SiglipEncoderLayer

        config, state, self.receipt = load_bundle(folder)
        self.config = SiglipVisionConfig(**config["vision_config"])
        self.config._attn_implementation = "eager"
        prefixes = ("vision_tower.vision_model.", "model.vision_tower.vision_model.")
        prefix = next(p for p in prefixes if any(k.startswith(p) for k in state))
        self.embeddings = load_submodule(SiglipVisionEmbeddings(self.config), state,
                                        prefix + "embeddings.", device, dtype)
        self.block = load_submodule(SiglipEncoderLayer(self.config), state,
                                   prefix + "encoder.layers.0.", device, dtype)

    def qkv(self, pixels: torch.Tensor):
        hidden = self.block.layer_norm1(self.embeddings(pixels))
        attention = self.block.self_attn
        shape = (*hidden.shape[:-1], attention.num_heads, attention.head_dim)
        return tuple(projection(hidden).view(shape).transpose(1, 2)
                     for projection in (attention.q_proj, attention.k_proj, attention.v_proj))


class QwenFirstLayer(nn.Module):
    def __init__(self, folder: Path, device: str, dtype: torch.dtype):
        super().__init__()
        from transformers import Qwen3_5VisionConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

        config, state, self.receipt = load_bundle(folder)
        self.config = Qwen3_5VisionConfig(**config["vision_config"])
        # Depth zero avoids initializing unused blocks. Merger is unused as well.
        self.config.depth = 0
        self.config._attn_implementation = "eager"
        self.inputs = Qwen3_5VisionModel(self.config)
        del self.inputs.merger
        load_submodule(self.inputs.patch_embed, state, "model.visual.patch_embed.", device, dtype)
        load_submodule(self.inputs.pos_embed, state, "model.visual.pos_embed.", device, dtype)
        self.inputs.rotary_pos_emb.to(device)  # frequencies remain float32
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionBlock
        self.block = load_submodule(Qwen3_5VisionBlock(self.config), state,
                                   "model.visual.blocks.0.", device, dtype)

    def qkv(self, pixels: torch.Tensor, grid: torch.Tensor):
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision

        hidden = self.inputs.patch_embed(pixels) + self.inputs.fast_pos_embed_interpolate(grid)
        hidden = self.block.norm1(hidden)
        rotary = self.inputs.rot_pos_emb(grid)
        rotary = torch.cat((rotary, rotary), dim=-1)
        q, k, v = (self.block.attn.qkv(hidden)
                   .reshape(len(hidden), 3, self.config.num_heads, -1)
                   .permute(1, 0, 2, 3).unbind(0))
        q, k = apply_rotary_pos_emb_vision(q, k, rotary.cos(), rotary.sin())
        return tuple(x.transpose(0, 1) for x in (q, k, v))


@torch.inference_mode()
def verify_native_qkv(model: nn.Module, pixels: torch.Tensor, expected: tuple,
                      grid: torch.Tensor | None = None) -> dict:
    """Compare every Q/K/V element to the native attention forward dispatch.

    SDPA supplies the discarded output, keeping the probe's memory bounded.
    The temporary interface does not alter weights or native position handling.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from torch.nn import functional as F

    pending = []
    if isinstance(model, GemmaFirstLayer):
        attention = model.block.self_attn
        hidden = model.block.layer_norm1(model.embeddings(pixels))
        pending.append(expected)
        arguments = {"hidden_states": hidden, "attention_mask": None}
    else:
        attention = model.block.attn
        hidden = model.inputs.patch_embed(pixels) + model.inputs.fast_pos_embed_interpolate(grid)
        hidden = model.block.norm1(hidden)
        rotary = model.inputs.rot_pos_emb(grid)
        emb = torch.cat((rotary, rotary), dim=-1)
        lengths = torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0]).tolist()
        offset = 0
        for length in lengths:
            pending.append(tuple(x[:, offset:offset + length].unsqueeze(0) for x in expected))
            offset += length
        arguments = {"hidden_states": hidden,
                     "cu_seqlens": F.pad(torch.tensor(lengths, device=hidden.device,
                                                     dtype=torch.int32).cumsum(0), (1, 0)),
                     "position_embeddings": (emb.cos(), emb.sin())}
    calls = len(pending)

    def capture(module, query, key, value, attention_mask, scaling, **kwargs):
        if module is not attention or not pending:
            raise ValueError("Unexpected attention dispatch")
        for native, probe in zip((query, key, value), pending.pop(0), strict=True):
            torch.testing.assert_close(native, probe, atol=0, rtol=0)
        output = F.scaled_dot_product_attention(query, key, value, attention_mask,
                                                dropout_p=0, scale=scaling)
        return output.transpose(1, 2).contiguous(), None

    name = "mesh_first_layer_qkv_verification"
    original = attention.config._attn_implementation
    ALL_ATTENTION_FUNCTIONS[name] = capture
    try:
        attention.config._attn_implementation = name
        attention(**arguments)
        if pending:
            raise ValueError("Native attention did not visit every temporal segment")
    finally:
        attention.config._attn_implementation = original
        del ALL_ATTENTION_FUNCTIONS[name]
    return {"native_qkv_exact_match": True, "native_attention_segments": calls}
