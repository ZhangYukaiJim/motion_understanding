"""Matched decode and arithmetic-count helpers for the Qwen mesh diagnostic."""

from __future__ import annotations

import torch
from math import prod
from torch.utils._pytree import tree_leaves


@torch.inference_mode()
def decode_after_prefill(
    model, output, length, next_spatial_position, *, budget, stop_at_eos
):
    """The prefill supplies token one; N outputs require only N-1 cached calls."""
    if budget < 1:
        raise ValueError("Output budget must be positive")
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    ids = []
    for step in range(budget):
        token = output.logits[:, -1].argmax(-1, keepdim=True)
        ids.append(int(token))
        if (stop_at_eos and ids[-1] in eos_ids) or len(ids) == budget:
            break
        positions = torch.full(
            (4, 1, 1),
            next_spatial_position + step,
            device=token.device,
            dtype=torch.long,
        )
        positions[0] = length + step
        output = model(
            input_ids=token,
            position_ids=positions,
            attention_mask=torch.ones(
                (1, length + step + 1), device=token.device, dtype=torch.long
            ),
            past_key_values=output.past_key_values,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
    return ids


def _floating_elements(value):
    return sum(
        item.numel()
        for item in tree_leaves(value)
        if isinstance(item, torch.Tensor) and item.is_floating_point()
    )


def _pointwise(*args, out_val, **kwargs):
    return _floating_elements(out_val)


def _sum(source, *args, out_val, **kwargs):
    if not source.is_floating_point():
        return 0
    return max(0, source.numel() - _floating_elements(out_val))


def _mean(source, *args, out_val, **kwargs):
    if not source.is_floating_point():
        return 0
    return source.numel()  # N-M additions plus M divisions.


def dense_sdpa_flops(query_shape, key_shape, value_shape, *args, **kwargs):
    """Dense QK+AV, including grouped-query SDPA with fewer KV heads."""
    return (
        2
        * prod(query_shape[:-2])
        * query_shape[-2]
        * key_shape[-2]
        * (query_shape[-1] + value_shape[-1])
    )


for _formula in (_pointwise, _sum, _mean):
    _formula._get_raw = True


def arithmetic_flop_mapping():
    """Extend matrix/conv/SDPA counts to the unfused DeltaNet recurrence.

    Basic float add/sub/mul/div/neg and sum/mean are counted. This is an
    arithmetic estimate, not hardware instructions. Transcendentals, norms,
    activation and softmax kernels, integer/index/memory operations are omitted.
    SDPA follows PyTorch's dense QK+AV convention, including the causal triangle.
    """
    aten = torch.ops.aten
    return {
        **{op: _pointwise for op in (aten.add, aten.sub, aten.mul, aten.div, aten.neg)},
        aten.sum: _sum,
        aten.mean: _mean,
        # Torch 2.6's default formula asserts equal Q/K head counts; Qwen uses GQA.
        aten._scaled_dot_product_flash_attention: dense_sdpa_flops,
        aten._scaled_dot_product_efficient_attention: dense_sdpa_flops,
        aten._scaled_dot_product_cudnn_attention: dense_sdpa_flops,
    }
