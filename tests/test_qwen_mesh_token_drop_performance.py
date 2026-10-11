"""Validate FLOP coverage of unfused recurrences and matched decode budgets."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from motion_understanding.inference.qwen_mesh_token_drop_performance import (
    arithmetic_flop_mapping,
    decode_after_prefill,
    dense_sdpa_flops,
)


def test_counter_covers_matrix_and_floating_recurrence_arithmetic():
    a, b = torch.ones(2, 3), torch.ones(3, 4)
    with FlopCounterMode(
        display=False, custom_mapping=arithmetic_flop_mapping()
    ) as counter:
        result = a @ b  # 2*2*3*4 = 48
        result = result * 2  # 8
        result = result + 1  # 8
        result.sum(dim=-1)  # 2*(4-1) = 6
        torch.ones(8, dtype=torch.long) + 1  # integer indexing is not floating work
    assert counter.get_total_flops() == 70


def test_dense_attention_flops_accounts_for_all_query_heads_in_gqa():
    assert dense_sdpa_flops((1, 16, 5, 8), (1, 4, 7, 8), (1, 4, 7, 8)) == 17920


@pytest.mark.parametrize(
    "stop_at_eos,expected,calls", [(True, [1, 2], 1), (False, [1, 2, 3, 4], 3)]
)
def test_prefill_and_decode_generate_no_unused_forward(stop_at_eos, expected, calls):
    def output(token):
        logits = torch.zeros(1, 1, 8)
        logits[0, 0, token] = 1
        return SimpleNamespace(logits=logits, past_key_values="cache")

    class Model:
        generation_config = SimpleNamespace(eos_token_id=2)
        invocations = []

        def __call__(self, **kwargs):
            self.invocations.append(kwargs)
            return output(len(self.invocations) + 1)

    model = Model()
    result = decode_after_prefill(
        model, output(1), 10, 100, budget=4, stop_at_eos=stop_at_eos
    )
    assert result == expected and len(model.invocations) == calls
    for step, kwargs in enumerate(model.invocations):
        assert (
            kwargs["position_ids"][:, 0, 0].tolist() == [10 + step] + [100 + step] * 3
        )
        assert kwargs["attention_mask"].shape == (1, 11 + step)


def test_invalid_decode_budget_fails_before_forward():
    with pytest.raises(ValueError, match="positive"):
        decode_after_prefill(None, None, 0, 0, budget=0, stop_at_eos=False)
