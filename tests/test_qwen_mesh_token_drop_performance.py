"""Validate FLOP coverage of unfused recurrences and matched decode budgets."""

from types import SimpleNamespace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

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


def test_single_gpu_request_only_syncs_and_reads_memory_on_selected_gpu(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    spec = spec_from_file_location(
        "benchmark_selected_gpu_test",
        Path(__file__).parents[1] / "scripts/benchmark_ntu_mesh_token_conditions.py",
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    for operation in (
        "synchronize",
        "reset_peak_memory_stats",
        "max_memory_allocated",
        "max_memory_reserved",
    ):

        def cuda_call(gpu, op=operation):
            assert gpu == 1
            calls.append((op, gpu))
            return 2**30

        monkeypatch.setattr(torch.cuda, operation, cuda_call)
    hidden = torch.zeros(1)
    vision = SimpleNamespace(parameters=lambda: iter([hidden]))

    class Model:
        model = SimpleNamespace(visual=vision)
        generation_config = SimpleNamespace(eos_token_id=1)

        def get_input_embeddings(self):
            return SimpleNamespace(weight=hidden)

        def __call__(self, **kwargs):
            return SimpleNamespace(
                logits=torch.tensor([[[0.0, 1.0]]]), past_key_values=None
            )

    class Processor:
        def apply_chat_template(self, *a, **k):
            return "test"

        def __call__(self, **kwargs):
            return {
                "pixel_values": torch.zeros(4, 24),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            }

    plan = SimpleNamespace(counts=lambda: {"language_visual_tokens_kept": 1})
    adapter = SimpleNamespace(
        prepare=lambda *a: plan,
        vision=lambda *a: torch.zeros(1, 2),
        language=lambda *a: (
            {"inputs_embeds": torch.zeros(1, 3, 2)},
            20,
            torch.ones(3, dtype=torch.bool),
        ),
    )
    record = module.request(
        Model(),
        Processor(),
        [object()],
        "prompt",
        "full",
        mode="direct_eos",
        budget=2,
        adapter=adapter,
        gpus=(1,),
    )
    assert record["gpu_indices"] == [1]
    assert record["peak_allocated_gib_per_gpu"] == [1.0]
    assert record["peak_reserved_gib_per_gpu"] == [1.0]
    assert {gpu for op, gpu in calls} == {1}


def test_summary_uses_single_gpu_peak_array_instead_of_assuming_two_gpus(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    spec = spec_from_file_location(
        "benchmark_single_gpu_summary_test",
        Path(__file__).parents[1] / "scripts/benchmark_ntu_mesh_token_conditions.py",
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    records = []
    for condition, seconds, peak in (("full", 2.0, 20.0), ("tome_r1", 1.5, 19.0)):
        for kind in ("measured", "flops"):
            record = {
                "condition": condition,
                "mode": "fixed_64",
                "kind": kind,
                "sequence_id": "clip",
                "times_seconds": {
                    **{phase: seconds / 5 for phase in module.PHASES},
                    "model_total": seconds,
                    "decoded_images_to_output": seconds + 0.1,
                },
                "peak_allocated_gib_per_gpu": [peak],
                "decode_tokens_per_second": 50.0,
                "generated_tokens": 64,
                "language_prefix_length": 100,
                "token_counts": {"language_visual_tokens_kept": 20},
                "flops_total": 100.0,
                "flops_by_phase": {phase: 20.0 for phase in module.PHASES},
            }
            records.append(record)
    result = module.summarize(
        records, [17.5], conditions=("full", "tome_r1"), modes=("fixed_64",)
    )
    assert (
        result["modes"]["fixed_64"]["conditions"]["full"][
            "mean_sum_per_gpu_peak_allocated_gib"
        ]
        == 20.0
    )
    assert result["modes"]["fixed_64"]["comparison"]["tome_r1"][
        "model_throughput_ratio"
    ] == pytest.approx(4 / 3)
    tome_only = module.summarize(
        [r for r in records if r["condition"] == "tome_r1"],
        [17.5],
        conditions=("tome_r1",),
        modes=("fixed_64",),
    )
    assert tome_only["modes"]["fixed_64"]["comparison"] == {}
    assert set(tome_only["modes"]["fixed_64"]["conditions"]) == {"tome_r1"}
