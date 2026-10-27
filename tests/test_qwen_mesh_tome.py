"""Progressive matching, source mass, native merger slots and positional parity."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from motion_understanding.inference.qwen_mesh_tome import (
    FrameState,
    _attention,
    _scatter_add,
    bipartite_matching,
    prepare_tome,
    tome_flop_mapping,
    tome_language_input,
    tome_vision_features,
)
from torch.nn import functional as F


def test_pooling_enforces_determinism_and_restores_process_setting(monkeypatch):
    calls = []
    original = torch.Tensor.scatter_add

    def probe(source, dim, index, values):
        calls.append(torch.are_deterministic_algorithms_enabled())
        return original(source, dim, index, values)

    monkeypatch.setattr(torch.Tensor, "scatter_add", probe)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False, warn_only=True)
        result = _scatter_add(torch.zeros(2), 0, torch.tensor([0, 0, 1]), torch.ones(3))
        assert result.tolist() == [2, 1]
        assert calls == [True]
        assert not torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def tiny_vision():
    from transformers import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    config = Qwen3_5VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        depth=2,
        out_hidden_size=32,
        patch_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        spatial_merge_size=2,
    )
    config._attn_implementation = "sdpa"
    return Qwen3_5VisionModel(config).eval()


def test_bipartite_edges_match_paper_algorithm_without_ties():
    torch.manual_seed(73)
    metric = torch.randn(2, 9, 5)
    normalized = metric / metric.norm(dim=-1, keepdim=True)
    best, target = (normalized[:, ::2] @ normalized[:, 1::2].transpose(-1, -2)).max(-1)
    order = best.argsort(-1, descending=True)
    plan = bipartite_matching(metric, 3)
    assert plan.retained.shape == (2, 6)
    for batch in range(2):
        assert plan.retained[batch].tolist() == [
            *(2 * order[batch, 3:]).tolist(),
            1,
            3,
            5,
            7,
        ]
        for source in order[batch, :3]:
            assert plan.mapping[batch, 2 * source] == 2 + target[batch, source]


def test_slot_weighting_and_repeated_merges_conserve_mass_and_original_assignment():
    angles = torch.arange(4 * 4 * 2).reshape(1, 4, 4, 2).float()
    state = FrameState(
        angles.clone(), torch.ones(1, 4), torch.arange(4)[None], torch.arange(4)[None]
    )
    hidden = angles + 100
    # Both even sources select destination group 1; one unmerged source remains.
    metric = torch.tensor([[[1.0, 0], [1.0, 0], [0.9, 0.1], [0.0, 1]]])
    first = state.merge(hidden, metric, 1)
    second = state.merge(first, torch.ones(1, 3, 2), 10)
    second = state.sort(second)
    assert second.shape == (1, 2, 4, 2)
    assert int(state.masses.sum()) == 4
    for group in range(2):
        sources = state.assignment[0] == group
        torch.testing.assert_close(second[0, group], hidden[0, sources].mean(0))
        torch.testing.assert_close(state.angles[0, group], angles[0, sources].mean(0))
        assert state.masses[0, group] == sources.sum()
    assert len(set(state.anchors.flatten().tolist())) == 2


def test_zero_metrics_ties_clamp_and_zero_merge():
    metric = torch.zeros(1, 5, 3)
    match = bipartite_matching(metric, 999)
    assert match.retained.tolist() == [[4, 1, 3]]
    assert match.mapping.tolist() == [[1, 1, 1, 2, 0]]
    one = bipartite_matching(torch.zeros(1, 1, 3), 100)
    assert one.mapping.tolist() == [[0]]
    identity = bipartite_matching(metric, 0)
    assert identity.mapping.tolist() == [list(range(5))]
    with pytest.raises(ValueError):
        bipartite_matching(metric, -1)


def test_real_tiny_native_zero_parity_and_frame_isolation_with_blank_image():
    torch.manual_seed(7)
    vision = tiny_vision()
    pixels = torch.rand(32, 24) * 2 - 1
    pixels[16:] = -1  # Entirely black second image, retained without exclusion.
    grid = torch.tensor([[1, 4, 4], [1, 4, 4]])
    zero = prepare_tome(vision, pixels, grid, 0)
    native = vision(pixels, grid_thw=grid).pooler_output
    torch.testing.assert_close(
        tome_vision_features(vision, pixels, grid, zero), native, rtol=0, atol=0
    )
    plan = prepare_tome(vision, pixels, grid, 1)
    features = tome_vision_features(vision, pixels, grid, plan)
    assert features.shape == (4, 32) and torch.isfinite(features).all()
    assert plan.layer_groups == [[3, 3], [2, 2]]
    counts = plan.counts()
    assert counts["vision_token_mass"] == 32
    assert counts["frame_group_mass"] == [4, 4]
    assert "mesh_groups_omitted" not in counts
    other = pixels.clone()
    other[:16] = 0
    other_plan = prepare_tome(vision, other, grid, 1)
    other_features = tome_vision_features(vision, other, grid, other_plan)
    torch.testing.assert_close(features[2:], other_features[2:], rtol=0, atol=0)
    with pytest.raises(ValueError, match="fresh"):
        tome_vision_features(vision, pixels, grid, plan)


def test_language_centroids_original_text_positions_and_zero_parity():
    vision = tiny_vision()
    pixels, grid = torch.zeros(32, 24), torch.tensor([[1, 4, 4], [1, 4, 4]])
    plan = prepare_tome(vision, pixels, grid, 1)
    features = tome_vision_features(vision, pixels, grid, plan)
    ids = torch.tensor([[1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 3]])
    native = torch.arange(11)[None, None].expand(3, 1, -1).clone()
    native[1] += 100
    embeddings = torch.nn.Embedding(20, 32)
    model = SimpleNamespace(
        config=SimpleNamespace(image_token_id=9),
        get_input_embeddings=lambda: embeddings,
        model=SimpleNamespace(get_rope_index=lambda *a, **k: (native, None)),
    )
    inputs = {
        "input_ids": ids,
        "image_grid_thw": grid,
        "attention_mask": torch.ones_like(ids),
        "mm_token_type_ids": torch.zeros_like(ids),
    }
    prepared, next_position, keep = tome_language_input(model, inputs, features, plan)
    visual = ids[0] == 9
    text = ~visual[keep]
    torch.testing.assert_close(
        prepared["position_ids"][1:, 0, text],
        native[:, 0, ~visual].float(),
        rtol=0,
        atol=0,
    )
    expected = []
    for positions, frame in zip(native[:, 0, visual].T.split(4), plan.frames):
        for group in range(2):
            expected.append(positions[frame.assignment[0] == group].float().mean(0))
    torch.testing.assert_close(
        prepared["position_ids"][1:, 0, ~text], torch.stack(expected).T
    )
    assert next_position == int(native.max()) + 1
    assert prepared["position_ids"][0, 0].tolist() == list(range(7))
    torch.testing.assert_close(
        prepared["inputs_embeds"][0, ~text], features, rtol=0, atol=0
    )


def test_flop_counter_counts_matching_matmul_and_float_pool_scatter():
    metric = torch.randn(1, 6, 3)
    values = torch.randn(1, 6, 4, 2)
    with FlopCounterMode(display=False, custom_mapping=tome_flop_mapping()) as counter:
        match = bipartite_matching(metric, 2)
        masses = torch.ones(1, 6)
        match.mean(values, masses, match.sum(masses))
    operators = counter.get_flop_counts()["Global"]
    assert operators[torch.ops.aten.bmm] == 2 * 3 * 3 * 3
    assert operators[torch.ops.aten.scatter_add] == 6 + 48


def test_custom_attention_exact_native_dispatch_and_key_metric():
    vision = tiny_vision()
    hidden = torch.randn(32, 32)
    grid = torch.tensor([[1, 4, 4], [1, 4, 4]])
    angles = vision.rot_pos_emb(grid)
    positions = torch.cat((angles, angles), -1)
    attn = vision.blocks[0].attn
    states = [
        FrameState(
            a.reshape(1, 4, 4, -1),
            torch.ones(1, 4),
            torch.arange(4)[None],
            torch.arange(4)[None],
        )
        for a in angles.split(16)
    ]
    actual, metric = _attention(attn, hidden, angles, [16, 16], states, False)
    expected = attn(
        hidden,
        cu_seqlens=torch.tensor([0, 16, 32], dtype=torch.int32),
        position_embeddings=(positions.cos(), positions.sin()),
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    native_k = attn.qkv(hidden).reshape(32, 3, 4, 8)[:, 1]
    torch.testing.assert_close(
        metric, native_k.mean(1).reshape(8, 4, 8).mean(1), rtol=0, atol=0
    )


def test_proportional_attention_equals_source_mass_repeated_key_slots():
    vision = tiny_vision()
    attn = vision.blocks[0].attn
    hidden = torch.randn(12, 32)
    angles = torch.zeros(12, 4)
    masses = torch.tensor([[1.0, 3.0, 2.0]])
    frame = FrameState(
        angles.reshape(1, 3, 4, 4), masses, torch.arange(3)[None], torch.arange(3)[None]
    )
    actual, _ = _attention(attn, hidden, angles, [12], [frame], True)
    q, k, v = attn.qkv(hidden).reshape(12, 3, 4, 8).permute(1, 2, 0, 3)
    repeats = masses.flatten().long().repeat_interleave(4)
    expected = F.scaled_dot_product_attention(
        q[None],
        k.repeat_interleave(repeats, 1)[None],
        v.repeat_interleave(repeats, 1)[None],
        scale=attn.scaling,
    )
    expected = attn.proj(expected.transpose(1, 2).reshape(12, 32))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
