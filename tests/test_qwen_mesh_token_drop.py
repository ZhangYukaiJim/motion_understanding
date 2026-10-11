"""Pruning layout, dense parity, and downstream positional contracts."""

from types import SimpleNamespace

import pytest
import torch

from motion_understanding.inference.qwen_mesh_token_drop import (
    select_mesh_groups,
    selected_vision_features,
    build_selected_language_input,
)


def fixture_pixels():
    # Two images, each 4x4 raw patches = four native merger groups.
    pixels = torch.full((32, 3 * 2 * 2 * 2), -1.0)
    pixels[5, 0] = -0.9999
    pixels[18, 0] = 0.0
    grid = torch.tensor([[1, 4, 4], [1, 4, 4]])
    return pixels, grid


def test_group_selection_preserves_every_mesh_boundary_pixel_and_frame():
    pixels, grid = fixture_pixels()
    selected = select_mesh_groups(pixels, grid, patch=2)
    assert selected.kept_lengths == [4, 4]
    assert selected.merged_keep.tolist() == [
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    assert selected.patch_keep[4:8].all() and selected.patch_keep[16:20].all()
    assert selected.counts()["mesh_groups_omitted"] == 0
    assert selected.counts()["language_visual_tokens_kept"] == 2


def test_all_keep_vision_matches_native_and_sparse_groups_stay_packed():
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
    config._attn_implementation = "eager"
    vision = Qwen3_5VisionModel(config).eval()
    pixels, grid = fixture_pixels()
    dense = select_mesh_groups(pixels, grid, patch=2, drop=False)
    expected = vision(pixels, grid_thw=grid).pooler_output
    actual = selected_vision_features(vision, pixels, grid, dense)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    sparse = select_mesh_groups(pixels, grid, patch=2)
    output = selected_vision_features(vision, pixels, grid, sparse)
    assert output.shape == (2, 32) and torch.isfinite(output).all()


def test_sparse_language_input_keeps_text_and_original_spatial_coordinates():
    pixels, grid = fixture_pixels()
    selection = select_mesh_groups(pixels, grid, patch=2)
    ids = torch.tensor([[1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 3]])
    original_positions = torch.arange(11)[None, None].expand(3, 1, -1).clone()
    original_positions[1] += 100
    embedding = torch.nn.Embedding(20, 4)
    model = SimpleNamespace(
        config=SimpleNamespace(image_token_id=9),
        get_input_embeddings=lambda: embedding,
        model=SimpleNamespace(
            get_rope_index=lambda *args, **kwargs: (original_positions, None)
        ),
    )
    inputs = {
        "input_ids": ids,
        "image_grid_thw": grid,
        "attention_mask": torch.ones_like(ids),
        "mm_token_type_ids": (ids == 9).long(),
    }
    features = torch.tensor([[3.0, 4.0, 5.0, 6.0], [7.0, 8.0, 9.0, 10.0]])
    prepared, next_pos, keep = build_selected_language_input(
        model, inputs, features, selection
    )
    assert keep.nonzero().flatten().tolist() == [0, 2, 5, 6, 10]
    torch.testing.assert_close(
        prepared["position_ids"][1:], original_positions[:, :, keep]
    )
    torch.testing.assert_close(prepared["position_ids"][0, 0], torch.arange(5))
    torch.testing.assert_close(prepared["inputs_embeds"][0, [1, 3]], features)
    assert next_pos == 111


def test_empty_frame_and_inconsistent_grid_fail():
    pixels, grid = fixture_pixels()
    pixels[:16] = -1
    with pytest.raises(ValueError, match="lose every"):
        select_mesh_groups(pixels, grid, patch=2)
    with pytest.raises(ValueError, match="inventory"):
        select_mesh_groups(pixels[:-1], grid, patch=2)
