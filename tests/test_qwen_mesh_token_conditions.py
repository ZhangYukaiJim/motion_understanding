"""Mass conservation, positional contracts, native parity and tight mesh crops."""

from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from motion_understanding.inference.qwen_mesh_token_conditions import (
    crop_mesh_images,
    select_background_merge,
    pool_groups,
    merged_vision_features,
    build_merged_language_input,
    proportional_vision_attention,
)


def fixture_pixels():
    pixels = torch.full((32, 24), -1.0)
    pixels[5, 0] = -0.9999
    return pixels, torch.tensor([[1, 4, 4], [1, 4, 4]])


def test_background_mass_and_blank_frames_preserve_all_mesh_and_frame_order():
    pixels, grid = fixture_pixels()
    plan = select_background_merge(pixels, grid, patch=2)
    assert plan.selection.kept_lengths == [8, 4]
    assert plan.counts()["mesh_groups_omitted"] == 0
    assert plan.counts()["background_groups_per_frame"] == [3, 4]
    assert plan.counts()["language_visual_tokens_kept"] == 3
    assert plan.counts()["vision_token_mass"] == 32
    values = torch.arange(32 * 2).reshape(32, 2).float()
    pooled = pool_groups(values, plan)
    torch.testing.assert_close(pooled[4:8], values[4:8], rtol=0, atol=0)
    torch.testing.assert_close(pooled[:4], values.reshape(8, 4, 2)[[0, 2, 3]].mean(0))
    torch.testing.assert_close(pooled[-4:], values.reshape(8, 4, 2)[4:].mean(0))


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


def test_merge_all_foreground_matches_native_and_blank_frame_is_finite():
    vision = tiny_vision()
    pixels, grid = fixture_pixels()
    foreground = torch.zeros_like(pixels)
    plan = select_background_merge(foreground, grid, patch=2)
    expected = vision(foreground, grid_thw=grid).pooler_output
    actual = merged_vision_features(vision, foreground, grid, plan)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    plan = select_background_merge(pixels, grid, patch=2)
    output = merged_vision_features(vision, pixels, grid, plan)
    assert output.shape == (3, 32) and torch.isfinite(output).all()


def test_proportional_attention_equals_repeated_identical_keys():
    vision = tiny_vision()
    attn = vision.blocks[0].attn
    hidden = torch.randn(3, 32)
    sizes = torch.tensor([1.0, 4.0, 2.0])
    positions = (torch.ones(3, 8), torch.zeros(3, 8))
    actual = proportional_vision_attention(attn, hidden, positions, [3], sizes)
    q, k, v = attn.qkv(hidden).reshape(3, 3, 4, 8).permute(1, 2, 0, 3)
    repeats = sizes.long()
    expected = F.scaled_dot_product_attention(
        q[None],
        k.repeat_interleave(repeats, dim=1)[None],
        v.repeat_interleave(repeats, dim=1)[None],
        scale=attn.scaling,
    )
    expected = attn.proj(expected.transpose(1, 2).reshape(3, 32))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_merge_preserves_text_foreground_and_uses_background_centroid():
    pixels, grid = fixture_pixels()
    plan = select_background_merge(pixels, grid, patch=2)
    ids = torch.tensor([[1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 3]])
    native = torch.arange(11)[None, None].expand(3, 1, -1).clone()
    native[1] += 100
    embedding = torch.nn.Embedding(20, 4)
    model = SimpleNamespace(
        config=SimpleNamespace(image_token_id=9),
        get_input_embeddings=lambda: embedding,
        model=SimpleNamespace(get_rope_index=lambda *args, **kwargs: (native, None)),
    )
    inputs = {
        "input_ids": ids,
        "image_grid_thw": grid,
        "attention_mask": torch.ones_like(ids),
        "mm_token_type_ids": torch.zeros_like(ids),
    }
    prepared, next_pos, keep = build_merged_language_input(
        model, inputs, torch.randn(3, 4), plan
    )
    expected = native[:, :, keep].float()
    expected[:, 0, 1] = native[:, 0, [1, 3, 4]].float().mean(-1)
    expected[:, 0, 4] = native[:, 0, [6, 7, 8, 9]].float().mean(-1)
    torch.testing.assert_close(prepared["position_ids"][1:], expected, rtol=0, atol=0)
    assert next_pos == int(native.max()) + 1


def test_crop_union_antialias_border_and_blank_frames():
    first = np.zeros((20, 30, 3), dtype=np.uint8)
    first[0, 2] = 1
    first[12, 29] = 200
    second = np.zeros((20, 30, 3), dtype=np.uint8)
    second[8:12, 5:8] = 100
    images = [
        Image.fromarray(first),
        Image.fromarray(second),
        Image.new("RGB", (30, 20)),
    ]
    cropped, metadata = crop_mesh_images(images)
    assert [image.size for image in cropped] == [(28, 13), (3, 4), (30, 20)]
    assert metadata[-1]["blank"]
    np.testing.assert_array_equal(np.asarray(cropped[0]), first[:13, 2:30])
    assert sum(np.asarray(image).sum() for image in cropped) == sum(
        np.asarray(image).sum() for image in images
    )
