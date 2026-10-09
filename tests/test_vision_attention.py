"""Numerical and token-layout contracts for the native first-layer probe."""
import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest
import torch

from motion_understanding.visualization.vision_attention import (
    rasterize_tokens, spatial_order, summarize_attention,
)


def test_chunked_summary_matches_native_eager_attention():
    from transformers.models.siglip.modeling_siglip import eager_attention_forward

    generator = torch.Generator().manual_seed(19)
    q, k, v = [torch.randn(1, 3, 17, 8, generator=generator) for _ in range(3)]
    foreground = torch.linspace(0, 1, 17)
    module = torch.nn.Module().eval()
    _, native = eager_attention_forward(module, q, k, v, None, scaling=8 ** -.5)
    expected = torch.stack((native[0].mean(1),
        (native[0] * foreground[None, :, None]).sum(1) / foreground.sum()))
    summary, diagnostic = summarize_attention(q[0], k[0], foreground, chunk=5)
    torch.testing.assert_close(summary, expected, rtol=1e-6, atol=1e-7)
    assert diagnostic["max_row_sum_error"] < 1e-6


def test_qwen_block_order_roundtrip_non_square_grid():
    # Native order is blocks first, then rows and columns inside each 2x2 block.
    expected = [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11,
                12, 13, 18, 19, 14, 15, 20, 21, 16, 17, 22, 23]
    assert spatial_order(4, 6, 2).tolist() == expected
    raster = np.arange(24).reshape(4, 6)
    native = raster.flatten()[expected]
    np.testing.assert_array_equal(rasterize_tokens(native, 4, 6, 2), raster)


def test_uniform_attention_preserves_foreground_baseline():
    q = torch.zeros(2, 12, 8)
    foreground = torch.tensor([1., .5] + [0.] * 10)
    summary, diagnostic = summarize_attention(q, q, foreground, chunk=7)
    torch.testing.assert_close(summary, torch.full((2, 2, 12), 1/12))
    np.testing.assert_allclose(diagnostic["silhouette_weighted_attention_mass"], .125, atol=1e-6)
    np.testing.assert_allclose(diagnostic["mean_query_entropy_over_log_n"], 1., atol=1e-6)


def test_invalid_foreground_fails():
    with pytest.raises(ValueError, match="nonempty"):
        summarize_attention(torch.zeros(1, 2, 8), torch.zeros(1, 2, 8), torch.zeros(2))
    with pytest.raises(ValueError, match="complete spatial"):
        spatial_order(3, 4, 2)


def test_export_preserves_selected_tensor_bytes(tmp_path):
    from safetensors.torch import load_file, save_file
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from export_first_vision_layer import export

    source = tmp_path / "source"
    source.mkdir()
    selected = "model.visual.patch_embed.proj.weight"
    excluded = "model.language_model.layers.0.weight"
    state = {selected: torch.randn(2, 3), excluded: torch.randn(4, 4)}
    save_file(state, source / "model.safetensors")
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(state, "model.safetensors")}))
    (source / "config.json").write_text('{}')
    target = tmp_path / "export"
    receipt = export(source, target, "qwen35", "fixture", "revision")
    actual = load_file(target / "first_layer.safetensors")
    assert set(actual) == {selected}
    torch.testing.assert_close(actual[selected], state[selected], rtol=0, atol=0)
    assert receipt["tensor_bytes"] == state[selected].numel() * state[selected].element_size()
    with (target / "first_layer.safetensors").open('rb') as handle:
        length = struct.unpack('<Q', handle.read(8))[0]
        assert length % 8 == 0
