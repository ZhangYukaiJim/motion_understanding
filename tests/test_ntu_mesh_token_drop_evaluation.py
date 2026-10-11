"""Ensure paired accuracy keeps invalid answers and the official test split."""

from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest
import torch
from PIL import Image

from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    HELD_OUT_ACTIONS,
    paired_summary,
    validate_manifest,
    select_test_mesh_groups,
)


def manifest():
    return {
        "split": "ntu60_48_cs",
        "protocol_split": "test",
        "action_ids": list(HELD_OUT_ACTIONS),
        "clips": [
            {
                "sequence_id": "clip",
                "action_id": 4,
                "subject": 3,
                "split": "test",
                "frames": [None] * 12,
                "frame_indices": list(range(12)),
                "action": "brush hair",
            }
        ],
    }


def test_verified_mesh_can_touch_image_border_in_original_test_reader(
    tmp_path, monkeypatch
):
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/evaluate_ntu_mesh_token_drop_full.py"
    )
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location("ntu_full_reader_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    file = tmp_path / "source_artifacts/artifacts/edge/mesh_only.png"
    file.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), (100, 100, 100)).save(file)
    source = "/data/yzhanghe/ntu_rgbd_60_full_benchmark/artifacts/edge/mesh_only.png"
    clip = {"frames": [{"condition_paths": {"mesh_only": source}}] * 12}
    images, hashes = module.original_test_images(tmp_path, clip)
    assert len(images) == 12 and len(hashes) == 1
    assert all(image.getpixel((0, 0)) == (100, 100, 100) for image in images)
    for image in images:
        image.close()


def test_secondary_label_field_separates_formatting_without_guessing_prose(monkeypatch):
    script = (
        Path(__file__).resolve().parents[1] / "scripts/summarize_ntu_token_drop_full.py"
    )
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location("ntu_accuracy_report_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    extract = module.exact_label_field
    labels = ["clapping", "pick up"]
    assert extract('{"label":"clapping", "evidence":\ninvalid}', labels) == "clapping"
    assert extract("The motion is clapping.", labels) is None
    assert extract('{"label":"clapping"} {"label":"pick up"}', labels) is None
    assert extract('{"label":"unknown"}', labels) is None


def test_original_black_frame_has_zero_tokens_and_other_frame_remains_native():
    from transformers import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    from motion_understanding.inference.qwen_mesh_token_drop import (
        selected_vision_features,
    )

    pixels = torch.full((32, 24), -1.0)
    pixels[18, 0] = 0.0
    grid = torch.tensor([[1, 4, 4], [1, 4, 4]])
    selection = select_test_mesh_groups(pixels, grid, patch=2)
    assert selection.kept_lengths == [0, 4]
    assert selection.counts()["mesh_groups_omitted"] == 0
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
    vision = Qwen3_5VisionModel(config).eval()
    features = selected_vision_features(vision, pixels, grid, selection)
    assert features.shape == (1, 32) and torch.isfinite(features).all()
    with pytest.raises(ValueError, match="entirely black"):
        select_test_mesh_groups(torch.full_like(pixels, -1), grid, patch=2)


@pytest.mark.parametrize(
    "field,value", [("subject", 1), ("action_id", 1), ("split", "train")]
)
def test_cross_subject_and_action_leaks_fail(field, value):
    data = manifest()
    validate_manifest(data, expected_clips=1)
    data["clips"][0][field] = value
    with pytest.raises(ValueError, match="violates"):
        validate_manifest(data, expected_clips=1)


def test_invalid_outputs_remain_in_accuracy_denominator_and_pairs_are_complete():
    clips = manifest()["clips"]
    other = deepcopy(clips[0])
    other["sequence_id"] = "other"
    clips.append(other)
    rows = []
    for clip, corrects in zip(clips, [(True, False), (False, True)]):
        for condition, correct in zip(("full", "mesh_only_tokens"), corrects):
            rows.append(
                {
                    "sequence_id": clip["sequence_id"],
                    "condition": condition,
                    "correct": correct,
                    "parsed_label": "brush hair" if correct else None,
                    "valid_json": correct,
                    "ended_with_eos": True,
                    "token_counts": {"language_visual_tokens_kept": 1},
                }
            )
    result = paired_summary(clips, rows)
    assert result["conditions"]["full"]["accuracy"] == 0.5
    assert result["conditions"]["mesh_only_tokens"]["invalid_labels"] == 1
    assert result["paired"]["improved"] == result["paired"]["worsened"] == 1
    assert result["paired"]["mcnemar_exact_two_sided_p"] == 1
    with pytest.raises(ValueError, match="exactly one"):
        paired_summary(clips, rows[:-1])
