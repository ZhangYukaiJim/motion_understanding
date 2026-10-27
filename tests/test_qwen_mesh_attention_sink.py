import torch
import pytest

from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    select_test_mesh_groups,
)
from motion_understanding.inference.qwen_mesh_attention_sink import (
    mass_attention,
    received_attention,
    selection_with_anchors,
)


def dense_fixture():
    pixels = torch.full((64, 6), -1.0)
    pixels[8] = 0.5
    return select_test_mesh_groups(
        pixels,
        torch.tensor([[1, 4, 8], [1, 4, 8]]),
        drop=False,
        patch=1,
        channels=3,
        temporal=2,
    )


def test_native_foreground_order_and_blank_frame_anchors():
    dense = dense_fixture()
    plan, mass, receipt = selection_with_anchors(dense, "first4")
    assert (plan.group_mesh & ~plan.merged_keep).sum() == 0
    assert plan.kept_lengths == [20, 16]
    assert receipt[0]["retained_background_indices"] == [0, 1, 3, 4]
    assert receipt[1]["retained_background_indices"] == [0, 1, 2, 3]
    assert torch.all(mass == 1)


def test_score_rank_is_frame_local_and_stable():
    dense = dense_fixture()
    scores = torch.arange(16, dtype=torch.float32)
    plan, _, rows = selection_with_anchors(dense, "sink4", scores)
    assert rows[0]["retained_background_indices"] == [4, 5, 6, 7]
    assert rows[1]["retained_background_indices"] == [4, 5, 6, 7]
    assert plan.merged_keep.sum() == 9
    with pytest.raises(ValueError):
        selection_with_anchors(dense, "sink4", scores[:2])


def test_uniform_attention_matches_dense_and_normalizes():
    q = torch.zeros(2, 8, 3)
    k = torch.randn_like(q)
    for foreground in (torch.tensor([False] * 8), torch.tensor([True] + [False] * 7)):
        score, heads = received_attention(q, k, foreground, scale=0.5, chunk=1)
        torch.testing.assert_close(score, torch.tensor([0.5, 0.5]))
        torch.testing.assert_close(heads.sum(-1), torch.ones(2))


def test_random_scores_and_exact_background_multiplicity():
    dense = dense_fixture()
    a, _, ar = selection_with_anchors(dense, "random4", sequence_id="a")
    b, _, br = selection_with_anchors(dense, "random4", sequence_id="a")
    assert ar == br and torch.equal(a.merged_keep, b.merged_keep)
    plan, sizes, _ = selection_with_anchors(
        dense, "sink4_mass", torch.arange(16).float()
    )
    assert int(sizes.sum()) == 64
    assert torch.all(sizes[plan.group_mesh[plan.merged_keep].repeat_interleave(4)] == 1)


def test_exhaust_background_returns_all_keep_and_late_mesh_zero_blank():
    dense = dense_fixture()
    plan, _, _ = selection_with_anchors(dense, "sink16", torch.ones(16))
    assert plan.merged_keep.all()
    late, _, _ = selection_with_anchors(dense, "late_mesh")
    assert torch.equal(late.merged_keep, dense.group_mesh)
    assert late.kept_lengths == [4, 0]


def test_chunked_probability_matches_direct_softmax():
    torch.manual_seed(17)
    q, k = torch.randn(2, 12, 4), torch.randn(2, 12, 4)
    mask = torch.tensor([False] * 4 + [True] * 8)
    scores, heads = received_attention(q, k, mask, scale=0.5, chunk=3)
    expected = (
        (q[:, mask] @ k.transpose(-1, -2) * 0.5)
        .softmax(-1)
        .mean(1)
        .reshape(2, 3, 4)
        .sum(-1)
    )
    torch.testing.assert_close(heads, expected)
    torch.testing.assert_close(scores, expected.mean(0))


def test_mass_bias_conserves_uniform_background_contribution_and_frame_isolation():
    from types import SimpleNamespace

    linear = torch.nn.Linear(2, 6, bias=False)
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[4:] = torch.eye(2)
    attention = SimpleNamespace(
        qkv=linear, proj=torch.nn.Identity(), num_heads=1, scaling=1.0
    )
    hidden = torch.tensor([[2.0, 0.0], [6.0, 0.0], [100.0, 0.0], [200.0, 0.0]])
    positions = (torch.ones(4, 2), torch.zeros(4, 2))
    weighted = mass_attention(
        attention, hidden, positions, [2, 2], torch.tensor([1.0, 3.0, 1.0, 1.0])
    )
    torch.testing.assert_close(weighted[:, 0], torch.tensor([5.0, 5.0, 150.0, 150.0]))
    unit = mass_attention(attention, hidden, positions, [2, 2], torch.ones(4))
    torch.testing.assert_close(unit[:, 0], torch.tensor([4.0, 4.0, 150.0, 150.0]))


def test_native_hook_is_read_only_and_score_matches_independent_block_zero_probe():
    from test_qwen_mesh_tome import tiny_vision
    from motion_understanding.inference.qwen_mesh_token_conditions import (
        prepare_condition,
    )
    from motion_understanding.inference.qwen_mesh_attention_sink import (
        VisionSinkProbe,
        first_layer_sink_scores,
    )

    torch.manual_seed(19)
    vision = tiny_vision()
    pixels = torch.full((32, 24), -1.0)
    pixels[8] = 0.5
    grid = torch.tensor([[1, 4, 4], [1, 4, 4]])
    dense = prepare_condition(vision, pixels, grid, "full")
    with torch.inference_mode():
        original = vision(pixels, grid).pooler_output
        with VisionSinkProbe(vision, dense, (0, 1)) as probe:
            measured = vision(pixels, grid).pooler_output
        independent, _ = first_layer_sink_scores(vision, pixels, grid, dense)
    torch.testing.assert_close(original, measured, rtol=0, atol=0)
    torch.testing.assert_close(probe.scores[0], independent, rtol=0, atol=0)
    assert len(probe.rows) == 4
    assert max(r["normalization_max_error"] for r in probe.rows) < 1e-6


def test_hash_screen_selection_is_action_balanced_order_independent_and_disjoint(
    monkeypatch,
):
    import importlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    select = importlib.import_module("investigate_ntu_attention_sinks").screen_inventory
    clips = [
        {"sequence_id": f"a{a}c{i}", "action_id": a} for a in (4, 10) for i in range(8)
    ]
    config = {"screen_seed": "test", "screen_per_action": 3, "diagnostic_per_action": 1}
    split = select(clips, config)
    assert split["screen"] == select(list(reversed(clips)), config)["screen"]
    assert len(split["screen"]) == 6 and len(split["diagnostic"]) == 2
    assert not set(split["screen"]) & set(split["confirmation"])
    assert set(split["screen"]) | set(split["confirmation"]) == {
        c["sequence_id"] for c in clips
    }
    assert set(split["diagnostic"]) <= set(split["screen"])


def test_calibrated_anchors_skip_new_foreground_and_keep_original_slots():
    from motion_understanding.inference.qwen_mesh_sink_calibration import (
        calibrated_selection,
    )

    dense = dense_fixture()
    calibration = {"groups_per_frame": 8, "ranked_indices": [2, 7, 6, 5, 4, 3, 1, 0]}
    plan, _, rows = calibrated_selection(dense, "deep1", calibration)
    assert rows[0]["retained_background_indices"] == [7]
    assert rows[1]["retained_background_indices"] == [2]
    assert (dense.group_mesh & ~plan.merged_keep).sum() == 0
    plan, sizes, rows = calibrated_selection(dense, "deep4_mass", calibration)
    assert rows[0]["retained_background_indices"] == [4, 5, 6, 7]
    assert int(sizes.sum()) == 64
    with pytest.raises(ValueError):
        calibrated_selection(dense, "deep4", {**calibration, "groups_per_frame": 9})


def test_deep_budget_sweep_is_nested_frame_local_and_preserves_foreground():
    from motion_understanding.inference.qwen_mesh_sink_calibration import (
        calibrated_selection,
    )

    # Native-sized 180-group frames, including an entirely black second frame.
    pixels = torch.full((1440, 6), -1.0)
    pixels[36] = 0.5
    pixels[500] = 0.5
    dense = select_test_mesh_groups(
        pixels,
        torch.tensor([[1, 20, 36], [1, 20, 36]]),
        drop=False,
        patch=1,
        channels=3,
        temporal=2,
    )
    ranking = [9, 4, 125, 35] + [i for i in range(180) if i not in (9, 4, 125, 35)]
    calibration = {"groups_per_frame": 180, "ranked_indices": ranking}
    previous = dense.group_mesh
    for budget in (4, 8, 16, 32):
        plan, sizes, rows = calibrated_selection(dense, f"deep{budget}", calibration)
        assert not (previous & ~plan.merged_keep).any()
        assert not (dense.group_mesh & ~plan.merged_keep).any()
        assert torch.all(sizes == 1)
        assert torch.equal(plan.patch_keep, plan.merged_keep.repeat_interleave(4))
        assert plan.counts()["language_visual_tokens_kept"] == 2 + 2 * budget
        for frame, row in enumerate(rows):
            mesh = dense.group_mesh[frame * 180 : (frame + 1) * 180]
            expected = [i for i in ranking if not mesh[i]][:budget]
            assert row["retained_background_indices"] == sorted(expected)
        previous = plan.merged_keep


@pytest.mark.parametrize("method", ["deep8", "deep16", "deep32"])
def test_deep_larger_budgets_cap_at_available_background(method):
    from motion_understanding.inference.qwen_mesh_sink_calibration import (
        calibrated_selection,
    )

    dense = dense_fixture()
    calibration = {"groups_per_frame": 8, "ranked_indices": list(reversed(range(8)))}
    plan, sizes, _ = calibrated_selection(dense, method, calibration)
    assert plan.merged_keep.all()
    assert plan.kept_lengths == dense.raw_lengths
    assert torch.all(sizes == 1)


@pytest.mark.parametrize("ranking", [[0] * 8, list(range(7)), list(range(1, 9))])
def test_calibrated_ranking_rejects_duplicate_missing_or_out_of_range_indices(ranking):
    from motion_understanding.inference.qwen_mesh_sink_calibration import (
        calibrated_selection,
    )

    with pytest.raises(ValueError, match="permutation"):
        calibrated_selection(
            dense_fixture(),
            "deep8",
            {
                "groups_per_frame": 8,
                "ranked_indices": ranking,
            },
        )


def test_report_rejects_wrong_clip_frames_duplicate_predictions_and_incomplete_coverage(
    tmp_path, monkeypatch
):
    import importlib
    import json
    from pathlib import Path
    from motion_understanding.utils.mesh_experiment import atomic_json, file_hash

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    audit = importlib.import_module("summarize_ntu_attention_sinks").audited_rows
    source = tmp_path / "source"
    output = tmp_path / "run"
    worker = output / "screen_worker_0"
    frames = [
        {
            "condition_paths": {
                "mesh_only": f"/data/yzhanghe/ntu_rgbd_60_full_benchmark/artifacts/s/{i}.png"
            }
        }
        for i in range(12)
    ]
    clip = {
        "sequence_id": "s",
        "action": "clapping",
        "frames": frames,
        "frame_indices": list(range(12)),
    }
    inventory = [
        {"path": f"artifacts/s/{i}.png", "sha256": f"digest{i}"} for i in range(12)
    ]
    inventory_path = source / "source_reference/frame_inventory.json"
    atomic_json(inventory_path, inventory)
    baseline = source / "baseline.jsonl"
    baseline.write_text("{}\n")
    config = {
        "workers": 1,
        "source_root": str(source),
        "baseline_predictions": str(baseline),
        "screen_conditions": ["full"],
    }
    contract = {
        "conditions": ["full"],
        "source_manifest_sha256": "manifest",
        "config": config,
        "baseline_predictions_sha256": file_hash(baseline),
        "code_sha256": {},
        "clips": ["s"],
    }
    atomic_json(worker / "contract.json", contract)
    atomic_json(worker / "status.json", {"state": "complete", "total_predictions": 1})
    atomic_json(worker / "parity.json", {"native": True})
    row = {
        "sequence_id": "s",
        "action": "clapping",
        "condition": "full",
        "source_frame_indices": list(range(12)),
        "source_hashes": {
            str(source / "source_artifacts" / r["path"]): r["sha256"] for r in inventory
        },
        "response": json.dumps({"label": "clapping", "evidence": "Hands meet."}),
        "parsed_label": "clapping",
        "valid_json": True,
        "correct": True,
        "exact_label": "clapping",
        "exact_correct": True,
        "historical_response_exact": True,
        "token_counts": {"mesh_groups_omitted": 0},
    }
    record_path = worker / "records/s__full.json"
    atomic_json(record_path, row)
    metadata = {
        "source_manifest_sha256": "manifest",
        "inventory_sha256": file_hash(inventory_path),
        "action_labels": ["clapping"],
    }
    split = {"screen": ["s"]}
    assert len(audit(output, "screen", config, metadata, split, [clip])[0]) == 1
    wrong = {
        **row,
        "source_hashes": {
            k.replace("artifacts/s/", "artifacts/other/"): v
            for k, v in row["source_hashes"].items()
        },
    }
    atomic_json(record_path, wrong)
    with pytest.raises(ValueError, match="identity"):
        audit(output, "screen", config, metadata, split, [clip])
    atomic_json(record_path, row)
    duplicate = worker / "records/duplicate.json"
    atomic_json(duplicate, row)
    with pytest.raises(ValueError, match="duplicate"):
        audit(output, "screen", config, metadata, split, [clip])
    duplicate.unlink()
    record_path.unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        audit(output, "screen", config, metadata, split, [clip])
