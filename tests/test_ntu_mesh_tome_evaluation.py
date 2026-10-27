"""Reject invalid ToMe provenance, incomplete coverage and mismatched workloads."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import torch

from motion_understanding.inference.ntu_mesh_tome_evaluation import (
    accuracy_conditions,
    accuracy_summary,
    audit_performance,
    historical_performance_records,
    performance_conditions,
    validate_historical_performance_contract,
    validate_coverage,
    validate_tome_counts,
    trial_conditions,
)
from motion_understanding.inference.qwen_mesh_tome import (
    conditions,
    prepare_tome,
    tome_vision_features,
)
from test_qwen_mesh_tome import tiny_vision


def test_source_mass_assignments_anchors_and_schedule_audit():
    vision = tiny_vision()
    pixels, grid = torch.zeros(32, 24), torch.tensor([[1, 4, 4], [1, 4, 4]])
    plan = prepare_tome(vision, pixels, grid, 1)
    tome_vision_features(vision, pixels, grid, plan)
    counts = plan.counts()
    validate_tome_counts(counts, r=1, depth=2)
    for key, replacement in (
        ("vision_token_mass", 31),
        ("tome_r", 2),
        ("language_visual_tokens_kept", 3),
        ("frame_final_anchors", [[0, 0], [0, 1]]),
        ("frame_source_assignment", [[0, 0, 0, 0], [0, 1, 1, 1]]),
        ("frame_final_group_masses", [[1, 3], [4, 0]]),
    ):
        with pytest.raises(ValueError):
            validate_tome_counts({**counts, key: replacement}, r=1, depth=2)


def test_variable_frame_grids_and_reduction_schedule():
    vision = tiny_vision()
    grid = torch.tensor([[1, 2, 2], [1, 4, 4], [1, 4, 6]])
    pixels = torch.zeros(44, 24)
    plan = prepare_tome(vision, pixels, grid, 1)
    features = tome_vision_features(vision, pixels, grid, plan)
    validate_tome_counts(plan.counts(), r=1, depth=2)
    assert features.shape == (7, 32)
    assert plan.layer_groups == [[1, 3, 5], [1, 2, 4]]
    assert plan.counts()["frame_group_mass"] == [1, 4, 6]


def fixture():
    clips = [
        {
            "sequence_id": "a",
            "action_id": 10,
            "action": "clapping",
            "frame_indices": [0, 4],
        },
        {
            "sequence_id": "b",
            "action_id": 6,
            "action": "pick up",
            "frame_indices": [1, 8],
        },
    ]
    requested = conditions([1, 4])
    records = [
        {
            "sequence_id": clip["sequence_id"],
            "condition": condition,
            "action": clip["action"],
            "source_frame_indices": clip["frame_indices"],
            "correct": condition == "full",
            "valid_json": condition == "full",
            "parsed_label": clip["action"] if condition == "full" else None,
            "ended_with_eos": True,
            "token_counts": {"language_visual_tokens_kept": 2},
        }
        for clip in clips
        for condition in requested
    ]
    return clips, records, requested


def test_complete_dynamic_coverage_invalid_answers_and_separate_pair_effects():
    clips, records, requested = fixture()
    summary = accuracy_summary(clips, records, requested)
    assert summary["conditions"]["tome_r1"]["accuracy"] == 0
    assert summary["conditions"]["tome_r1"]["total"] == 2
    assert summary["conditions"]["tome_r1"]["invalid_labels"] == 2
    assert summary["paired_against_full"]["tome_r4"]["worsened"] == 2
    for invalid in (
        records[:-1],
        records + [records[0]],
        [{**records[0], "source_frame_indices": [0, 5]}, *records[1:]],
    ):
        with pytest.raises(ValueError):
            validate_coverage(clips, invalid, requested)


def test_performance_audit_requires_warmups_unique_measurements_and_profile_ids():
    records = [
        {
            "sequence_id": "clip",
            "condition": condition,
            "mode": "fixed_64",
            "kind": kind,
            "repeat": repeat,
            "generated_ids": list(range(64)),
            "generated_tokens": 64,
            "cached_decode_steps": 63,
            "profiled": kind == "flops",
        }
        for condition in ("full", "tome_r1")
        for kind, count in (("warmup", 2), ("measured", 5), ("flops", 1))
        for repeat in range(count)
    ]
    audit_performance(records, ["clip"], ("full", "tome_r1"), 2, 5, ("fixed_64",))
    for invalid in (records[:-1], records + [records[0]]):
        with pytest.raises(ValueError):
            audit_performance(
                invalid, ["clip"], ("full", "tome_r1"), 2, 5, ("fixed_64",)
            )
    altered = deepcopy(records)
    altered[-1]["generated_ids"][0] = 999
    with pytest.raises(ValueError, match="IDs differ"):
        audit_performance(altered, ["clip"], ("full", "tome_r1"), 2, 5, ("fixed_64",))


def test_queue_requires_no_compute_process_and_low_memory(monkeypatch, tmp_path):
    spec = spec_from_file_location(
        "queue_tome_test", Path(__file__).parents[1] / "scripts/queue_ntu_mesh_tome.py"
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.available({"pids": [], "memory_mib": 900}, 1024)
    assert not module.available({"pids": [123], "memory_mib": 0}, 1024)
    assert not module.available({"pids": [], "memory_mib": 2000}, 1024)
    responses = iter(["0, GPU-0, 999\n1, GPU-1, 88\n", "GPU-0, 123\n"])
    monkeypatch.setattr(
        module.subprocess, "check_output", lambda *a, **k: next(responses)
    )
    state = module.gpu_state()
    assert state[0]["pids"] == [123] and state[1]["pids"] == []


def test_queue_rejects_baseline_changes_after_preflight(tmp_path):
    spec = spec_from_file_location(
        "queue_tome_provenance",
        Path(__file__).parents[1] / "scripts/queue_ntu_mesh_tome.py",
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    baseline = tmp_path / "baseline.jsonl"
    baseline.write_text('{"response":"original"}\n')
    (tmp_path / "preflight.json").write_text(
        json.dumps(
            {"state": "complete", "inputs": {str(baseline): module.file_hash(baseline)}}
        )
    )
    module.verify_preflight_inputs(tmp_path)
    baseline.write_text('{"response":"changed"}\n')
    with pytest.raises(ValueError, match="changed while queued"):
        module.verify_preflight_inputs(tmp_path)


def test_budget_validation():
    for budgets in ([], [0], [1, 1], [-1], [1.5], [True]):
        with pytest.raises(ValueError):
            conditions(budgets)


def test_queue_runs_performance_before_workers_and_summarizes_only_after_completion(
    monkeypatch, tmp_path
):
    spec = spec_from_file_location(
        "queue_tome_pipeline",
        Path(__file__).parents[1] / "scripts/queue_ntu_mesh_tome.py",
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config = {
        "idle_seconds": 0,
        "poll_seconds": 1,
        "maximum_idle_memory_mib": 1024,
        "workers": 2,
    }
    root = tmp_path / "run"
    root.mkdir()
    monkeypatch.setattr(module, "prepare", lambda args: (config, root))
    monkeypatch.setattr(
        module,
        "gpu_state",
        lambda: {gpu: {"pids": [], "memory_mib": 0} for gpu in (0, 1)},
    )
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(module.signal, "signal", lambda *a: None)
    events = []

    def launch(config, root, stage, gpu=0, worker_index=0):
        name = (
            "performance"
            if stage == "performance"
            else f"accuracy_worker_{worker_index}"
        )
        if stage == "accuracy":
            assert module.complete(root, "performance")
        events.append(name)
        directory = root / name
        directory.mkdir()
        (directory / "status.json").write_text(json.dumps({"state": "complete"}))
        return SimpleNamespace(pid=99, poll=lambda: 0)

    def summary(*args, **kwargs):
        assert all(module.complete(root, f"accuracy_worker_{gpu}") for gpu in (0, 1))
        events.append("summary")

    monkeypatch.setattr(module, "launch", launch)
    monkeypatch.setattr(module.subprocess, "run", summary)
    module.run(SimpleNamespace(prepare_only=False))
    assert events == [
        "performance",
        "accuracy_worker_0",
        "accuracy_worker_1",
        "summary",
    ]
    assert json.loads((root / "queue_status.json").read_text())["state"] == "complete"


@pytest.mark.parametrize("free_gpu", (0, 1))
def test_single_gpu_queue_finishes_both_partitions_while_other_gpu_stays_busy(
    monkeypatch, tmp_path, free_gpu
):
    spec = spec_from_file_location(
        "queue_single_gpu", Path(__file__).parents[1] / "scripts/queue_ntu_mesh_tome.py"
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config = {
        "placement": "single_gpu",
        "eligible_gpus": [0, 1],
        "idle_seconds": 0,
        "poll_seconds": 1,
        "maximum_idle_memory_mib": 1024,
        "workers": 2,
    }
    root = tmp_path / "run"
    root.mkdir()
    monkeypatch.setattr(module, "prepare", lambda args: (config, root))
    monkeypatch.setattr(
        module,
        "gpu_state",
        lambda: {
            gpu: {
                "pids": [] if gpu == free_gpu else [99999],
                "memory_mib": 0 if gpu == free_gpu else 20000,
            }
            for gpu in (0, 1)
        },
    )
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(module.signal, "signal", lambda *a: None)
    events = []

    def launch(config, root, stage, gpu=0, worker_index=0):
        assert gpu == free_gpu
        name = (
            "performance"
            if stage == "performance"
            else f"accuracy_worker_{worker_index}"
        )
        events.append((name, gpu))
        directory = root / name
        directory.mkdir()
        (directory / "status.json").write_text(json.dumps({"state": "complete"}))
        return SimpleNamespace(pid=99, poll=lambda: 0)

    def summary(*a, **k):
        assert all(
            module.complete(root, f"accuracy_worker_{index}") for index in range(2)
        )
        events.append(("summary", None))

    monkeypatch.setattr(module, "launch", launch)
    monkeypatch.setattr(module.subprocess, "run", summary)
    module.run(SimpleNamespace(prepare_only=False))
    assert events == [
        ("performance", free_gpu),
        ("accuracy_worker_0", free_gpu),
        ("accuracy_worker_1", free_gpu),
        ("summary", None),
    ]
    assert json.loads((root / "performance_placement.json").read_text())[
        "gpu_indices"
    ] == [free_gpu]
    assert json.loads((root / "queue_status.json").read_text())["state"] == "complete"


def test_fresh_condition_contract_includes_all_previous_baselines():
    config = {
        "budgets": [1, 2, 4, 6],
        "include_background_merge": True,
        "fresh_baseline_accuracy": True,
    }
    assert trial_conditions(config) == (
        "full",
        "mesh_only_tokens",
        "background_merge",
        "cropped_input",
        "tome_r1",
        "tome_r2",
        "tome_r4",
        "tome_r6",
    )
    assert accuracy_conditions(config) == trial_conditions(config)
    assert len(set(accuracy_conditions(config))) == 8


def test_tome_only_trial_measures_only_new_conditions_but_reports_all_baselines():
    config = {
        "budgets": [1, 2, 4, 6],
        "include_background_merge": True,
        "fresh_baseline_accuracy": False,
        "tome_only_performance": True,
        "placement": "two_gpu",
        "historical_performance_root": "reference",
    }
    expected = ("tome_r1", "tome_r2", "tome_r4", "tome_r6")
    assert accuracy_conditions(config) == performance_conditions(config) == expected
    assert trial_conditions(config)[:4] == (
        "full",
        "mesh_only_tokens",
        "background_merge",
        "cropped_input",
    )
    with pytest.raises(ValueError, match="two-GPU reference"):
        performance_conditions({**config, "placement": "single_gpu"})


def test_historical_warmup_and_profile_indices_normalize_without_rewriting_source():
    original = [
        {"kind": "warmup", "repeat": -2},
        {"kind": "warmup", "repeat": -1},
        {"kind": "measured", "repeat": 4},
        {"kind": "flops"},
    ]
    assert [r["repeat"] for r in historical_performance_records(original, 2)] == [
        0,
        1,
        4,
        0,
    ]
    assert original[0]["repeat"] == -2 and "repeat" not in original[-1]


def test_historical_cost_comparison_rejects_placement_runtime_and_protocol_changes():
    model = {
        "repo": "qwen",
        "revision": "pinned",
        "dtype": "bf16",
        "device_map": {"vision": "0", "lm": "1"},
    }
    previous = {
        "input": {"frames": 12},
        "prompt_sha256": "prompt",
        "torch": "2.6",
        "transformers": "5.8",
        "model": model,
        "protocol": {
            "warmups_per_clip_condition_mode": 2,
            "measured_repeats_per_clip_condition_mode": 5,
        },
        "new_condition_protocol": {"crop": "tight"},
        "backend": {"delta": "None"},
    }
    current = {
        **{k: previous[k] for k in ("input", "prompt_sha256", "torch", "transformers")},
        "model": {**model, "device_map": {"vision": 0, "lm": 1}},
        "performance": {
            "warmups": 2,
            "repeats": 5,
            "modes": ["fixed_64", "direct_eos"],
        },
        "gpu_indices": [0, 1],
        "baseline_protocol": {"crop": "tight"},
        "backend_fast_kernels": {"delta": False},
    }
    validate_historical_performance_contract(previous, current)
    for key, value in (
        ("torch", "changed"),
        ("prompt_sha256", "changed"),
        ("gpu_indices", [0]),
        ("baseline_protocol", {"crop": "different"}),
    ):
        with pytest.raises(ValueError):
            validate_historical_performance_contract(previous, {**current, key: value})
    changed = deepcopy(current)
    changed["model"]["device_map"] = {"": 0}
    with pytest.raises(ValueError, match="placement differs"):
        validate_historical_performance_contract(previous, changed)


def test_cost_combination_preserves_reference_metrics_and_fresh_source(
    monkeypatch, tmp_path
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from tome_performance_reference import combine_performance

    metrics = {
        "mean_flops": 100,
        "model_videos_per_second": 2,
        "mean_sum_per_gpu_peak_allocated_gib": 20,
    }
    old = {
        "model_resident_gib_per_gpu": [7, 10],
        "modes": {"fixed_64": {"conditions": {"full": metrics}, "clips": []}},
    }
    (tmp_path / "summary.json").write_text(json.dumps(old))
    (tmp_path / "measurements.jsonl").write_text("reference records\n")
    fresh = {
        "gpu_indices": [0, 1],
        "modes": {
            "fixed_64": {
                "conditions": {
                    "tome_r4": {
                        **metrics,
                        "mean_flops": 50,
                        "model_videos_per_second": 3,
                    }
                },
                "clips": [],
            }
        },
    }
    original = deepcopy(fresh)
    result = combine_performance({"historical_performance_root": str(tmp_path)}, fresh)
    assert fresh == original
    assert result["modes"]["fixed_64"]["conditions"]["full"] == metrics
    assert (
        result["modes"]["fixed_64"]["comparison"]["tome_r4"]["model_throughput_ratio"]
        == 1.5
    )
    assert result["historical_reference"]["root"] == str(tmp_path)
    assert (tmp_path / "summary.json").read_text() == json.dumps(old)
    fresh["modes"]["fixed_64"]["conditions"]["full"] = metrics
    with pytest.raises(ValueError, match="unexpectedly includes baseline"):
        combine_performance({"historical_performance_root": str(tmp_path)}, fresh)


def test_reference_hardware_records_pinned_driver_difference_and_rejects_other_gpu(
    monkeypatch, tmp_path
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import tome_performance_reference as reference

    monkeypatch.setattr(
        reference, "validate_historical_performance_contract", lambda *a: None
    )
    header = "index,name,uuid,driver_version,memory.total [MiB],power.limit [W]\n"
    old = (
        header
        + "0,4090D,GPU-0,580.173.02,24564 MiB,425.00 W\n1,4090D,GPU-1,580.173.02,24564 MiB,425.00 W\n"
    )
    new = old.replace("580.173.02", "580.178.04")
    (tmp_path / "contract.json").write_text(json.dumps({"hardware_before": old}))
    config = {
        "historical_performance_root": str(tmp_path),
        "expected_driver_version": "580.178.04",
    }
    receipt = reference.validate_reference(config, {}, new)
    assert not receipt["driver_versions_match"]
    assert receipt["gpu_hardware_and_power_match"]
    with pytest.raises(ValueError, match="pinned trial version"):
        reference.validate_reference(config, {}, new.replace("580.178.04", "different"))
    with pytest.raises(ValueError, match="hardware/power"):
        reference.validate_reference(config, {}, new.replace("GPU-1", "GPU-other"))


@pytest.mark.parametrize("missing", (False, True))
def test_single_gpu_checkpoint_stages_on_cpu_and_rejects_missing_weights(
    monkeypatch, missing
):
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = spec_from_file_location("tome_load_test", scripts / "run_ntu_mesh_tome.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []

    class Model:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append(("load", kwargs))
            return cls(), {
                "missing_keys": {"lm_head.weight"} if missing else set(),
                "unexpected_keys": {"mtp.norm.weight"},
                "mismatched_keys": set(),
                "error_msgs": [],
            }

        def eval(self):
            return self

        def requires_grad_(self, value):
            assert value is False
            return self

        def to(self, device):
            calls.append(("move", device))
            return self

    if missing:
        with pytest.raises(ValueError, match="did not load completely"):
            module.load_checkpoint(Model, "checkpoint", {"": 1})
        assert len(calls) == 1
    else:
        model, receipt = module.load_checkpoint(Model, "checkpoint", {"": 1})
        assert json.loads(json.dumps(receipt))["unexpected_keys"] == ["mtp.norm.weight"]
        assert calls[1] == ("move", torch.device("cuda:1"))
        assert model.hf_device_map == {"": 1}
    assert calls[0][1]["device_map"] == {"": "cpu"}
    assert calls[0][1]["dtype"] == torch.bfloat16
    assert calls[0][1]["output_loading_info"] is True


def test_queue_overlaps_accuracy_on_other_gpu_without_sharing_performance_gpu(
    monkeypatch, tmp_path
):
    spec = spec_from_file_location(
        "queue_overlap", Path(__file__).parents[1] / "scripts/queue_ntu_mesh_tome.py"
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config = {
        "placement": "single_gpu",
        "overlap_accuracy_with_performance": True,
        "idle_seconds": 0,
        "poll_seconds": 1,
        "maximum_idle_memory_mib": 1024,
        "workers": 2,
    }
    root = tmp_path / "run"
    root.mkdir()
    monkeypatch.setattr(module, "prepare", lambda args: (config, root))
    monkeypatch.setattr(
        module,
        "gpu_state",
        lambda: {g: {"pids": [], "memory_mib": 0} for g in (0, 1)},
    )
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(module.signal, "signal", lambda *a: None)
    active, events = {}, []

    def launch(config, root, stage, gpu=0, worker_index=0):
        assert gpu not in active.values()
        name = (
            "performance"
            if stage == "performance"
            else f"accuracy_worker_{worker_index}"
        )
        active[name] = gpu
        events.append(("start", name, gpu))
        polls = 0

        def poll():
            nonlocal polls
            polls += 1
            if polls < (3 if stage == "performance" else 5):
                return None
            directory = root / name
            directory.mkdir(exist_ok=True)
            (directory / "status.json").write_text(json.dumps({"state": "complete"}))
            active.pop(name)
            events.append(("end", name, gpu))
            return 0

        return SimpleNamespace(pid=99, poll=poll)

    monkeypatch.setattr(module, "launch", launch)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: None)
    module.run(SimpleNamespace(prepare_only=False))
    assert events[:2] == [
        ("start", "performance", 0),
        ("start", "accuracy_worker_0", 1),
    ]
    assert events.index(("start", "accuracy_worker_1", 0)) > events.index(
        ("end", "performance", 0)
    )
