from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import recover_skeletonllm_stage as recovery  # noqa: E402
import run_skeletonllm_reproduction as runner  # noqa: E402
import skeletonllm_train_entrypoint as entrypoint  # noqa: E402


def saved_stage(path, *, finite=True):
    path.mkdir()
    state = {
        "global_step": 2,
        "max_steps": 2,
        "epoch": 1,
        "log_history": [{"step": 2, "train_loss": 0.5}],
    }
    (path / "trainer_state.json").write_text(json.dumps(state))
    (path / "training_args.json").write_text(json.dumps({"num_train_epochs": 1}))
    (path / "train_results.json").write_text(
        json.dumps({"epoch": 1, "train_loss": 0.5})
    )
    (path / "config.json").write_text(json.dumps({"use_skeleton": True}))
    (path / "training.log").write_text("Training completed.\nNCCL watchdog hang\n")
    weights = {
        "temporal_gru.weight": torch.ones(2),
        "nfm.weight": torch.ones(2),
        "mlp1.weight": torch.ones(2) * (1 if finite else float("nan")),
    }
    shard = "model-00001-of-00001.safetensors"
    save_file(weights, str(path / shard))
    index = {"metadata": {"total_size": 24}, "weight_map": {k: shard for k in weights}}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    checkpoint = path / "checkpoint-2"
    checkpoint.mkdir()
    for name in (shard, "model.safetensors.index.json", "trainer_state.json"):
        shutil.copyfile(path / name, checkpoint / name)
    return path


def test_saved_completed_stage_can_be_audited_without_changing_weights(tmp_path):
    path = saved_stage(tmp_path / "stage1")
    result = recovery.audit(path)
    assert result["all_tensors_finite"] is True
    assert result["identical_to_epoch_checkpoint"] is True
    assert result["global_step"] == 2
    assert not (path / "COMPLETED.json").exists()


def test_incomplete_training_is_not_recovered(tmp_path):
    path = saved_stage(tmp_path / "stage1")
    state = json.loads((path / "trainer_state.json").read_text())
    state["global_step"] = 1
    (path / "trainer_state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="did not complete"):
        recovery.audit(path)


def test_nonfinite_checkpoint_is_rejected(tmp_path):
    path = saved_stage(tmp_path / "stage1", finite=False)
    with pytest.raises(ValueError, match="Non-finite"):
        recovery.audit(path)


def test_different_final_and_epoch_weights_are_rejected(tmp_path):
    path = saved_stage(tmp_path / "stage1")
    (path / "checkpoint-2/model-00001-of-00001.safetensors").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="checksum mismatch"):
        recovery.audit(path)


def test_non_teardown_failure_cannot_be_relabelled_complete(tmp_path):
    path = saved_stage(tmp_path / "stage1")
    (path / "training.log").write_text("Training completed.\nSome other error\n")
    with pytest.raises(ValueError, match="teardown failure"):
        recovery.audit(path)


@pytest.mark.parametrize("fail", [False, True])
def test_entrypoint_cleans_up_on_success_or_failure(tmp_path, monkeypatch, fail):
    calls = []
    target = tmp_path / "train.py"
    monkeypatch.setattr(sys, "argv", ["wrapper", str(target), "args.json"])
    monkeypatch.setattr(sys, "path", list(sys.path))

    def run(path, run_name):
        assert path == str(target) and run_name == "__main__"
        assert sys.argv == [str(target), "args.json"]
        if fail:
            raise RuntimeError("training failed")

    monkeypatch.setattr(entrypoint.runpy, "run_path", run)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed, "destroy_process_group", lambda: calls.append("cleanup")
    )
    if fail:
        with pytest.raises(RuntimeError, match="training failed"):
            entrypoint.main()
    else:
        entrypoint.main()
    assert calls == ["cleanup"]


def test_completed_stage_does_not_rewrite_training_configuration(tmp_path, monkeypatch):
    output = tmp_path / "stage1"
    output.mkdir()
    (output / "COMPLETED.json").write_text('{"stage": 1}')
    monkeypatch.setattr(
        runner, "training_args", lambda *args: pytest.fail("Rewrote completed stage")
    )
    runner.train({}, tmp_path, tmp_path, {}, 1, False)


def test_new_stages_save_periodically_without_changing_training_schedule(tmp_path):
    (tmp_path / "stage1").mkdir()
    (tmp_path / "stage1/config.json").write_text("{}")
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations/discft.jsonl").write_text("{}\n")
    spec = {
        "batch_size": 2,
        "per_device_batch_size": 1,
        "render_frames": 12,
        "render_size": 448,
        "model_path": str(tmp_path / "base"),
        "epochs": [1, 1, 1, 3],
    }
    _, args = runner.training_args(spec, tmp_path, tmp_path, 2, False)
    values = json.loads(args.read_text())
    assert values["save_strategy"] == "steps"
    assert values["save_steps"] == 500
    assert values["save_total_limit"] == 2
    assert values["gradient_accumulation_steps"] == 2
    assert values["num_train_epochs"] == 1
    assert values["learning_rate"] == 2e-5
