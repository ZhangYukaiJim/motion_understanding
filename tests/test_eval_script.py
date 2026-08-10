from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_SCRIPT_PATH = REPO_ROOT / "scripts" / "test.py"
if str(TEST_SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(TEST_SCRIPT_PATH.parent))
SPEC = importlib.util.spec_from_file_location("test_script_module", TEST_SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
test_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(test_script)


def test_caption_eval_batch_size_cli_overrides_config(monkeypatch, tmp_path: Path):
    captured: dict[str, object] = {}

    class StubCaptionEvalModule:
        def __init__(self, *, host, student, teacher, config) -> None:
            captured["host"] = host
            captured["student"] = student
            captured["teacher"] = teacher
            captured["config"] = config
            self.records = []
            self.metrics_payload = {"num_samples": 0}

    class StubDataModule:
        def __init__(self, config) -> None:
            captured["data_config"] = config

    class StubTrainer:
        def __init__(self, **kwargs) -> None:
            captured["trainer_kwargs"] = kwargs

        def test(self, module, datamodule):
            captured["trainer_module"] = module
            captured["trainer_datamodule"] = datamodule
            module.records = []
            module.metrics_payload = {"num_samples": 0}
            return [{"num_samples": 0}]

    class FakeModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_calls: list[str] = []

        def to(self, device):
            self.to_calls.append(str(device))
            return self

    experiment = {
        "experiment_name": "unit_test_exp",
        "data": {"manifest_path": str(tmp_path / "manifest.json")},
        "model": {},
        "caption_eval": {
            "mode": "teacher_swap",
            "vlm_config": str(tmp_path / "vlm.yaml"),
            "batch_size": 4,
            "metric_batch_size": 9,
            "reference_caption_model_key": "fake-key",
        },
    }
    student = FakeModule()
    teacher = FakeModule()
    args = argparse.Namespace(
        checkpoint=str(tmp_path / "checkpoint.ckpt"),
        max_samples=None,
        split="test",
        vlm_config=None,
        eval_device="cpu",
        vlm_device="cuda:1",
        device=None,
        caption_output=None,
        metrics_output=None,
        batch_size=2,
        metric_batch_size=3,
        num_workers=5,
        no_progress=True,
    )

    monkeypatch.setattr(test_script, "build_data_config", lambda *_args, **_kwargs: SimpleNamespace(
        manifest_path=tmp_path / "manifest.json",
        load_reference_captions=False,
        load_teacher_embeddings=True,
        reference_caption_model_key=None,
        max_val_samples=None,
        max_test_samples=None,
        seed=0,
        person_selection="all",
        num_workers=1,
        batch_size=4,
        pin_memory=True,
        persistent_workers=False,
    ))
    monkeypatch.setattr(test_script, "seed_everything", lambda _seed: None)
    monkeypatch.setattr(test_script, "build_model_config", lambda _config: SimpleNamespace(teacher=None))
    monkeypatch.setattr(test_script, "configure_teacher_embeddings", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(test_script, "load_student_model_from_checkpoint", lambda **_kwargs: student)
    monkeypatch.setattr(test_script, "build_teacher", lambda _config: teacher)
    monkeypatch.setattr(test_script, "_load_yaml", lambda _path: {"host_type": "gemma3", "device": "auto"})

    def build_vlm_host(config):
        captured["vlm_config"] = dict(config)
        return SimpleNamespace(backend_name="stub-host")

    monkeypatch.setattr(test_script, "build_vlm_host", build_vlm_host)
    monkeypatch.setattr(test_script, "PoseImageDataModule", StubDataModule)
    monkeypatch.setattr(test_script, "CaptionEvalLightningModule", StubCaptionEvalModule)
    monkeypatch.setattr(test_script.L, "Trainer", StubTrainer)

    test_script._run_caption_eval(experiment=experiment, args=args)

    assert captured["config"].batch_size == 2
    assert captured["config"].metric_batch_size == 3
    assert captured["config"].show_progress is False
    assert captured["config"].bertscore_device == "cpu"
    assert captured["data_config"].batch_size == 2
    assert captured["data_config"].num_workers == 5
    assert captured["data_config"].pin_memory is False
    assert captured["data_config"].persistent_workers is True
    assert captured["data_config"].person_selection == "primary"
    assert captured["data_config"].load_teacher_embeddings is False
    assert captured["trainer_kwargs"]["accelerator"] == "cpu"
    assert captured["trainer_kwargs"]["devices"] == 1
    assert captured["trainer_kwargs"]["enable_progress_bar"] is False
    assert captured["vlm_config"]["device"] == "cuda:1"


def test_vlm_device_override_only_uses_vlm_device():
    config = {"host_type": "gemma3", "device": "auto"}
    test_script._apply_vlm_device_override(config, argparse.Namespace(device="cuda", eval_device="cpu", vlm_device=None))
    assert config["device"] == "auto"

    test_script._apply_vlm_device_override(config, argparse.Namespace(device=None, eval_device="cuda", vlm_device="cpu"))
    assert config["device"] == "cpu"


def test_deprecated_device_alias_resolves_eval_device():
    assert test_script._resolve_eval_device_request(argparse.Namespace(device="cpu", eval_device=None)) == "cpu"
    assert test_script._resolve_eval_device_request(argparse.Namespace(device=None, eval_device="cuda")) == "cuda"


def test_deprecated_device_alias_conflicts_with_eval_device():
    try:
        test_script._resolve_eval_device_request(argparse.Namespace(device="cpu", eval_device="cuda"))
    except ValueError as exc:
        assert "--eval-device" in str(exc)
        assert "--device" in str(exc)
    else:
        raise AssertionError("Expected a ValueError when --device and --eval-device are both set")


def test_resolve_caption_eval_device_prefers_cuda_when_available(monkeypatch):
    monkeypatch.setattr(test_script.torch.cuda, "is_available", lambda: True)
    assert str(test_script._resolve_caption_eval_device(None)) == "cuda"


def test_resolve_caption_eval_device_honors_explicit_cpu(monkeypatch):
    monkeypatch.setattr(test_script.torch.cuda, "is_available", lambda: True)
    assert str(test_script._resolve_caption_eval_device("cpu")) == "cpu"


def test_resolve_caption_eval_device_raises_when_cuda_requested_but_unavailable(monkeypatch):
    monkeypatch.setattr(test_script.torch.cuda, "is_available", lambda: False)
    try:
        test_script._resolve_caption_eval_device("cuda")
    except RuntimeError as exc:
        assert "CUDA was requested" in str(exc)
    else:
        raise AssertionError("Expected a RuntimeError when CUDA is unavailable")
