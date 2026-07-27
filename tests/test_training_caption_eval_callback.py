from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import lightning as L
import pytest
import torch

from motion_understanding.data import PoseImageDataConfig, PoseImageDataModule
from motion_understanding.evaluation import CaptionEvalConfig
from motion_understanding.lightning import CaptionEvalValidationCallback, TrainingCaptionEvalConfig


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT_PATH = REPO_ROOT / "scripts" / "train.py"
if str(TRAIN_SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(TRAIN_SCRIPT_PATH.parent))
SPEC = importlib.util.spec_from_file_location("train_script_module", TRAIN_SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
train_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train_script)


class TinyStudent(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))


class RecordingModule(L.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.student = TinyStudent()
        self.logged: list[dict[str, object]] = []

    def log(self, name, value, **kwargs) -> None:  # type: ignore[override]
        self.logged.append({"name": name, "value": value, **kwargs})


class RecordingLogger:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    def log_metrics(self, metrics, step=None) -> None:
        self.records.append({"metrics": dict(metrics), "step": step})


def _build_callback(**train_validation_overrides) -> CaptionEvalValidationCallback:
    return CaptionEvalValidationCallback(
        caption_eval_config=CaptionEvalConfig(
            mode="student_swap",
            vlm_config="configs/vlm/gemma3_4b_siglip_so400m.yaml",
            reference_caption_model_key="google/gemma-3-4b-it__google/siglip-so400m-patch14-384",
            metrics=("rouge_l",),
            show_progress=False,
        ),
        train_validation_config=TrainingCaptionEvalConfig(enabled=True, **train_validation_overrides),
        model_config=train_script.build_model_config({}),
        data_config=PoseImageDataConfig(manifest_path="/tmp/unused.json", image_size=32),
        experiment_name="unit_test_exp",
    )


def test_training_callbacks_disabled_by_default():
    checkpoint = object()
    callbacks = train_script.build_training_callbacks(
        checkpoint=checkpoint,
        experiment={"experiment_name": "unit_test_exp"},
        experiment_name="unit_test_exp",
        data_config=PoseImageDataConfig(manifest_path="/tmp/manifest.json"),
        model_config=train_script.build_model_config({}),
    )

    assert callbacks == [checkpoint]


def test_training_callbacks_add_caption_eval_when_enabled():
    checkpoint = object()
    callbacks = train_script.build_training_callbacks(
        checkpoint=checkpoint,
        experiment={
            "experiment_name": "unit_test_exp",
            "caption_eval": {
                "vlm_config": "configs/vlm/gemma3_4b_siglip_so400m.yaml",
                "train_validation": {"enabled": True},
            },
        },
        experiment_name="unit_test_exp",
        data_config=PoseImageDataConfig(manifest_path="/tmp/manifest.json"),
        model_config=train_script.build_model_config({}),
    )

    assert len(callbacks) == 2
    assert isinstance(callbacks[1], CaptionEvalValidationCallback)


def test_callback_skips_during_sanity_check(monkeypatch: pytest.MonkeyPatch, sample_pose_dataset: Path):
    callback = _build_callback(skip_sanity_check=True)
    datamodule = PoseImageDataModule(PoseImageDataConfig(manifest_path=str(sample_pose_dataset), image_size=32))
    datamodule.setup("fit")
    trainer = type("TrainerStub", (), {"sanity_checking": True, "is_global_zero": True, "current_epoch": 0, "global_step": 0, "datamodule": datamodule})()
    module = RecordingModule()
    module.student.train(True)

    def _unexpected(*_args, **_kwargs):
        raise AssertionError("evaluate_dataloader should not run during sanity checking")

    monkeypatch.setattr(
        "motion_understanding.evaluation.vlm_evaluator.DatasetVLMEvaluator.evaluate_dataloader",
        _unexpected,
    )

    callback.on_validation_epoch_end(trainer, module)

    assert module.logged == []
    assert module.student.training is True


def test_callback_respects_every_n_epochs(monkeypatch: pytest.MonkeyPatch, sample_pose_dataset: Path):
    callback = _build_callback(every_n_epochs=2, save_outputs=False)
    datamodule = PoseImageDataModule(PoseImageDataConfig(manifest_path=str(sample_pose_dataset), image_size=32))
    datamodule.setup("fit")
    module = RecordingModule()
    module.student.train(True)
    calls: list[int] = []

    monkeypatch.setattr(
        "motion_understanding.lightning.callbacks.caption_eval_validation.CaptionEvalValidationCallback._get_or_build_host",
        lambda self: object(),
    )

    def _evaluate(self, *, dataloader, config):
        calls.append(len(dataloader.dataset))
        return [], {"num_samples": len(dataloader.dataset), "rouge_l": 0.5}

    monkeypatch.setattr(
        "motion_understanding.evaluation.vlm_evaluator.DatasetVLMEvaluator.evaluate_dataloader",
        _evaluate,
    )

    logger = RecordingLogger()
    trainer0 = type("TrainerStub", (), {"sanity_checking": False, "is_global_zero": True, "current_epoch": 0, "global_step": 0, "datamodule": datamodule, "logger": logger, "loggers": [logger]})()
    trainer1 = type("TrainerStub", (), {"sanity_checking": False, "is_global_zero": True, "current_epoch": 1, "global_step": 0, "datamodule": datamodule, "logger": logger, "loggers": [logger]})()
    callback.on_validation_epoch_end(trainer0, module)
    callback.on_validation_epoch_end(trainer1, module)

    assert calls == [2]
    assert logger.records == [{"metrics": {"val_caption/num_samples": 2.0, "val_caption/rouge_l": 0.5}, "step": 0}]


def test_callback_logs_metrics_and_restores_student_mode(monkeypatch: pytest.MonkeyPatch, sample_pose_dataset: Path, tmp_path: Path):
    callback = CaptionEvalValidationCallback(
        caption_eval_config=CaptionEvalConfig(
            mode="student_swap",
            vlm_config="configs/vlm/gemma3_4b_siglip_so400m.yaml",
            reference_caption_model_key="google/gemma-3-4b-it__google/siglip-so400m-patch14-384",
            metrics=("rouge_l", "bleu"),
            show_progress=False,
        ),
        train_validation_config=TrainingCaptionEvalConfig(
            enabled=True,
            max_samples=2,
            batch_size=2,
            save_outputs=True,
            output_path=str(tmp_path / "${experiment_name}_${epoch}.jsonl"),
            metrics_path=str(tmp_path / "${experiment_name}_${epoch}.json"),
        ),
        model_config=train_script.build_model_config({}),
        data_config=PoseImageDataConfig(manifest_path=str(sample_pose_dataset), image_size=32),
        experiment_name="unit_test_exp",
    )
    datamodule = PoseImageDataModule(PoseImageDataConfig(manifest_path=str(sample_pose_dataset), image_size=32))
    datamodule.setup("fit")
    csv_logger = RecordingLogger()
    wandb_logger = RecordingLogger()
    trainer = type("TrainerStub", (), {"sanity_checking": False, "is_global_zero": True, "current_epoch": 0, "global_step": 7, "datamodule": datamodule, "logger": csv_logger, "loggers": [csv_logger, wandb_logger]})()
    module = RecordingModule()
    module.student.train(True)

    monkeypatch.setattr(
        "motion_understanding.lightning.callbacks.caption_eval_validation.CaptionEvalValidationCallback._get_or_build_host",
        lambda self: object(),
    )

    def _evaluate(self, *, dataloader, config):
        assert config.metric_batch_size == 4
        assert config.bertscore_device == "cpu"
        return [
            {"sample_id": "a", "references": ["ref"], "metrics": {"rouge_l": 0.5}, "response": "caption"},
            {"sample_id": "b", "references": ["ref"], "metrics": {"rouge_l": 0.7}, "response": "caption"},
        ], {"num_samples": 2, "rouge_l": 0.6, "bleu": 0.4}

    monkeypatch.setattr(
        "motion_understanding.evaluation.vlm_evaluator.DatasetVLMEvaluator.evaluate_dataloader",
        _evaluate,
    )

    callback.on_validation_epoch_end(trainer, module)

    assert module.student.training is True
    assert {entry["name"] for entry in module.logged} == {"val_caption/num_samples", "val_caption/rouge_l", "val_caption/bleu"}
    assert all(entry["logger"] is False for entry in module.logged)
    expected_logger_record = {
        "metrics": {
            "val_caption/num_samples": 2.0,
            "val_caption/rouge_l": 0.6,
            "val_caption/bleu": 0.4,
        },
        "step": 7,
    }
    assert csv_logger.records == [expected_logger_record]
    assert wandb_logger.records == [expected_logger_record]
    payload = json.loads((tmp_path / "unit_test_exp_0.json").read_text(encoding="utf-8"))
    assert payload["selected_indices"] == list(callback._selected_indices or [])


def test_callback_runs_on_train_step_interval(monkeypatch: pytest.MonkeyPatch, sample_pose_dataset: Path, tmp_path: Path):
    callback = CaptionEvalValidationCallback(
        caption_eval_config=CaptionEvalConfig(
            mode="student_swap",
            vlm_config="configs/vlm/gemma3_4b_siglip_so400m.yaml",
            reference_caption_model_key="google/gemma-3-4b-it__google/siglip-so400m-patch14-384",
            metrics=("rouge_l",),
            show_progress=False,
        ),
        train_validation_config=TrainingCaptionEvalConfig(
            enabled=True,
            every_n_epochs=None,
            every_n_train_steps=3,
            max_samples=2,
            batch_size=2,
            save_outputs=True,
            output_path=str(tmp_path / "${experiment_name}_${global_step}.jsonl"),
            metrics_path=str(tmp_path / "${experiment_name}_${global_step}.json"),
        ),
        model_config=train_script.build_model_config({}),
        data_config=PoseImageDataConfig(manifest_path=str(sample_pose_dataset), image_size=32),
        experiment_name="unit_test_exp",
    )
    datamodule = PoseImageDataModule(PoseImageDataConfig(manifest_path=str(sample_pose_dataset), image_size=32))
    datamodule.setup("fit")
    module = RecordingModule()
    module.student.train(True)
    calls: list[int] = []

    monkeypatch.setattr(
        "motion_understanding.lightning.callbacks.caption_eval_validation.CaptionEvalValidationCallback._get_or_build_host",
        lambda self: object(),
    )

    def _evaluate(self, *, dataloader, config):
        calls.append(int(config.max_samples or 0))
        return [], {"num_samples": 2, "rouge_l": 0.5}

    monkeypatch.setattr(
        "motion_understanding.evaluation.vlm_evaluator.DatasetVLMEvaluator.evaluate_dataloader",
        _evaluate,
    )

    logger = RecordingLogger()
    trainer0 = type("TrainerStub", (), {"sanity_checking": False, "is_global_zero": True, "current_epoch": 0, "global_step": 0, "datamodule": datamodule, "logger": logger, "loggers": [logger]})()
    trainer2 = type("TrainerStub", (), {"sanity_checking": False, "is_global_zero": True, "current_epoch": 0, "global_step": 2, "datamodule": datamodule, "logger": logger, "loggers": [logger]})()
    trainer3 = type("TrainerStub", (), {"sanity_checking": False, "is_global_zero": True, "current_epoch": 0, "global_step": 3, "datamodule": datamodule, "logger": logger, "loggers": [logger]})()

    callback.on_train_batch_end(trainer0, module, outputs=None, batch=None, batch_idx=0)
    callback.on_train_batch_end(trainer2, module, outputs=None, batch=None, batch_idx=1)
    callback.on_train_batch_end(trainer3, module, outputs=None, batch=None, batch_idx=2)

    assert calls == [2]
    assert module.student.training is True
    assert {entry["name"] for entry in module.logged} == {"val_caption/num_samples", "val_caption/rouge_l"}
    assert all(entry["logger"] is False for entry in module.logged)
    assert all(bool(entry["on_step"]) for entry in module.logged)
    assert logger.records == [{"metrics": {"val_caption/num_samples": 2.0, "val_caption/rouge_l": 0.5}, "step": 3}]
    payload = json.loads((tmp_path / "unit_test_exp_3.json").read_text(encoding="utf-8"))
    assert payload["trigger"] == "step"


def test_callback_subset_selection_is_deterministic():
    callback_a = _build_callback(max_samples=2, subset_strategy="fixed_random", subset_seed=123)
    callback_b = _build_callback(max_samples=2, subset_strategy="fixed_random", subset_seed=123)
    callback_first = _build_callback(max_samples=2, subset_strategy="first_n")

    assert callback_a._select_subset_indices(5) == callback_b._select_subset_indices(5)
    assert callback_first._select_subset_indices(5) == [0, 1]


def test_callback_builds_frame_level_subset_before_selection(sample_pose_dataset: Path):
    datamodule = PoseImageDataModule(
        PoseImageDataConfig(
            manifest_path=str(sample_pose_dataset),
            image_size=32,
            person_selection="all",
        )
    )
    datamodule.setup("fit")
    assert datamodule.val_dataset is not None
    for sample in datamodule.val_dataset.samples:
        detections_path = Path(sample.detections_path)
        detections = json.loads(detections_path.read_text(encoding="utf-8"))
        detections["num_persons"] = 2
        detections["persons"] = [
            {"person_id": 0, "bbox_xyxy": [0.0, 0.0, 10.0, 10.0]},
            {"person_id": 1, "bbox_xyxy": [12.0, 0.0, 22.0, 10.0]},
        ]
        detections_path.write_text(json.dumps(detections), encoding="utf-8")

    datamodule.setup("fit")
    assert datamodule.val_dataset is not None
    assert len(datamodule.val_dataset) == 4
    callback = _build_callback(max_samples=3, subset_strategy="first_n")

    subset = callback._get_or_build_subset(datamodule)

    assert subset is not None
    assert len(subset) == 2
    assert subset.dataset.person_selection == "primary"
    assert callback._selected_indices == [0, 1]
    assert len({sample.frame_index for sample in subset.dataset.samples}) == 2
    assert datamodule.config.person_selection == "all"


def test_training_caption_eval_config_validation():
    with pytest.raises(ValueError, match="every_n_epochs"):
        TrainingCaptionEvalConfig(enabled=True, every_n_epochs=0)

    with pytest.raises(ValueError, match="every_n_train_steps"):
        TrainingCaptionEvalConfig(enabled=True, every_n_epochs=None, every_n_train_steps=0)

    with pytest.raises(ValueError, match="At least one of every_n_epochs or every_n_train_steps"):
        TrainingCaptionEvalConfig(enabled=True, every_n_epochs=None, every_n_train_steps=None)

    config = TrainingCaptionEvalConfig(enabled=True, every_n_epochs=None, every_n_train_steps=10)
    assert config.every_n_epochs is None
    assert config.every_n_train_steps == 10


def test_build_trainer_config_preserves_checkpoint_and_adds_callback(tmp_path: Path):
    args = argparse.Namespace(
        max_epochs=None,
        accelerator=None,
        devices=None,
        fast_dev_run=False,
        default_root_dir=str(tmp_path / "outputs"),
        manifest_path=None,
        seed=None,
    )
    trainer_config = train_script.build_trainer_config(
        {"max_epochs": 1},
        args,
        experiment={
            "experiment_name": "unit_test_exp",
            "caption_eval": {
                "vlm_config": "configs/vlm/gemma3_4b_siglip_so400m.yaml",
                "train_validation": {"enabled": True},
            },
        },
        experiment_name="unit_test_exp",
        data_config=PoseImageDataConfig(manifest_path="/tmp/manifest.json"),
        model_config=train_script.build_model_config({}),
    )

    assert len(trainer_config["callbacks"]) == 2
    assert isinstance(trainer_config["callbacks"][1], CaptionEvalValidationCallback)
