from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import lightning as L
import pytest

from motion_understanding.data import PoseImageDataConfig, PoseImageDataModule
from motion_understanding.evaluation import CaptionEvalConfig
from motion_understanding.inference.vlm_hosts.gemma3 import VLMGenerationResult
from motion_understanding.lightning import CaptionEvalLightningModule


class RecordingHost:
    backend_name = "recording"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate_batch(self, items, bridge=None):
        self.calls.append(
            {
                "batch_size": len(items),
                "mode": items[0].mode if items else None,
                "frame_indices": [int(item.sample_metadata["frame_index"]) for item in items],
                "bridge_type": None if bridge is None else type(bridge).__name__,
            }
        )
        return [
            VLMGenerationResult(
                response=f"caption-{index}",
                backend=self.backend_name,
                host_model="recording-host",
                mode=item.mode,
            )
            for index, item in enumerate(items)
        ]


def test_caption_eval_lightning_module_writes_ordered_jsonl(sample_pose_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class StubMetricComputer:
        def __init__(self, config) -> None:
            self.config = config

        def compute_batch(self, *, responses, references):
            return [
                SimpleNamespace(values={} if not sample_references else {"rouge_l": 0.5})
                for sample_references in references
            ]

    monkeypatch.setattr("motion_understanding.evaluation.vlm_evaluator.BatchedCaptionMetricComputer", StubMetricComputer)
    host = RecordingHost()
    datamodule = PoseImageDataModule(
        PoseImageDataConfig(
            manifest_path=str(sample_pose_dataset),
            batch_size=2,
            num_workers=0,
            image_size=32,
            load_reference_captions=True,
            reference_caption_model_key="google/gemma-3-4b-it__google/siglip-so400m-patch14-384",
        )
    )
    module = CaptionEvalLightningModule(
        host=host,
        student=None,
        teacher=None,
        config=CaptionEvalConfig(
            mode="native",
            batch_size=2,
            output_path=str(tmp_path / "captions.jsonl"),
            metrics_output_path=str(tmp_path / "metrics.json"),
            metrics=("rouge_l",),
            show_progress=False,
        ),
    )

    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        inference_mode=True,
    )
    results = trainer.test(module, datamodule=datamodule)

    assert len(results) == 1
    assert host.calls == [
        {
            "batch_size": 2,
            "mode": "native",
            "frame_indices": [1, 2],
            "bridge_type": None,
        }
    ]
    written = [json.loads(line) for line in (tmp_path / "captions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [record["frame_index"] for record in written] == [1, 2]
    assert [record["response"] for record in written] == ["caption-0", "caption-1"]
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["num_samples"] == 2
    assert module.metrics_payload["num_samples"] == 2
