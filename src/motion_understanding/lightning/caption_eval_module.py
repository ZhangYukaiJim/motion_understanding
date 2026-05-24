from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightning as L

from motion_understanding.evaluation import CaptionEvalConfig, DatasetVLMEvaluator
from motion_understanding.inference.vlm_hosts import Gemma3Host
from motion_understanding.models import PoseImageEncoder
from motion_understanding.models.vlm_teachers.base import BaseVisionTeacher


class CaptionEvalLightningModule(L.LightningModule):
    def __init__(
        self,
        *,
        host: Gemma3Host,
        student: PoseImageEncoder | None,
        teacher: BaseVisionTeacher | None,
        config: CaptionEvalConfig,
    ) -> None:
        super().__init__()
        self.host = host
        self.student = student
        self.teacher = teacher
        self.config = config
        self.evaluator = DatasetVLMEvaluator(host=host, student=student, teacher=teacher)
        self.metric_computer = None
        self.records: list[dict[str, Any]] = []
        self.metrics_payload: dict[str, Any] = {}
        self._output_path = Path(self.config.output_path).expanduser().resolve()
        self._metrics_output_path = Path(self.config.metrics_output_path).expanduser().resolve()
        self._output_handle = None

    def on_test_start(self) -> None:
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
        self.metric_computer = self.evaluator.build_metric_computer(self.config)
        self.records = []
        self.metrics_payload = {}
        self._output_handle = self._output_path.open("w", encoding="utf-8")

    def test_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        if self.metric_computer is None:
            raise RuntimeError("metric_computer was not initialized before test_step")
        if self._output_handle is None:
            raise RuntimeError("output handle was not initialized before test_step")
        batch_records = self.evaluator.evaluate_collated_batch(
            batch=batch,
            config=self.config,
            metric_computer=self.metric_computer,
        )
        for record in batch_records:
            payload = record.asdict()
            self._output_handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
            self.records.append(payload)

    def on_test_epoch_end(self) -> None:
        aggregate = self.evaluator.aggregate_records(self.records)
        self.metrics_payload = {
            **aggregate,
            "mode": self.config.mode,
            "output_path": str(self._output_path),
            "metrics_output_path": str(self._metrics_output_path),
        }
        for key, value in aggregate.items():
            if isinstance(value, (int, float)):
                self.log(f"test/{key}", value, prog_bar=(key in {"rouge_l", "bleu", "bertscore_f1"}), on_step=False, on_epoch=True)
        self._metrics_output_path.write_text(json.dumps(self.metrics_payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    def on_test_end(self) -> None:
        if self._output_handle is not None:
            self._output_handle.close()
            self._output_handle = None
