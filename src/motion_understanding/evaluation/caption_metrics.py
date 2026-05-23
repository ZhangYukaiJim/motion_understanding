from __future__ import annotations

import inspect
import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .text_normalization import normalize_caption


class MissingCaptionMetricDependencyError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class CaptionMetricBundle:
    values: dict[str, float]
    normalized_response: str
    normalized_references: list[str]


@dataclass(frozen=True, slots=True)
class CaptionMetricConfig:
    metrics: tuple[str, ...] = ("rouge_l", "bleu", "bertscore")
    normalize: bool = True
    normalization: str = "caption_v1"
    metric_batch_size: int | None = None
    bertscore_model_name: str = "roberta-large"
    bertscore_device: str | None = None


class BatchedCaptionMetricComputer:
    def __init__(
        self,
        config: CaptionMetricConfig | None = None,
        *,
        bertscore_backend: Any | None = None,
    ) -> None:
        self.config = config or CaptionMetricConfig()
        self.metrics = tuple(str(metric).lower() for metric in self.config.metrics)
        unsupported = sorted(set(self.metrics).difference({"rouge_l", "bleu", "bertscore"}))
        if unsupported:
            raise ValueError(f"Unsupported caption metrics requested: {unsupported}")
        if self.config.metric_batch_size is not None and self.config.metric_batch_size < 1:
            raise ValueError("metric_batch_size must be >= 1 when provided")

        self._rouge_scorer = None
        if "rouge_l" in self.metrics:
            rouge_scorer = _import_metric_dependency("rouge_score.rouge_scorer", "rouge_l")
            self._rouge_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

        self._bertscore_backend = None
        if "bertscore" in self.metrics:
            self._bertscore_backend = bertscore_backend or _build_default_bertscore_backend(
                model_name=self.config.bertscore_model_name,
                device=self.config.bertscore_device,
            )

    def compute(self, *, response: str, references: Sequence[str]) -> CaptionMetricBundle:
        return self.compute_batch(responses=[response], references=[references])[0]

    def compute_batch(
        self,
        *,
        responses: Sequence[str],
        references: Sequence[Sequence[str]],
    ) -> list[CaptionMetricBundle]:
        if len(responses) != len(references):
            raise ValueError("responses and references must have the same batch size")

        normalized_responses = [
            normalize_caption(response, version=self.config.normalization) if self.config.normalize else response.strip()
            for response in responses
        ]
        normalized_references = [
            [
                normalize_caption(reference, version=self.config.normalization) if self.config.normalize else reference.strip()
                for reference in sample_references
            ]
            for sample_references in references
        ]
        metric_values = [{} for _ in normalized_responses]

        if "rouge_l" in self.metrics:
            for index, (response, sample_references) in enumerate(zip(normalized_responses, normalized_references, strict=True)):
                if sample_references:
                    metric_values[index]["rouge_l"] = self._compute_rouge_l(response, sample_references)

        if "bleu" in self.metrics:
            for index, (response, sample_references) in enumerate(zip(normalized_responses, normalized_references, strict=True)):
                if sample_references:
                    metric_values[index]["bleu"] = self._compute_bleu(response, sample_references)

        if "bertscore" in self.metrics:
            self._populate_bertscore(
                metric_values=metric_values,
                responses=normalized_responses,
                references=normalized_references,
            )

        return [
            CaptionMetricBundle(
                values=values,
                normalized_response=response,
                normalized_references=sample_references,
            )
            for values, response, sample_references in zip(metric_values, normalized_responses, normalized_references, strict=True)
        ]

    def _compute_rouge_l(self, response: str, references: Sequence[str]) -> float:
        if self._rouge_scorer is None:
            raise RuntimeError("ROUGE-L scorer is unavailable")
        return max(float(self._rouge_scorer.score(reference, response)["rougeL"].fmeasure) for reference in references)

    @staticmethod
    def _compute_bleu(response: str, references: Sequence[str]) -> float:
        sacrebleu = _import_metric_dependency("sacrebleu", "bleu")
        return float(sacrebleu.sentence_bleu(response, list(references)).score) / 100.0

    def _populate_bertscore(
        self,
        *,
        metric_values: list[dict[str, float]],
        responses: Sequence[str],
        references: Sequence[Sequence[str]],
    ) -> None:
        if self._bertscore_backend is None:
            raise RuntimeError("BERTScore backend is unavailable")

        flattened_candidates: list[str] = []
        flattened_references: list[str] = []
        pair_sample_indices: list[int] = []
        for sample_index, (response, sample_references) in enumerate(zip(responses, references, strict=True)):
            for reference in sample_references:
                flattened_candidates.append(response)
                flattened_references.append(reference)
                pair_sample_indices.append(sample_index)
        if not flattened_candidates:
            return

        best_values: list[dict[str, float] | None] = [None] * len(metric_values)
        chunk_size = self.config.metric_batch_size or len(flattened_candidates)
        for start in range(0, len(flattened_candidates), chunk_size):
            stop = start + chunk_size
            precision, recall, f1 = self._bertscore_backend.score(
                flattened_candidates[start:stop],
                flattened_references[start:stop],
                batch_size=self.config.metric_batch_size,
            )
            precision_values = _to_float_list(precision)
            recall_values = _to_float_list(recall)
            f1_values = _to_float_list(f1)
            for offset, (precision_value, recall_value, f1_value) in enumerate(
                zip(precision_values, recall_values, f1_values, strict=True)
            ):
                sample_index = pair_sample_indices[start + offset]
                values = {
                    "bertscore_precision": precision_value,
                    "bertscore_recall": recall_value,
                    "bertscore_f1": f1_value,
                }
                current_best = best_values[sample_index]
                if current_best is None or values["bertscore_f1"] > current_best["bertscore_f1"]:
                    best_values[sample_index] = values

        for sample_index, values in enumerate(best_values):
            if values is not None:
                metric_values[sample_index].update(values)


def compute_caption_metrics(
    *,
    response: str,
    references: Sequence[str],
    metrics: Sequence[str],
    normalize: bool = True,
    normalization: str = "caption_v1",
) -> CaptionMetricBundle:
    return BatchedCaptionMetricComputer(
        CaptionMetricConfig(
            metrics=tuple(metrics),
            normalize=normalize,
            normalization=normalization,
        )
    ).compute(
        response=response,
        references=references,
    )


def aggregate_caption_metrics(records: Sequence[dict[str, object]]) -> dict[str, float | int | list[str]]:
    metric_totals: dict[str, float] = {}
    metric_counts: dict[str, int] = {}
    num_missing_references = 0
    skipped_samples = 0
    for record in records:
        references = record.get("references", [])
        if not references:
            num_missing_references += 1
        metrics = record.get("metrics", {})
        if not metrics:
            skipped_samples += 1
            continue
        for key, value in metrics.items():
            metric_totals[key] = metric_totals.get(key, 0.0) + float(value)
            metric_counts[key] = metric_counts.get(key, 0) + 1
    aggregate: dict[str, float | int | list[str]] = {
        "num_samples": len(records),
        "num_missing_references": num_missing_references,
        "skipped_samples": skipped_samples,
        "computed_metrics": sorted(metric_totals.keys()),
    }
    for key, total in metric_totals.items():
        aggregate[key] = total / metric_counts[key]
    return aggregate


def _compute_rouge_l(response: str, references: Sequence[str]) -> float:
    return BatchedCaptionMetricComputer(CaptionMetricConfig(metrics=("rouge_l",)))._compute_rouge_l(response, references)


def _compute_bleu(response: str, references: Sequence[str]) -> float:
    return BatchedCaptionMetricComputer._compute_bleu(response, references)


def _compute_bertscore(response: str, references: Sequence[str]) -> dict[str, float]:
    return BatchedCaptionMetricComputer(CaptionMetricConfig(metrics=("bertscore",))).compute(
        response=response,
        references=references,
    ).values


class _BERTScorerBackend:
    def __init__(self, scorer: Any) -> None:
        self._scorer = scorer

    def score(self, candidates: Sequence[str], references: Sequence[str], *, batch_size: int | None = None):
        return _call_with_supported_kwargs(self._scorer.score, candidates, references, batch_size=batch_size)


class _BERTScoreFunctionBackend:
    def __init__(self, score_fn: Any, *, model_name: str, device: str | None) -> None:
        self._score_fn = score_fn
        self._model_name = model_name
        self._device = device

    def score(self, candidates: Sequence[str], references: Sequence[str], *, batch_size: int | None = None):
        kwargs: dict[str, Any] = {
            "lang": "en",
            "verbose": False,
            "model_type": self._model_name,
            "batch_size": batch_size,
        }
        if self._device is not None:
            kwargs["device"] = self._device
        return _call_with_supported_kwargs(self._score_fn, candidates, references, **kwargs)


def _build_default_bertscore_backend(*, model_name: str, device: str | None) -> Any:
    bert_score = _import_metric_dependency("bert_score", "bertscore")
    scorer_cls = getattr(bert_score, "BERTScorer", None)
    if scorer_cls is not None:
        kwargs: dict[str, Any] = {"lang": "en", "model_type": model_name}
        if device is not None:
            kwargs["device"] = device
        scorer = _call_with_supported_kwargs(scorer_cls, **kwargs)
        return _BERTScorerBackend(scorer)
    score_fn = getattr(bert_score, "score", None)
    if callable(score_fn):
        return _BERTScoreFunctionBackend(score_fn, model_name=model_name, device=device)
    raise TypeError("bert_score backend does not expose BERTScorer or score")


def _call_with_supported_kwargs(func: Any, /, *args: Any, **kwargs: Any):
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return func(*args, **kwargs)
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()):
        return func(*args, **kwargs)
    filtered_kwargs = {key: value for key, value in kwargs.items() if key in signature.parameters}
    return func(*args, **filtered_kwargs)


def _to_float_list(values: Any) -> list[float]:
    if isinstance(values, torch.Tensor):
        raw_values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        raw_values = values.tolist()
    else:
        raw_values = list(values)
    if not isinstance(raw_values, list):
        raw_values = [raw_values]
    return [float(value) for value in raw_values]


def _import_metric_dependency(module_name: str, metric_name: str):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise MissingCaptionMetricDependencyError(
            f"Metric {metric_name!r} requires optional dependency {module_name!r}. Install evaluation dependencies with `uv sync --extra eval`."
        ) from exc
