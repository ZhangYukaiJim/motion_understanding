from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass

from .text_normalization import normalize_caption


class MissingCaptionMetricDependencyError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class CaptionMetricBundle:
    values: dict[str, float]
    normalized_response: str
    normalized_references: list[str]


def compute_caption_metrics(
    *,
    response: str,
    references: Sequence[str],
    metrics: Sequence[str],
    normalize: bool = True,
    normalization: str = "caption_v1",
) -> CaptionMetricBundle:
    normalized_response = normalize_caption(response, version=normalization) if normalize else response.strip()
    normalized_references = [
        normalize_caption(reference, version=normalization) if normalize else reference.strip()
        for reference in references
    ]
    metric_values: dict[str, float] = {}
    if not normalized_references:
        return CaptionMetricBundle(
            values=metric_values,
            normalized_response=normalized_response,
            normalized_references=normalized_references,
        )

    requested = tuple(str(metric).lower() for metric in metrics)
    if "rouge_l" in requested:
        metric_values["rouge_l"] = _compute_rouge_l(normalized_response, normalized_references)
    if "bleu" in requested:
        metric_values["bleu"] = _compute_bleu(normalized_response, normalized_references)
    if "bertscore" in requested:
        metric_values.update(_compute_bertscore(normalized_response, normalized_references))
    unsupported = sorted(set(requested).difference({"rouge_l", "bleu", "bertscore"}))
    if unsupported:
        raise ValueError(f"Unsupported caption metrics requested: {unsupported}")
    return CaptionMetricBundle(
        values=metric_values,
        normalized_response=normalized_response,
        normalized_references=normalized_references,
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
    rouge_scorer = _import_metric_dependency("rouge_score.rouge_scorer", "rouge_l")
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return max(float(scorer.score(reference, response)["rougeL"].fmeasure) for reference in references)


def _compute_bleu(response: str, references: Sequence[str]) -> float:
    sacrebleu = _import_metric_dependency("sacrebleu", "bleu")
    return float(sacrebleu.sentence_bleu(response, list(references)).score) / 100.0


def _compute_bertscore(response: str, references: Sequence[str]) -> dict[str, float]:
    bert_score = _import_metric_dependency("bert_score", "bertscore")
    best_values: dict[str, float] | None = None
    for reference in references:
        precision, recall, f1 = bert_score.score([response], [reference], lang="en", verbose=False)
        values = {
            "bertscore_precision": float(precision[0].item()),
            "bertscore_recall": float(recall[0].item()),
            "bertscore_f1": float(f1[0].item()),
        }
        if best_values is None or values["bertscore_f1"] > best_values["bertscore_f1"]:
            best_values = values
    if best_values is None:
        return {}
    return best_values


def _import_metric_dependency(module_name: str, metric_name: str):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise MissingCaptionMetricDependencyError(
            f"Metric {metric_name!r} requires optional dependency {module_name!r}. Install evaluation dependencies with `uv sync --extra eval`."
        ) from exc
