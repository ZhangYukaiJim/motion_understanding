from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from motion_understanding.evaluation import (  # noqa: E402
    BatchedCaptionMetricComputer,
    CaptionMetricConfig,
    aggregate_caption_metrics,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score generated caption JSONL in efficient metric batches.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--metrics", default="rouge_l,bleu,bertscore")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bertscore-model-name", default="roberta-large")
    parser.add_argument("--device", default=None)
    parser.add_argument("--normalization", default="caption_v1")
    parser.add_argument("--no-normalize", action="store_true")
    return parser


def load_records(path: Path) -> list[dict]:
    records = []
    for line_number, line in enumerate(path.expanduser().resolve().read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if "response" not in payload or "references" not in payload:
            raise KeyError(f"Missing response/references in {path} line {line_number}")
        records.append(payload)
    return records


def score_records(
    records: list[dict],
    *,
    metrics: tuple[str, ...],
    batch_size: int,
    bertscore_model_name: str,
    device: str | None,
    normalize: bool,
    normalization: str,
) -> list[dict]:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    computer = BatchedCaptionMetricComputer(
        CaptionMetricConfig(
            metrics=metrics,
            normalize=normalize,
            normalization=normalization,
            metric_batch_size=batch_size,
            bertscore_model_name=bertscore_model_name,
            bertscore_device=device,
        )
    )
    scored = []
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        bundles = computer.compute_batch(
            responses=[str(record["response"]) for record in chunk],
            references=[list(record["references"]) for record in chunk],
        )
        for record, bundle in zip(chunk, bundles, strict=True):
            scored.append({**record, "metrics": bundle.values})
    return scored


def main() -> None:
    args = build_parser().parse_args()
    metrics = tuple(part.strip() for part in args.metrics.split(",") if part.strip())
    if not metrics:
        raise ValueError("--metrics must contain at least one metric")
    records = load_records(args.input)
    scored = score_records(
        records,
        metrics=metrics,
        batch_size=args.batch_size,
        bertscore_model_name=args.bertscore_model_name,
        device=args.device,
        normalize=not args.no_normalize,
        normalization=args.normalization,
    )
    output_path = args.output.expanduser().resolve()
    metrics_path = args.metrics_output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(record, ensure_ascii=True) + "\n" for record in scored),
        encoding="utf-8",
    )
    aggregate = aggregate_caption_metrics(scored)
    aggregate.update(
        {
            "input_path": str(args.input.expanduser().resolve()),
            "output_path": str(output_path),
            "metrics_output_path": str(metrics_path),
        }
    )
    metrics_path.write_text(json.dumps(aggregate, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
