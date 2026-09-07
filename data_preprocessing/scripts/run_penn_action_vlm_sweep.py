from __future__ import annotations

import argparse
import base64
import gc
import json
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Any, Protocol, Sequence

import torch
import yaml
from PIL import Image
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from motion_understanding.inference.vlm_hosts import build_vlm_host  # noqa: E402
from motion_understanding.utils.config import _load_yaml  # noqa: E402
from run_penn_action_mesh_demo import (  # noqa: E402
    CONDITIONS,
    CONDITION_LABELS,
    parse_closed_set_label,
)


SWEEP_VERSION = "penn_action_vlm_sweep_v1"
PROFILES = ("baseline", "condition_v1", "condition_v2", "cot", "fewshot", "cot_fewshot")
PROMPT_VERSIONS = {
    "baseline": 1,
    "condition_v1": 1,
    "condition_v2": 1,
    "cot": 2,
    "fewshot": 1,
    "cot_fewshot": 2,
}

CONDITION_CONTEXT = {
    "rgb": (
        "These are original RGB frames. Use body motion, visible objects, contact, and scene context."
    ),
    "mesh_overlay": (
        "The person has been replaced by a neutral-gray shaded 3D human mesh aligned to the original frames. "
        "The surrounding RGB background and visible objects are real scene evidence. Treat the gray mesh as the "
        "acting person, not as an animation or rendering action."
    ),
    "mesh_only": (
        "Only a neutral-gray shaded 3D human mesh is shown on black. The background and all manipulated objects "
        "were intentionally removed. Infer the action from the person's posture and temporal motion; absence of an "
        "object is not evidence that an object-related action is impossible."
    ),
}

DISCRIMINATION_GUIDE = (
    "Use the full temporal trajectory, not a single pose. Distinguish horizontal floor support (push_ups) from "
    "supine torso flexion (sit_ups) and supine arm pressing (bench_press); repeated vertical hip/knee flexion "
    "(squats) from a floor-to-overhead lift (clean_and_jerk); symmetric arm-and-leg spreading (jumping_jacks) "
    "from compact repeated hopping (jump_rope); and throwing, serving, and two-handed swinging by arm path, torso "
    "rotation, stance, and follow-through. Use any visible sports equipment or scene layout when available."
)

FEWSHOT_EXAMPLES = """Reference examples:
- Observation: the body stays face-down and horizontal while the arms repeatedly bend and extend against the ground. Answer: {"label":"push_ups"}
- Observation: the body lies face-up and repeatedly curls the torso toward bent knees. Answer: {"label":"sit_ups"}
- Observation: from standing, hips and knees repeatedly lower and rise while the torso stays mostly upright. Answer: {"label":"squats"}
- Observation: arms and legs repeatedly spread outward together and return inward. Answer: {"label":"jumping_jacks"}
- Observation: small repeated hops occur while both hands rotate near the sides; the rope may be invisible. Answer: {"label":"jump_rope"}
- Observation: a side-on two-handed swing rotates the torso and follows through across the body. Answer: {"label":"baseball_swing"}
- Observation: one arm reaches upward before an overhead racket-like striking motion. Answer: {"label":"tennis_serve"}
- Observation: the body lifts from a deep crouch and finishes with both arms extended overhead; the bar may be invisible. Answer: {"label":"clean_and_jerk"}"""


class MultiImageRunner(Protocol):
    model_name: str

    def generate(
        self, *, prompt: str, image_paths: Sequence[Path], reasoning: bool
    ) -> tuple[str, str | None]: ...

    def close(self) -> None: ...


class TransformersRunner:
    def __init__(self, spec: dict[str, Any]) -> None:
        config_path = Path(spec["config"])
        if not config_path.is_absolute():
            config_path = REPO_ROOT / config_path
        config = _load_yaml(config_path)
        config["device"] = str(spec.get("device", config.get("device", "auto")))
        config["torch_dtype"] = str(
            spec.get("torch_dtype", config.get("torch_dtype", "auto"))
        )
        config.setdefault("generation", {})["max_new_tokens"] = int(
            spec.get("max_new_tokens", 192)
        )
        config["generation"]["do_sample"] = False
        self.host = build_vlm_host(config)
        self.model_name = str(config["pretrained_model_name"])

    def generate(
        self, *, prompt: str, image_paths: Sequence[Path], reasoning: bool
    ) -> tuple[str, str | None]:
        del reasoning
        images = [Image.open(path).convert("RGB") for path in image_paths]
        try:
            result = self.host.generate_multi_image(
                prompt=prompt, images=images, mode="native"
            )
        finally:
            for image in images:
                image.close()
        return result.response, None

    def close(self) -> None:
        del self.host
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class OllamaRunner:
    def __init__(self, spec: dict[str, Any]) -> None:
        self.model_name = str(spec["model"])
        self.base_url = str(spec.get("base_url", "http://127.0.0.1:11434")).rstrip("/")
        self.max_new_tokens = int(spec.get("max_new_tokens", 192))
        self.reasoning_max_new_tokens = int(
            spec.get("reasoning_max_new_tokens", max(self.max_new_tokens, 512))
        )
        self.supports_thinking = bool(spec.get("supports_thinking", False))
        self.num_ctx = int(spec.get("num_ctx", 32768))
        self.timeout_seconds = float(spec.get("timeout_seconds", 600.0))
        self.unload_on_close = bool(spec.get("unload_on_close", True))

    def generate(
        self, *, prompt: str, image_paths: Sequence[Path], reasoning: bool
    ) -> tuple[str, str | None]:
        use_native_thinking = reasoning and self.supports_thinking
        num_predict = (
            self.reasoning_max_new_tokens
            if use_native_thinking
            else self.max_new_tokens
        )
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [
                        base64.b64encode(path.read_bytes()).decode("ascii")
                        for path in image_paths
                    ],
                }
            ],
            "stream": False,
            "think": use_native_thinking,
            "keep_alive": "15m",
            "options": {
                "temperature": 0,
                "seed": 0,
                "num_predict": num_predict,
                "num_ctx": self.num_ctx,
            },
        }
        response = self._post("/api/chat", payload)
        message = response.get("message")
        if not isinstance(message, dict):
            raise RuntimeError(f"Ollama response is missing message: {response}")
        content = str(message.get("content", "")).strip()
        thinking = str(message.get("thinking", "")).strip() or None
        if not content and use_native_thinking:
            payload["think"] = False
            payload["options"]["num_predict"] = self.max_new_tokens
            fallback = self._post("/api/chat", payload)
            fallback_message = fallback.get("message")
            if isinstance(fallback_message, dict):
                content = str(fallback_message.get("content", "")).strip()
        if not content:
            raise RuntimeError(
                f"Ollama returned an empty response for {self.model_name}; "
                f"thinking_chars={len(thinking or '')}, num_predict={num_predict}"
            )
        return content, thinking

    def close(self) -> None:
        if not self.unload_on_close:
            return
        try:
            self._post("/api/generate", {"model": self.model_name, "keep_alive": 0})
        except RuntimeError:
            pass

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout_seconds
            ) as response:
                result = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Ollama request failed for {self.model_name}: {exc}"
            ) from exc
        if not isinstance(result, dict):
            raise RuntimeError(
                f"Ollama returned a non-object response: {type(result).__name__}"
            )
        if result.get("error"):
            raise RuntimeError(f"Ollama error for {self.model_name}: {result['error']}")
        return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Penn Action VLM model and prompt ablations."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/eval/penn_action_vlm_sweep.yaml",
    )
    parser.add_argument(
        "--stage", choices=("import-baseline", "run", "report", "all"), default="all"
    )
    parser.add_argument("--model", action="append", default=None)
    parser.add_argument("--profile", action="append", default=None)
    parser.add_argument(
        "--condition", action="append", choices=CONDITIONS, default=None
    )
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Sweep config must be a mapping: {path}")
    return payload


def build_prompt(profile: str, *, condition: str, action_labels: Sequence[str]) -> str:
    if profile not in PROFILES:
        raise ValueError(f"Unknown prompt profile: {profile}")
    labels = ", ".join(action_labels)
    base = "The images are evenly sampled video frames in chronological order. "
    if profile != "baseline":
        base += CONDITION_CONTEXT[condition] + " "
    if profile in {"condition_v2", "cot", "fewshot", "cot_fewshot"}:
        base += DISCRIMINATION_GUIDE + " "
    if profile in {"fewshot", "cot_fewshot"}:
        base += FEWSHOT_EXAMPLES + " "
    base += f"Choose the single best action label from this list: {labels}. "
    if profile in {"cot", "cot_fewshot"}:
        base += (
            "Analyze step by step internally about body orientation, motion over time, object interaction, and "
            "the closest competing labels. Do not reveal the intermediate reasoning. Return only a final JSON "
            "object in the form "
            '{"label":"one_label_from_the_list","evidence":"one short sentence"}.'
        )
    else:
        base += 'Return JSON only in the form {"label":"one_label_from_the_list"}.'
    return base


def import_baseline(config: dict[str, Any]) -> int:
    source = _load_jsonl(Path(config["baseline_predictions_path"]))
    output_path = _predictions_path(config)
    existing = _load_jsonl(output_path) if output_path.is_file() else []
    existing_keys = {_record_key(record) for record in existing}
    added = 0
    for record in source:
        if record.get("prompt_mode") != "closed_set":
            continue
        imported = {
            "sweep_version": SWEEP_VERSION,
            "model_key": "gemma3_4b",
            "model_name": record.get("host_model", "google/gemma-3-4b-it"),
            "backend": "transformers",
            "profile": "baseline",
            "prompt_version": PROMPT_VERSIONS["baseline"],
            "sequence_id": record["sequence_id"],
            "action": record["action"],
            "condition": record["condition"],
            "prompt": record["prompt"],
            "response": record["response"],
            "thinking": None,
            "parsed_label": record["parsed_label"],
            "correct": record["correct"],
            "elapsed_seconds": None,
            "imported": True,
        }
        if _record_key(imported) in existing_keys:
            continue
        _append_jsonl(output_path, imported)
        existing_keys.add(_record_key(imported))
        added += 1
    return added


def run_sweep(config: dict[str, Any], args: argparse.Namespace) -> None:
    manifest = _load_json(Path(config["manifest_path"]))
    clips = list(manifest["clips"])
    if args.max_clips is not None:
        clips = clips[: args.max_clips]
    models = list(args.model or config["models"].keys())
    profiles = list(args.profile or config["prompt_profiles"])
    conditions = list(args.condition or CONDITIONS)
    unknown_models = sorted(set(models).difference(config["models"]))
    unknown_profiles = sorted(set(profiles).difference(PROFILES))
    if unknown_models:
        raise ValueError(f"Unknown models: {unknown_models}")
    if unknown_profiles:
        raise ValueError(f"Unknown profiles: {unknown_profiles}")

    output_path = _predictions_path(config)
    if args.overwrite and output_path.exists():
        output_path.unlink()
    existing = _load_jsonl(output_path) if output_path.is_file() else []
    completed = {
        _record_key(record)
        for record in existing
        if record.get("sweep_version") == SWEEP_VERSION and _is_current_prompt(record)
    }

    for model_key in models:
        runner = _build_runner(dict(config["models"][model_key]))
        try:
            jobs = [
                (profile, clip, condition)
                for profile in profiles
                for clip in clips
                for condition in conditions
                if (
                    model_key,
                    profile,
                    clip["sequence_id"],
                    condition,
                    PROMPT_VERSIONS[profile],
                )
                not in completed
            ]
            for profile, clip, condition in tqdm(
                jobs, desc=f"{model_key} sweep", unit="prediction"
            ):
                image_paths = [
                    Path(frame["condition_paths"][condition])
                    for frame in clip["frames"]
                ]
                prompt = build_prompt(
                    profile,
                    condition=condition,
                    action_labels=manifest["action_labels"],
                )
                started = time.perf_counter()
                response, thinking = runner.generate(
                    prompt=prompt,
                    image_paths=image_paths,
                    reasoning=profile in {"cot", "cot_fewshot"},
                )
                parsed_label = parse_closed_set_label(
                    response, action_labels=manifest["action_labels"]
                )
                record = {
                    "sweep_version": SWEEP_VERSION,
                    "model_key": model_key,
                    "model_name": runner.model_name,
                    "backend": str(config["models"][model_key]["backend"]),
                    "profile": profile,
                    "prompt_version": PROMPT_VERSIONS[profile],
                    "sequence_id": clip["sequence_id"],
                    "action": clip["action"],
                    "condition": condition,
                    "prompt": prompt,
                    "response": response,
                    "thinking": thinking,
                    "parsed_label": parsed_label,
                    "correct": parsed_label == clip["action"]
                    if parsed_label is not None
                    else False,
                    "elapsed_seconds": time.perf_counter() - started,
                    "imported": False,
                }
                _append_jsonl(output_path, record)
                completed.add(_record_key(record))
        finally:
            runner.close()
    write_summary(config)


def summarize(
    records: Sequence[dict[str, Any]], *, expected_per_condition: int | None = None
) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = (record["model_key"], record["profile"], record["condition"])
        grouped[key].append(record)
    runs: dict[str, dict[str, Any]] = {}
    for (model, profile, condition), condition_records in grouped.items():
        run = runs.setdefault(
            f"{model}/{profile}",
            {"model_key": model, "profile": profile, "by_condition": {}},
        )
        timings = [
            float(record["elapsed_seconds"])
            for record in condition_records
            if record.get("elapsed_seconds") is not None
        ]
        correct = sum(bool(record.get("correct")) for record in condition_records)
        total = len(condition_records)
        run["by_condition"][condition] = {
            "correct": correct,
            "total": total,
            "accuracy": correct / total,
            "unparsed": sum(
                record.get("parsed_label") is None for record in condition_records
            ),
            "mean_seconds": sum(timings) / len(timings) if timings else None,
            "timed_count": len(timings),
            "complete": expected_per_condition is None
            or total == expected_per_condition,
        }
    for run in runs.values():
        metrics = list(run["by_condition"].values())
        total = sum(item["total"] for item in metrics)
        correct = sum(item["correct"] for item in metrics)
        timed_total = sum(
            item["mean_seconds"] * item["timed_count"]
            for item in metrics
            if item["mean_seconds"] is not None
        )
        timed_count = sum(item["timed_count"] for item in metrics)
        run["overall"] = {
            "correct": correct,
            "total": total,
            "accuracy": correct / total,
            "unparsed": sum(item["unparsed"] for item in metrics),
            "mean_seconds": timed_total / timed_count if timed_count else None,
            "complete": len(metrics) == len(CONDITIONS)
            and all(item["complete"] for item in metrics),
        }
    return {"sweep_version": SWEEP_VERSION, "runs": runs}


def write_summary(config: dict[str, Any]) -> Path:
    records = [
        record
        for record in _load_jsonl(_predictions_path(config))
        if _is_current_prompt(record)
    ]
    manifest = _load_json(Path(config["manifest_path"]))
    summary = summarize(records, expected_per_condition=len(manifest["clips"]))
    output_root = Path(config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    rows = []
    for run in sorted(
        summary["runs"].values(), key=lambda item: (item["model_key"], item["profile"])
    ):
        condition_cells = []
        for condition in CONDITIONS:
            metric = run["by_condition"].get(condition)
            if metric is None:
                condition_cells.append("-")
                continue
            partial = " partial" if not metric["complete"] else ""
            condition_cells.append(
                f"{metric['correct']}/{metric['total']} ({metric['accuracy']:.1%}){partial}"
            )
        overall = run["overall"]
        overall_partial = " partial" if not overall["complete"] else ""
        mean_seconds = (
            "-" if overall["mean_seconds"] is None else f"{overall['mean_seconds']:.2f}"
        )
        rows.append(
            "<tr>"
            f"<th>{escape(run['model_key'])}</th><td>{escape(run['profile'])}</td>"
            + "".join(f"<td>{escape(value)}</td>" for value in condition_cells)
            + f"<td>{overall['correct']}/{overall['total']} ({overall['accuracy']:.1%}){overall_partial}</td>"
            + f"<td>{overall['unparsed']}</td><td>{mean_seconds}</td></tr>"
        )
    report = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Penn Action VLM sweep</title><style>body{{font-family:system-ui,sans-serif;margin:24px;background:#101214;color:#edf1f3}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #465057;padding:9px;text-align:left}}thead th{{background:#242a2e}}tbody th{{white-space:nowrap}}</style></head><body><h1>Penn Action VLM model and prompt sweep</h1><p>Partial rows have fewer than the expected clips in at least one input condition.</p><table><thead><tr><th>Model</th><th>Prompt</th><th>{escape(CONDITION_LABELS["rgb"])}</th><th>{escape(CONDITION_LABELS["mesh_overlay"])}</th><th>{escape(CONDITION_LABELS["mesh_only"])}</th><th>Overall</th><th>Unparsed</th><th>Mean sec</th></tr></thead><tbody>{"".join(rows)}</tbody></table></body></html>"""
    report_path = output_root / "index.html"
    report_path.write_text(report, encoding="utf-8")
    return report_path


def _build_runner(spec: dict[str, Any]) -> MultiImageRunner:
    backend = str(spec["backend"])
    if backend == "transformers":
        return TransformersRunner(spec)
    if backend == "ollama":
        return OllamaRunner(spec)
    raise ValueError(f"Unsupported backend: {backend}")


def _record_key(record: dict[str, Any]) -> tuple[str, str, str, str, int]:
    return (
        record["model_key"],
        record["profile"],
        record["sequence_id"],
        record["condition"],
        int(record.get("prompt_version", 1)),
    )


def _is_current_prompt(record: dict[str, Any]) -> bool:
    profile = str(record.get("profile", ""))
    return (
        profile in PROMPT_VERSIONS
        and int(record.get("prompt_version", 1)) == PROMPT_VERSIONS[profile]
    )


def _predictions_path(config: dict[str, Any]) -> Path:
    path = Path(config["output_root"]) / "predictions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.stage in {"import-baseline", "all"}:
        print(json.dumps({"imported_baseline": import_baseline(config)}))
    if args.stage in {"run", "all"}:
        run_sweep(config, args)
    if args.stage in {"report", "all"}:
        print(json.dumps({"report": str(write_summary(config))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
