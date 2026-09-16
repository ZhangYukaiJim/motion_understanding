"""Resumable NTU ablations on immutable, synchronized baseline observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

import yaml

from run_ntu_rgbd_demo import (
    CONDITION_CONTEXT,
    CONDITION_LABELS,
    FEWSHOT_EXAMPLES,
    INFERENCE_PIPELINE_VERSION,
    _load_json,
    _load_prediction_map,
    _parse_response_object,
    _select_report_clips,
    _write_json,
    build_prompt as baseline_prompt,
    parse_closed_set_label,
    summarize_benchmark,
)
from run_penn_action_mesh_demo import _encode_webm
from run_penn_action_vlm_sweep import OllamaRunner

ROOT = Path(__file__).resolve().parents[2]
VERSION = "ntu_extensions_v1"
BACKGROUND_CONTEXT = {
    "mesh_static_background": (
        "Neutral-gray shaded human meshes are rendered on a single fixed person-free scene image. "
        "The same background is repeated in all frames. It is reconstructed from this clip, with "
        "unobserved areas inpainted if necessary; it is not evidence of object motion. "
        "Infer the action mainly from mesh motion and use visible scene context cautiously."
    ),
    "mesh_dynamic_background": (
        "Neutral-gray shaded human meshes are rendered on synchronized original scene frames. "
        "All detected people in the RGB have been black-masked before compositing the mesh; "
        "black regions are missing observations, not real objects. Background and unmasked object "
        "motion remain visible. Treat each mesh as a person performing the action."
    ),
    "static_background": (
        "This is a single fixed person-free scene image repeated in time. No human motion is "
        "visible. Some unobserved pixels may be inpainted. This is a scene-only control; do not "
        "invent visible people or motion, and choose the most plausible label from scene evidence."
    ),
    "dynamic_background": (
        "These are chronological RGB scene frames with detected people black-masked in every "
        "frame. No human appearance is shown. Unmasked objects, background motion and changing "
        "mask silhouettes may remain; infer only from that visible evidence."
    ),
}
LABELS = {
    **CONDITION_LABELS,
    "mesh_static_background": "MHR + static background",
    "mesh_dynamic_background": "MHR + dynamic background",
    "static_background": "Static background only",
    "dynamic_background": "Dynamic background only",
    "skeletonllm": "SkeletonLLM (trained InternVL3-8B)",
}


def fingerprint(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def model_identity(spec: dict) -> dict:
    if spec["backend"] != "ollama":
        return {
            "model": spec["model"],
            "revision": spec["revision"],
            "dtype": spec["dtype"],
        }
    with urllib.request.urlopen(spec["base_url"] + "/api/tags", timeout=30) as response:
        tags = json.load(response)["models"]
    matching = [tag for tag in tags if tag["name"] == spec["model"]]
    if len(matching) != 1:
        raise ValueError(f"Model is not installed: {spec['model']}")
    tag = matching[0]
    if spec.get("digest") and spec["digest"] != tag["digest"]:
        raise ValueError(f"Pinned model digest mismatch: {spec['model']}")
    return {key: tag[key] for key in ("name", "digest", "details")}


def load_suite(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    root = Path(config["output_root"]).resolve()
    for protected in [config["source_root"], config["archive_root"]]:
        protected = Path(protected).resolve()
        if root == protected or protected in root.parents or root in protected.parents:
            raise ValueError(
                "New experiment output must not overlap a baseline/archive"
            )
    config["output_root"] = str(root)
    if not config["models"] or not config["profiles"]:
        raise ValueError("At least one model and profile are required")
    return config


def prompt_for(condition: str, labels: list[str], profile: dict) -> str:
    if condition in BACKGROUND_CONTEXT:
        prompt = baseline_prompt(
            condition="mesh_overlay", action_labels=labels, **profile
        )
        return prompt.replace(
            CONDITION_CONTEXT["mesh_overlay"], BACKGROUND_CONTEXT[condition]
        )
    return baseline_prompt(condition=condition, action_labels=labels, **profile)


def plans(config: dict) -> list[dict]:
    jobs = [
        {
            "id": f"{model}__{profile}__mesh_only",
            "model_key": model,
            "profile": profile,
            "condition": "mesh_only",
        }
        for model in config["models"]
        for profile in config["profiles"]
    ]
    jobs += [
        {
            "id": f"qwen3_8_27b__cot_fewshot__{condition}",
            "model_key": "qwen3_8_27b",
            "profile": "cot_fewshot",
            "condition": condition,
        }
        for condition in BACKGROUND_CONTEXT
    ]
    jobs.append(
        {
            "id": "qwen3_8_27b__cot_fewshot__draction",
            "model_key": "qwen3_8_27b",
            "profile": "cot_fewshot",
            "condition": "draction",
            "baseline_only": True,
        }
    )
    return jobs


def source_manifest(config: dict, condition: str) -> tuple[dict, Path]:
    root = (
        Path(config["output_root"]) / "background"
        if condition in BACKGROUND_CONTEXT
        else Path(config["source_root"])
    )
    path = root / "manifest.json"
    return _load_json(path), path


def initialize(config: dict) -> Path:
    root = Path(config["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": VERSION,
        "config": config,
        "source_manifest_sha256": file_hash(
            Path(config["source_root"]) / "manifest.json"
        ),
    }
    path = root / "experiment.json"
    if path.exists() and _load_json(path) != metadata:
        raise ValueError(
            "Existing suite provenance/config differs; use a new output root"
        )
    _write_json(path, metadata)
    _write_json(root / "plan.json", {"runs": plans(config)})
    return root


def run_contract(config: dict, job: dict, manifest: dict, manifest_path: Path) -> dict:
    spec = config["models"][job["model_key"]]
    profile = config["profiles"][job["profile"]]
    return {
        "version": VERSION,
        "job": job,
        "model": spec,
        "prompting": profile,
        "source_manifest_sha256": file_hash(manifest_path),
        "prompt": prompt_for(job["condition"], manifest["action_labels"], profile),
    }


def read_records(path: Path, contract_id: str | None = None) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open() as handle:
        for line in handle:
            if not line.endswith("\n"):
                break
            record = json.loads(line)
            if contract_id is not None and record.get("contract_id") != contract_id:
                raise ValueError(f"Stale prediction contract in {path}")
            records.append(record)
    ids = [record["sequence_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate predictions in {path}")
    return records


def repair_incomplete_tail(path: Path) -> None:
    if not path.exists() or not path.stat().st_size:
        return
    with path.open("rb+") as handle:
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) == b"\n":
            return
        handle.seek(0)
        data = handle.read()
        handle.truncate(data.rfind(b"\n") + 1)


class AuditedOllamaRunner(OllamaRunner):
    def generate(self, **kwargs):
        self.calls = []
        return super().generate(**kwargs)

    def _post(self, path, payload):
        if path == "/api/chat":
            self.calls.append(
                {
                    "think": payload["think"],
                    "num_predict": payload["options"]["num_predict"],
                }
            )
        return super()._post(path, payload)


class InternVLRunner:
    def __init__(self, spec: dict, log: Path):
        self.spec = spec
        self.model_name = spec["model"]
        self.log = log.open("a")
        self.process = subprocess.Popen(
            [
                spec["python"],
                str(ROOT / "scripts/internvl_worker.py"),
                "--model-path",
                spec["model_path"],
                "--vision-batch-size",
                str(spec.get("vision_batch_size", 1)),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
        )
        try:
            if not self._read(600).get("ready"):
                raise RuntimeError("InternVL worker did not become ready")
        except BaseException:
            self.close()
            raise

    def _read(self, timeout):
        if not select.select([self.process.stdout], [], [], timeout)[0]:
            raise TimeoutError("InternVL worker timed out; see internvl.log")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("InternVL worker exited; see internvl.log")
        payload = json.loads(line)
        if "error" in payload:
            raise RuntimeError(payload["error"])
        return payload

    def generate(self, *, prompt, image_paths, reasoning):
        request = {
            "prompt": prompt,
            "image_paths": [str(p) for p in image_paths],
            "max_new_tokens": self.spec["max_new_tokens"],
        }
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        return self._read(600)["response"], None

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()


def import_baseline(config: dict) -> None:
    source = Path(config["source_root"])
    manifest = _load_json(source / "manifest.json")
    clips = {clip["sequence_id"]: clip for clip in manifest["clips"]}
    old = list(_load_prediction_map(source, manifest=manifest).values())
    historical_model = yaml.safe_load(
        subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "show",
                "e9c5fb7:configs/eval/ntu_rgbd_full_benchmark.yaml",
            ],
            text=True,
        )
    )["model"]
    for condition in ("mesh_only", "draction"):
        job = next(
            j
            for j in plans(config)
            if j["condition"] == condition
            and j["model_key"] == "qwen3_8_27b"
            and j["profile"] == "cot_fewshot"
        )
        contract = run_contract(config, job, manifest, source / "manifest.json")
        contract_id = fingerprint(contract)
        root = Path(config["output_root"]) / "runs" / job["id"]
        root.mkdir(parents=True, exist_ok=True)
        path = root / "predictions.jsonl"
        if path.exists():
            read_records(path, contract_id)
            continue
        records = []
        for record in old:
            if record["condition"] != condition:
                continue
            if (
                record.get("pipeline_version") != INFERENCE_PIPELINE_VERSION
                or record["prompt"] != contract["prompt"]
                or record["model_name"] != contract["model"]["model"]
                or record["source_frame_indices"]
                != clips[record["sequence_id"]]["frame_indices"]
            ):
                raise ValueError(
                    "Baseline provenance does not match the requested control"
                )
            for key in (
                "num_ctx",
                "max_new_tokens",
                "reasoning_max_new_tokens",
                "supports_thinking",
            ):
                if (
                    record.get("generation_config", historical_model)[key]
                    != contract["model"][key]
                ):
                    raise ValueError(f"Baseline generation config mismatch: {key}")
            records.append(
                {
                    **record,
                    "contract_id": contract_id,
                    "imported_from": str(source / "predictions*.jsonl"),
                    "generation_provenance": "per_record"
                    if "generation_config" in record
                    else "historical config e9c5fb7; not recorded per prediction",
                }
            )
        if len(records) != len(clips):
            raise ValueError("Incomplete baseline import")
        _write_json(root / "contract.json", contract)
        with path.open("x") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")


def infer(config: dict, job: dict, max_clips: int | None = None) -> None:
    manifest, manifest_path = source_manifest(config, job["condition"])
    if manifest.get("complete") is False:
        raise ValueError(
            "Background inference requires the complete, frozen preparation manifest"
        )
    contract = run_contract(config, job, manifest, manifest_path)
    contract_id = fingerprint(contract)
    root = Path(config["output_root"]) / "runs" / job["id"]
    root.mkdir(parents=True, exist_ok=True)
    contract_path = root / "contract.json"
    if contract_path.exists() and _load_json(contract_path) != contract:
        raise ValueError(f"Contract changed for {job['id']}; use a new suite")
    _write_json(contract_path, contract)
    path = root / "predictions.jsonl"
    records = read_records(path, contract_id)
    repair_incomplete_tail(path)
    done = {record["sequence_id"] for record in records}
    pending = [clip for clip in manifest["clips"] if clip["sequence_id"] not in done]
    if max_clips is not None:
        pending = pending[:max_clips]
    if not pending:
        return
    spec = contract["model"]
    identity = model_identity(spec)
    identity_path = root / "model_identity.json"
    if identity_path.exists() and _load_json(identity_path) != identity:
        raise ValueError("Actual model weights changed since this run started")
    _write_json(identity_path, identity)
    if spec["backend"] == "ollama":
        runner = AuditedOllamaRunner(spec)
        tags = runner._post("/api/show", {"model": spec["model"]})
        if "vision" not in tags.get("capabilities", []):
            raise ValueError(f"Model has no vision capability: {spec['model']}")
        _write_json(root / "model_info.json", tags)
    else:
        runner = InternVLRunner(spec, root / "internvl.log")
    atomic_json(root / "status.json", {"state": "running", "pid": os.getpid()})
    try:
        for clip in pending:
            paths = [
                Path(f["condition_paths"][job["condition"]]) for f in clip["frames"]
            ]
            if not all(p.is_file() for p in paths):
                raise FileNotFoundError(
                    f"Missing condition frames: {clip['sequence_id']}"
                )
            start = time.perf_counter()
            response, thinking = runner.generate(
                prompt=contract["prompt"],
                image_paths=paths,
                reasoning=contract["prompting"]["cot"],
            )
            calls = list(getattr(runner, "calls", []))
            parsed = parse_closed_set_label(
                response, action_labels=manifest["action_labels"]
            )
            initial = None
            if parsed is None:
                initial = response
                response, _ = runner.generate(
                    prompt=contract["prompt"], image_paths=paths, reasoning=False
                )
                calls.extend(getattr(runner, "calls", []))
                parsed = parse_closed_set_label(
                    response, action_labels=manifest["action_labels"]
                )
            record = {
                "contract_id": contract_id,
                "sequence_id": clip["sequence_id"],
                "condition": job["condition"],
                "action": clip["action"],
                "action_id": clip["action_id"],
                "model_key": job["model_key"],
                "model_name": runner.model_name,
                "profile": job["profile"],
                "prompt": contract["prompt"],
                "response": response,
                "thinking": thinking,
                "parsed_label": parsed,
                "correct": parsed == clip["action"],
                "initial_unparsed_response": initial,
                "generation_calls": calls,
                "source_frame_indices": clip["frame_indices"],
                "evidence": str(_parse_response_object(response).get("evidence", "")),
                "elapsed_seconds": time.perf_counter() - start,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
            with path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.flush()
            records.append(record)
            atomic_json(
                root / "status.json",
                {
                    "state": "running",
                    "completed": len(records),
                    "expected": len(manifest["clips"]),
                    "last_id": clip["sequence_id"],
                },
            )
            print(
                f"{job['id']} {len(records)}/{len(manifest['clips'])}: {clip['sequence_id']} {parsed}",
                flush=True,
            )
        atomic_json(
            root / "status.json",
            {
                "state": "complete"
                if len(records) == len(manifest["clips"])
                else "partial",
                "completed": len(records),
                "expected": len(manifest["clips"]),
            },
        )
    except BaseException as exc:
        atomic_json(
            root / "status.json",
            {"state": "failed", "error": str(exc), "completed": len(records)},
        )
        raise
    finally:
        runner.close()


def report(config: dict) -> Path:
    root = Path(config["output_root"])
    baseline = _load_json(Path(config["source_root"]) / "manifest.json")
    runs = []
    all_records = {}
    report_clips = _select_report_clips(baseline["clips"], samples_per_class=2)
    report_ids = {clip["sequence_id"] for clip in report_clips}
    for job in plans(config):
        run_root = root / "runs" / job["id"]
        records = read_records(run_root / "predictions.jsonl")
        metrics = summarize_benchmark(
            records,
            action_labels=baseline["action_labels"],
            conditions=[job["condition"]],
        )["conditions"][job["condition"]]
        expected = len(baseline["clips"])
        status = (
            _load_json(run_root / "status.json")
            if (run_root / "status.json").exists()
            else {}
        )
        runs.append(
            {
                **job,
                "model_name": config["models"][job["model_key"]]["model"],
                "metrics": metrics,
                "expected": expected,
                "complete": len(records) == expected,
                "state": "complete"
                if len(records) == expected
                else status.get("state", "pending"),
                "error": status.get("error"),
                "prompt": prompt_for(
                    job["condition"],
                    baseline["action_labels"],
                    config["profiles"][job["profile"]],
                ),
            }
        )
        all_records[job["id"]] = {
            r["sequence_id"]: {
                k: r.get(k)
                for k in (
                    "parsed_label",
                    "correct",
                    "evidence",
                    "elapsed_seconds",
                    "response",
                )
            }
            for r in records
            if r["sequence_id"] in report_ids
        }
    training_path = root / "skeletonllm" / "status.json"
    training = (
        _load_json(training_path)
        if training_path.exists()
        else {"state": "pending", "stage": "preflight"}
    )
    skeleton_records = read_records(root / "skeletonllm/benchmark/predictions.jsonl")
    teacher_path = root / "skeletonllm/teacher_config.json"
    teacher = _load_json(teacher_path) if teacher_path.exists() else None
    skeleton_name = f"SkeletonLLM (Qwen27B teacher: {teacher['model']})" if teacher else "SkeletonLLM (trained InternVL3-8B)"
    skeleton_metrics = summarize_benchmark(
        skeleton_records,
        action_labels=baseline["action_labels"],
        conditions=["skeletonllm"],
    )["conditions"]["skeletonllm"]
    upstream = Path(config["skeletonllm"]["repo"])
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from skeletonllm.data.ntu_meta import build_mqa_question

    runs.append(
        {
            "id": "skeletonllm__paper_mqa",
            "model_key": "skeletonllm",
            "profile": "paper_mqa",
            "condition": "skeletonllm",
            "model_name": skeleton_name,
            "teacher": teacher,
            "metrics": skeleton_metrics,
            "expected": len(baseline["clips"]),
            "complete": len(skeleton_records) == len(baseline["clips"]),
            "state": "complete"
            if len(skeleton_records) == len(baseline["clips"])
            else training["state"],
            "prompt": build_mqa_question(baseline["action_ids"], 12),
            "error": training.get("error"),
        }
    )
    all_records["skeletonllm__paper_mqa"] = {
        r["sequence_id"]: r for r in skeleton_records if r["sequence_id"] in report_ids
    }
    atomic_json(
        root / "summary.json",
        {
            "runs": runs,
            "expected_clips": len(baseline["clips"]),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    report_root = root / "report"
    report_root.mkdir(exist_ok=True)
    archive_link = root / "archive"
    if not archive_link.exists():
        archive_link.symlink_to(config["archive_root"], target_is_directory=True)
    cards = []
    bg_path = root / "background" / "manifest.json"
    bg_clips = (
        {c["sequence_id"]: c for c in _load_json(bg_path)["clips"]}
        if bg_path.exists()
        else {}
    )
    for clip in report_clips:
        media = {}
        for condition in ["mesh_only", "draction", *BACKGROUND_CONTEXT, "skeletonllm"]:
            target = report_root / "assets" / clip["sequence_id"] / f"{condition}.webm"
            target.parent.mkdir(parents=True, exist_ok=True)
            original = (
                Path(config["source_root"])
                / "report"
                / "assets"
                / clip["sequence_id"]
                / f"{condition}.webm"
            )
            if not target.exists():
                if original.is_file():
                    shutil.copy2(original, target)
                elif (
                    condition in BACKGROUND_CONTEXT and clip["sequence_id"] in bg_clips
                ):
                    paths = [
                        Path(f["condition_paths"][condition])
                        for f in bg_clips[clip["sequence_id"]]["frames"]
                    ]
                    _encode_webm(paths, target, fps=3)
                elif condition == "skeletonllm":
                    paths = sorted(
                        (
                            root / "skeletonllm/rendered_frames" / clip["sequence_id"]
                        ).glob("frame_*.png")
                    )
                    if len(paths) == 12:
                        _encode_webm(paths, target, fps=3)
            if target.exists():
                media[condition] = str(target.relative_to(report_root))
        cards.append(
            {"id": clip["sequence_id"], "action": clip["action"], "media": media}
        )
    data = {
        "runs": runs,
        "records": all_records,
        "clips": cards,
        "labels": LABELS,
        "profiles": {
            **config["profiles"],
            "paper_mqa": {"fewshot": False, "cot": False},
        },
        "fewshot": FEWSHOT_EXAMPLES,
        "training": training,
    }
    atomic_json(report_root / "data.json", data)
    shutil.copy2(
        ROOT / "data_preprocessing/templates/ntu_extensions.html",
        report_root / "index.html",
    )
    return report_root / "index.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/eval/ntu_rgbd_extensions.yaml"
    )
    parser.add_argument(
        "--stage", choices=["init", "infer", "report"], default="report"
    )
    parser.add_argument("--run", action="append")
    parser.add_argument("--max-clips", type=int)
    args = parser.parse_args()
    config = load_suite(args.config)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config["physical_gpu"])
    initialize(config)
    if args.stage == "init":
        import_baseline(config)
    if args.stage == "infer":
        if not args.run:
            parser.error("--run is required for inference")
        jobs = {j["id"]: j for j in plans(config)}
        for run_id in args.run:
            infer(config, jobs[run_id], args.max_clips)
    print(report(config))


if __name__ == "__main__":
    main()
