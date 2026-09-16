from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import skeletonllm_local_teacher as teacher  # noqa: E402
import run_skeletonllm_teacher as pipeline  # noqa: E402


@pytest.fixture
def settings():
    return yaml.safe_load(
        (ROOT / "configs/eval/skeletonllm_teacher_qwen27b.yaml").read_text()
    )


def rationale(label="clapping"):
    return f"The person repeatedly brings both hands together in front of the chest and separates them.\nLabel: {label}"


@pytest.mark.parametrize(
    "url",
    [
        "https://api.openai.com",
        "http://example.com",
        "http://user:secret@localhost:11434",
    ],
)
def test_local_endpoint_never_uses_paid_or_remote_api(settings, url):
    settings["base_url"] = url
    with pytest.raises(ValueError, match="loopback"):
        teacher.validate_settings(settings)


def test_teacher_configuration_is_idempotent_and_locked(tmp_path, settings):
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(settings))
    assert teacher.configure(tmp_path, path) == settings
    assert teacher.configure(tmp_path, path) == settings
    selection = json.loads((tmp_path / "teacher_selection.json").read_text())
    assert selection["paid_api"] is False
    settings["max_tokens"] += 1
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="locked"):
        teacher.configure(tmp_path, path)


def test_existing_teacher_data_cannot_be_relabelled(tmp_path, settings):
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations/crdistill.jsonl").touch()
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="locked"):
        teacher.configure(tmp_path, path)


@pytest.mark.parametrize(
    "text,reason",
    [
        ("Label: clapping", "stop"),
        (rationale("waving"), "stop"),
        (rationale(), "length"),
        ("Label: clapping\n" + rationale(), "stop"),
        ("<think>analysis</think>\n" + rationale(), "stop"),
        (rationale() + "\nOther commentary", "stop"),
    ],
)
def test_invalid_outputs_are_not_training_targets(text, reason):
    with pytest.raises(ValueError):
        teacher.validate_rationale(text, "clapping", reason)


def test_valid_explicit_rationale_is_retained():
    assert teacher.validate_rationale(rationale(), "clapping") == rationale()


def test_resume_repairs_only_incomplete_tail_and_rejects_changed_contract(tmp_path):
    path = tmp_path / "teacher.jsonl"
    expected = {"a": {"label": "clapping"}}
    row = {
        "id": "a",
        "label": "clapping",
        "rationale": rationale(),
        "contract_id": "v1",
    }
    data = json.dumps(row) + "\n"
    path.write_text(data + '{"id":')
    assert len(teacher.resume_records(path, expected, "v1")) == 1
    assert path.read_text() == data
    with pytest.raises(ValueError, match="provenance"):
        teacher.resume_records(path, expected, "v2")
    path.write_text(data * 2)
    with pytest.raises(ValueError, match="duplicate"):
        teacher.resume_records(path, expected, "v1")


def test_balanced_preview_visits_each_class_first():
    rows = {
        str(i): {"id": str(i), "label": label}
        for i, label in enumerate(["b", "b", "a", "a", "c"])
    }
    assert [r["label"] for r in teacher.balanced_order(rows)[:3]] == ["a", "b", "c"]


def test_preflight_checks_digest_without_inference(monkeypatch, settings):
    calls = []

    def request(spec, endpoint, payload=None):
        calls.append(endpoint)
        if endpoint == "/api/tags":
            return {
                "models": [
                    {"name": spec["model"], "digest": spec["digest"], "details": {}}
                ]
            }
        return {"capabilities": ["vision"]}

    monkeypatch.setattr(teacher, "request_json", request)
    assert teacher.preflight(settings)["name"] == "qwen3.8:27b"
    assert calls == ["/api/tags", "/api/show"]


def test_payload_uses_all_images_original_instruction_and_explicit_output(
    tmp_path, monkeypatch, settings
):
    module = types.ModuleType("skeletonllm.data.prompts")
    module.SYSTEM_PROMPT = "original system"
    module.build_cr_teacher_prompt = lambda label, num_frames: (
        f"Original label-conditioned prompt: {label}"
    )
    monkeypatch.setitem(sys.modules, "skeletonllm.data.prompts", module)
    paths = [tmp_path / f"{i}.png" for i in range(12)]
    for i, path in enumerate(paths):
        path.write_bytes(bytes([i]))
    payload = teacher.teacher_payload(settings, "clapping", paths, 0)
    assert len(payload["messages"][-1]["images"]) == 12
    assert payload["messages"][0]["content"] == module.SYSTEM_PROMPT
    assert payload["messages"][-1]["content"].endswith(
        "Original label-conditioned prompt: clapping"
    )
    assert payload["options"]["num_predict"] == 512
    assert payload["think"] is False
    assert (
        teacher.teacher_payload(settings, "clapping", paths, 1)["options"][
            "num_predict"
        ]
        == 1024
    )


def setup_frames(root, records):
    for name in records:
        folder = root / "teacher_frames" / name
        folder.mkdir(parents=True)
        for i in range(1, 13):
            (folder / f"frame_{i:02d}.png").write_bytes(b"test image")
        teacher.atomic_json(
            folder / "teacher_render.json",
            {
                "contract_id": "v1",
                "frame_sha256": [
                    teacher.file_hash(p) for p in teacher.frame_paths(root, name)
                ],
            },
        )
    (root / "teacher_qwen27b").mkdir()
    (root / "annotations").mkdir()


def test_generate_retries_truncation_then_resumes_without_duplicate_calls(
    tmp_path, monkeypatch, settings
):
    records = {"a": {"id": "a", "label": "clapping"}}
    setup_frames(tmp_path, records)
    calls = []
    monkeypatch.setattr(teacher.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        teacher,
        "teacher_payload",
        lambda *args: {
            "messages": [{"content": "label-conditioned prompt"}],
            "options": {"num_predict": 512},
        },
    )

    def request(*args):
        calls.append(args)
        return {
            "message": {"content": rationale(), "thinking": "not a training target"},
            "done_reason": "length" if len(calls) == 1 else "stop",
        }

    monkeypatch.setattr(teacher, "request_json", request)
    teacher.generate(tmp_path, settings, records, "v1")
    teacher.generate(tmp_path, settings, records, "v1")
    assert len(calls) == 2
    rows = (tmp_path / "annotations/teacher_rationales.jsonl").read_text().splitlines()
    assert len(rows) == 1
    assert "thinking" not in json.loads(rows[0])
    assert (
        json.loads((tmp_path / "teacher_qwen27b/COMPLETED.json").read_text())["count"]
        == 1
    )
    assert (tmp_path / "teacher_qwen27b/preview.json").is_file()


def test_failed_generation_cannot_mark_dataset_complete(
    tmp_path, monkeypatch, settings
):
    records = {"a": {"id": "a", "label": "clapping"}}
    setup_frames(tmp_path, records)
    monkeypatch.setattr(teacher.time, "sleep", lambda _: None)
    monkeypatch.setattr(teacher, "teacher_payload", lambda *args: {})
    monkeypatch.setattr(
        teacher,
        "request_json",
        lambda *args: {
            "message": {"content": "Label: clapping"},
            "done_reason": "stop",
        },
    )
    with pytest.raises(ValueError, match="Incomplete"):
        teacher.generate(tmp_path, settings, records, "v1")
    assert not (tmp_path / "teacher_qwen27b/COMPLETED.json").exists()


def test_pipeline_cannot_run_before_stage2_or_call_api(tmp_path, monkeypatch, settings):
    root = tmp_path / "skeletonllm"
    root.mkdir()
    teacher.atomic_json(root / "teacher_config.json", settings)
    monkeypatch.setattr(
        pipeline, "preflight", lambda _: pytest.fail("Must not contact model yet")
    )
    with pytest.raises(ValueError, match="completed Stage 2"):
        pipeline.pipeline({"output_root": str(tmp_path)}, tmp_path / "suite.yaml")


def test_gpu_guard_does_not_touch_gpu0_or_start_work_when_gpu1_busy(monkeypatch):
    answers = iter(["gpu-one\n", "gpu-zero, 10\ngpu-one, 20\n"])
    monkeypatch.setattr(
        teacher.subprocess, "check_output", lambda *a, **kw: next(answers)
    )
    with pytest.raises(RuntimeError, match="GPU 1"):
        teacher.assert_gpu_idle(1)


def test_stage3_rejects_changed_teacher_settings(tmp_path, monkeypatch, settings):
    import run_skeletonllm_reproduction as runner

    (tmp_path / "annotations").mkdir()
    annotation = tmp_path / "annotations/crdistill.jsonl"
    annotation.write_text("validated annotation")
    rationales = tmp_path / "annotations/teacher_rationales.jsonl"
    rationales.write_text("validated rationales")
    teacher.atomic_json(tmp_path / "teacher_config.json", settings)
    teacher.atomic_json(
        tmp_path / "teacher_qwen27b/COMPLETED.json",
        {
            "annotation_sha256": teacher.file_hash(annotation),
            "rationales_sha256": teacher.file_hash(rationales),
            "settings_sha256": "different",
        },
    )
    monkeypatch.setattr(
        runner, "training_args", lambda *a: pytest.fail("Must not start training")
    )
    with pytest.raises(ValueError, match="validated local-teacher"):
        runner.train({}, tmp_path, tmp_path, {}, 3, False)
