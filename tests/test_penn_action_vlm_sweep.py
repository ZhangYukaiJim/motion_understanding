from __future__ import annotations

import sys
from pathlib import Path


SCRIPTS_ROOT = Path(__file__).resolve().parents[1] / "data_preprocessing" / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from run_penn_action_vlm_sweep import OllamaRunner, build_prompt, summarize  # noqa: E402


def test_condition_prompts_explain_rendered_inputs() -> None:
    labels = ["push_ups", "jumping_jacks"]

    overlay = build_prompt(
        "condition_v1", condition="mesh_overlay", action_labels=labels
    )
    mesh_only = build_prompt(
        "condition_v1", condition="mesh_only", action_labels=labels
    )

    assert "neutral-gray shaded 3D human mesh" in overlay
    assert "background and visible objects are real scene evidence" in overlay
    assert (
        "background and all manipulated objects were intentionally removed" in mesh_only
    )
    assert "absence of an object is not evidence" in mesh_only


def test_cot_and_fewshot_prompts_add_requested_guidance() -> None:
    prompt = build_prompt(
        "cot_fewshot", condition="mesh_only", action_labels=["push_ups", "squats"]
    )

    assert "Analyze step by step internally" in prompt
    assert "Do not reveal the intermediate reasoning" in prompt
    assert "Reference examples:" in prompt
    assert '"evidence":"one short sentence"' in prompt


def test_summarize_groups_model_profile_and_condition() -> None:
    records = [
        {
            "model_key": "gemma",
            "profile": "baseline",
            "condition": "rgb",
            "correct": True,
            "parsed_label": "push_ups",
            "elapsed_seconds": 1.0,
        },
        {
            "model_key": "gemma",
            "profile": "baseline",
            "condition": "rgb",
            "correct": False,
            "parsed_label": "squats",
            "elapsed_seconds": 3.0,
        },
        {
            "model_key": "gemma",
            "profile": "baseline",
            "condition": "mesh_only",
            "correct": True,
            "parsed_label": "push_ups",
            "elapsed_seconds": None,
        },
    ]

    summary = summarize(records, expected_per_condition=2)["runs"]["gemma/baseline"]

    assert summary["by_condition"]["rgb"]["accuracy"] == 0.5
    assert summary["by_condition"]["rgb"]["mean_seconds"] == 2.0
    assert summary["by_condition"]["rgb"]["complete"] is True
    assert summary["by_condition"]["mesh_only"]["complete"] is False
    assert summary["overall"]["correct"] == 2
    assert summary["overall"]["total"] == 3
    assert summary["overall"]["accuracy"] == 2 / 3
    assert summary["overall"]["unparsed"] == 0
    assert summary["overall"]["complete"] is False


def test_ollama_runner_uses_larger_budget_only_for_native_thinking(
    monkeypatch, tmp_path: Path
) -> None:
    image_path = tmp_path / "frame.png"
    image_path.write_bytes(b"image")
    runner = OllamaRunner(
        {
            "model": "qwen",
            "max_new_tokens": 100,
            "reasoning_max_new_tokens": 300,
            "supports_thinking": True,
        }
    )
    payloads = []
    monkeypatch.setattr(
        runner,
        "_post",
        lambda _path, payload: (
            payloads.append(payload) or {"message": {"content": '{"label":"x"}'}}
        ),
    )

    runner.generate(prompt="p", image_paths=[image_path], reasoning=False)
    runner.generate(prompt="p", image_paths=[image_path], reasoning=True)

    assert payloads[0]["think"] is False
    assert payloads[0]["options"]["num_predict"] == 100
    assert payloads[1]["think"] is True
    assert payloads[1]["options"]["num_predict"] == 300


def test_ollama_runner_retries_without_native_thinking_when_answer_is_empty(
    monkeypatch, tmp_path: Path
) -> None:
    image_path = tmp_path / "frame.png"
    image_path.write_bytes(b"image")
    runner = OllamaRunner(
        {
            "model": "qwen",
            "max_new_tokens": 100,
            "reasoning_max_new_tokens": 300,
            "supports_thinking": True,
        }
    )
    payloads = []

    def fake_post(_path, payload):
        payloads.append({**payload, "options": dict(payload["options"])})
        if payload["think"]:
            return {"message": {"content": "", "thinking": "long reasoning"}}
        return {"message": {"content": '{"label":"push_ups"}'}}

    monkeypatch.setattr(runner, "_post", fake_post)

    content, thinking = runner.generate(
        prompt="p", image_paths=[image_path], reasoning=True
    )

    assert content == '{"label":"push_ups"}'
    assert thinking == "long reasoning"
    assert [payload["think"] for payload in payloads] == [True, False]
    assert payloads[1]["options"]["num_predict"] == 100


def test_ollama_shared_server_is_not_unloaded_on_close(monkeypatch) -> None:
    runner = OllamaRunner({"model": "qwen", "unload_on_close": False})
    calls = []
    monkeypatch.setattr(runner, "_post", lambda *args: calls.append(args))

    runner.close()

    assert calls == []
