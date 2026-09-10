from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_preprocessing/scripts"))

from run_ntu_rgbd_demo import FEWSHOT_EXAMPLES, build_prompt  # noqa: E402
from run_ntu_extensions import (  # noqa: E402
    BACKGROUND_CONTEXT,
    fingerprint,
    load_suite,
    plans,
    prompt_for,
    read_records,
    repair_incomplete_tail,
)
from prepare_ntu_backgrounds import masked_temporal_background, dilate_mask  # noqa: E402


@pytest.mark.parametrize(
    "fewshot,cot", [(True, True), (True, False), (False, True), (False, False)]
)
def test_ntu_prompt_ablation_independent_switches(fewshot, cot):
    prompt = build_prompt(
        condition="mesh_only", action_labels=["clapping"], fewshot=fewshot, cot=cot
    )
    assert (FEWSHOT_EXAMPLES in prompt) is fewshot
    assert ("Analyze step by step internally" in prompt) is cot
    assert "background and all manipulated objects were intentionally removed" in prompt
    assert '"evidence"' in prompt


def test_default_prompt_remains_byte_compatible():
    labels = ["clapping"]
    assert build_prompt(condition="mesh_only", action_labels=labels) == prompt_for(
        "mesh_only", labels, {"fewshot": True, "cot": True}
    )


def test_suite_has_full_factorial_and_explicit_model_size():
    config = load_suite(ROOT / "configs/eval/ntu_rgbd_extensions.yaml")
    runs = plans(config)
    assert len([r for r in runs if r["condition"] == "mesh_only"]) == 12
    assert len([r for r in runs if r["condition"] in BACKGROUND_CONTEXT]) == 4
    assert config["models"]["qwen3_5_9b"]["model"] == "qwen3.5:9b"
    assert len({r["id"] for r in runs}) == len(runs)


def test_contract_is_order_invariant_and_sensitive():
    assert fingerprint({"cot": True, "fewshot": False}) == fingerprint(
        {"fewshot": False, "cot": True}
    )
    assert fingerprint({"model": "a"}) != fingerprint({"model": "b"})


def test_predictions_reject_stale_contract_and_duplicate_ids(tmp_path):
    path = tmp_path / "predictions.jsonl"
    record = {"contract_id": "a", "sequence_id": "clip"}
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="Stale"):
        read_records(path, "b")
    path.write_text((json.dumps(record) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        read_records(path, "a")


def test_incomplete_jsonl_tail_is_not_reused(tmp_path):
    path = tmp_path / "predictions.jsonl"
    complete = '{"sequence_id":"clip","contract_id":"a"}\n'
    path.write_text(complete + '{"sequence_id":')
    assert len(read_records(path, "a")) == 1
    repair_incomplete_tail(path)
    assert path.read_text() == complete


def test_masked_median_never_uses_occluded_person_pixels():
    frames = np.full((3, 4, 5, 3), 20, dtype=np.uint8)
    masks = np.zeros((3, 4, 5), dtype=bool)
    masks[0, 0, 0] = True
    frames[0, 0, 0] = 255
    masks[:, 1, 1] = True
    frames[:, 1, 1] = 240
    background, missing, counts = masked_temporal_background(frames, masks)
    assert np.all(background[0, 0] == 20)
    assert not missing[0, 0]
    assert missing[1, 1]
    assert counts[1, 1] == 0
    assert np.all(background[1, 1] == 0)


def test_mask_dilation_is_conservative():
    mask = np.zeros((9, 9), dtype=bool)
    mask[4, 4] = True
    dilated = dilate_mask(mask, 2)
    assert dilated[mask].all()
    assert dilated.sum() > mask.sum()


def test_background_prompts_describe_missing_evidence():
    profile = {"fewshot": False, "cot": False}
    assert "single fixed" in prompt_for("static_background", ["clapping"], profile)
    assert "mask silhouettes" in prompt_for("dynamic_background", ["clapping"], profile)
    assert "black regions are missing observations" in prompt_for(
        "mesh_dynamic_background", ["clapping"], profile
    )


def test_inference_switches_native_thinking_and_resumes(tmp_path, monkeypatch):
    import run_ntu_extensions as suite

    config = suite.load_suite(ROOT / "configs/eval/ntu_rgbd_extensions.yaml")
    config["source_root"] = str(tmp_path / "source")
    config["output_root"] = str(tmp_path / "output")
    source = Path(config["source_root"])
    source.mkdir()
    image = source / "frame.png"
    image.touch()
    manifest = {
        "action_labels": ["clapping"],
        "clips": [{"sequence_id": "clip", "action": "clapping", "action_id": 10,
                   "frame_indices": [1], "frames": [{"condition_paths": {"mesh_only": str(image)}}]}],
    }
    (source / "manifest.json").write_text(json.dumps(manifest))
    reasoning_calls = []

    class Runner:
        def __init__(self, spec):
            self.model_name = spec["model"]

        def _post(self, *args):
            return {"capabilities": ["vision"]}

        def generate(self, *, prompt, image_paths, reasoning):
            reasoning_calls.append(reasoning)
            return '{"label":"clapping","evidence":"Hands meet."}', None

        def close(self):
            pass

    monkeypatch.setattr(suite, "AuditedOllamaRunner", Runner)
    monkeypatch.setattr(suite, "model_identity", lambda spec: {"digest": "fixed"})
    job = next(j for j in suite.plans(config) if j["id"] == "qwen3_8_27b__direct__mesh_only")
    suite.infer(config, job)
    suite.infer(config, job)
    assert reasoning_calls == [False]
    record = suite.read_records(Path(config["output_root"]) / "runs" / job["id"] / "predictions.jsonl")[0]
    assert record["correct"] is True
    assert "Reference examples:" not in record["prompt"]
    config["profiles"]["direct"]["cot"] = True
    with pytest.raises(ValueError, match="Contract changed"):
        suite.infer(config, job)


def test_partial_background_cannot_be_misreported_as_full(tmp_path):
    import run_ntu_extensions as suite

    config = {"output_root": str(tmp_path)}
    root = tmp_path / "background"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"complete": False}))
    with pytest.raises(ValueError, match="complete, frozen"):
        suite.infer(config, {"condition": "mesh_static_background"})


def test_model_change_is_part_of_contract_identity(tmp_path):
    import run_ntu_extensions as suite

    path = tmp_path / "manifest.json"
    path.write_text('{"action_labels":["clapping"]}')
    manifest = json.loads(path.read_text())
    config = suite.load_suite(ROOT / "configs/eval/ntu_rgbd_extensions.yaml")
    job = suite.plans(config)[0]
    first = suite.fingerprint(suite.run_contract(config, job, manifest, path))
    config["models"][job["model_key"]]["digest"] = "different"
    assert first != suite.fingerprint(suite.run_contract(config, job, manifest, path))
