from __future__ import annotations

import json
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from motion_understanding.utils.io import load_rgb_image

from motion_understanding.data.datasets import PoseImageDataset
from motion_understanding.evaluation import (
    BatchedCaptionMetricComputer,
    CaptionEvalConfig,
    CaptionMetricConfig,
    DatasetVLMEvaluator,
    MissingCaptionMetricDependencyError,
    aggregate_caption_metrics,
    compute_caption_metrics,
    normalize_caption,
)
from motion_understanding.inference.vlm_bridge import StudentVisionTower, TeacherVisionTower
from motion_understanding.inference.vlm_hosts import Gemma3Host, Gemma3HostConfig
from motion_understanding.inference.vlm_hosts.gemma3 import (
    VLMGenerationBatchItem,
    VLMGenerationResult,
    _TransformersGemma3Backend,
)
from motion_understanding.models import PoseImageEncoder, PoseImageEncoderConfig
from motion_understanding.models.vlm_teachers.base import BaseVisionTeacher, VisionTeacherConfig
from motion_understanding.utils.io import load_manifest


class TinyTokenBackbone(torch.nn.Module):
    def __init__(self, *, in_chans: int, num_features: int = 24, spatial_size: int = 4) -> None:
        super().__init__()
        self.num_features = num_features
        self.patch_embed = SimpleNamespace(img_size=(32, 32))
        self.proj = torch.nn.Conv2d(in_chans, num_features, kernel_size=1)
        self.spatial_size = spatial_size

    def forward_features(self, image: torch.Tensor) -> torch.Tensor:
        pooled = torch.nn.functional.adaptive_avg_pool2d(image, (self.spatial_size, self.spatial_size))
        return self.proj(pooled)


def _patch_timm_create_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def create_model(_name: str, *, in_chans: int = 3, **_kwargs):
        return TinyTokenBackbone(in_chans=in_chans)

    monkeypatch.setattr("motion_understanding.models.components.image_encoder.timm.create_model", create_model)


class RecordingHost:
    backend_name = "recording"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate_batch(self, items, bridge=None) -> list[VLMGenerationResult]:
        bridge_inputs = self._collate_bridge_inputs(items)
        self.calls.append(
            {
                "mode": items[0].mode if items else None,
                "bridge_type": None if bridge is None else type(bridge).__name__,
                "batch_size": len(items),
                "prompts": [item.prompt for item in items],
                "image_sizes": [item.image.size for item in items],
                "images": [item.image.copy() for item in items],
                "bridge_inputs": bridge_inputs,
                "sample_metadata": [dict(item.sample_metadata or {}) for item in items],
            }
        )
        return [
            VLMGenerationResult(
                response=f"response-for-{item.mode}-{index}",
                backend=self.backend_name,
                host_model="recording-host",
                mode=item.mode,
            )
            for index, item in enumerate(items)
        ]

    def generate(
        self,
        *,
        prompt: str,
        image,
        mode,
        bridge=None,
        bridge_inputs=None,
        sample_metadata=None,
    ) -> VLMGenerationResult:
        return self.generate_batch(
            [
                VLMGenerationBatchItem(
                    prompt=prompt,
                    image=image,
                    mode=mode,
                    bridge_inputs=bridge_inputs,
                    sample_metadata=sample_metadata,
                )
            ],
            bridge=bridge,
        )[0]

    @staticmethod
    def _clone_bridge_inputs(bridge_inputs):
        return {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in dict(bridge_inputs or {}).items()
        }

    @classmethod
    def _collate_bridge_inputs(cls, items):
        if not items or not items[0].bridge_inputs:
            return {}
        collated = {}
        for key in items[0].bridge_inputs:
            values = [item.bridge_inputs[key] for item in items]
            first_value = values[0]
            if isinstance(first_value, torch.Tensor):
                collated[key] = torch.stack(values, dim=0)
            else:
                collated[key] = first_value
        return cls._clone_bridge_inputs(collated)


class MismatchHost(RecordingHost):
    def generate_batch(self, items, bridge=None) -> list[VLMGenerationResult]:
        results = super().generate_batch(items, bridge=bridge)
        return results[:-1]


class TrackingBackend:
    def __init__(self) -> None:
        self.native_calls: list[dict[str, object]] = []
        self.multi_image_calls: list[dict[str, object]] = []
        self.bridge_calls: list[dict[str, object]] = []
        self.multi_image_bridge_calls: list[dict[str, object]] = []

    def generate_native_batch(self, *, prompts, images, mode):
        self.native_calls.append({"prompts": list(prompts), "images": list(images), "mode": mode})
        return [
            VLMGenerationResult(response=f"native-{index}", backend="tracking", host_model="tracking-host", mode=mode)
            for index, _prompt in enumerate(prompts)
        ]

    def generate_with_bridge_batch(self, *, prompts, images, mode, bridge, bridge_inputs):
        self.bridge_calls.append(
            {
                "prompts": list(prompts),
                "images": list(images),
                "mode": mode,
                "bridge": bridge,
                "bridge_inputs": bridge_inputs,
            }
        )
        return [
            VLMGenerationResult(response=f"bridge-{index}", backend="tracking", host_model="tracking-host", mode=mode)
            for index, _prompt in enumerate(prompts)
        ]

    def generate_native_multi_image(self, *, prompt, images, mode):
        self.multi_image_calls.append({"prompt": prompt, "images": list(images), "mode": mode})
        return VLMGenerationResult(response="native-multi", backend="tracking", host_model="tracking-host", mode=mode)

    def generate_multi_image_with_bridge(self, *, prompt, images, mode, bridge, bridge_inputs):
        self.multi_image_bridge_calls.append(
            {
                "prompt": prompt,
                "images": list(images),
                "mode": mode,
                "bridge": bridge,
                "bridge_inputs": bridge_inputs,
            }
        )
        return VLMGenerationResult(response="bridge-multi", backend="tracking", host_model="tracking-host", mode=mode)


class TinyTeacher(BaseVisionTeacher):
    def __init__(self) -> None:
        super().__init__(VisionTeacherConfig(name="tiny", image_size=32, token_dim=24, num_tokens=16))
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def encode_image(self, image) -> torch.Tensor:
        pixels = self._to_batched_tensor(image).to(self.anchor.device)
        batch_size = pixels.shape[0]
        return torch.zeros(
            batch_size,
            self.config.num_tokens,
            self.config.token_dim,
            device=self.anchor.device,
        )


def _build_dataset(sample_pose_dataset: Path, **kwargs) -> PoseImageDataset:
    manifest = load_manifest(sample_pose_dataset)
    return PoseImageDataset(manifest_path=sample_pose_dataset, video_records=manifest["videos"][:1], **kwargs)


def _patch_stub_metric_computer(monkeypatch: pytest.MonkeyPatch, *, metric_value: float = 0.5):
    instances: list[object] = []

    class StubMetricComputer:
        def __init__(self, config) -> None:
            self.config = config
            self.calls: list[dict[str, object]] = []
            instances.append(self)

        def compute_batch(self, *, responses, references):
            self.calls.append({"responses": list(responses), "references": [list(sample) for sample in references]})
            return [
                SimpleNamespace(values={} if not sample_references else {"rouge_l": metric_value})
                for sample_references in references
            ]

    monkeypatch.setattr("motion_understanding.evaluation.vlm_evaluator.BatchedCaptionMetricComputer", StubMetricComputer)
    return instances


def test_normalize_caption_is_deterministic():
    assert normalize_caption("  Hello,   WORLD!  ") == "hello, world!"


def test_caption_metrics_aggregate_average_correctly():
    aggregate = aggregate_caption_metrics(
        [
            {"references": ["a"], "metrics": {"rouge_l": 0.4, "bleu": 0.2}},
            {"references": ["b"], "metrics": {"rouge_l": 0.6, "bleu": 0.4}},
            {"references": [], "metrics": {}},
        ]
    )
    assert aggregate["num_samples"] == 3
    assert aggregate["num_missing_references"] == 1
    assert aggregate["skipped_samples"] == 1
    assert aggregate["rouge_l"] == pytest.approx(0.5)
    assert aggregate["bleu"] == pytest.approx(0.3)


def test_caption_metrics_missing_dependency_error(monkeypatch: pytest.MonkeyPatch):
    def _raise_import(_name: str):
        raise ImportError("missing")

    monkeypatch.setattr("motion_understanding.evaluation.caption_metrics.importlib.import_module", _raise_import)
    with pytest.raises(MissingCaptionMetricDependencyError, match="uv sync --extra eval"):
        compute_caption_metrics(response="a", references=["b"], metrics=["rouge_l"])


def test_caption_metrics_bertscore_path_is_mockable(monkeypatch: pytest.MonkeyPatch):
    fake_module = types.SimpleNamespace(
        score=lambda candidates, references, lang, verbose: (
            torch.tensor([0.8]),
            torch.tensor([0.7]),
            torch.tensor([0.75]),
        )
    )

    def _fake_import(name: str):
        if name == "bert_score":
            return fake_module
        raise ImportError(name)

    monkeypatch.setattr("motion_understanding.evaluation.caption_metrics.importlib.import_module", _fake_import)
    metrics = compute_caption_metrics(response="hello", references=["hello there"], metrics=["bertscore"]).values
    assert metrics["bertscore_f1"] == pytest.approx(0.75)


def test_batched_caption_metric_computer_flattens_bertscore_pairs_and_preserves_order():
    class FakeBERTScoreBackend:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def score(self, candidates, references, *, batch_size=None):
            self.calls.append(
                {
                    "candidates": list(candidates),
                    "references": list(references),
                    "batch_size": batch_size,
                }
            )
            scores = {
                ("alpha response", "alpha low"): (0.20, 0.21, 0.22),
                ("alpha response", "alpha best"): (0.90, 0.91, 0.92),
                ("gamma response", "gamma best"): (0.80, 0.81, 0.82),
                ("gamma response", "gamma low"): (0.10, 0.11, 0.12),
            }
            triples = [scores[(candidate, reference)] for candidate, reference in zip(candidates, references, strict=True)]
            precision, recall, f1 = zip(*triples, strict=True)
            return torch.tensor(precision), torch.tensor(recall), torch.tensor(f1)

    backend = FakeBERTScoreBackend()
    computer = BatchedCaptionMetricComputer(
        CaptionMetricConfig(metrics=("bertscore",), metric_batch_size=2),
        bertscore_backend=backend,
    )

    bundles = computer.compute_batch(
        responses=["alpha response", "beta response", "gamma response"],
        references=[
            ["alpha low", "alpha best"],
            [],
            ["gamma best", "gamma low"],
        ],
    )

    assert len(backend.calls) == 2
    assert backend.calls[0] == {
        "candidates": ["alpha response", "alpha response"],
        "references": ["alpha low", "alpha best"],
        "batch_size": 2,
    }
    assert backend.calls[1] == {
        "candidates": ["gamma response", "gamma response"],
        "references": ["gamma best", "gamma low"],
        "batch_size": 2,
    }
    assert [bundle.values for bundle in bundles] == [
        {
            "bertscore_precision": pytest.approx(0.90),
            "bertscore_recall": pytest.approx(0.91),
            "bertscore_f1": pytest.approx(0.92),
        },
        {},
        {
            "bertscore_precision": pytest.approx(0.80),
            "bertscore_recall": pytest.approx(0.81),
            "bertscore_f1": pytest.approx(0.82),
        },
    ]


def test_batched_caption_metric_computer_raises_for_unsupported_metric():
    with pytest.raises(ValueError, match="Unsupported caption metrics requested"):
        BatchedCaptionMetricComputer(CaptionMetricConfig(metrics=("meteor",)))


def test_gemma3_host_raises_when_transformers_backend_cannot_load(monkeypatch: pytest.MonkeyPatch):
    class BrokenAutoProcessor:
        @staticmethod
        def from_pretrained(_name: str):
            raise RuntimeError("processor load failed")

    broken_transformers = SimpleNamespace(
        AutoProcessor=BrokenAutoProcessor,
        AutoModelForImageTextToText=SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: object()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: object()),
    )

    monkeypatch.setitem(__import__("sys").modules, "transformers", broken_transformers)

    with pytest.raises(RuntimeError, match="processor load failed"):
        Gemma3Host(Gemma3HostConfig(pretrained_model_name="google/gemma-3-4b-it"))


def test_gemma3_backend_decodes_generated_tokens_only():
    backend = object.__new__(_TransformersGemma3Backend)
    backend.config = Gemma3HostConfig()
    backend.device = torch.device("cpu")
    backend.processor = SimpleNamespace(batch_decode=lambda tokens, skip_special_tokens: ["final concise caption"])
    backend.model = SimpleNamespace(generate=lambda **_kwargs: torch.tensor([[11, 12, 13, 21, 22, 23]]))
    backend._build_inputs_batch = lambda *, prompts, images: {"input_ids": torch.tensor([[11, 12, 13]])}
    backend._build_generation_kwargs = lambda: {}

    text = backend._generate_text(prompt="ignored", image=SimpleNamespace())

    assert text == "final concise caption"


def test_gemma3_backend_batch_decode_uses_per_sample_prompt_lengths():
    backend = object.__new__(_TransformersGemma3Backend)
    backend.config = Gemma3HostConfig()
    backend.device = torch.device("cpu")
    captured: dict[str, object] = {}

    def batch_decode(tokens, skip_special_tokens):
        captured["tokens"] = [token.tolist() for token in tokens]
        return [" caption zero ", "caption one"]

    backend.processor = SimpleNamespace(batch_decode=batch_decode)
    backend.model = SimpleNamespace(
        generate=lambda **_kwargs: torch.tensor(
            [
                [10, 11, 12, 20, 21],
                [30, 31, 40, 41, 42],
            ]
        )
    )
    backend._build_generation_kwargs = lambda: {}
    backend._build_inputs_batch = lambda *, prompts, images: {
        "input_ids": torch.tensor([[10, 11, 12], [30, 31, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
    }

    texts = backend._generate_text_batch(prompts=["a", "bb"], images=[SimpleNamespace(), SimpleNamespace()])

    assert texts == ["caption zero", "caption one"]
    assert captured["tokens"] == [[20, 21], [40, 41, 42]]


def test_gemma3_host_generate_delegates_to_batch_path():
    host = object.__new__(Gemma3Host)
    host.config = Gemma3HostConfig(pretrained_model_name="tracking-host")
    backend = TrackingBackend()
    host._hf_backend = backend
    image = SimpleNamespace()

    result = host.generate(prompt="Describe", image=image, mode="native")

    assert result.response == "native-0"
    assert backend.native_calls == [{"prompts": ["Describe"], "images": [image], "mode": "native"}]


def test_gemma3_host_generate_batch_collates_bridge_inputs():
    host = object.__new__(Gemma3Host)
    host.config = Gemma3HostConfig(pretrained_model_name="tracking-host")
    backend = TrackingBackend()
    host._hf_backend = backend
    bridge = SimpleNamespace(set_runtime_inputs=lambda **_kwargs: None, clear_runtime_inputs=lambda: None)

    results = host.generate_batch(
        [
            VLMGenerationBatchItem(
                prompt="a",
                image=SimpleNamespace(),
                mode="student_swap",
                bridge_inputs={"scene_image": torch.zeros(3, 32, 32), "pose": torch.zeros(204)},
            ),
            VLMGenerationBatchItem(
                prompt="b",
                image=SimpleNamespace(),
                mode="student_swap",
                bridge_inputs={"scene_image": torch.ones(3, 32, 32), "pose": torch.ones(204)},
            ),
        ],
        bridge=bridge,
    )

    assert [result.response for result in results] == ["bridge-0", "bridge-1"]
    assert tuple(backend.bridge_calls[0]["bridge_inputs"]["scene_image"].shape) == (2, 3, 32, 32)
    assert tuple(backend.bridge_calls[0]["bridge_inputs"]["pose"].shape) == (2, 204)


def test_gemma3_host_generate_multi_image_delegates_to_backend():
    host = object.__new__(Gemma3Host)
    host.config = Gemma3HostConfig(pretrained_model_name="tracking-host")
    backend = TrackingBackend()
    host._hf_backend = backend
    images = [SimpleNamespace(name="frame0"), SimpleNamespace(name="frame1")]

    result = host.generate_multi_image(prompt="Describe sequence", images=images, mode="native")

    assert result.response == "native-multi"
    assert backend.multi_image_calls == [{"prompt": "Describe sequence", "images": images, "mode": "native"}]


def test_gemma3_host_generate_multi_image_rejects_empty_images():
    host = object.__new__(Gemma3Host)
    host.config = Gemma3HostConfig(pretrained_model_name="tracking-host")
    host._hf_backend = TrackingBackend()

    with pytest.raises(ValueError, match="images must not be empty"):
        host.generate_multi_image(prompt="Describe sequence", images=[], mode="native")


def test_gemma3_host_generate_multi_image_requires_bridge_for_student_swap():
    host = object.__new__(Gemma3Host)
    host.config = Gemma3HostConfig(pretrained_model_name="tracking-host")
    host._hf_backend = TrackingBackend()

    with pytest.raises(ValueError, match="bridge is required"):
        host.generate_multi_image(prompt="Describe sequence", images=[SimpleNamespace()], mode="student_swap")


def test_gemma3_host_generate_multi_image_delegates_student_swap_to_backend():
    host = object.__new__(Gemma3Host)
    host.config = Gemma3HostConfig(pretrained_model_name="tracking-host")
    backend = TrackingBackend()
    host._hf_backend = backend
    bridge = SimpleNamespace(set_runtime_inputs=lambda **_kwargs: None, clear_runtime_inputs=lambda: None)
    images = [SimpleNamespace(name="frame0"), SimpleNamespace(name="frame1")]
    bridge_inputs = {
        "scene_image": torch.zeros(2, 3, 32, 32),
        "pose": torch.zeros(2, 204),
    }

    result = host.generate_multi_image(
        prompt="Describe sequence",
        images=images,
        mode="student_swap",
        bridge=bridge,
        bridge_inputs=bridge_inputs,
    )

    assert result.response == "bridge-multi"
    assert backend.multi_image_bridge_calls == [
        {
            "prompt": "Describe sequence",
            "images": images,
            "mode": "student_swap",
            "bridge": bridge,
            "bridge_inputs": bridge_inputs,
        }
    ]


def test_gemma3_backend_generate_multi_image_with_bridge_uses_temporary_swap(monkeypatch: pytest.MonkeyPatch):
    backend = object.__new__(_TransformersGemma3Backend)
    backend.config = Gemma3HostConfig(pretrained_model_name="tracking-host")
    backend.model = SimpleNamespace()
    events: list[tuple[str, object]] = []

    class FakeBridge:
        def set_runtime_inputs(self, **kwargs):
            events.append(("set", sorted(kwargs.keys())))

        def clear_runtime_inputs(self):
            events.append(("clear", None))

    class FakeContext:
        def __enter__(self):
            events.append(("enter", None))
            return None

        def __exit__(self, exc_type, exc, tb):
            events.append(("exit", exc_type))
            return False

    monkeypatch.setattr(
        "motion_understanding.inference.vlm_hosts.gemma3.temporary_gemma3_image_feature_swap",
        lambda model, bridge: FakeContext(),
    )
    backend._generate_text_multi_image = lambda *, prompt, images: f"ok-{len(images)}"
    bridge = FakeBridge()

    result = backend.generate_multi_image_with_bridge(
        prompt="Describe",
        images=[SimpleNamespace(), SimpleNamespace()],
        mode="student_swap",
        bridge=bridge,
        bridge_inputs={
            "scene_image": torch.zeros(2, 3, 32, 32),
            "pose": torch.zeros(2, 204),
        },
    )

    assert result.response == "ok-2"
    assert events == [
        ("enter", None),
        ("set", ["pose", "scene_image"]),
        ("clear", None),
        ("exit", None),
    ]


def test_gemma3_backend_generate_multi_image_with_bridge_validates_frame_count():
    backend = object.__new__(_TransformersGemma3Backend)
    backend.config = Gemma3HostConfig(pretrained_model_name="tracking-host")
    backend.model = SimpleNamespace()
    bridge = SimpleNamespace(set_runtime_inputs=lambda **_kwargs: None, clear_runtime_inputs=lambda: None)

    with pytest.raises(ValueError, match="must match image count 2"):
        backend.generate_multi_image_with_bridge(
            prompt="Describe",
            images=[SimpleNamespace(), SimpleNamespace()],
            mode="student_swap",
            bridge=bridge,
            bridge_inputs={
                "scene_image": torch.zeros(1, 3, 32, 32),
                "pose": torch.zeros(1, 204),
            },
        )


@pytest.mark.parametrize(
    ("device", "expected_device_map"),
    [
        ("auto", "auto"),
        ("cuda", {"": "cuda:0"}),
        ("cuda:1", {"": "cuda:1"}),
        ("cpu", {"": "cpu"}),
    ],
)
def test_gemma3_backend_build_model_kwargs_device_map(device: str, expected_device_map):
    backend = object.__new__(_TransformersGemma3Backend)
    backend.config = Gemma3HostConfig(device=device)

    kwargs = backend._build_model_kwargs()

    assert kwargs["device_map"] == expected_device_map
    assert "torch_dtype" not in kwargs


def test_gemma3_backend_build_inputs_multi_image_uses_multiple_image_blocks_before_text():
    backend = object.__new__(_TransformersGemma3Backend)
    backend.config = Gemma3HostConfig()
    backend.device = torch.device("cpu")
    recorded: dict[str, object] = {}

    class FakeProcessor:
        def apply_chat_template(self, conversation, **kwargs):
            recorded["conversation"] = conversation
            recorded["kwargs"] = kwargs
            return {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "attention_mask": torch.tensor([[1, 1, 1]]),
            }

    backend.processor = FakeProcessor()
    image0 = SimpleNamespace(name="frame0")
    image1 = SimpleNamespace(name="frame1")

    payload = backend._build_inputs_multi_image(prompt="Describe sequence", images=[image0, image1])

    assert payload["input_ids"].device.type == "cpu"
    assert recorded["kwargs"] == {
        "add_generation_prompt": True,
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
        "padding": True,
    }
    conversation = recorded["conversation"]
    assert len(conversation) == 1
    assert conversation[0]["role"] == "user"
    assert conversation[0]["content"] == [
        {"type": "image", "image": image0},
        {"type": "image", "image": image1},
        {"type": "text", "text": "Describe sequence"},
    ]


def test_caption_eval_config_uses_concise_default_prompt():
    assert CaptionEvalConfig().prompt == (
        "Write one concise sentence describing only the person's visible action. "
        "No reasoning, no bullet points, no extra commentary."
    )


def test_dataset_vlm_evaluator_writes_jsonl_for_all_modes(sample_pose_dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    metric_instances = _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    host = RecordingHost()
    student = PoseImageEncoder(PoseImageEncoderConfig(token_dim=24, num_tokens=16, teacher={"image_size": 32}))
    teacher = TinyTeacher()
    evaluator = DatasetVLMEvaluator(host=host, student=student, teacher=teacher)

    expected_bridge_types = {
        "native": None,
        "teacher_swap": "TeacherVisionTower",
        "student_swap": "StudentVisionTower",
    }

    for index, mode in enumerate(("native", "teacher_swap", "student_swap")):
        output_path = tmp_path / f"{mode}.jsonl"
        metrics_path = tmp_path / f"{mode}.json"
        records, aggregate = evaluator.run(
            dataset=[dataset[0]],
            config=CaptionEvalConfig(mode=mode, output_path=str(output_path), metrics_output_path=str(metrics_path), metrics=("rouge_l",)),
        )
        assert len(records) == 1
        payload = json.loads(output_path.read_text(encoding="utf-8").strip())
        assert payload["mode"] == mode
        assert payload["response"] == f"response-for-{mode}-0"
        assert payload["references"]
        assert payload["metadata"]["reference_captions_path"].endswith("reference_captions.json")
        assert aggregate["num_samples"] == 1
        assert len(metric_instances[index].calls) == 1

        call = host.calls[index]
        assert call["mode"] == mode
        assert call["bridge_type"] == expected_bridge_types[mode]
        bridge_inputs = call["bridge_inputs"]
        if mode == "native":
            assert bridge_inputs == {}
        elif mode == "teacher_swap":
            teacher_image = bridge_inputs["teacher_image"]
            assert tuple(teacher_image.shape) == (1, 3, 32, 32)
        else:
            scene_image = bridge_inputs["scene_image"]
            pose = bridge_inputs["pose"]
            assert tuple(scene_image.shape) == (1, 3, 32, 32)
            assert tuple(pose.shape) == (1, 204)


def test_dataset_vlm_evaluator_uses_matching_configured_prompt(sample_pose_dataset, monkeypatch: pytest.MonkeyPatch):
    _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    item = dataset[0]
    item["reference_captions"]["prompt"] = "configured prompt"
    host = RecordingHost()
    evaluator = DatasetVLMEvaluator(host=host, student=None, teacher=None)

    record = evaluator._evaluate_item(
        item=item,
        config=CaptionEvalConfig(mode="native", prompt="  configured prompt  ", metrics=("rouge_l",)),
    )

    assert host.calls[0]["prompts"] == ["  configured prompt  "]
    assert record.prompt == "  configured prompt  "


def test_dataset_vlm_evaluator_native_background_source_uses_masked_image(
    sample_pose_dataset,
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    item = dataset[0]
    host = RecordingHost()
    evaluator = DatasetVLMEvaluator(host=host, student=None, teacher=None)

    evaluator._evaluate_item(
        item=item,
        config=CaptionEvalConfig(
            mode="native",
            native_image_source="background",
            prompt=item["reference_captions"]["prompt"],
            metrics=("rouge_l",),
        ),
    )

    expected = load_rgb_image(item["meta"]["background_path"])
    assert host.calls[0]["images"][0].getpixel((0, 0)) == expected.getpixel((0, 0))


def test_dataset_vlm_evaluator_rejects_invalid_native_image_source(
    sample_pose_dataset,
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    item = dataset[0]
    evaluator = DatasetVLMEvaluator(host=RecordingHost(), student=None, teacher=None)

    with pytest.raises(ValueError, match="native_image_source"):
        evaluator._evaluate_item(
            item=item,
            config=CaptionEvalConfig(
                mode="native",
                native_image_source="invalid",
                prompt=item["reference_captions"]["prompt"],
                metrics=("rouge_l",),
            ),
        )


def test_dataset_vlm_evaluator_rejects_mismatched_reference_prompt(sample_pose_dataset, monkeypatch: pytest.MonkeyPatch):
    _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    item = dataset[0]
    host = RecordingHost()
    evaluator = DatasetVLMEvaluator(host=host, student=None, teacher=None)

    with pytest.raises(ValueError) as exc_info:
        evaluator._evaluate_item(
            item=item,
            config=CaptionEvalConfig(mode="native", prompt="different prompt", metrics=("rouge_l",)),
        )

    message = str(exc_info.value)
    assert "Reference caption prompt mismatch" in message
    assert item["meta"]["reference_captions_path"] in message
    assert item["reference_captions"]["model_key"] in message
    assert "different prompt" in message
    assert item["reference_captions"]["prompt"] in message
    assert host.calls == []


@pytest.mark.parametrize("stored_prompt", [None, "", "   "])
def test_dataset_vlm_evaluator_rejects_missing_reference_prompt(
    sample_pose_dataset,
    monkeypatch: pytest.MonkeyPatch,
    stored_prompt,
):
    _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    item = dataset[0]
    item["reference_captions"]["prompt"] = stored_prompt
    host = RecordingHost()
    evaluator = DatasetVLMEvaluator(host=host, student=None, teacher=None)

    with pytest.raises(ValueError, match="missing or empty prompt"):
        evaluator._evaluate_item(item=item, config=CaptionEvalConfig(mode="native", metrics=("rouge_l",)))

    assert host.calls == []


def test_dataset_vlm_evaluator_includes_pose_depth_for_depth_student(sample_pose_dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True, load_depth=True, depth_image_size=32)
    host = RecordingHost()
    student = PoseImageEncoder(
        PoseImageEncoderConfig(
            architecture="pose_depth_gated_query_decoder",
            pose_input_type="depth_image",
            image_backbone_name="fake_backbone",
            pose_depth_backbone_name="fake_backbone",
            pose_depth_in_chans=2,
            token_dim=24,
            num_tokens=16,
            fusion_type="aligned_gated",
            query_num_heads=4,
            teacher={"image_size": 32},
        )
    )
    evaluator = DatasetVLMEvaluator(host=host, student=student, teacher=TinyTeacher())
    evaluator.run(
        dataset=[dataset[0]],
        config=CaptionEvalConfig(mode="student_swap", output_path=str(tmp_path / "depth.jsonl"), metrics_output_path=str(tmp_path / "depth.json"), metrics=("rouge_l",)),
    )
    bridge_inputs = host.calls[0]["bridge_inputs"]
    assert tuple(bridge_inputs["pose_depth_image"].shape) == (1, 2, 32, 32)


def test_dataset_vlm_evaluator_batches_native_mode_and_preserves_output_order(sample_pose_dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    metric_instances = _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    host = RecordingHost()
    evaluator = DatasetVLMEvaluator(host=host, student=None, teacher=None)

    records, _aggregate = evaluator.run(
        dataset=[dataset[0], dataset[1]],
        config=CaptionEvalConfig(mode="native", batch_size=2, output_path=str(tmp_path / "native_batch.jsonl"), metrics_output_path=str(tmp_path / "native_batch.json"), metrics=("rouge_l",)),
    )

    assert len(host.calls) == 1
    assert host.calls[0]["batch_size"] == 2
    assert [record["frame_index"] for record in records] == [1, 2]
    written = [json.loads(line) for line in (tmp_path / "native_batch.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [record["frame_index"] for record in written] == [1, 2]
    assert [record["response"] for record in records] == ["response-for-native-0", "response-for-native-1"]
    assert len(metric_instances) == 1
    assert metric_instances[0].calls == [
        {
            "responses": ["response-for-native-0", "response-for-native-1"],
            "references": [
                list(records[0]["references"]),
                list(records[1]["references"]),
            ],
        }
    ]


def test_dataset_vlm_evaluator_batches_student_swap_inputs(sample_pose_dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    host = RecordingHost()
    student = PoseImageEncoder(PoseImageEncoderConfig(token_dim=24, num_tokens=16, teacher={"image_size": 32}))
    evaluator = DatasetVLMEvaluator(host=host, student=student, teacher=None)

    evaluator.run(
        dataset=[dataset[0], dataset[1]],
        config=CaptionEvalConfig(mode="student_swap", batch_size=2, output_path=str(tmp_path / "student_batch.jsonl"), metrics_output_path=str(tmp_path / "student_batch.json"), metrics=("rouge_l",)),
    )

    assert host.calls[0]["batch_size"] == 2
    bridge_inputs = host.calls[0]["bridge_inputs"]
    assert tuple(bridge_inputs["scene_image"].shape) == (2, 3, 32, 32)
    assert tuple(bridge_inputs["pose"].shape) == (2, 204)


def test_dataset_vlm_evaluator_batches_teacher_swap_inputs(sample_pose_dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    host = RecordingHost()
    evaluator = DatasetVLMEvaluator(host=host, student=None, teacher=TinyTeacher())

    evaluator.run(
        dataset=[dataset[0], dataset[1]],
        config=CaptionEvalConfig(mode="teacher_swap", batch_size=2, output_path=str(tmp_path / "teacher_batch.jsonl"), metrics_output_path=str(tmp_path / "teacher_batch.json"), metrics=("rouge_l",)),
    )

    assert host.calls[0]["batch_size"] == 2
    assert tuple(host.calls[0]["bridge_inputs"]["teacher_image"].shape) == (2, 3, 32, 32)


def test_dataset_vlm_evaluator_raises_on_result_count_mismatch(sample_pose_dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    evaluator = DatasetVLMEvaluator(host=MismatchHost(), student=None, teacher=None)

    with pytest.raises(ValueError, match="Host returned 1 results for 2 batch items"):
        evaluator.run(
            dataset=[dataset[0], dataset[1]],
            config=CaptionEvalConfig(mode="native", batch_size=2, output_path=str(tmp_path / "mismatch.jsonl"), metrics_output_path=str(tmp_path / "mismatch.json"), metrics=("rouge_l",)),
        )


def test_dataset_vlm_evaluator_constructs_metric_computer_once_per_run(sample_pose_dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    metric_instances = _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    evaluator = DatasetVLMEvaluator(host=RecordingHost(), student=None, teacher=None)

    evaluator.run(
        dataset=[dataset[0], dataset[1]],
        config=CaptionEvalConfig(
            mode="native",
            batch_size=1,
            output_path=str(tmp_path / "single_metric_computer.jsonl"),
            metrics_output_path=str(tmp_path / "single_metric_computer.json"),
            metrics=("rouge_l",),
            metric_batch_size=7,
        ),
    )

    assert len(metric_instances) == 1
    assert metric_instances[0].config.metric_batch_size == 7
    assert len(metric_instances[0].calls) == 2


def test_dataset_vlm_evaluator_progress_uses_sample_total_and_can_be_disabled(sample_pose_dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    progress_events: list[dict[str, object]] = []

    class StubProgressBar:
        def __init__(self, *, total=None, unit=None, disable=None) -> None:
            progress_events.append({"event": "create", "total": total, "unit": unit, "disable": disable})

        def update(self, amount: int = 1) -> None:
            progress_events.append({"event": "update", "amount": amount})

        def close(self) -> None:
            progress_events.append({"event": "close"})

    monkeypatch.setattr("motion_understanding.evaluation.vlm_evaluator.tqdm", lambda *args, **kwargs: StubProgressBar(**kwargs))
    _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    evaluator = DatasetVLMEvaluator(host=RecordingHost(), student=None, teacher=None)

    evaluator.run(
        dataset=[dataset[0], dataset[1]],
        config=CaptionEvalConfig(
            mode="native",
            batch_size=1,
            max_samples=1,
            output_path=str(tmp_path / "progress.jsonl"),
            metrics_output_path=str(tmp_path / "progress.json"),
            metrics=("rouge_l",),
        ),
    )
    evaluator.run(
        dataset=[dataset[0]],
        config=CaptionEvalConfig(
            mode="native",
            batch_size=1,
            show_progress=False,
            output_path=str(tmp_path / "no_progress.jsonl"),
            metrics_output_path=str(tmp_path / "no_progress.json"),
            metrics=("rouge_l",),
        ),
    )

    assert progress_events[0] == {"event": "create", "total": 1, "unit": "sample", "disable": False}
    assert progress_events[1] == {"event": "update", "amount": 1}
    assert progress_events[2] == {"event": "close"}
    assert progress_events[3] == {"event": "create", "total": 1, "unit": "sample", "disable": True}


def test_dataset_vlm_evaluator_evaluate_dataloader_returns_records_without_writing_files(
    sample_pose_dataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_stub_metric_computer(monkeypatch)
    dataset = _build_dataset(sample_pose_dataset, load_reference_captions=True)
    evaluator = DatasetVLMEvaluator(host=RecordingHost(), student=None, teacher=None)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=lambda batch: {
        "scene_image": torch.stack([item["scene_image"] for item in batch], dim=0),
        "teacher_image": torch.stack([item["teacher_image"] for item in batch], dim=0),
        "pose": torch.stack([item["pose"] for item in batch], dim=0),
        "meta": [dict(item["meta"]) for item in batch],
        "reference_captions": [dict(item["reference_captions"]) for item in batch],
    })

    records, aggregate = evaluator.evaluate_dataloader(
        dataloader=dataloader,
        config=CaptionEvalConfig(
            mode="native",
            batch_size=2,
            output_path=str(tmp_path / "unused.jsonl"),
            metrics_output_path=str(tmp_path / "unused.json"),
            metrics=("rouge_l",),
            show_progress=False,
        ),
    )

    assert len(records) == 2
    assert aggregate["num_samples"] == 2
    assert not (tmp_path / "unused.jsonl").exists()
    assert not (tmp_path / "unused.json").exists()


def test_teacher_and_student_bridges_produce_runtime_tokens_for_depth_student(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    student = PoseImageEncoder(
        PoseImageEncoderConfig(
            architecture="pose_depth_gated_query_decoder",
            pose_input_type="depth_image",
            image_backbone_name="fake_backbone",
            pose_depth_backbone_name="fake_backbone",
            pose_depth_in_chans=2,
            token_dim=24,
            num_tokens=16,
            fusion_type="aligned_gated",
            query_num_heads=4,
            teacher={"image_size": 32},
        )
    )
    student_bridge = StudentVisionTower(student)
    student_bridge.set_runtime_inputs(scene_image=torch.zeros(1, 3, 32, 32), pose_depth_image=torch.zeros(1, 2, 32, 32))
    try:
        student_outputs = student_bridge()
    finally:
        student_bridge.clear_runtime_inputs()
    assert tuple(student_outputs.last_hidden_state.shape) == (1, 16, 24)


def test_student_bridge_supports_batched_runtime_inputs():
    student = PoseImageEncoder(PoseImageEncoderConfig(token_dim=24, num_tokens=16, teacher={"image_size": 32}))
    student_bridge = StudentVisionTower(student)
    student_bridge.set_runtime_inputs(scene_image=torch.zeros(2, 3, 32, 32), pose=torch.zeros(2, 204))
    try:
        student_outputs = student_bridge(pixel_values=torch.zeros(2, 3, 16, 16))
    finally:
        student_bridge.clear_runtime_inputs()
    assert tuple(student_outputs.last_hidden_state.shape) == (2, 16, 24)


def test_student_bridge_validates_runtime_batch_alignment():
    student = PoseImageEncoder(PoseImageEncoderConfig(token_dim=24, num_tokens=16, teacher={"image_size": 32}))
    student_bridge = StudentVisionTower(student)
    student_bridge.set_runtime_inputs(scene_image=torch.zeros(2, 3, 32, 32), pose=torch.zeros(1, 204))
    try:
        with pytest.raises(ValueError, match="pose batch size 1 must match image batch size 2"):
            student_bridge(pixel_values=torch.zeros(2, 3, 16, 16))
    finally:
        student_bridge.clear_runtime_inputs()


def test_gemma3_config_defaults_to_nested_vision_tower_path():
    config = Gemma3HostConfig()
    assert config.vision_tower_attr == "model.vision_tower"


def test_teacher_and_student_bridges_produce_runtime_tokens():
    teacher = TinyTeacher()
    teacher_bridge = TeacherVisionTower(teacher)
    teacher_image = torch.zeros(1, 3, 32, 32)
    teacher_outputs = teacher_bridge(pixel_values=teacher_image)
    assert tuple(teacher_outputs.last_hidden_state.shape) == (1, 16, 24)

    student = PoseImageEncoder(PoseImageEncoderConfig(token_dim=24, num_tokens=16, teacher={"image_size": 32}))
    student_bridge = StudentVisionTower(student)
    student_bridge.set_runtime_inputs(scene_image=torch.zeros(1, 3, 32, 32), pose=torch.zeros(1, 204))
    try:
        student_outputs = student_bridge()
    finally:
        student_bridge.clear_runtime_inputs()
    assert tuple(student_outputs.last_hidden_state.shape) == (1, 16, 24)
