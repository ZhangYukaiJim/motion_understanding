from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
from PIL import Image

from motion_understanding.inference.vlm_bridge import VisionSourceMode, temporary_gemma3_image_feature_swap


@dataclass(slots=True)
class Gemma3GenerationConfig:
    max_new_tokens: int = 64
    temperature: float = 0.0
    do_sample: bool = False


@dataclass(slots=True)
class Gemma3HostConfig:
    name: str = "gemma3_4b_siglip_so400m"
    host_type: str = "gemma3"
    pretrained_model_name: str = "google/gemma-3-4b-it"
    processor_name: str | None = None
    vision_encoder_name: str = "google/siglip-so400m-patch14-384"
    vision_tower_attr: str | None = "model.vision_tower"
    image_size: int = 384
    device: str = "auto"
    torch_dtype: str = "auto"
    generation: Gemma3GenerationConfig = field(default_factory=Gemma3GenerationConfig)

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "Gemma3HostConfig":
        kwargs = dict(config)
        kwargs.pop("_config_path", None)
        generation_payload = dict(kwargs.pop("generation", {}))
        kwargs["generation"] = Gemma3GenerationConfig(**generation_payload)
        return cls(**kwargs)


@dataclass(slots=True)
class VLMGenerationResult:
    response: str
    backend: str
    host_model: str
    mode: VisionSourceMode

    def asdict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VLMGenerationBatchItem:
    prompt: str
    image: Image.Image
    mode: VisionSourceMode
    bridge_inputs: Mapping[str, Any] | None = None
    sample_metadata: Mapping[str, Any] | None = None


class Gemma3Host:
    def __init__(self, config: Gemma3HostConfig) -> None:
        self.config = config
        self._hf_backend = _TransformersGemma3Backend(config)

    @property
    def backend_name(self) -> str:
        return self._hf_backend.backend_name

    def generate(
        self,
        *,
        prompt: str,
        image: Image.Image,
        mode: VisionSourceMode,
        bridge: torch.nn.Module | None = None,
        bridge_inputs: Mapping[str, Any] | None = None,
        sample_metadata: Mapping[str, Any] | None = None,
    ) -> VLMGenerationResult:
        results = self.generate_batch(
            [
                VLMGenerationBatchItem(
                    prompt=prompt,
                    image=image,
                    mode=mode,
                    bridge_inputs=_normalize_single_bridge_inputs(bridge_inputs),
                    sample_metadata=sample_metadata,
                )
            ],
            bridge=bridge,
        )
        return results[0]

    def generate_multi_image(
        self,
        *,
        prompt: str,
        images: Sequence[Image.Image],
        mode: VisionSourceMode = "native",
        bridge: torch.nn.Module | None = None,
        bridge_inputs: Mapping[str, Any] | None = None,
        sample_metadata: Mapping[str, Any] | None = None,
    ) -> VLMGenerationResult:
        del sample_metadata
        if not images:
            raise ValueError("images must not be empty")
        if mode == "native":
            return self._hf_backend.generate_native_multi_image(prompt=prompt, images=images, mode=mode)
        if mode == "student_swap":
            if bridge is None:
                raise ValueError("bridge is required for mode='student_swap'")
            if bridge_inputs is None:
                raise ValueError("bridge_inputs are required for mode='student_swap'")
            return self._hf_backend.generate_multi_image_with_bridge(
                prompt=prompt,
                images=images,
                mode=mode,
                bridge=bridge,
                bridge_inputs=dict(bridge_inputs),
            )
        if mode == "teacher_swap":
            raise ValueError("Gemma3Host.generate_multi_image does not support mode='teacher_swap' yet")
        raise ValueError(f"Unsupported mode for Gemma3Host.generate_multi_image: {mode!r}")

    def generate_batch(
        self,
        items: Sequence[VLMGenerationBatchItem],
        bridge: torch.nn.Module | None = None,
    ) -> list[VLMGenerationResult]:
        if not items:
            return []
        modes = {item.mode for item in items}
        if len(modes) != 1:
            raise ValueError("All batch items must use the same mode")
        mode = items[0].mode
        prompts = [item.prompt for item in items]
        images = [item.image for item in items]
        if mode == "native":
            return self._hf_backend.generate_native_batch(prompts=prompts, images=images, mode=mode)
        if bridge is None:
            raise ValueError(f"bridge is required for mode={mode}")
        return self._hf_backend.generate_with_bridge_batch(
            prompts=prompts,
            images=images,
            mode=mode,
            bridge=bridge,
            bridge_inputs=_collate_bridge_inputs(items),
        )

    def _generate_native(
        self,
        *,
        prompt: str,
        image: Image.Image,
        mode: VisionSourceMode,
        sample_metadata: Mapping[str, Any] | None,
    ) -> VLMGenerationResult:
        return self._hf_backend.generate_native(prompt=prompt, image=image, mode=mode)


class _TransformersGemma3Backend:
    backend_name = "transformers"

    def __init__(self, config: Gemma3HostConfig) -> None:
        self.config = config
        import transformers

        processor_name = config.processor_name or config.pretrained_model_name
        self.processor = transformers.AutoProcessor.from_pretrained(processor_name)
        model_cls = getattr(transformers, "AutoModelForImageTextToText", None)
        if model_cls is None:
            model_cls = transformers.AutoModelForCausalLM
        model_kwargs = self._build_model_kwargs()
        self.model = model_cls.from_pretrained(config.pretrained_model_name, **model_kwargs)
        self.model.eval()
        self.device = self._infer_device()

    def generate_native(self, *, prompt: str, image: Image.Image, mode: VisionSourceMode) -> VLMGenerationResult:
        return self.generate_native_batch(prompts=[prompt], images=[image], mode=mode)[0]

    def generate_native_batch(
        self,
        *,
        prompts: Sequence[str],
        images: Sequence[Image.Image],
        mode: VisionSourceMode,
    ) -> list[VLMGenerationResult]:
        responses = self._generate_text_batch(prompts=prompts, images=images)
        return [
            VLMGenerationResult(
                response=response,
                backend=self.backend_name,
                host_model=self.config.pretrained_model_name,
                mode=mode,
            )
            for response in responses
        ]

    def generate_native_multi_image(
        self,
        *,
        prompt: str,
        images: Sequence[Image.Image],
        mode: VisionSourceMode,
    ) -> VLMGenerationResult:
        response = self._generate_text_multi_image(prompt=prompt, images=images)
        return VLMGenerationResult(
            response=response,
            backend=self.backend_name,
            host_model=self.config.pretrained_model_name,
            mode=mode,
        )

    def generate_with_bridge(
        self,
        *,
        prompt: str,
        image: Image.Image,
        mode: VisionSourceMode,
        bridge: torch.nn.Module,
        bridge_inputs: Mapping[str, Any],
    ) -> VLMGenerationResult:
        return self.generate_with_bridge_batch(
            prompts=[prompt],
            images=[image],
            mode=mode,
            bridge=bridge,
            bridge_inputs=_collate_bridge_inputs(
                [VLMGenerationBatchItem(prompt=prompt, image=image, mode=mode, bridge_inputs=_normalize_single_bridge_inputs(bridge_inputs))]
            ),
        )[0]

    def generate_with_bridge_batch(
        self,
        *,
        prompts: Sequence[str],
        images: Sequence[Image.Image],
        mode: VisionSourceMode,
        bridge: torch.nn.Module,
        bridge_inputs: Mapping[str, Any],
    ) -> list[VLMGenerationResult]:
        if not hasattr(bridge, "set_runtime_inputs"):
            raise TypeError("bridge module must support set_runtime_inputs")
        with temporary_gemma3_image_feature_swap(self.model, bridge):
            bridge.set_runtime_inputs(**bridge_inputs)
            try:
                responses = self._generate_text_batch(prompts=prompts, images=images)
            finally:
                bridge.clear_runtime_inputs()
        return [
            VLMGenerationResult(
                response=response,
                backend=self.backend_name,
                host_model=self.config.pretrained_model_name,
                mode=mode,
            )
            for response in responses
        ]

    def generate_multi_image_with_bridge(
        self,
        *,
        prompt: str,
        images: Sequence[Image.Image],
        mode: VisionSourceMode,
        bridge: torch.nn.Module,
        bridge_inputs: Mapping[str, Any],
    ) -> VLMGenerationResult:
        if not hasattr(bridge, "set_runtime_inputs"):
            raise TypeError("bridge module must support set_runtime_inputs")
        _validate_multi_image_bridge_inputs(images=images, bridge_inputs=bridge_inputs)
        with temporary_gemma3_image_feature_swap(self.model, bridge):
            bridge.set_runtime_inputs(**bridge_inputs)
            try:
                response = self._generate_text_multi_image(prompt=prompt, images=images)
            finally:
                bridge.clear_runtime_inputs()
        return VLMGenerationResult(
            response=response,
            backend=self.backend_name,
            host_model=self.config.pretrained_model_name,
            mode=mode,
        )

    def _generate_text(self, *, prompt: str, image: Image.Image) -> str:
        return self._generate_text_batch(prompts=[prompt], images=[image])[0]

    def _generate_text_multi_image(self, *, prompt: str, images: Sequence[Image.Image]) -> str:
        if not images:
            raise ValueError("images must not be empty")
        inputs = self._build_inputs_multi_image(prompt=prompt, images=images)
        with torch.no_grad():
            generated = self.model.generate(**inputs, **self._build_generation_kwargs())
        input_ids = inputs.get("input_ids")
        attention_mask = inputs.get("attention_mask")
        prompt_length = self._resolve_prompt_lengths(input_ids=input_ids, attention_mask=attention_mask, batch_size=1)[0]
        generated_tokens = [generated[0, prompt_length:]]
        if hasattr(self.processor, "batch_decode"):
            decoded = self.processor.batch_decode(generated_tokens, skip_special_tokens=True)
        else:
            decoded = self.processor.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        return str(decoded[0]).strip()

    def _generate_text_batch(self, *, prompts: Sequence[str], images: Sequence[Image.Image]) -> list[str]:
        if len(prompts) != len(images):
            raise ValueError("prompts and images must have the same batch size")
        if not prompts:
            return []
        inputs = self._build_inputs_batch(prompts=prompts, images=images)
        with torch.no_grad():
            generated = self.model.generate(**inputs, **self._build_generation_kwargs())
        input_ids = inputs.get("input_ids")
        attention_mask = inputs.get("attention_mask")
        prompt_lengths = self._resolve_prompt_lengths(input_ids=input_ids, attention_mask=attention_mask, batch_size=len(prompts))
        generated_tokens = [generated[index, prompt_length:] for index, prompt_length in enumerate(prompt_lengths)]
        if hasattr(self.processor, "batch_decode"):
            decoded = self.processor.batch_decode(generated_tokens, skip_special_tokens=True)
        else:
            decoded = self.processor.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        return [text.strip() for text in decoded]

    def _build_inputs(self, *, prompt: str, image: Image.Image) -> dict[str, Any]:
        return self._build_inputs_batch(prompts=[prompt], images=[image])

    def _build_inputs_batch(self, *, prompts: Sequence[str], images: Sequence[Image.Image]) -> dict[str, Any]:
        if hasattr(self.processor, "apply_chat_template"):
            conversations = [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                for prompt, image in zip(prompts, images, strict=True)
            ]
            try:
                payload = self.processor.apply_chat_template(
                    conversations,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    padding=True,
                )
            except TypeError as exc:
                raise RuntimeError("Batched apply_chat_template is unsupported for this processor version") from exc
        else:
            payload = self.processor(images=list(images), text=list(prompts), return_tensors="pt", padding=True)
        return self._move_payload_to_device(payload)

    def _build_inputs_multi_image(self, *, prompt: str, images: Sequence[Image.Image]) -> dict[str, Any]:
        if not images:
            raise ValueError("images must not be empty")
        if not hasattr(self.processor, "apply_chat_template"):
            raise RuntimeError("Gemma3 multi-image generation requires processor.apply_chat_template support")
        conversation = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": image} for image in images],
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        try:
            payload = self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
            )
        except TypeError as exc:
            raise RuntimeError("Multi-image apply_chat_template is unsupported for this processor version") from exc
        return self._move_payload_to_device(payload)

    def _move_payload_to_device(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return {key: value.to(self.device) if hasattr(value, "to") else value for key, value in payload.items()}

    @staticmethod
    def _resolve_prompt_lengths(
        *,
        input_ids: Any,
        attention_mask: Any,
        batch_size: int,
    ) -> list[int]:
        if attention_mask is not None and hasattr(attention_mask, "sum"):
            return [int(length) for length in attention_mask.sum(dim=-1).tolist()]
        if input_ids is not None and hasattr(input_ids, "shape"):
            return [int(input_ids.shape[-1])] * batch_size
        return [0] * batch_size

    def _build_generation_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.generation.max_new_tokens,
            "do_sample": self.config.generation.do_sample,
        }
        if self.config.generation.do_sample:
            kwargs["temperature"] = self.config.generation.temperature
        return kwargs

    def _build_model_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        device = self.config.device.strip().lower()
        if device == "auto":
            kwargs["device_map"] = "auto"
        elif device == "cpu":
            kwargs["device_map"] = {"": "cpu"}
        elif device == "cuda":
            kwargs["device_map"] = {"": "cuda:0"}
        elif device.startswith("cuda:"):
            cuda_index = device.removeprefix("cuda:")
            if not cuda_index.isdigit():
                raise ValueError(f"Unsupported device value for Gemma3 host: {self.config.device}")
            kwargs["device_map"] = {"": device}
        else:
            raise ValueError(f"Unsupported device value for Gemma3 host: {self.config.device}")
        dtype = self._resolve_dtype(self.config.torch_dtype)
        if dtype is not None:
            kwargs["torch_dtype"] = dtype
        return kwargs

    def _infer_device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @staticmethod
    def _resolve_dtype(dtype_name: str) -> torch.dtype | None:
        normalized = dtype_name.lower()
        if normalized == "auto":
            return None
        if normalized == "float16":
            return torch.float16
        if normalized == "bfloat16":
            return torch.bfloat16
        if normalized == "float32":
            return torch.float32
        raise ValueError(f"Unsupported torch_dtype value: {dtype_name}")


def _collate_bridge_inputs(items: Sequence[VLMGenerationBatchItem]) -> dict[str, Any]:
    first_inputs = items[0].bridge_inputs or {}
    expected_keys = set(first_inputs.keys())
    collated: dict[str, Any] = {}
    for item in items[1:]:
        item_keys = set((item.bridge_inputs or {}).keys())
        if item_keys != expected_keys:
            raise ValueError("All batch items must provide the same bridge input keys")
    for key in expected_keys:
        values = [(item.bridge_inputs or {})[key] for item in items]
        first_value = values[0]
        if isinstance(first_value, torch.Tensor):
            collated[key] = torch.stack(values, dim=0)
            continue
        raise TypeError(f"Unsupported bridge input type for key={key!r}: {type(first_value).__name__}")
    return collated


def _normalize_single_bridge_inputs(bridge_inputs: Mapping[str, Any] | None) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in (bridge_inputs or {}).items():
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == 1:
            normalized[key] = value.squeeze(0)
        else:
            normalized[key] = value
    return normalized


def _validate_multi_image_bridge_inputs(*, images: Sequence[Image.Image], bridge_inputs: Mapping[str, Any]) -> None:
    image_count = len(images)
    if image_count < 1:
        raise ValueError("images must not be empty")
    if not bridge_inputs:
        raise ValueError("bridge_inputs must not be empty for multi-image bridge generation")
    for key, value in bridge_inputs.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"bridge_inputs[{key!r}] must be a torch.Tensor, got {type(value).__name__}")
        if value.ndim == 0:
            raise ValueError(f"bridge_inputs[{key!r}] must have a leading frame dimension")
        if value.shape[0] != image_count:
            raise ValueError(
                f"bridge_inputs[{key!r}] batch size {value.shape[0]} must match image count {image_count}"
            )
