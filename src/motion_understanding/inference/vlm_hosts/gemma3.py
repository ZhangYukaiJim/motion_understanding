from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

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
        if mode == "native":
            return self._generate_native(prompt=prompt, image=image, mode=mode, sample_metadata=sample_metadata)
        if bridge is None:
            raise ValueError(f"bridge is required for mode={mode}")
        return self._hf_backend.generate_with_bridge(
            prompt=prompt,
            image=image,
            mode=mode,
            bridge=bridge,
            bridge_inputs=bridge_inputs or {},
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
        response = self._generate_text(prompt=prompt, image=image)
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
        if not hasattr(bridge, "set_runtime_inputs"):
            raise TypeError("bridge module must support set_runtime_inputs")
        with temporary_gemma3_image_feature_swap(self.model, bridge):
            bridge.set_runtime_inputs(**bridge_inputs)
            try:
                response = self._generate_text(prompt=prompt, image=image)
            finally:
                bridge.clear_runtime_inputs()
        return VLMGenerationResult(
            response=response,
            backend=self.backend_name,
            host_model=self.config.pretrained_model_name,
            mode=mode,
        )

    def _generate_text(self, *, prompt: str, image: Image.Image) -> str:
        inputs = self._build_inputs(prompt=prompt, image=image)
        with torch.no_grad():
            generated = self.model.generate(**inputs, **self._build_generation_kwargs())
        input_ids = inputs.get("input_ids")
        generated_tokens = generated
        if input_ids is not None and hasattr(input_ids, "shape"):
            prompt_tokens = int(input_ids.shape[-1])
            generated_tokens = generated[:, prompt_tokens:]
        if hasattr(self.processor, "batch_decode"):
            decoded = self.processor.batch_decode(generated_tokens, skip_special_tokens=True)
        else:
            decoded = self.processor.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        return decoded[0].strip()

    def _build_inputs(self, *, prompt: str, image: Image.Image) -> dict[str, Any]:
        if hasattr(self.processor, "apply_chat_template"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            payload = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        else:
            payload = self.processor(images=image, text=prompt, return_tensors="pt")
        return {key: value.to(self.device) if hasattr(value, "to") else value for key, value in payload.items()}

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
        if self.config.device == "auto":
            kwargs["device_map"] = "auto"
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
