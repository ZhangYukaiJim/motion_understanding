from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

TEACHER_EMBEDDING_SCHEMA_VERSION = "teacher_embedding_v1"


def teacher_embedding_key(teacher_config: Mapping[str, Any] | None) -> str:
    config = dict(teacher_config or {})
    teacher_name = str(config.get("name", "random")).strip().lower() or "random"
    pretrained_model_name = config.get("pretrained_model_name")
    if pretrained_model_name:
        return _sanitize_key(str(pretrained_model_name))
    image_size = int(config.get("image_size", 224))
    num_tokens = int(config.get("num_tokens", 196))
    token_dim = int(config.get("token_dim", 768))
    return _sanitize_key(f"{teacher_name}__{image_size}_{num_tokens}_{token_dim}")


def teacher_embedding_path(frame_dir: str | Path, key: str) -> Path:
    return Path(frame_dir) / "precomputed_teacher_embedding" / f"{key}.npz"


def save_teacher_embedding(path: str | Path, tokens: torch.Tensor | np.ndarray, metadata: Mapping[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    token_array = _to_numpy_tokens(tokens)
    if token_array.ndim != 2:
        raise ValueError(f"Teacher embedding tokens must be rank 2, got shape {token_array.shape}")
    payload = {
        "tokens": token_array,
        "schema_version": str(metadata.get("schema_version", TEACHER_EMBEDDING_SCHEMA_VERSION)),
        "teacher_name": str(metadata.get("teacher_name", "")),
        "pretrained_model_name": str(metadata.get("pretrained_model_name", "")),
        "image_size": np.asarray(int(metadata.get("image_size", 0)), dtype=np.int64),
        "num_tokens": np.asarray(int(metadata.get("num_tokens", token_array.shape[0])), dtype=np.int64),
        "token_dim": np.asarray(int(metadata.get("token_dim", token_array.shape[1])), dtype=np.int64),
        "source_image": str(metadata.get("source_image", "frame.jpg")),
    }
    np.savez_compressed(output_path, **payload)


def load_teacher_embedding(
    path: str | Path,
    expected_num_tokens: int | None = None,
    expected_token_dim: int | None = None,
) -> torch.Tensor:
    embedding_path = Path(path)
    if not embedding_path.exists():
        raise FileNotFoundError(f"Teacher embedding not found: {embedding_path}")
    with np.load(embedding_path, allow_pickle=False) as payload:
        if "tokens" not in payload.files:
            raise KeyError(f"Teacher embedding missing 'tokens': {embedding_path}")
        tokens = np.asarray(payload["tokens"], dtype=np.float32)
        _validate_metadata(payload, embedding_path)
    if tokens.ndim != 2:
        raise ValueError(f"Teacher embedding tokens must be rank 2 in {embedding_path}, got shape {tokens.shape}")
    if expected_num_tokens is not None and tokens.shape[0] != int(expected_num_tokens):
        raise ValueError(
            f"Teacher embedding num_tokens mismatch for {embedding_path}: {tokens.shape[0]} != {int(expected_num_tokens)}"
        )
    if expected_token_dim is not None and tokens.shape[1] != int(expected_token_dim):
        raise ValueError(
            f"Teacher embedding token_dim mismatch for {embedding_path}: {tokens.shape[1]} != {int(expected_token_dim)}"
        )
    return torch.from_numpy(tokens.copy())


def _sanitize_key(raw: str) -> str:
    slash_placeholder = "--slash--"
    text = raw.strip().replace("/", slash_placeholder)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._-")
    text = text.replace(slash_placeholder, "__")
    if not text:
        raise ValueError("Teacher embedding key resolved to an empty string")
    return text


def _to_numpy_tokens(tokens: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(tokens, torch.Tensor):
        return tokens.detach().cpu().float().numpy()
    return np.asarray(tokens, dtype=np.float32)


def _validate_metadata(payload: np.lib.npyio.NpzFile, path: Path) -> None:
    required = {"schema_version", "teacher_name", "pretrained_model_name", "image_size", "num_tokens", "token_dim", "source_image"}
    missing = sorted(required.difference(payload.files))
    if missing:
        raise KeyError(f"Teacher embedding metadata missing keys in {path}: {missing}")
    schema_version = str(payload["schema_version"])
    if schema_version != TEACHER_EMBEDDING_SCHEMA_VERSION:
        raise ValueError(f"Unexpected teacher embedding schema in {path}: {schema_version!r}")
