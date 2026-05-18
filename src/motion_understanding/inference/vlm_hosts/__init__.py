from __future__ import annotations

from typing import Any, Mapping

from .gemma3 import Gemma3Host, Gemma3HostConfig


def build_vlm_host(config: Mapping[str, Any]) -> Gemma3Host:
    host_type = str(config.get("host_type", "gemma3")).lower()
    if host_type != "gemma3":
        raise KeyError(f"Unsupported VLM host type: {host_type}")
    return Gemma3Host(Gemma3HostConfig.from_mapping(config))


__all__ = ["Gemma3Host", "Gemma3HostConfig", "build_vlm_host"]
