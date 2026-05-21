from __future__ import annotations

import re
import unicodedata


_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_SPACING_RE = re.compile(r"\s*([,.;:!?])\s*")


def normalize_caption(text: str, version: str = "caption_v1") -> str:
    if version != "caption_v1":
        raise ValueError(f"Unsupported caption normalization version: {version}")
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.lower().strip()
    normalized = _PUNCT_SPACING_RE.sub(r"\1 ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized
