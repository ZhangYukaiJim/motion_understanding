from __future__ import annotations

from typing import Any


def summarize_overlay_payload(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "sequence_id": meta.get("sequence_id"),
        "video_id": meta.get("video_id"),
        "frame_index": meta.get("frame_index"),
        "person_index": meta.get("person_index"),
    }
