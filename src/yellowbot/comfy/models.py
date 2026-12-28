"""Case-insensitive model and LoRA name resolution."""

from __future__ import annotations

from pathlib import Path


def resolve_model_name(requested: str, available: list[str]) -> str | None:
    """Match a requested model/LoRA name against ComfyUI's available filenames.

    Matches exact name, stem without extension, case-insensitive, or unique substring.
    """
    if not requested or not available:
        return None
    req = requested.strip()
    if req in available:
        return req
    req_low = req.lower()
    for name in available:
        if name.lower() == req_low or Path(name).stem.lower() == req_low:
            return name
    matches = [name for name in available if req_low in name.lower()]
    if len(matches) == 1:
        return matches[0]
    return None
