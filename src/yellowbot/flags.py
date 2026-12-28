"""Inline flag parser and aspect-ratio presets.

Supports:
  a castle at dusk --ar 16:9 --steps 30 --cfg 7 --seed 42 --n 2
                   --no "blurry, text" --strength 0.6 --model name --lora name:0.8

Out-of-range values raise FlagError with a clear user-facing message.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# SDXL-native aspect ratios at base_resolution=1024 (all multiples of 64).
ASPECT_RATIOS_1024: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "4:3": (1152, 896),
    "3:4": (896, 1152),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "3:2": (1216, 832),
    "2:3": (832, 1216),
    "21:9": (1536, 640),
}

_FLAG_RE = re.compile(
    r"(?:^|\s)--(ar|steps|cfg|seed|n|no|strength|model|lora)(?=\s|$)",
    re.IGNORECASE,
)


class FlagError(ValueError):
    """Raised when an inline flag is invalid or out of range."""


def resolve_dimensions(ar: str, base_resolution: int = 1024) -> tuple[int, int]:
    """Return (width, height) scaled cleanly to base_resolution (multiples of 64)."""
    if ar not in ASPECT_RATIOS_1024:
        valid = ", ".join(ASPECT_RATIOS_1024)
        raise FlagError(f"Unknown aspect ratio '{ar}'. Use one of: {valid}")
    w1024, h1024 = ASPECT_RATIOS_1024[ar]
    if base_resolution == 1024:
        return w1024, h1024
    scale = base_resolution / 1024.0
    w = max(256, int(round((w1024 * scale) / 64.0)) * 64)
    h = max(256, int(round((h1024 * scale) / 64.0)) * 64)
    return w, h


def parse_lora_spec(raw: str) -> tuple[str, float]:
    """Parse 'my_lora:0.7' or 'my_lora' into (name, strength)."""
    raw = raw.strip()
    if not raw:
        raise FlagError("LoRA name cannot be empty.")
    if ":" in raw:
        name, weight_str = raw.rsplit(":", 1)
        name = name.strip()
        if not name:
            raise FlagError(f"Invalid --lora value '{raw}'. Use name or name:strength.")
        try:
            weight = float(weight_str.strip())
        except ValueError as exc:
            raise FlagError(f"Invalid LoRA strength in '{raw}'. Must be a number.") from exc
        if not -2.0 <= weight <= 2.0:
            raise FlagError(f"LoRA strength must be between -2.0 and 2.0, got {weight}.")
        return name, weight
    return raw, 0.8


@dataclass
class ParsedPrompt:
    prompt: str
    ar: str | None = None
    steps: int | None = None
    cfg: float | None = None
    seed: int | None = None
    n: int | None = None
    negative: str | None = None
    strength: float | None = None
    model: str | None = None
    lora: str | None = None
    lora_strength: float | None = None


def _strip_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'", "“", "”"):
        return val[1:-1].strip()
    return val


def parse_prompt_flags(
    text: str,
    *,
    max_steps: int = 60,
    max_batch: int = 4,
) -> ParsedPrompt:
    """Split a message into prompt text and validated inline flags."""
    text = (text or "").strip()
    matches = list(_FLAG_RE.finditer(text))
    if not matches:
        return ParsedPrompt(prompt=text)

    prompt = text[: matches[0].start()].strip()
    result = ParsedPrompt(prompt=prompt)

    for i, m in enumerate(matches):
        flag = m.group(1).lower()
        val_start = m.end()
        val_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        raw_val = _strip_quotes(text[val_start:val_end])
        if not raw_val:
            raise FlagError(f"Flag --{flag} needs a value.")

        if flag == "ar":
            if raw_val not in ASPECT_RATIOS_1024:
                valid = ", ".join(ASPECT_RATIOS_1024)
                raise FlagError(f"Unknown --ar '{raw_val}'. Choose from: {valid}")
            result.ar = raw_val
        elif flag == "steps":
            try:
                v = int(raw_val)
            except ValueError as exc:
                raise FlagError(f"--steps must be an integer, got '{raw_val}'.") from exc
            if not 1 <= v <= max_steps:
                raise FlagError(f"--steps must be between 1 and {max_steps}, got {v}.")
            result.steps = v
        elif flag == "cfg":
            try:
                v = float(raw_val)
            except ValueError as exc:
                raise FlagError(f"--cfg must be a number, got '{raw_val}'.") from exc
            if not 1.0 <= v <= 20.0:
                raise FlagError(f"--cfg must be between 1 and 20, got {v}.")
            result.cfg = v
        elif flag == "seed":
            try:
                v = int(raw_val)
            except ValueError as exc:
                raise FlagError(f"--seed must be an integer, got '{raw_val}'.") from exc
            if not 0 <= v <= 2**32 - 1:
                raise FlagError(f"--seed must be between 0 and {2**32 - 1}.")
            result.seed = v
        elif flag == "n":
            try:
                v = int(raw_val)
            except ValueError as exc:
                raise FlagError(f"--n must be an integer, got '{raw_val}'.") from exc
            if not 1 <= v <= max_batch:
                raise FlagError(f"--n must be between 1 and {max_batch}, got {v}.")
            result.n = v
        elif flag == "no":
            result.negative = raw_val
        elif flag == "strength":
            try:
                v = float(raw_val)
            except ValueError as exc:
                raise FlagError(f"--strength must be a number, got '{raw_val}'.") from exc
            if not 0.05 <= v <= 1.0:
                raise FlagError(f"--strength must be between 0.05 and 1.0, got {v}.")
            result.strength = v
        elif flag == "model":
            result.model = raw_val
        elif flag == "lora":
            name, weight = parse_lora_spec(raw_val)
            result.lora = name
            result.lora_strength = weight

    return result
