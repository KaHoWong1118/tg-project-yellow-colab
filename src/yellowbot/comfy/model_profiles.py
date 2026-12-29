"""Recommended generation profiles for known open-source checkpoints.

Using the right default resolution, steps, and CFG matters heavily when
comparing models: e.g. SD 1.5 produces distorted images at 1024px, and
SDXL Turbo burns/oversaturates images if run with cfg=7.0 and steps=25.
Explicit user flags (--steps, --cfg, --ar) always override these defaults.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProfile:
    label: str
    architecture: str
    base_resolution: int
    default_steps: int
    default_cfg: float
    notes: str = ""


# Matched case-insensitively by substring against the checkpoint filename.
# More specific patterns must come before generic ones.
_PROFILES: list[tuple[str, ModelProfile]] = [
    (
        "dreamshaperxl_lightning",
        ModelProfile(
            label="DreamShaper XL Lightning",
            architecture="SDXL-Lightning",
            base_resolution=1024,
            default_steps=6,
            default_cfg=2.0,
            notes="Fast distilled DreamShaper XL Lightning model.",
        ),
    ),
    (
        "dreamshaperxl_turbo",
        ModelProfile(
            label="DreamShaper XL Turbo",
            architecture="SDXL-Turbo",
            base_resolution=1024,
            default_steps=6,
            default_cfg=2.0,
            notes="Versatile fast DreamShaper XL v2.1 Turbo model.",
        ),
    ),
    (
        "sdxl_lightning",
        ModelProfile(
            label="SDXL Lightning 4-step",
            architecture="SDXL-Lightning",
            base_resolution=1024,
            default_steps=4,
            default_cfg=1.0,
            notes="ByteDance 4-step distilled SDXL model; keep CFG near 1.0.",
        ),
    ),
    (
        "cyberrealisticxl",
        ModelProfile(
            label="CyberRealistic XL v5.8",
            architecture="SDXL",
            base_resolution=1024,
            default_steps=28,
            default_cfg=5.5,
            notes="Photorealistic SDXL fine-tune.",
        ),
    ),
    (
        "illustrious-xl",
        ModelProfile(
            label="Illustrious XL v0.1",
            architecture="SDXL",
            base_resolution=1024,
            default_steps=28,
            default_cfg=6.5,
            notes="Popular illustration/anime SDXL fine-tune.",
        ),
    ),
    (
        "sd_xl_turbo",
        ModelProfile(
            label="SDXL Turbo",
            architecture="SDXL-Turbo",
            base_resolution=512,
            default_steps=4,
            default_cfg=1.0,
            notes="Distilled 1–4 step model; keep CFG near 1.0.",
        ),
    ),
    (
        "realvisxl",
        ModelProfile(
            label="RealVisXL V5",
            architecture="SDXL",
            base_resolution=1024,
            default_steps=28,
            default_cfg=5.5,
            notes="Photorealistic SDXL fine-tune.",
        ),
    ),
    (
        "juggernaut",
        ModelProfile(
            label="Juggernaut XL v9",
            architecture="SDXL",
            base_resolution=1024,
            default_steps=28,
            default_cfg=6.0,
            notes="General-purpose SDXL fine-tune with strong prompt adherence.",
        ),
    ),
    (
        "animagine",
        ModelProfile(
            label="Animagine XL 3.1",
            architecture="SDXL",
            base_resolution=1024,
            default_steps=28,
            default_cfg=7.0,
            notes="Anime/illustration SDXL fine-tune.",
        ),
    ),
    (
        "ponydiffusion",
        ModelProfile(
            label="Pony Diffusion V6 XL",
            architecture="SDXL",
            base_resolution=1024,
            default_steps=28,
            default_cfg=7.0,
            notes="Community SDXL fine-tune (often responds best to tag-style prompts).",
        ),
    ),
    (
        "sd_xl_base",
        ModelProfile(
            label="SDXL Base 1.0",
            architecture="SDXL",
            base_resolution=1024,
            default_steps=25,
            default_cfg=7.0,
            notes="Official Stability AI SDXL baseline.",
        ),
    ),
    (
        "v1-5-pruned",
        ModelProfile(
            label="SD 1.5",
            architecture="SD1.5",
            base_resolution=512,
            default_steps=25,
            default_cfg=7.5,
            notes="Classic lightweight SD 1.5 baseline (native 512px).",
        ),
    ),
    (
        "sd15",
        ModelProfile(
            label="SD 1.5",
            architecture="SD1.5",
            base_resolution=512,
            default_steps=25,
            default_cfg=7.5,
            notes="Classic lightweight SD 1.5 baseline (native 512px).",
        ),
    ),
]


def get_model_profile(
    checkpoint: str,
    *,
    fallback_resolution: int = 1024,
    fallback_steps: int = 25,
    fallback_cfg: float = 7.0,
) -> ModelProfile:
    """Return the recommended profile for a checkpoint filename."""
    low = (checkpoint or "").lower()
    for needle, profile in _PROFILES:
        if needle in low:
            return profile
    short = checkpoint.rsplit(".", 1)[0] if checkpoint else "Custom model"
    return ModelProfile(
        label=short,
        architecture="Custom",
        base_resolution=fallback_resolution,
        default_steps=fallback_steps,
        default_cfg=fallback_cfg,
    )


def format_model_label(checkpoint: str) -> str:
    """Short phone-friendly label for /model buttons and captions."""
    profile = get_model_profile(checkpoint)
    if profile.architecture == "Custom":
        return checkpoint[:48]
    norm_label = profile.label.lower().replace("-", "").replace(" ", "")
    norm_arch = profile.architecture.lower().replace("-", "").replace(" ", "")
    if norm_arch in norm_label:
        return profile.label
    return f"{profile.label} ({profile.architecture})"
