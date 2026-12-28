"""ComfyUI API-format workflow builders for txt2img, img2img/variation, and upscale."""

from __future__ import annotations

from typing import Any


def _attach_lora(
    wf: dict[str, Any],
    model_ref: list[Any],
    clip_ref: list[Any],
    lora_name: str | None,
    lora_strength: float,
) -> tuple[list[Any], list[Any]]:
    if not lora_name:
        return model_ref, clip_ref
    wf["10"] = {
        "class_type": "LoraLoader",
        "inputs": {
            "lora_name": lora_name,
            "strength_model": float(lora_strength),
            "strength_clip": float(lora_strength),
            "model": model_ref,
            "clip": clip_ref,
        },
    }
    return ["10", 0], ["10", 1]


def build_txt2img_workflow(
    *,
    prompt: str,
    negative: str,
    checkpoint: str,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    seed: int,
    batch_size: int = 1,
    lora: str | None = None,
    lora_strength: float = 0.8,
) -> dict[str, Any]:
    wf: dict[str, Any] = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
    }
    model_ref, clip_ref = _attach_lora(wf, ["4", 0], ["4", 1], lora, lora_strength)
    wf.update(
        {
            "5": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": int(width), "height": int(height), "batch_size": int(batch_size)},
            },
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip_ref}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}},
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": int(seed),
                    "steps": int(steps),
                    "cfg": float(cfg),
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": 1.0,
                    "model": model_ref,
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                },
            },
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "yellow", "images": ["8", 0]}},
        }
    )
    return wf


def build_img2img_workflow(
    *,
    image_filename: str,
    prompt: str,
    negative: str,
    checkpoint: str,
    steps: int,
    cfg: float,
    seed: int,
    denoise: float = 0.65,
    batch_size: int = 1,
    lora: str | None = None,
    lora_strength: float = 0.8,
) -> dict[str, Any]:
    wf: dict[str, Any] = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
    }
    model_ref, clip_ref = _attach_lora(wf, ["4", 0], ["4", 1], lora, lora_strength)
    wf.update(
        {
            "11": {"class_type": "LoadImage", "inputs": {"image": image_filename}},
            "12": {"class_type": "VAEEncode", "inputs": {"pixels": ["11", 0], "vae": ["4", 2]}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip_ref}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}},
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": int(seed),
                    "steps": int(steps),
                    "cfg": float(cfg),
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": float(denoise),
                    "model": model_ref,
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": (
                        ["13", 0] if int(batch_size) > 1 else ["12", 0]
                    ),
                },
            },
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "yellow_i2i", "images": ["8", 0]}},
        }
    )
    if int(batch_size) > 1:
        wf["13"] = {
            "class_type": "RepeatLatentBatch",
            "inputs": {"samples": ["12", 0], "amount": int(batch_size)},
        }
    return wf


def build_upscale_workflow(
    *,
    image_filename: str,
    upscale_model: str = "RealESRGAN_x4plus.pth",
) -> dict[str, Any]:
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_filename}},
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": upscale_model}},
        "3": {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]},
        },
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "yellow_up", "images": ["3", 0]}},
    }


def validate_workflow(wf: dict[str, Any]) -> list[str]:
    """Return a list of structural errors in a workflow graph (empty if valid)."""
    errors: list[str] = []
    if not wf:
        return ["Workflow is empty."]
    for node_id, node in wf.items():
        if "class_type" not in node:
            errors.append(f"Node {node_id} missing class_type")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            errors.append(f"Node {node_id} missing inputs dict")
            continue
        for key, val in inputs.items():
            if isinstance(val, list):
                if len(val) != 2 or not isinstance(val[0], str) or not isinstance(val[1], int):
                    errors.append(f"Node {node_id}.{key} has malformed link {val!r}")
                elif val[0] not in wf:
                    errors.append(f"Node {node_id}.{key} references missing node {val[0]!r}")
    return errors
