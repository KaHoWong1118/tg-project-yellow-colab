#!/usr/bin/env python3
"""Build notebooks/colab_launcher.ipynb cleanly from structured cell definitions."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.strip().splitlines(True),
    }


cells = [
    md("""
# tg-project-yellow-colab

Runs **Telegram → ComfyUI (SDXL) → Telegram** on a Google Colab GPU.

### Before you click *Run all*
1. *Runtime → Change runtime type →* **T4 GPU** (or **L4**).
2. Open the 🔑 **Secrets** panel in the left sidebar and add:
   - `TELEGRAM_BOT_TOKEN` — token from [@BotFather](https://t.me/BotFather)
   - `ADMIN_USER_IDS` — your Telegram user ID (comma-separated if more than one). Message `@userinfobot` on Telegram to find it.
   - Toggle **Notebook access** ON for both.
3. Click *Runtime → Run all* and keep this tab open while using the bot.

When you finish: *Runtime → Disconnect and delete runtime* so you stop using compute units.
"""),
    code("""
# 1. Verify GPU and Colab Secrets
import subprocess, sys
from google.colab import userdata

gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    capture_output=True, text=True
)
if gpu.returncode != 0 or not gpu.stdout.strip():
    raise RuntimeError("No GPU found. Go to Runtime → Change runtime type → T4 GPU.")
print("GPU:", gpu.stdout.strip())

for secret in ("TELEGRAM_BOT_TOKEN", "ADMIN_USER_IDS"):
    val = userdata.get(secret)
    if not val or not val.strip():
        raise RuntimeError(f"Missing Colab Secret: {secret}. Add it under the 🔑 icon.")
print("Secrets OK.")
"""),
    code("""
# 2. Configuration & Google Drive storage
REPO_URL = "https://github.com/KaHoWong1118/tg-project-yellow-colab.git"
COMFY_TAG = "v0.50.0"

USE_DRIVE = True
BASE_DIR = "/content/drive/MyDrive/tg-project-yellow" if USE_DRIVE else "/content/tg-project-yellow"

CKPT_NAME = "sd_xl_base_1.0.safetensors"
CKPT_URL = "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors"
CKPT_MIN_BYTES = 6_000_000_000

UPSCALE_NAME = "RealESRGAN_x4plus.pth"
UPSCALE_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
UPSCALE_MIN_BYTES = 50_000_000

DEFAULT_MODE = "adult"  # "adult" or "sfw" (minors + face check always stay on)

import os, shutil
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")

for sub in ("models/checkpoints", "models/loras", "models/upscale_models", "data", "logs", "outputs"):
    os.makedirs(f"{BASE_DIR}/{sub}", exist_ok=True)

free_gb = shutil.disk_usage(BASE_DIR).free / (1024 ** 3)
print(f"Storage: {BASE_DIR} ({free_gb:.1f} GB free)")
if free_gb < 10:
    print("WARNING: Less than 10 GB free. SDXL base needs ~7 GB.")
"""),
    code("""
# 3. Clone ComfyUI (pinned tag) + this repo, and install dependencies
!rm -rf /content/ComfyUI /content/bot_repo
!git clone --depth 1 --branch "{COMFY_TAG}" https://github.com/comfyanonymous/ComfyUI.git /content/ComfyUI
!git clone --depth 1 "{REPO_URL}" /content/bot_repo
!pip install -q -r /content/ComfyUI/requirements.txt
!pip install -q /content/bot_repo
print("Install complete.")
"""),
    code("""
# 4. Download default models to Drive (skipped if already present) and symlink into ComfyUI
def ensure_file(path, url, min_bytes):
    if os.path.exists(path) and os.path.getsize(path) >= min_bytes:
        print(f"Already present: {path} ({os.path.getsize(path) / 1e6:.0f} MB)")
        return
    print(f"Downloading {os.path.basename(path)} ...")
    ret = os.system(f'wget -q --show-progress -O "{path}.part" "{url}"')
    if ret != 0 or not os.path.exists(f"{path}.part") or os.path.getsize(f"{path}.part") < min_bytes:
        raise RuntimeError(f"Download failed or incomplete for {url}")
    os.replace(f"{path}.part", path)
    print(f"Saved: {path} ({os.path.getsize(path) / 1e6:.0f} MB)")

ensure_file(f"{BASE_DIR}/models/checkpoints/{CKPT_NAME}", CKPT_URL, CKPT_MIN_BYTES)
ensure_file(f"{BASE_DIR}/models/upscale_models/{UPSCALE_NAME}", UPSCALE_URL, UPSCALE_MIN_BYTES)

for folder in ("checkpoints", "loras", "upscale_models"):
    target = f"/content/ComfyUI/models/{folder}"
    !rm -rf "{target}"
    os.symlink(f"{BASE_DIR}/models/{folder}", target)

!ls -lh /content/ComfyUI/models/checkpoints /content/ComfyUI/models/upscale_models
"""),
    code("""
# 5. Start ComfyUI headless on localhost:8188 and wait for health check
import subprocess, time, urllib.request

comfy_log = open("/content/comfyui.log", "w")
comfy = subprocess.Popen(
    ["python", "main.py", "--listen", "127.0.0.1", "--port", "8188", "--preview-method", "none"],
    cwd="/content/ComfyUI",
    stdout=comfy_log,
    stderr=subprocess.STDOUT,
)
for i in range(180):
    try:
        urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=2)
        print(f"ComfyUI is ready ({i+1}s).")
        break
    except Exception:
        if comfy.poll() is not None:
            print("ComfyUI exited early! Last 40 log lines:")
            !tail -n 40 /content/comfyui.log
            raise RuntimeError("ComfyUI failed to start.")
        time.sleep(1)
else:
    !tail -n 40 /content/comfyui.log
    raise RuntimeError("ComfyUI did not become healthy within 180s.")
"""),
    code("""
# 6. Launch the Telegram bot (press ■ to stop cleanly)
os.environ["TELEGRAM_BOT_TOKEN"] = userdata.get("TELEGRAM_BOT_TOKEN")
os.environ["ADMIN_USER_IDS"] = userdata.get("ADMIN_USER_IDS")
os.environ["COMFY_URL"] = "http://127.0.0.1:8188"
os.environ["DATA_DIR"] = f"{BASE_DIR}/data"
os.environ["LOG_DIR"] = f"{BASE_DIR}/logs"
os.environ["OUTPUT_DIR"] = f"{BASE_DIR}/outputs"
os.environ["DEFAULT_CHECKPOINT"] = CKPT_NAME
os.environ["UPSCALE_MODEL"] = UPSCALE_NAME
os.environ["DEFAULT_MODE"] = DEFAULT_MODE
os.environ["BASE_RESOLUTION"] = "1024"

!python -m yellowbot.main
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

out = ROOT / "notebooks" / "colab_launcher.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
print("Wrote", out)
