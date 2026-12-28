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
   - `ADMIN_USER_IDS` — your Telegram user ID (message `@getmyid_bot` or `@RawDataBot` to find it)
   - Toggle **Notebook access** ON for both.
3. Click **▷ Run all** and keep this tab open while using the bot.

When you finish: *Runtime → Disconnect and delete runtime* so you stop using compute units.
"""),
    code("""
# 1. Verify GPU and Colab Secrets
import json, subprocess, urllib.error, urllib.request
from google.colab import userdata

gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    capture_output=True, text=True,
)
if gpu.returncode != 0 or not gpu.stdout.strip():
    raise RuntimeError("No GPU found. Go to Runtime → Change runtime type → T4 GPU, then click Run all again.")
print("GPU:", gpu.stdout.strip())

def _get_secret(name):
    try:
        return (userdata.get(name) or "").strip()
    except Exception as exc:
        raise RuntimeError(
            f"Could not read Colab Secret {name!r} ({type(exc).__name__}). "
            "Add it under the 🔑 Secrets panel and turn Notebook access ON."
        ) from None

raw_token = _get_secret("TELEGRAM_BOT_TOKEN")
token_lines = [ln.strip() for ln in raw_token.replace("\\r", "\\n").splitlines() if ln.strip()]
if len(token_lines) > 1:
    print("NOTE: TELEGRAM_BOT_TOKEN had multiple lines (looks pasted twice); using the first line.")
token = token_lines[0] if token_lines else ""
if not token or ":" not in token or any(ch.isspace() for ch in token):
    raise RuntimeError("TELEGRAM_BOT_TOKEN is missing or invalid. Check it under the 🔑 Secrets icon.")

BOT_USERNAME = "your bot"
try:
    with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/getMe", timeout=10) as resp:
        info = json.loads(resp.read().decode("utf-8"))
        if not info.get("ok"):
            raise RuntimeError("Telegram rejected TELEGRAM_BOT_TOKEN. Re-copy the full token from @BotFather.")
        BOT_USERNAME = "@" + str(info["result"].get("username", "unknown"))
        print("Telegram bot OK:", BOT_USERNAME)
except urllib.error.HTTPError as exc:
    raise RuntimeError(
        f"Telegram rejected TELEGRAM_BOT_TOKEN (HTTP {exc.code}). "
        "Open @BotFather → /token → pick your bot → paste the FULL token into 🔑 Secrets."
    ) from None
except (urllib.error.URLError, TimeoutError) as exc:
    print(f"WARNING: Could not reach api.telegram.org ({exc}); continuing anyway.")

admins = _get_secret("ADMIN_USER_IDS")
admin_parts = [p.strip() for p in admins.replace(";", ",").split(",") if p.strip()]
if not admin_parts or not all(p.isdigit() and int(p) > 0 for p in admin_parts):
    raise RuntimeError("ADMIN_USER_IDS must be one or more positive numeric Telegram user IDs.")

print("Secrets OK.")
"""),
    code("""
# 2. Configuration & Storage
# USE_DRIVE = True saves models & settings to Google Drive (faster future starts).
# If the Drive popup is blocked or fails, it automatically falls back to temporary Colab storage.
REPO_URL = "https://github.com/KaHoWong1118/tg-project-yellow-colab.git"
COMFY_TAG = "v0.50.0"

USE_DRIVE = True
LOCAL_BASE = "/content/tg-project-yellow"
DRIVE_BASE = "/content/drive/MyDrive/tg-project-yellow"

CKPT_NAME = "sd_xl_base_1.0.safetensors"
CKPT_URL = "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors"
CKPT_MIN_BYTES = 6_000_000_000

UPSCALE_NAME = "RealESRGAN_x4plus.pth"
UPSCALE_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
UPSCALE_MIN_BYTES = 50_000_000

DEFAULT_MODE = "adult"  # "adult" or "sfw" (minors + face check always stay on)

import os, shutil

SUBDIRS = ("models/checkpoints", "models/loras", "models/upscale_models", "data", "logs", "outputs")

BASE_DIR = LOCAL_BASE
if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        for sub in SUBDIRS:
            os.makedirs(f"{DRIVE_BASE}/{sub}", exist_ok=True)
        BASE_DIR = DRIVE_BASE
        print("Google Drive mounted.")
    except Exception as exc:
        print(f"Google Drive unavailable ({exc}); falling back to temporary Colab storage.")
        BASE_DIR = LOCAL_BASE

for sub in SUBDIRS:
    os.makedirs(f"{BASE_DIR}/{sub}", exist_ok=True)

free_gb = shutil.disk_usage(BASE_DIR).free / (1024 ** 3)
print(f"Storage ready: {BASE_DIR} ({free_gb:.1f} GB free)")
if free_gb < 10:
    print("WARNING: Less than 10 GB free. SDXL base needs ~7 GB.")
"""),
    code("""
# 3. Clone ComfyUI (pinned tag) + this repo, and install dependencies
import os, shutil, subprocess, sys

def run_cmd(cmd):
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)

if not os.path.isdir("/content/ComfyUI/.git"):
    if os.path.exists("/content/ComfyUI"):
        shutil.rmtree("/content/ComfyUI")
    run_cmd(["git", "clone", "--depth", "1", "--branch", COMFY_TAG, "https://github.com/comfyanonymous/ComfyUI.git", "/content/ComfyUI"])
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", "/content/ComfyUI/requirements.txt"])
else:
    print("ComfyUI already installed at /content/ComfyUI.")

if os.path.exists("/content/bot_repo"):
    shutil.rmtree("/content/bot_repo")
run_cmd(["git", "clone", "--depth", "1", REPO_URL, "/content/bot_repo"])
run_cmd([sys.executable, "-m", "pip", "install", "-q", "/content/bot_repo"])

# Verify imports right away so any packaging issue fails fast.
run_cmd([sys.executable, "-c", "import yellowbot, telegram, httpx, cv2, PIL; print('Imports OK')"])
print("Install complete.")
"""),
    code("""
# 4. Download default models (skipped if already present) and link into ComfyUI
import os, shutil, subprocess

def ensure_file(path, url, min_bytes):
    if os.path.exists(path) and os.path.getsize(path) >= min_bytes:
        print(f"Already present: {path} ({os.path.getsize(path) / 1e6:.0f} MB)")
        return
    part = f"{path}.part"
    if os.path.exists(part):
        os.remove(part)
    print(f"Downloading {os.path.basename(path)} ...")
    try:
        subprocess.run(
            ["curl", "-fSL", "--connect-timeout", "30", "--retry", "3", "-o", part, url],
            check=True,
        )
        if not os.path.exists(part) or os.path.getsize(part) < min_bytes:
            raise RuntimeError(f"Download incomplete for {url}")
        os.replace(part, path)
    except Exception:
        if os.path.exists(part):
            os.remove(part)
        raise
    print(f"Saved: {path} ({os.path.getsize(path) / 1e6:.0f} MB)")

ensure_file(f"{BASE_DIR}/models/checkpoints/{CKPT_NAME}", CKPT_URL, CKPT_MIN_BYTES)
ensure_file(f"{BASE_DIR}/models/upscale_models/{UPSCALE_NAME}", UPSCALE_URL, UPSCALE_MIN_BYTES)

os.makedirs("/content/ComfyUI/models", exist_ok=True)
for folder in ("checkpoints", "loras", "upscale_models"):
    target = f"/content/ComfyUI/models/{folder}"
    if os.path.islink(target):
        os.unlink(target)
    elif os.path.isdir(target):
        shutil.rmtree(target)
    elif os.path.exists(target):
        os.remove(target)
    os.symlink(f"{BASE_DIR}/models/{folder}", target)

print("Checkpoints:", os.listdir("/content/ComfyUI/models/checkpoints"))
print("Upscalers:", os.listdir("/content/ComfyUI/models/upscale_models"))
"""),
    code("""
# 5. Start ComfyUI headless on localhost:8188 and wait for health check
import subprocess, sys, time, urllib.request

def comfy_healthy():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False

if comfy_healthy():
    print("ComfyUI is already running and healthy.")
else:
    with open("/content/comfyui.log", "w") as comfy_log:
        comfy = subprocess.Popen(
            [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188", "--preview-method", "none"],
            cwd="/content/ComfyUI",
            stdout=comfy_log,
            stderr=subprocess.STDOUT,
        )
    for i in range(180):
        if comfy_healthy():
            print(f"ComfyUI is ready ({i+1}s).")
            break
        if comfy.poll() is not None:
            print("ComfyUI exited early! Last 40 log lines:")
            with open("/content/comfyui.log", "r", errors="replace") as f:
                print("".join(f.readlines()[-40:]))
            raise RuntimeError("ComfyUI failed to start.")
        time.sleep(1)
    else:
        comfy.terminate()
        try:
            comfy.wait(timeout=5)
        except subprocess.TimeoutExpired:
            comfy.kill()
            comfy.wait()
        with open("/content/comfyui.log", "r", errors="replace") as f:
            print("".join(f.readlines()[-40:]))
        raise RuntimeError("ComfyUI did not become healthy within 180s.")
"""),
    code("""
# 6. Launch the Telegram bot (press ■ to stop cleanly)
import os, subprocess, sys
from google.colab import userdata

bot_handle = globals().get("BOT_USERNAME", "your bot")
env = os.environ.copy()
raw_token = (userdata.get("TELEGRAM_BOT_TOKEN") or "").strip()
token_lines = [ln.strip() for ln in raw_token.replace("\\r", "\\n").splitlines() if ln.strip()]
env["TELEGRAM_BOT_TOKEN"] = token_lines[0] if token_lines else ""
env["ADMIN_USER_IDS"] = (userdata.get("ADMIN_USER_IDS") or "").strip()
env["COMFY_URL"] = "http://127.0.0.1:8188"
env["DATA_DIR"] = f"{BASE_DIR}/data"
env["LOG_DIR"] = f"{BASE_DIR}/logs"
env["OUTPUT_DIR"] = f"{BASE_DIR}/outputs"
env["DEFAULT_CHECKPOINT"] = CKPT_NAME
env["UPSCALE_MODEL"] = UPSCALE_NAME
env["DEFAULT_MODE"] = DEFAULT_MODE
env["BASE_RESOLUTION"] = "1024"
env["PYTHONUNBUFFERED"] = "1"

print(f"Starting Telegram bot... check {bot_handle} for '🟢 Bot is online.'")
proc = subprocess.Popen(
    [sys.executable, "-m", "yellowbot.main"],
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
interrupted = False
try:
    if proc.stdout is not None:
        for line in proc.stdout:
            print(line, end="", flush=True)
    rc = proc.wait()
except KeyboardInterrupt:
    interrupted = True
    print("\\nStopping bot cleanly...")
    proc.terminate()
    try:
        rc = proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = proc.wait()
finally:
    if proc.stdout is not None:
        proc.stdout.close()

if not interrupted and rc != 0:
    raise RuntimeError(
        f"Bot stopped with exit code {rc}. Check the log lines above. "
        "If it says 'Unauthorized' / 'InvalidToken', check TELEGRAM_BOT_TOKEN in 🔑 Secrets."
    )
print("Bot stopped.")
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
