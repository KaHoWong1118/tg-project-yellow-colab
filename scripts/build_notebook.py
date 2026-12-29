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

Runs **Telegram → ComfyUI (multi-model SDXL / SD 1.5) → Telegram** on a Google Colab GPU.

### Before you click *Run all*
1. *Runtime → Change runtime type →* **T4 GPU** (or **L4**).
2. Open the 🔑 **Secrets** panel in the left sidebar and add:
   - `TELEGRAM_BOT_TOKEN` — token from [@BotFather](https://t.me/BotFather)
   - `ADMIN_USER_IDS` — your Telegram user ID (message `@getmyid_bot` or `@RawDataBot` to find it)
   - Toggle **Notebook access** ON for both.
3. Optional: tick extra models in **Cell 2** to compare them with `/compare <description>` in Telegram.
4. Click **▷ Run all** and keep this tab open while using the bot.

When you finish: *Runtime → Disconnect and delete runtime* so you stop using compute units.
"""),
    code("""
# 1. Verify GPU and Colab Secrets
import json, subprocess, urllib.error, urllib.request
from google.colab import userdata

USE_CPU = False
try:
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    if gpu.returncode == 0 and gpu.stdout.strip():
        print("GPU:", gpu.stdout.strip())
    else:
        USE_CPU = True
except (FileNotFoundError, OSError):
    USE_CPU = True

if USE_CPU:
    print("No GPU found — running in CPU mode (slower than T4/L4; SD 1.5 at 512px is recommended).")
    print("Tip: for faster images, switch Runtime → Change runtime type → T4 GPU.")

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
# 2. Configuration, Storage & Open-Source Model Selection
# USE_DRIVE = True saves models & settings to Google Drive (faster future starts).
# If the Drive popup is blocked or fails, it automatically falls back to temporary Colab storage.
REPO_URL = "https://github.com/KaHoWong1118/tg-project-yellow-colab.git"
COMFY_TAG = "v0.50.0"

USE_DRIVE = True  #@param {type:"boolean"}
LOCAL_BASE = "/content/tg-project-yellow"
DRIVE_BASE = "/content/drive/MyDrive/tg-project-yellow"

# Choose which open-source text-to-image models to download for comparison (all fit T4 16 GB):
DOWNLOAD_SDXL_BASE = True       #@param {type:"boolean"}
DOWNLOAD_SD15 = True            #@param {type:"boolean"}
DOWNLOAD_REALVISXL = True       #@param {type:"boolean"}
DOWNLOAD_JUGGERNAUT_XL = True   #@param {type:"boolean"}
DOWNLOAD_SDXL_TURBO = False     #@param {type:"boolean"}
DOWNLOAD_ANIMAGINE_XL = False   #@param {type:"boolean"}
DOWNLOAD_PONY_XL = False        #@param {type:"boolean"}

# Optional: add any custom direct .safetensors download URL below
CUSTOM_CKPT_NAME = ""           #@param {type:"string"}
CUSTOM_CKPT_URL = ""            #@param {type:"string"}

MODEL_CATALOG = [
    (
        DOWNLOAD_SDXL_BASE,
        "sd_xl_base_1.0.safetensors",
        "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors",
        6_800_000_000,
    ),
    (
        DOWNLOAD_SD15,
        "v1-5-pruned-emaonly-fp16.safetensors",
        "https://huggingface.co/Comfy-Org/stable-diffusion-v1-5-archive/resolve/main/v1-5-pruned-emaonly-fp16.safetensors",
        2_100_000_000,
    ),
    (
        DOWNLOAD_REALVISXL,
        "RealVisXL_V5.0_fp16.safetensors",
        "https://huggingface.co/SG161222/RealVisXL_V5.0/resolve/main/RealVisXL_V5.0_fp16.safetensors",
        6_800_000_000,
    ),
    (
        DOWNLOAD_JUGGERNAUT_XL,
        "Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors",
        "https://huggingface.co/RunDiffusion/Juggernaut-XL-v9/resolve/main/Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors",
        7_000_000_000,
    ),
    (
        DOWNLOAD_SDXL_TURBO,
        "sd_xl_turbo_1.0_fp16.safetensors",
        "https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/sd_xl_turbo_1.0_fp16.safetensors",
        6_800_000_000,
    ),
    (
        DOWNLOAD_ANIMAGINE_XL,
        "animagine-xl-3.1.safetensors",
        "https://huggingface.co/cagliostrolab/animagine-xl-3.1/resolve/main/animagine-xl-3.1.safetensors",
        6_800_000_000,
    ),
    (
        DOWNLOAD_PONY_XL,
        "ponyDiffusionV6XL_v6StartWithThisOne.safetensors",
        "https://huggingface.co/LyliaEngine/Pony_Diffusion_V6_XL/resolve/main/ponyDiffusionV6XL_v6StartWithThisOne.safetensors",
        6_800_000_000,
    ),
]

import os, re, shutil

c_name = CUSTOM_CKPT_NAME.strip()
c_url = CUSTOM_CKPT_URL.strip()
if bool(c_name) != bool(c_url):
    print("WARNING: Fill BOTH CUSTOM_CKPT_NAME and CUSTOM_CKPT_URL to download a custom model (ignoring).")
elif c_name and c_url:
    base = os.path.basename(c_name)
    if base.lower().endswith(".safetensors"):
        stem = base[:-12]
    else:
        stem = base
    safe_stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem).strip("._-")
    if not safe_stem:
        raise RuntimeError(f"CUSTOM_CKPT_NAME {c_name!r} is not a valid filename.")
    MODEL_CATALOG.append((True, f"{safe_stem}.safetensors", c_url, 500_000_000))

CKPT_NAME = "sd_xl_base_1.0.safetensors"
UPSCALE_NAME = "RealESRGAN_x4plus.pth"
UPSCALE_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
UPSCALE_MIN_BYTES = 50_000_000

DEFAULT_MODE = "adult"  # "adult" or "sfw" (minors + face check always stay on)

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

selected = [(name, min_b) for enabled, name, _, min_b in MODEL_CATALOG if enabled]
if not selected:
    raise RuntimeError("Select at least one model in Cell 2.")

total_gb = sum(min_b for _, min_b in selected) / 1e9
free_gb = shutil.disk_usage(BASE_DIR).free / (1024 ** 3)
print(f"Storage ready: {BASE_DIR} ({free_gb:.1f} GB free)")
print(f"Selected models ({len(selected)}, ~{total_gb:.1f} GB total): {', '.join(n for n, _ in selected)}")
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
# 4. Download selected models (skipped if already present) and link into ComfyUI
import os, shutil, subprocess

HEADROOM_BYTES = 2_000_000_000  # Keep at least 2 GB free after each download

def ensure_file(path, url, min_bytes):
    if os.path.exists(path) and os.path.getsize(path) >= min_bytes:
        print(f"Already present: {os.path.basename(path)} ({os.path.getsize(path) / 1e9:.2f} GB)")
        return True
    free_bytes = shutil.disk_usage(os.path.dirname(path)).free
    if free_bytes < min_bytes + HEADROOM_BYTES:
        print(
            f"SKIPPED {os.path.basename(path)}: not enough free space "
            f"({free_bytes / 1e9:.1f} GB free, need {(min_bytes + HEADROOM_BYTES) / 1e9:.1f} GB)."
        )
        return False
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
    except Exception as exc:
        if os.path.exists(part):
            os.remove(part)
        print(f"WARNING: Failed to download {os.path.basename(path)} ({exc}). Continuing with other models.")
        return False
    print(f"Saved: {os.path.basename(path)} ({os.path.getsize(path) / 1e9:.2f} GB)")
    return True

downloaded_ckpts = []
for enabled, name, url, min_bytes in MODEL_CATALOG:
    if not enabled:
        continue
    if ensure_file(f"{BASE_DIR}/models/checkpoints/{name}", url, min_bytes):
        downloaded_ckpts.append(name)

if not downloaded_ckpts:
    raise RuntimeError("No checkpoints are available. Free up disk space or pick a smaller model (e.g. SD 1.5).")

if globals().get("USE_CPU", False) and "v1-5-pruned-emaonly-fp16.safetensors" in downloaded_ckpts:
    CKPT_NAME = "v1-5-pruned-emaonly-fp16.safetensors"
    print(f"CPU mode: defaulting to faster checkpoint {CKPT_NAME} (others still available via /model).")
elif CKPT_NAME not in downloaded_ckpts:
    CKPT_NAME = downloaded_ckpts[0]
    print(f"Default checkpoint set to: {CKPT_NAME}")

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

print("Ready checkpoints:", os.listdir("/content/ComfyUI/models/checkpoints"))
print("Ready upscalers:", os.listdir("/content/ComfyUI/models/upscale_models"))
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
    use_cpu = globals().get("USE_CPU")
    if use_cpu is None:
        try:
            g = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
            use_cpu = not (g.returncode == 0 and g.stdout.strip())
        except (FileNotFoundError, OSError):
            use_cpu = True
    comfy_cmd = [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188", "--preview-method", "none"]
    if use_cpu:
        comfy_cmd.append("--cpu")
        print("Starting ComfyUI in CPU mode (--cpu)...")
    else:
        print("Starting ComfyUI in GPU mode...")
    wait_secs = 240 if use_cpu else 180
    with open("/content/comfyui.log", "w") as comfy_log:
        comfy = subprocess.Popen(
            comfy_cmd,
            cwd="/content/ComfyUI",
            stdout=comfy_log,
            stderr=subprocess.STDOUT,
        )
    for i in range(wait_secs):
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
        raise RuntimeError(f"ComfyUI did not become healthy within {wait_secs}s.")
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
try:
    env["ALLOWED_USER_IDS"] = (userdata.get("ALLOWED_USER_IDS") or "").strip()
except Exception:
    env["ALLOWED_USER_IDS"] = ""
env["COMFY_URL"] = "http://127.0.0.1:8188"
env["DATA_DIR"] = f"{BASE_DIR}/data"
env["LOG_DIR"] = f"{BASE_DIR}/logs"
env["OUTPUT_DIR"] = f"{BASE_DIR}/outputs"
env["DEFAULT_CHECKPOINT"] = CKPT_NAME
env["UPSCALE_MODEL"] = UPSCALE_NAME
env["DEFAULT_MODE"] = DEFAULT_MODE
use_cpu = globals().get("USE_CPU", False)
env["BASE_RESOLUTION"] = "512" if use_cpu else "1024"
env["JOB_TIMEOUT"] = "1800" if use_cpu else "900"
env["PYTHONUNBUFFERED"] = "1"

mode_tag = "CPU" if use_cpu else "GPU"
print(f"Starting Telegram bot ({mode_tag} mode)... check {bot_handle} for '🟢 Bot is online.'")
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
