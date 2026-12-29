# tg-project-yellow-colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KaHoWong1118/tg-project-yellow-colab/blob/main/notebooks/colab_launcher.ipynb)

A robust, extensible **Telegram → ComfyUI (SDXL) → Telegram** image generation pipeline designed to run on a **Google Colab GPU** (\$0 out-of-pocket with Google AI Pro compute units). Built as a final-year computer imaging project.

> **Content & usage note:** Default examples and this README are safe-for-work. The bot includes an always-on minor-safety filter, automatic face detection (`OpenCV YuNet`) that switches image-to-image uploads containing a human face to SFW mode, and an optional SFW output classifier (`Falconsai/nsfw_image_detection`). Users are responsible for complying with Google Colab's Terms of Service.

## Architecture

```mermaid
flowchart LR
    U["Telegram users"] -->|"prompt / photo"| TG["Telegram API"]
    TG -->|"polling (no webhook)"| BOT["yellowbot (Python)"]
    BOT --> Q["Async job queue (1 GPU worker)"]
    Q --> SAFE["Prompt filter + YuNet face check"]
    SAFE --> C["ComfyUI API (127.0.0.1:8188)"]
    C --> GPU["SDXL on Colab T4 / L4"]
    C -->|"image bytes"| BOT
    BOT -->|"photo / album / document + buttons"| TG
    D[("Google Drive: models, LoRAs, data, logs")] <--> BOT
    D <--> C
```

- **Nothing exposed to the internet:** ComfyUI listens only on `127.0.0.1:8188`, and the bot uses Telegram long-polling.
- **Google Drive persistence:** Checkpoints, LoRAs, upscalers, user allowlist, per-user defaults, and rotating logs survive session restarts.
- **Atomic writes:** `users.json` and `settings.json` use temp-file + `fsync` + `os.replace()` so disconnects cannot corrupt state.

## Features

- **Text → Image** (`/create <description>`), **Model Comparison** (`/compare <description>` — same prompt & seed across up to 12 installed models), and **Image → Image** (send a photo with a caption).
- **Smart per-model profiles:** Automatically uses recommended resolution, steps, and CFG per checkpoint (e.g., 512px for SD 1.5, 4 steps / CFG 1.0 for SDXL Turbo & Lightning, 6 steps / CFG 2.0 for DreamShaper XL, 1024px for SDXL).
- **Batch generation** (`--n 1..4`) sent back as a Telegram album.
- **Per-request flags** overriding saved **`/settings`** defaults.
- **Inline result buttons:** `Regenerate` · `Variation` · `Upscale` (Real-ESRGAN x4, sent uncompressed as a file).
- **Model & LoRA switching:** `/model` and `/lora` list everything downloaded or placed in your Drive folders.
- **Admin controls:** `/allow`, `/revoke`, `/users`, `/mode adult|sfw`, `/stop`, plus online/offline/error alerts.
- **Resilience:** Notebook startup checks (GPU/CPU auto-detect, secrets, Telegram token check, disk free space before each model download, model completeness, ComfyUI health), `/cancel`, friendly OOM/timeout/mismatch errors, unlimited queue by default (`MAX_QUEUE=0`, `MAX_PENDING_PER_USER=0`, `COOLDOWN_SECONDS=0`), and rotating logs.

## Supported Open-Source Models (Selectable in Colab Cell 2)

| Checkbox | Checkpoint | Default | Size | Recommended Profile |
|---|---|---|---|---|
| `DOWNLOAD_SDXL_BASE` | SDXL Base 1.0 | ✅ | ~6.9 GB | 1024px · 25 steps · CFG 7.0 |
| `DOWNLOAD_SD15` | SD 1.5 (FP16) | ✅ | ~2.1 GB | 512px · 25 steps · CFG 7.5 |
| `DOWNLOAD_REALVISXL` | RealVisXL V5 (FP16) | ✅ | ~6.9 GB | 1024px · 28 steps · CFG 5.5 |
| `DOWNLOAD_JUGGERNAUT_XL` | Juggernaut XL v9 | ✅ | ~7.1 GB | 1024px · 28 steps · CFG 6.0 |
| `DOWNLOAD_SDXL_TURBO` | SDXL Turbo (FP16) | ✅ | ~6.9 GB | 512px · 4 steps · CFG 1.0 |
| `DOWNLOAD_ANIMAGINE_XL` | Animagine XL 3.1 | ✅ | ~6.9 GB | 1024px · 28 steps · CFG 7.0 |
| `DOWNLOAD_PONY_XL` | Pony Diffusion V6 XL | ✅ | ~6.9 GB | 1024px · 28 steps · CFG 7.0 |
| `DOWNLOAD_DREAMSHAPER_TURBO` | DreamShaper XL v2.1 Turbo | ✅ | ~6.9 GB | 1024px · 6 steps · CFG 2.0 |
| `DOWNLOAD_DREAMSHAPER_LIGHTNING` | DreamShaper XL Lightning | ✅ | ~6.9 GB | 1024px · 6 steps · CFG 2.0 |
| `DOWNLOAD_CYBERREALISTIC_XL` | CyberRealistic XL v5.8 | ✅ | ~6.9 GB | 1024px · 28 steps · CFG 5.5 |
| `DOWNLOAD_ILLUSTRIOUS_XL` | Illustrious XL v0.1 | ✅ | ~6.9 GB | 1024px · 28 steps · CFG 6.5 |
| `DOWNLOAD_SDXL_LIGHTNING` | SDXL Lightning 4-step | ✅ | ~6.9 GB | 1024px · 4 steps · CFG 1.0 |
| `CUSTOM_CKPT_URL` | Any direct `.safetensors` | ☐ | varies | fallback defaults |

## Inline Flags

```text
/create a misty mountain lake at sunrise --ar 16:9 --steps 30 --cfg 7 --seed 42 --n 2 --no "blurry, text" --strength 0.6 --model sdxl --lora detail:0.7
/compare a glass teapot on a wooden desk, morning sun --ar 16:9
```

| Flag | Values | Default |
|---|---|---|
| `--ar` | `1:1`, `4:3`, `3:4`, `16:9`, `9:16`, `3:2`, `2:3`, `21:9` | `1:1` |
| `--steps` | `1`–`60` | model profile |
| `--cfg` | `1`–`20` | model profile |
| `--seed` | `0`–`4294967295` | random |
| `--n` | `1`–`4` | `1` |
| `--no` | negative prompt text | `""` |
| `--strength` | `0.05`–`1.0` (img2img denoise) | `0.65` |
| `--model` | checkpoint name or unique substring | `sd_xl_base_1.0.safetensors` |
| `--lora` | `name` or `name:weight` (`-2.0`–`2.0`) | none |

## Commands

| User | Admin only |
|---|---|
| `/create <description>` — generate an image | `/allow <id> [note]` — add a user |
| `/compare <description>` — compare up to 4 installed models | `/revoke <id>` — remove a user |
| `/start` — rules & one-time acceptance | `/users` — list allowlist & rule status |
| `/help` — usage guide | `/mode adult\|sfw` — switch global mode |
| `/id` — show your Telegram user ID | `/stop` — shut down cleanly |
| `/settings` — default options menu | |
| `/model` — choose default checkpoint | |
| `/lora` — choose or clear default LoRA | |
| `/status` — ComfyUI health, mode, queue | |
| `/cancel` — cancel your pending jobs | |

*(Plain text messages without `/create` or `/compare` are ignored so normal chat messages won't trigger generations.)*

## Quick Start (Google Colab)

1. Click **Open in Colab** above.
2. In Colab, open **Runtime → Change runtime type** and select **T4 GPU** (or **L4**).
3. Open the **🔑 Secrets** sidebar and add:
   - `TELEGRAM_BOT_TOKEN` — from `@BotFather`
   - `ADMIN_USER_IDS` — your Telegram user ID (message `@getmyid_bot` or `@RawDataBot` to find it)
   - Turn **Notebook access** ON for both.
4. Click **Runtime → Run all** and keep the tab open while testing.

### 10-Minute Smoke Test Checklist
1. Confirm you receive `🟢 Bot is online.` in Telegram.
2. Send `/start` and tap **✅ I agree to the rules**.
3. Send `/create a red fox in a snowy forest, soft morning light --ar 16:9`.
4. Tap **🔁 Regenerate**, **🎲 Variation**, and **⬆️ Upscale** (check the upscaled file arrives as an uncompressed PNG).
5. Send `/status`, `/settings`, and `/model` to verify menus.
6. When done, click **Runtime → Disconnect and delete runtime**.

## Adding Custom Models or LoRAs
Drop `.safetensors` files into Google Drive:
- Checkpoints: `MyDrive/tg-project-yellow/models/checkpoints/`
- LoRAs: `MyDrive/tg-project-yellow/models/loras/`

Then run `/model` or `/lora` in Telegram (restart the notebook if you want ComfyUI to re-scan newly added files).

## Running Tests Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

To also run the real end-to-end ComfyUI test (`txt2img` + `img2img` + `Real-ESRGAN x4 upscale`):

```bash
E2E_COMFY_URL=http://127.0.0.1:8188 E2E_CKPT=sd15-tiny-test.safetensors pytest tests/e2e
```

## Project Structure

```text
tg-project-yellow-colab/
├── notebooks/colab_launcher.ipynb
├── scripts/build_notebook.py
├── src/yellowbot/
│   ├── main.py              # Entrypoint, worker loop, lifecycle
│   ├── config.py            # Validated env config
│   ├── store.py             # Atomic JSON persistence
│   ├── flags.py             # Inline flag parser & aspect ratios
│   ├── jobs.py              # Queue, limits, cancellation, LRU cache
│   ├── context.py           # Shared context & keyboards
│   ├── comfy/               # client.py, workflows.py, models.py, model_profiles.py
│   ├── safety/              # prompt_filter.py, face_check.py, nsfw_check.py
│   │   └── assets/face_detection_yunet_2023mar.onnx
│   └── handlers/            # commands.py, prompts.py, buttons.py, admin.py
└── tests/
    ├── unit/
    ├── integration/
    └── e2e/
```

## Known Limitations
- The bot is only online while the Colab notebook is running (with Google AI Pro, keep the browser tab open).
- If Colab terminates the runtime abruptly, no offline message can be sent.
- Prompt filters and face detection reduce risk significantly, but no automated detector is 100% infallible.
- On a free T4 GPU, a 1024×1024 SDXL image takes roughly 10–25 seconds; batches and 4× upscales take longer.

## License
MIT License. Bundled OpenCV YuNet face detector (`face_detection_yunet_2023mar.onnx`) is MIT licensed (OpenCV Zoo).
