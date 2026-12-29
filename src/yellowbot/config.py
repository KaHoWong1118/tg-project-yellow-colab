"""Runtime configuration, loaded from environment variables.

All settings have safe defaults except TELEGRAM_BOT_TOKEN and ADMIN_USER_IDS.
Invalid values raise ConfigError at startup with a readable message, so the
bot never starts half-configured.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

MODES = ("adult", "sfw")


class ConfigError(ValueError):
    """Raised when the environment contains an invalid or missing setting."""


def parse_id_list(raw: str | None) -> frozenset[int]:
    """Parse '123, 456' into {123, 456}. Raises ConfigError on garbage."""
    ids: set[int] = set()
    for part in (raw or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.add(int(part))
        except ValueError as exc:
            raise ConfigError(f"Invalid Telegram user ID: {part!r}") from exc
    return frozenset(ids)


def _int(env: Mapping[str, str], key: str, default: int, lo: int, hi: int) -> int:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be an integer, got {raw!r}") from exc
    if not lo <= val <= hi:
        raise ConfigError(f"{key} must be between {lo} and {hi}, got {val}")
    return val


def _float(env: Mapping[str, str], key: str, default: float, lo: float, hi: float) -> float:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be a number, got {raw!r}") from exc
    if not lo <= val <= hi:
        raise ConfigError(f"{key} must be between {lo} and {hi}, got {val}")
    return val


@dataclass(frozen=True)
class Config:
    token: str
    admin_ids: frozenset[int]
    allowed_ids: frozenset[int] = frozenset()
    comfy_url: str = "http://127.0.0.1:8188"
    data_dir: Path = Path("./data")
    log_dir: Path = Path("./logs")
    output_dir: Path = Path("./outputs")
    default_checkpoint: str = "sd_xl_base_1.0.safetensors"
    upscale_model: str = "RealESRGAN_x4plus.pth"
    default_mode: str = "adult"
    default_steps: int = 25
    default_cfg: float = 7.0
    max_steps: int = 60
    max_batch: int = 4
    max_prompt_len: int = 1000
    max_pending_per_user: int = 0  # 0 = unlimited
    max_queue: int = 0  # 0 = unlimited
    cooldown_seconds: float = 0.0
    job_timeout: float = 900.0
    nsfw_threshold: float = 0.5
    nsfw_model: str = "Falconsai/nsfw_image_detection"
    # Base resolution used for --ar presets. 1024 for SDXL; 512 for SD1.5 tests.
    base_resolution: int = 1024
    result_cache_size: int = 200
    extra: dict = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", Path(self.data_dir))
        object.__setattr__(self, "log_dir", Path(self.log_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Config":
        env = os.environ if env is None else env
        token = (env.get("TELEGRAM_BOT_TOKEN") or "").strip()
        if not token:
            raise ConfigError("TELEGRAM_BOT_TOKEN is not set")
        if ":" not in token:
            raise ConfigError("TELEGRAM_BOT_TOKEN looks wrong (expected '<digits>:<letters>')")
        admins = parse_id_list(env.get("ADMIN_USER_IDS"))
        if not admins:
            raise ConfigError(
                "ADMIN_USER_IDS is empty. Put your Telegram user ID there "
                "(message @getmyid_bot or @RawDataBot on Telegram to find it)."
            )
        allowed = parse_id_list(env.get("ALLOWED_USER_IDS"))
        mode = (env.get("DEFAULT_MODE") or "adult").strip().lower()
        if mode not in MODES:
            raise ConfigError(f"DEFAULT_MODE must be one of {MODES}, got {mode!r}")
        base_res = _int(env, "BASE_RESOLUTION", 1024, 256, 2048)
        if base_res % 64:
            raise ConfigError("BASE_RESOLUTION must be a multiple of 64")
        max_steps = _int(env, "MAX_STEPS", 60, 1, 150)
        default_steps = _int(env, "DEFAULT_STEPS", min(25, max_steps), 1, max_steps)

        return cls(
            token=token,
            admin_ids=admins,
            allowed_ids=allowed,
            comfy_url=(env.get("COMFY_URL") or cls.comfy_url).rstrip("/"),
            data_dir=Path(env.get("DATA_DIR") or cls.data_dir),
            log_dir=Path(env.get("LOG_DIR") or cls.log_dir),
            output_dir=Path(env.get("OUTPUT_DIR") or cls.output_dir),
            default_checkpoint=env.get("DEFAULT_CHECKPOINT") or cls.default_checkpoint,
            upscale_model=env.get("UPSCALE_MODEL") or cls.upscale_model,
            default_mode=mode,
            default_steps=default_steps,
            default_cfg=_float(env, "DEFAULT_CFG", 7.0, 1.0, 20.0),
            max_steps=max_steps,
            max_batch=_int(env, "MAX_BATCH", 4, 1, 8),
            max_prompt_len=_int(env, "MAX_PROMPT_LEN", 1000, 10, 4000),
            max_pending_per_user=_int(env, "MAX_PENDING_PER_USER", 0, 0, 10000),
            max_queue=_int(env, "MAX_QUEUE", 0, 0, 100000),
            cooldown_seconds=_float(env, "COOLDOWN_SECONDS", 0.0, 0.0, 3600.0),
            job_timeout=_float(env, "JOB_TIMEOUT", 900.0, 10.0, 7200.0),
            nsfw_threshold=_float(env, "NSFW_THRESHOLD", 0.5, 0.01, 0.99),
            nsfw_model=env.get("NSFW_MODEL") or cls.nsfw_model,
            base_resolution=base_res,
            result_cache_size=_int(env, "RESULT_CACHE_SIZE", 200, 1, 10000),
        )

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.log_dir, self.output_dir):
            d.mkdir(parents=True, exist_ok=True)
