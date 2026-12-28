"""Real end-to-end tests against a live ComfyUI server.

Skipped automatically unless E2E_COMFY_URL is set (e.g. http://127.0.0.1:8188).
"""

from __future__ import annotations

import io
import os

import pytest
from PIL import Image

from yellowbot.comfy.client import ComfyClient
from yellowbot.config import Config
from yellowbot.context import BotContext
from yellowbot.jobs import Job, JobQueue, ResultCache
from yellowbot.main import execute_job
from yellowbot.safety.face_check import FaceChecker
from yellowbot.store import Store

E2E_URL = os.environ.get("E2E_COMFY_URL")
E2E_CKPT = os.environ.get("E2E_CKPT", "sd15-tiny-test.safetensors")
E2E_UPSCALE = os.environ.get("E2E_UPSCALE", "RealESRGAN_x4plus.pth")

pytestmark = pytest.mark.skipif(not E2E_URL, reason="Set E2E_COMFY_URL to run live ComfyUI E2E tests.")


class _AllowAllNSFW:
    def is_nsfw(self, image_bytes: bytes) -> bool:
        return False


def _ctx(tmp_path) -> BotContext:
    cfg = Config(
        token="123:abc",
        admin_ids=frozenset({1}),
        comfy_url=E2E_URL or "http://127.0.0.1:8188",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        output_dir=tmp_path / "outputs",
        default_checkpoint=E2E_CKPT,
        upscale_model=E2E_UPSCALE,
        base_resolution=512,
        job_timeout=600.0,
    )
    return BotContext(
        config=cfg,
        store=Store(cfg.data_dir, cfg.admin_ids),
        comfy=ComfyClient(cfg.comfy_url),
        queue=JobQueue(),
        cache=ResultCache(),
        face_checker=FaceChecker(),
        nsfw_checker=_AllowAllNSFW(),
    )


async def test_e2e_txt2img_img2img_and_upscale(tmp_path):
    ctx = _ctx(tmp_path)
    try:
        health = await ctx.comfy.health()
        assert "system" in health

        # 1. txt2img (small size & few steps for fast CPU verification)
        t2i = Job(
            chat_id=1, reply_to=1, user_id=1, kind="txt2img",
            prompt="a red cube on a wooden table, studio lighting",
            negative="blurry",
            width=256, height=256, steps=2, cfg=7.0, seed=42, batch_size=1,
            checkpoint=E2E_CKPT, effective_mode="adult",
        )
        t2i_imgs = await execute_job(ctx, t2i)
        assert len(t2i_imgs) == 1
        im1 = Image.open(io.BytesIO(t2i_imgs[0]))
        assert im1.size == (256, 256)

        # 2. img2img reusing the generated image
        i2i = Job(
            chat_id=1, reply_to=2, user_id=1, kind="img2img",
            prompt="a blue cube on a wooden table, studio lighting",
            negative="blurry",
            width=256, height=256, steps=2, cfg=7.0, seed=43, batch_size=1,
            checkpoint=E2E_CKPT, effective_mode="adult",
            strength=0.6, input_image_bytes=t2i_imgs[0],
        )
        i2i_imgs = await execute_job(ctx, i2i)
        assert len(i2i_imgs) == 1
        im2 = Image.open(io.BytesIO(i2i_imgs[0]))
        assert im2.size == (256, 256)

        # 3. upscale (small 64x64 input -> 256x256 via RealESRGAN x4)
        small_buf = io.BytesIO()
        im1.resize((64, 64)).save(small_buf, format="PNG")
        up = Job(
            chat_id=1, reply_to=3, user_id=1, kind="upscale",
            prompt="", negative="", width=64, height=64, steps=1, cfg=1.0,
            seed=42, batch_size=1, checkpoint=E2E_CKPT, effective_mode="adult",
            source_image_bytes=small_buf.getvalue(),
        )
        up_imgs = await execute_job(ctx, up)
        assert len(up_imgs) == 1
        im3 = Image.open(io.BytesIO(up_imgs[0]))
        assert im3.size == (256, 256)
    finally:
        await ctx.comfy.close()
