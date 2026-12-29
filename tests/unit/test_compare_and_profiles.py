"""Tests for per-model profiles and the /compare command."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from yellowbot.comfy.client import ComfyClient
from yellowbot.comfy.model_profiles import format_model_label, get_model_profile
from yellowbot.config import Config
from yellowbot.context import BotContext
from yellowbot.handlers import prompts
from yellowbot.jobs import JobQueue, ResultCache
from yellowbot.main import send_results
from yellowbot.store import Store


def _make_ctx(tmp_path, ckpts: list[str]):
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/object_info/CheckpointLoaderSimple":
            return httpx.Response(
                200,
                json={"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [ckpts]}}}},
            )
        return httpx.Response(404)

    comfy = ComfyClient("http://comfy.test")
    comfy._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg = Config(
        token="123:abc",
        admin_ids=frozenset({1}),
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        output_dir=tmp_path / "out",
        cooldown_seconds=0.0,
    )
    store = Store(cfg.data_dir, cfg.admin_ids)
    store.accept_rules(1)
    return BotContext(
        config=cfg,
        store=store,
        comfy=comfy,
        queue=JobQueue(max_size=10, max_pending_per_user=2, cooldown_seconds=0.0),
        cache=ResultCache(max_size=10),
        face_checker=SimpleNamespace(has_face=lambda b: False),
        nsfw_checker=SimpleNamespace(is_nsfw=lambda b: False),
    )


def _msg(text: str):
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=1),
        message=SimpleNamespace(
            text=text, chat_id=101, message_id=1, photo=[], reply_text=AsyncMock()
        ),
    )


def _tg(ctx: BotContext):
    return SimpleNamespace(application=SimpleNamespace(bot_data={"ctx": ctx}), args=[])


def test_model_profiles_known_and_custom():
    turbo = get_model_profile("sd_xl_turbo_1.0_fp16.safetensors")
    assert (turbo.base_resolution, turbo.default_steps, turbo.default_cfg) == (512, 4, 1.0)
    assert format_model_label("sd_xl_turbo_1.0_fp16.safetensors") == "SDXL Turbo"

    sd15 = get_model_profile("v1-5-pruned-emaonly-fp16.safetensors")
    assert sd15.base_resolution == 512
    assert format_model_label("v1-5-pruned-emaonly-fp16.safetensors") == "SD 1.5"

    rv = get_model_profile("RealVisXL_V5.0_fp16.safetensors")
    assert (rv.base_resolution, rv.default_cfg) == (1024, 5.5)

    custom = get_model_profile("my_custom_model.safetensors", fallback_resolution=1024, fallback_steps=30, fallback_cfg=6.5)
    assert (custom.architecture, custom.default_steps, custom.default_cfg) == ("Custom", 30, 6.5)


async def test_create_uses_model_profile_defaults(tmp_path):
    ctx = _make_ctx(tmp_path, ["sd_xl_turbo_1.0_fp16.safetensors"])
    u = _msg("/create a red apple --model turbo")
    await prompts.handle_text_prompt(u, _tg(ctx))
    job = await ctx.queue.next_job()
    assert (job.width, job.height, job.steps, job.cfg) == (512, 512, 4, 1.0)
    ctx.queue.mark_done()


async def test_compare_queues_same_seed_across_models_and_labels_caption(tmp_path):
    ckpts = [
        "sd_xl_base_1.0.safetensors",
        "v1-5-pruned-emaonly-fp16.safetensors",
        "RealVisXL_V5.0_fp16.safetensors",
        "Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors",
        "animagine-xl-3.1.safetensors",
    ]
    ctx = _make_ctx(tmp_path, ckpts)
    # Put the 5th model as user's active model to confirm it is always included first!
    ctx.store.update_user_settings(1, model="animagine-xl-3.1.safetensors", lora="detail.safetensors")

    # Empty /compare prints usage
    u_empty = _msg("/compare")
    await prompts.handle_compare_prompt(u_empty, _tg(ctx))
    assert "Usage: /compare" in u_empty.message.reply_text.call_args.args[0]
    assert ctx.queue.pending_count == 0

    # /compare queues all 5 models with identical seed, active model first, notes skipped LoRA
    u = _msg("/compare a glass teapot --ar 1:1 --n 2")
    await prompts.handle_compare_prompt(u, _tg(ctx))
    reply = u.message.reply_text.call_args.args[0]
    assert ctx.queue.pending_count == 5
    assert "LoRA skipped" in reply
    assert "--n ignored" in reply

    jobs = []
    for _ in range(5):
        j = await ctx.queue.next_job()
        jobs.append(j)
        ctx.queue.mark_done()

    assert jobs[0].checkpoint == "animagine-xl-3.1.safetensors"
    assert len({j.seed for j in jobs}) == 1
    assert jobs[2].width == 512  # SD 1.5 gets 512x512 automatically
    assert jobs[1].width == 1024  # SDXL gets 1024x1024
    assert all(j.compare_label for j in jobs)

    fake_bot = SimpleNamespace(send_photo=AsyncMock(), send_document=AsyncMock(), send_message=AsyncMock())
    await send_results(fake_bot, ctx, jobs[2], [b"PNG"], elapsed=3.4)
    caption = fake_bot.send_photo.call_args.kwargs["caption"]
    assert "SD 1.5" in caption and "512x512" in caption and "3.4s" in caption

    # Regular /create caption also includes model label and clamps >1024 chars
    jobs[0].compare_label = None
    jobs[0].lora = "x" * 1200
    await send_results(fake_bot, ctx, jobs[0], [b"PNG"], elapsed=2.0)
    long_cap = fake_bot.send_photo.call_args.kwargs["caption"]
    assert len(long_cap) == 1024 and long_cap.endswith("...")
    assert "Animagine" in long_cap


async def test_settings_auto_steps_clears_override(tmp_path):
    from yellowbot.handlers import buttons

    ctx = _make_ctx(tmp_path, ["sd_xl_turbo_1.0_fp16.safetensors"])
    ctx.store.update_user_settings(1, steps=35)
    cb = SimpleNamespace(
        effective_user=SimpleNamespace(id=1),
        callback_query=SimpleNamespace(
            data="set:steps:auto",
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
            message=SimpleNamespace(chat_id=101, message_id=2),
        ),
    )
    await buttons.handle_callback(cb, _tg(ctx))
    assert ctx.store.get_user_settings(1).steps is None


def test_new_profiles_and_unlimited_queue():
    from yellowbot.jobs import Job

    assert get_model_profile("DreamShaperXL_Turbo_v2_1.safetensors").default_steps == 6
    assert get_model_profile("DreamShaperXL_Lightning.safetensors").default_cfg == 2.0
    assert get_model_profile("sdxl_lightning_4step.safetensors").default_steps == 4
    assert get_model_profile("CyberRealisticXLPlay_V5.8.safetensors").default_cfg == 5.5
    assert get_model_profile("Illustrious-XL-v0.1.safetensors").default_steps == 28

    q = JobQueue()
    for i in range(25):
        q.submit(
            Job(
                chat_id=1, reply_to=i, user_id=1, kind="txt2img", prompt="cat", negative="",
                width=512, height=512, steps=5, cfg=7.0, seed=i, batch_size=1,
                checkpoint="m.safetensors", effective_mode="adult",
            )
        )
    assert q.pending_count == 25
