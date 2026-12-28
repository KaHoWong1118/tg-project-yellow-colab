"""Integration tests against a mocked ComfyUI HTTP server and fake Telegram objects."""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image

from yellowbot.comfy.client import ComfyClient, ComfyOOMError, ComfyUnreachableError
from yellowbot.config import Config
from yellowbot.context import BotContext
from yellowbot.handlers import admin, buttons, commands, prompts
from yellowbot.jobs import JobQueue, ResultCache
from yellowbot.main import execute_job, send_results
from yellowbot.store import Store


def _png_bytes(color=(30, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeFace:
    def __init__(self, result: bool) -> None:
        self.result = result

    def has_face(self, image_bytes: bytes) -> bool:
        return self.result


class _FakeNSFW:
    def __init__(self, flag: bool = False) -> None:
        self.flag = flag

    def is_nsfw(self, image_bytes: bytes) -> bool:
        return self.flag


def _make_comfy(
    *,
    fail_oom: bool = False,
    unreachable: bool = False,
    ckpts: list[str] | None = None,
    loras: list[str] | None = None,
    batch_count: int = 1,
) -> ComfyClient:
    state = {"history": 0, "last_wf": None}
    png = _png_bytes()

    def handler(req: httpx.Request) -> httpx.Response:
        if unreachable:
            raise httpx.ConnectError("down", request=req)
        path = req.url.path
        if path == "/system_stats":
            return httpx.Response(200, json={"system": {"os": "linux"}})
        if path == "/object_info/CheckpointLoaderSimple":
            return httpx.Response(
                200,
                json={"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [ckpts or ["sd_xl_base_1.0.safetensors"]]}}}},
            )
        if path == "/object_info/LoraLoader":
            return httpx.Response(
                200,
                json={"LoraLoader": {"input": {"required": {"lora_name": [loras or ["detail.safetensors"]]}}}},
            )
        if path == "/upload/image":
            return httpx.Response(200, json={"name": "uploaded.png"})
        if path == "/prompt":
            if fail_oom:
                return httpx.Response(400, text="CUDA out of memory")
            import json

            state["last_wf"] = json.loads(req.content)["prompt"]
            return httpx.Response(200, json={"prompt_id": "p1"})
        if path == "/history/p1":
            state["history"] += 1
            if state["history"] < 2:
                return httpx.Response(200, json={})
            imgs = [
                {"filename": f"out_{i}.png", "subfolder": "", "type": "output"}
                for i in range(batch_count)
            ]
            return httpx.Response(
                200,
                json={"p1": {"status": {"status_str": "success"}, "outputs": {"9": {"images": imgs}}}},
            )
        if path == "/view":
            return httpx.Response(200, content=png)
        return httpx.Response(404)

    comfy = ComfyClient("http://comfy.test")
    comfy._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    comfy._state = state  # type: ignore[attr-defined]
    return comfy


def _make_ctx(tmp_path, *, comfy=None, face=False, nsfw=False, mode="adult") -> BotContext:
    cfg = Config(
        token="123:abc",
        admin_ids=frozenset({1}),
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        output_dir=tmp_path / "outputs",
        default_mode=mode,
        cooldown_seconds=0.0,
    )
    store = Store(cfg.data_dir, cfg.admin_ids, default_mode=mode)
    return BotContext(
        config=cfg,
        store=store,
        comfy=comfy or _make_comfy(),
        queue=JobQueue(max_size=10, max_pending_per_user=4, cooldown_seconds=0.0),
        cache=ResultCache(max_size=10),
        face_checker=_FakeFace(face),
        nsfw_checker=_FakeNSFW(nsfw),
    )


def _update_msg(user_id: int, text: str = "", caption: str | None = None, photo=None):
    msg = SimpleNamespace(
        text=text,
        caption=caption,
        chat_id=100 + user_id,
        message_id=42,
        photo=photo or [],
        reply_text=AsyncMock(),
    )
    return SimpleNamespace(effective_user=SimpleNamespace(id=user_id), message=msg)


def _tg_ctx(bot_ctx: BotContext, args: list[str] | None = None):
    app = SimpleNamespace(bot_data={"ctx": bot_ctx}, stop_running=lambda: None)
    return SimpleNamespace(application=app, args=args or [])


async def test_comfy_client_oom_and_unreachable():
    oom_comfy = _make_comfy(fail_oom=True)
    with pytest.raises(ComfyOOMError, match="out of memory"):
        await oom_comfy.run_workflow({}, poll_interval=0.01)

    down_comfy = _make_comfy(unreachable=True)
    with pytest.raises(ComfyUnreachableError):
        await down_comfy.health()


async def test_full_admin_and_user_command_flow(tmp_path):
    bot_ctx = _make_ctx(tmp_path)

    # Unauthorised user blocked
    u2_start = _update_msg(2)
    await commands.cmd_start(u2_start, _tg_ctx(bot_ctx))
    assert "not authorised" in u2_start.message.reply_text.call_args.args[0].lower()

    # Non-admin cannot /allow
    u2_allow = _update_msg(2)
    await admin.cmd_allow(u2_allow, _tg_ctx(bot_ctx, ["3"]))
    assert "Admin only" in u2_allow.message.reply_text.call_args.args[0]

    # Admin allows user 2
    u1_allow = _update_msg(1)
    await admin.cmd_allow(u1_allow, _tg_ctx(bot_ctx, ["2", "teammate"]))
    assert bot_ctx.store.is_allowed(2)

    # User 2 must accept rules before prompting
    u2_prompt = _update_msg(2, text="a mountain lake")
    await prompts.handle_text_prompt(u2_prompt, _tg_ctx(bot_ctx))
    assert "agree" in u2_prompt.message.reply_text.call_args.args[0].lower()

    # Accept rules via inline button
    cb = SimpleNamespace(
        effective_user=SimpleNamespace(id=2),
        callback_query=SimpleNamespace(
            data="rules:accept",
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
            message=SimpleNamespace(chat_id=102, message_id=50, reply_text=AsyncMock()),
        ),
    )
    await buttons.handle_callback(cb, _tg_ctx(bot_ctx))
    assert bot_ctx.store.has_accepted_rules(2)

    # Now prompting queues a job
    u2_ok = _update_msg(2, text="a mountain lake --ar 16:9 --steps 20 --n 2")
    await prompts.handle_text_prompt(u2_ok, _tg_ctx(bot_ctx))
    assert "Queued" in u2_ok.message.reply_text.call_args.args[0]
    assert bot_ctx.queue.pending_count == 1

    # Cancel works
    u2_cancel = _update_msg(2)
    await commands.cmd_cancel(u2_cancel, _tg_ctx(bot_ctx))
    assert "Cancelled 1" in u2_cancel.message.reply_text.call_args.args[0]


async def test_img2img_face_check_downgrades_to_sfw(tmp_path):
    bot_ctx = _make_ctx(tmp_path, face=True, mode="adult")
    bot_ctx.store.accept_rules(1)

    fake_file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(_png_bytes())))
    fake_photo = [SimpleNamespace(get_file=AsyncMock(return_value=fake_file))]

    # Explicit prompt + face photo => refused because face check downgraded to SFW
    u_bad = _update_msg(1, caption="nude portrait", photo=fake_photo)
    await prompts.handle_photo_prompt(u_bad, _tg_ctx(bot_ctx))
    assert "SFW" in u_bad.message.reply_text.call_args.args[0]

    # Safe prompt + face photo => queued in SFW mode
    u_ok = _update_msg(1, caption="watercolor portrait", photo=fake_photo)
    await prompts.handle_photo_prompt(u_ok, _tg_ctx(bot_ctx))
    assert "face detected" in u_ok.message.reply_text.call_args.args[0]
    job = await bot_ctx.queue.next_job()
    assert job.effective_mode == "sfw"
    assert job.face_downgraded is True
    bot_ctx.queue.mark_done()


async def test_execute_and_send_results_batch_and_nsfw_filter(tmp_path):
    comfy = _make_comfy(batch_count=2)
    bot_ctx = _make_ctx(tmp_path, comfy=comfy, nsfw=False, mode="adult")
    bot_ctx.store.accept_rules(1)

    u = _update_msg(1, text="a calm lake --n 2")
    await prompts.handle_text_prompt(u, _tg_ctx(bot_ctx))
    job = await bot_ctx.queue.next_job()
    images = await execute_job(bot_ctx, job)
    assert len(images) == 2

    fake_bot = SimpleNamespace(
        send_photo=AsyncMock(),
        send_document=AsyncMock(),
        send_media_group=AsyncMock(),
        send_message=AsyncMock(),
    )
    await send_results(fake_bot, bot_ctx, job, images, elapsed=1.2)
    fake_bot.send_media_group.assert_awaited_once()
    fake_bot.send_message.assert_awaited_once()  # action bar for image #1
    bot_ctx.queue.mark_done()

    # In SFW mode, if classifier flags output, image is withheld.
    sfw_ctx = _make_ctx(tmp_path / "sfw", comfy=_make_comfy(batch_count=1), nsfw=True, mode="sfw")
    sfw_ctx.store.accept_rules(1)
    u_sfw = _update_msg(1, text="a calm lake")
    await prompts.handle_text_prompt(u_sfw, _tg_ctx(sfw_ctx))
    job_sfw = await sfw_ctx.queue.next_job()
    out_sfw = await execute_job(sfw_ctx, job_sfw)
    assert out_sfw == []
    await send_results(fake_bot, sfw_ctx, job_sfw, out_sfw, elapsed=0.5)
    assert "withheld" in fake_bot.send_message.call_args.args[1].lower()
    sfw_ctx.queue.mark_done()
