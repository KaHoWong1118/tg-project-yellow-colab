"""Regression tests for every bug found in the independent codebase audit."""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image
from telegram.error import BadRequest

from yellowbot.comfy.client import ComfyClient, ComfyUnreachableError
from yellowbot.config import Config, ConfigError
from yellowbot.context import BotContext, safe_edit_text
from yellowbot.handlers import admin, buttons, commands, prompts
from yellowbot.jobs import Job, JobQueue, ResultCache
from yellowbot.main import send_results
from yellowbot.safety.nsfw_check import NSFWChecker
from yellowbot.safety.prompt_filter import check_prompt
from yellowbot.store import Store


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def _make_ctx(tmp_path, *, comfy=None, mode="adult") -> BotContext:
    cfg = Config(
        token="123:abc",
        admin_ids=frozenset({1}),
        data_dir=str(tmp_path / "data"),  # type: ignore[arg-type]
        log_dir=str(tmp_path / "logs"),  # type: ignore[arg-type]
        output_dir=str(tmp_path / "outputs"),  # type: ignore[arg-type]
        default_mode=mode,
        cooldown_seconds=0.0,
    )
    cfg.ensure_dirs()
    store = Store(cfg.data_dir, cfg.admin_ids, default_mode=mode)
    return BotContext(
        config=cfg,
        store=store,
        comfy=comfy or ComfyClient("http://comfy.test"),
        queue=JobQueue(max_size=2, max_pending_per_user=2, cooldown_seconds=0.0),
        cache=ResultCache(max_size=10),
        face_checker=SimpleNamespace(has_face=lambda b: False),
        nsfw_checker=SimpleNamespace(is_nsfw=lambda b: False),
    )


def _msg(uid: int, text: str = "", caption: str | None = None, photo=None):
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=uid),
        message=SimpleNamespace(
            text=text,
            caption=caption,
            chat_id=100 + uid,
            message_id=10,
            photo=photo or [],
            reply_text=AsyncMock(),
        ),
    )


def _tg(ctx: BotContext, args: list[str] | None = None):
    return SimpleNamespace(
        application=SimpleNamespace(bot_data={"ctx": ctx}, stop_running=lambda: None),
        args=args or [],
    )


def test_minor_regex_catches_hyphenated_ages():
    for bad in ["16-year-old girl", "15-yo portrait", "12-y/o", "17-yrs", "10-years-old"]:
        assert check_prompt(bad, mode="adult") is not None, bad
        assert check_prompt(bad, mode="sfw") is not None, bad


def test_sfw_block_list_matches_negative_terms():
    for bad in ["breasts", "buttocks", "lingerie"]:
        assert check_prompt(bad, mode="sfw") is not None, bad
        assert check_prompt(bad, mode="adult") is None, bad


def test_nsfw_checker_fails_closed_on_missing_label():
    checker = NSFWChecker()
    checker._pipe = lambda img: [{"label": "unexpected_class", "score": 0.99}]
    assert checker.is_nsfw(_png_bytes()) is True


def test_store_recovers_from_malformed_json(tmp_path):
    (tmp_path / "users.json").write_text('["not-a-dict"]', encoding="utf-8")
    (tmp_path / "settings.json").write_text(
        '{"global_mode":"bad","users":{"2":{"n":null,"strength":"oops","lora_strength":null}}}',
        encoding="utf-8",
    )
    store = Store(tmp_path, frozenset({1}), default_mode="adult")
    assert store.is_admin(1)
    assert store.get_global_mode() == "adult"
    s2 = store.get_user_settings(2)
    assert s2.n == 1
    assert s2.strength == 0.65
    assert s2.lora_strength == 0.8


def test_config_steps_and_cfg_bounds():
    cfg = Config.from_env({"TELEGRAM_BOT_TOKEN": "123:abc", "ADMIN_USER_IDS": "1", "MAX_STEPS": "10"})
    assert cfg.default_steps == 10
    with pytest.raises(ConfigError):
        Config.from_env({"TELEGRAM_BOT_TOKEN": "123:abc", "ADMIN_USER_IDS": "1", "DEFAULT_CFG": "25"})


async def test_cancelled_jobs_do_not_exhaust_queue_capacity():
    q = JobQueue(max_size=2, max_pending_per_user=2, cooldown_seconds=0.0)
    for _ in range(5):
        j = Job(
            chat_id=1, reply_to=1, user_id=1, kind="txt2img", prompt="cat", negative="",
            width=512, height=512, steps=5, cfg=7.0, seed=1, batch_size=1,
            checkpoint="m.safetensors", effective_mode="adult",
        )
        assert q.submit(j) == 1
        assert q.cancel_user_pending(1) == 1


async def test_comfy_completed_without_images_returns_empty_immediately():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1"})
        if req.url.path == "/history/p1":
            return httpx.Response(200, json={"p1": {"status": {"completed": True}, "outputs": {}}})
        return httpx.Response(404)

    comfy = ComfyClient("http://comfy.test")
    comfy._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert await comfy.run_workflow({}, job_timeout=5.0, poll_interval=0.01) == []


async def test_comfy_view_error_wrapped_as_unreachable():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1"})
        if req.url.path == "/history/p1":
            return httpx.Response(
                200,
                json={"p1": {"status": {"completed": True}, "outputs": {"9": {"images": [{"filename": "a.png"}]}}}},
            )
        if req.url.path == "/view":
            return httpx.Response(500, text="boom")
        return httpx.Response(404)

    comfy = ComfyClient("http://comfy.test")
    comfy._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(ComfyUnreachableError):
        await comfy.run_workflow({}, poll_interval=0.01)


async def test_buttons_cannot_bypass_sfw_mode_or_rules(tmp_path):
    ctx = _make_ctx(tmp_path, mode="adult")
    ctx.store.accept_rules(1)
    ctx.store.allow_user(2, added_by=1)  # allowed but has NOT accepted rules

    old_job = Job(
        chat_id=101, reply_to=1, user_id=1, kind="txt2img",
        prompt="artistic nude portrait", negative="", width=1024, height=1024,
        steps=20, cfg=7.0, seed=1, batch_size=1, checkpoint="m.safetensors",
        effective_mode="adult",
    )
    ctx.cache.put("k1", old_job, _png_bytes())

    # Admin switches to SFW mode -> clicking Regenerate must be blocked
    ctx.store.set_global_mode("sfw")
    cb1 = SimpleNamespace(
        effective_user=SimpleNamespace(id=1),
        callback_query=SimpleNamespace(
            data="act:regen:k1", answer=AsyncMock(),
            message=SimpleNamespace(chat_id=101, message_id=2),
        ),
    )
    await buttons.handle_callback(cb1, _tg(ctx))
    assert ctx.queue.pending_count == 0
    assert "SFW" in cb1.callback_query.answer.call_args.args[0]

    # Unaccepted user 2 cannot trigger buttons either
    cb2 = SimpleNamespace(
        effective_user=SimpleNamespace(id=2),
        callback_query=SimpleNamespace(
            data="act:up:k1", answer=AsyncMock(),
            message=SimpleNamespace(chat_id=101, message_id=2),
        ),
    )
    await buttons.handle_callback(cb2, _tg(ctx))
    assert ctx.queue.pending_count == 0
    assert "accept" in cb2.callback_query.answer.call_args.args[0].lower()


async def test_safe_edit_text_ignores_not_modified():
    query = SimpleNamespace(edit_message_text=AsyncMock(side_effect=BadRequest("Message is not modified")))
    await safe_edit_text(query, "same")  # must not raise


async def test_revoke_cancels_pending_jobs_and_rejects_nonpositive_ids(tmp_path):
    ctx = _make_ctx(tmp_path)
    ctx.store.allow_user(2, added_by=1)
    ctx.queue.submit(
        Job(
            chat_id=102, reply_to=1, user_id=2, kind="txt2img", prompt="cat", negative="",
            width=512, height=512, steps=5, cfg=7.0, seed=1, batch_size=1,
            checkpoint="m.safetensors", effective_mode="adult",
        )
    )
    u_bad = _msg(1)
    await admin.cmd_allow(u_bad, _tg(ctx, ["-5"]))
    assert "positive" in u_bad.message.reply_text.call_args.args[0].lower()

    u_rev = _msg(1)
    await admin.cmd_revoke(u_rev, _tg(ctx, ["2"]))
    assert not ctx.store.is_allowed(2)
    assert ctx.queue.pending_count == 0
    assert "cancelled 1" in u_rev.message.reply_text.call_args.args[0].lower()


async def test_photo_empty_caption_rejected_without_downloading(tmp_path):
    ctx = _make_ctx(tmp_path)
    ctx.store.accept_rules(1)
    photo_mock = SimpleNamespace(get_file=AsyncMock())
    u = _msg(1, caption="", photo=[photo_mock])
    await prompts.handle_photo_prompt(u, _tg(ctx))
    photo_mock.get_file.assert_not_awaited()


async def test_send_results_batch_falls_back_to_documents(tmp_path):
    ctx = _make_ctx(tmp_path)
    job = Job(
        chat_id=101, reply_to=1, user_id=1, kind="txt2img", prompt="cat", negative="",
        width=512, height=512, steps=5, cfg=7.0, seed=1, batch_size=2,
        checkpoint="m.safetensors", effective_mode="adult",
    )
    fake_bot = SimpleNamespace(
        send_media_group=AsyncMock(side_effect=[BadRequest("too big"), None]),
        send_message=AsyncMock(),
    )
    await send_results(fake_bot, ctx, job, [_png_bytes(), _png_bytes()], elapsed=1.0)
    assert fake_bot.send_media_group.await_count == 2


async def test_create_command_required_and_strips_prefix(tmp_path):
    from telegram.ext import CommandHandler, MessageHandler
    from yellowbot.main import build_application

    cfg = Config(
        token="123:abc",
        admin_ids=frozenset({1}),
        data_dir=tmp_path / "app_data",
        log_dir=tmp_path / "app_logs",
        output_dir=tmp_path / "app_out",
    )
    app = build_application(cfg)
    handlers = app.handlers[0]
    assert any(
        isinstance(h, CommandHandler) and "create" in h.commands for h in handlers
    ), "CommandHandler('create') must be registered"
    for h in handlers:
        if isinstance(h, MessageHandler):
            # Only photo uploads should be handled via MessageHandler — never plain text.
            assert "PHOTO" in repr(h.filters), f"Unexpected MessageHandler filter: {h.filters!r}"

    ctx = _make_ctx(tmp_path)
    ctx.store.accept_rules(1)

    # Bare /create prints usage and queues nothing.
    u_empty = _msg(1, text="/create")
    await prompts.handle_text_prompt(u_empty, _tg(ctx))
    assert "Usage: /create" in u_empty.message.reply_text.call_args.args[0]
    assert ctx.queue.pending_count == 0

    # /create with prompt strips the command prefix and keeps quoted flags intact.
    u_ok = _msg(1, text='/create a calm lake --no "blurry, text" --ar 16:9')
    await prompts.handle_text_prompt(u_ok, _tg(ctx))
    job = await ctx.queue.next_job()
    assert job.prompt == "a calm lake"
    assert "blurry" in job.negative and "text" in job.negative
    ctx.queue.mark_done()


def test_allowed_user_ids_env_preseeds_non_admin(tmp_path):
    cfg = Config.from_env(
        {
            "TELEGRAM_BOT_TOKEN": "123:abc",
            "ADMIN_USER_IDS": "1",
            "ALLOWED_USER_IDS": "2, 3",
            "DATA_DIR": str(tmp_path / "data"),
        }
    )
    store = Store(cfg.data_dir, cfg.admin_ids, pre_allowed_ids=cfg.allowed_ids)
    assert store.is_admin(1) and store.is_allowed(1)
    assert store.is_allowed(2) and not store.is_admin(2)
    assert store.is_allowed(3) and not store.is_admin(3)
    assert not store.is_allowed(999)
