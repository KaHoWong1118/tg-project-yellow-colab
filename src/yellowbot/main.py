"""Bot entrypoint, background GPU worker, and graceful lifecycle hooks."""

from __future__ import annotations

import asyncio
import logging
import sys
import time
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path

from telegram import InputMediaDocument, InputMediaPhoto, ReplyParameters
from telegram.error import BadRequest, NetworkError, TelegramError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from .comfy.client import (
    ComfyClient,
    ComfyError,
    ComfyOOMError,
    ComfyTimeoutError,
    ComfyUnreachableError,
)
from .comfy.workflows import (
    build_img2img_workflow,
    build_txt2img_workflow,
    build_upscale_workflow,
)
from .config import Config, ConfigError
from .context import BotContext, result_keyboard
from .handlers.admin import cmd_allow, cmd_mode, cmd_revoke, cmd_stop, cmd_users
from .handlers.buttons import handle_callback
from .handlers.commands import (
    cmd_cancel,
    cmd_help,
    cmd_id,
    cmd_lora,
    cmd_model,
    cmd_settings,
    cmd_start,
    cmd_status,
)
from .handlers.prompts import handle_compare_prompt, handle_photo_prompt, handle_text_prompt
from .jobs import Job, JobQueue, ResultCache
from .safety.face_check import FaceChecker
from .safety.nsfw_check import NSFWChecker
from .store import Store

log = logging.getLogger("yellowbot")


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)

    fh = RotatingFileHandler(
        log_dir / "bot.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    fh.setFormatter(fmt)
    root.addHandler(fh)
    logging.getLogger("httpx").setLevel(logging.WARNING)


async def notify_admins(bot, admin_ids: frozenset[int], text: str) -> None:
    for aid in admin_ids:
        try:
            await bot.send_message(chat_id=aid, text=text)
        except TelegramError as exc:
            log.warning("Could not message admin %s: %s", aid, exc)


async def execute_job(ctx: BotContext, job: Job) -> list[bytes]:
    """Run a single Job against ComfyUI and filter outputs if effective_mode == 'sfw'."""
    if job.kind == "upscale":
        if not job.source_image_bytes:
            raise ComfyError("Missing source image for upscale.")
        uploaded = await ctx.comfy.upload_image(job.source_image_bytes)
        wf = build_upscale_workflow(
            image_filename=uploaded,
            upscale_model=ctx.config.upscale_model,
        )
    elif job.kind in ("img2img", "variation"):
        if not job.input_image_bytes:
            raise ComfyError(f"Missing input image for {job.kind}.")
        uploaded = await ctx.comfy.upload_image(job.input_image_bytes)
        wf = build_img2img_workflow(
            image_filename=uploaded,
            prompt=job.prompt,
            negative=job.negative,
            checkpoint=job.checkpoint,
            steps=job.steps,
            cfg=job.cfg,
            seed=job.seed,
            denoise=job.strength,
            batch_size=job.batch_size,
            lora=job.lora,
            lora_strength=job.lora_strength,
        )
    else:
        wf = build_txt2img_workflow(
            prompt=job.prompt,
            negative=job.negative,
            checkpoint=job.checkpoint,
            width=job.width,
            height=job.height,
            steps=job.steps,
            cfg=job.cfg,
            seed=job.seed,
            batch_size=job.batch_size,
            lora=job.lora,
            lora_strength=job.lora_strength,
        )

    images = await ctx.comfy.run_workflow(wf, job_timeout=ctx.config.job_timeout)
    if job.effective_mode == "sfw":
        safe_images: list[bytes] = []
        for img in images:
            if not ctx.nsfw_checker.is_nsfw(img):
                safe_images.append(img)
        return safe_images
    return images


async def send_results(bot, ctx: BotContext, job: Job, images: list[bytes], elapsed: float) -> None:
    rp = ReplyParameters(message_id=job.reply_to, allow_sending_without_reply=True)
    if not images:
        note = (
            "Output was withheld by the SFW safety filter."
            if job.effective_mode == "sfw"
            else "ComfyUI returned no images."
        )
        await bot.send_message(job.chat_id, note, reply_parameters=rp)
        return

    from .comfy.model_profiles import format_model_label

    caption_bits = [job.compare_label or format_model_label(job.checkpoint)]
    caption_bits.extend([f"seed {job.seed}", f"{elapsed:.1f}s"])
    if job.compare_label:
        caption_bits.append(f"{job.width}x{job.height} s={job.steps} cfg={job.cfg}")
    if job.lora:
        caption_bits.append(f"lora:{job.lora}")
    if job.face_downgraded:
        caption_bits.append("SFW (face detected)")
    caption = " · ".join(caption_bits)
    if len(caption) > 1024:
        caption = caption[:1021] + "..."

    if job.kind == "upscale":
        await bot.send_document(
            chat_id=job.chat_id,
            document=images[0],
            filename=f"upscaled_{job.seed}.png",
            caption=f"Upscaled · {caption}",
            reply_parameters=rp,
        )
        return

    # Save first image into LRU cache so inline buttons work.
    result_key = uuid.uuid4().hex[:8]
    ctx.cache.put(result_key, job, images[0])
    kb = result_keyboard(result_key)

    if len(images) == 1:
        img = images[0]
        if len(img) > 9_500_000:
            await bot.send_document(
                chat_id=job.chat_id,
                document=img,
                filename=f"yellow_{job.seed}.png",
                caption=caption,
                reply_markup=kb,
                reply_parameters=rp,
            )
        else:
            try:
                await bot.send_photo(
                    chat_id=job.chat_id,
                    photo=img,
                    caption=caption,
                    reply_markup=kb,
                    reply_parameters=rp,
                )
            except BadRequest:
                await bot.send_document(
                    chat_id=job.chat_id,
                    document=img,
                    filename=f"yellow_{job.seed}.png",
                    caption=caption,
                    reply_markup=kb,
                    reply_parameters=rp,
                )
        return

    # Batch of 2-4 images: send as an album (falling back to documents if oversized/rejected).
    if any(len(img) > 9_500_000 for img in images):
        docs = [
            InputMediaDocument(
                media=img,
                filename=f"yellow_{job.seed}_{i+1}.png",
                caption=caption if i == 0 else None,
            )
            for i, img in enumerate(images)
        ]
        await bot.send_media_group(chat_id=job.chat_id, media=docs, reply_parameters=rp)
    else:
        media = [
            InputMediaPhoto(media=img, caption=caption if i == 0 else None)
            for i, img in enumerate(images)
        ]
        try:
            await bot.send_media_group(chat_id=job.chat_id, media=media, reply_parameters=rp)
        except BadRequest:
            docs = [
                InputMediaDocument(
                    media=img,
                    filename=f"yellow_{job.seed}_{i+1}.png",
                    caption=caption if i == 0 else None,
                )
                for i, img in enumerate(images)
            ]
            await bot.send_media_group(chat_id=job.chat_id, media=docs, reply_parameters=rp)

    await bot.send_message(
        chat_id=job.chat_id,
        text=f"Actions for image #1 ({caption}):",
        reply_markup=kb,
    )


async def worker_loop(app: Application) -> None:
    ctx: BotContext = app.bot_data["ctx"]
    while not ctx.stop_event.is_set():
        try:
            job = await ctx.queue.next_job()
        except asyncio.CancelledError:
            break
        started = time.monotonic()
        try:
            action = "upload_document" if job.kind == "upscale" else "upload_photo"
            try:
                await app.bot.send_chat_action(job.chat_id, action)
            except TelegramError:
                pass
            images = await execute_job(ctx, job)
            elapsed = time.monotonic() - started
            await send_results(app.bot, ctx, job, images, elapsed)
            log.info(
                "job=%s user=%s kind=%s mode=%s count=%d elapsed=%.1fs",
                job.job_id,
                job.user_id,
                job.kind,
                job.effective_mode,
                len(images),
                elapsed,
            )
        except ComfyUnreachableError as exc:
            log.error("ComfyUI unreachable on job %s: %s", job.job_id, exc)
            await notify_admins(app.bot, ctx.config.admin_ids, f"⚠️ Alert: {exc}")
            try:
                await app.bot.send_message(
                    job.chat_id,
                    str(exc),
                    reply_parameters=ReplyParameters(message_id=job.reply_to, allow_sending_without_reply=True),
                )
            except TelegramError:
                pass
        except (ComfyOOMError, ComfyTimeoutError, ComfyError) as exc:
            log.warning("Job %s failed: %s", job.job_id, exc)
            try:
                await app.bot.send_message(
                    job.chat_id,
                    str(exc),
                    reply_parameters=ReplyParameters(message_id=job.reply_to, allow_sending_without_reply=True),
                )
            except TelegramError:
                pass
        except NetworkError as exc:
            log.warning("Telegram network error sending result for %s: %s", job.job_id, exc)
        except Exception as exc:
            log.exception("Unexpected error in job %s", job.job_id)
            try:
                await app.bot.send_message(
                    job.chat_id,
                    f"Something went wrong while generating: {exc}",
                    reply_parameters=ReplyParameters(message_id=job.reply_to, allow_sending_without_reply=True),
                )
            except TelegramError:
                pass
        finally:
            ctx.queue.mark_done()


def build_application(
    config: Config,
    *,
    comfy: ComfyClient | None = None,
    face_checker=None,
    nsfw_checker=None,
) -> Application:
    config.ensure_dirs()
    store = Store(
        config.data_dir,
        config.admin_ids,
        default_mode=config.default_mode,
        pre_allowed_ids=config.allowed_ids,
    )
    ctx = BotContext(
        config=config,
        store=store,
        comfy=comfy or ComfyClient(config.comfy_url),
        queue=JobQueue(
            max_size=config.max_queue,
            max_pending_per_user=config.max_pending_per_user,
            cooldown_seconds=config.cooldown_seconds,
        ),
        cache=ResultCache(max_size=config.result_cache_size),
        face_checker=face_checker or FaceChecker(),
        nsfw_checker=nsfw_checker or NSFWChecker(config.nsfw_model, threshold=config.nsfw_threshold),
    )

    async def post_init(app: Application) -> None:
        app.bot_data["ctx"] = ctx
        app.bot_data["worker"] = asyncio.create_task(worker_loop(app))
        mode = store.get_global_mode()
        log.info("yellowbot started. mode=%s admins=%s", mode, sorted(config.admin_ids))
        await notify_admins(
            app.bot,
            config.admin_ids,
            f"🟢 Bot is online.\n• Mode: {mode}\n• Default model: {config.default_checkpoint}",
        )

    async def post_stop(app: Application) -> None:
        ctx.stop_event.set()
        task: asyncio.Task | None = app.bot_data.get("worker")
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        await notify_admins(app.bot, config.admin_ids, "🔴 Bot is offline.")

    async def post_shutdown(app: Application) -> None:
        ctx.stop_event.set()
        await ctx.comfy.close()
        log.info("yellowbot stopped.")

    app = (
        Application.builder()
        .token(config.token)
        .connect_timeout(30.0)
        .read_timeout(60.0)
        .write_timeout(60.0)
        .pool_timeout(30.0)
        .get_updates_connect_timeout(30.0)
        .get_updates_read_timeout(60.0)
        .get_updates_write_timeout(60.0)
        .get_updates_pool_timeout(30.0)
        .post_init(post_init)
        .post_stop(post_stop)
        .post_shutdown(post_shutdown)
        .build()
    )
    app.bot_data["ctx"] = ctx

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("id", cmd_id))
    app.add_handler(CommandHandler("settings", cmd_settings))
    app.add_handler(CommandHandler("model", cmd_model))
    app.add_handler(CommandHandler("lora", cmd_lora))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("cancel", cmd_cancel))

    app.add_handler(CommandHandler("allow", cmd_allow))
    app.add_handler(CommandHandler("revoke", cmd_revoke))
    app.add_handler(CommandHandler("users", cmd_users))
    app.add_handler(CommandHandler("mode", cmd_mode))
    app.add_handler(CommandHandler("stop", cmd_stop))

    app.add_handler(CommandHandler("create", handle_text_prompt))
    app.add_handler(CommandHandler("compare", handle_compare_prompt))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo_prompt))
    return app


def main() -> None:
    try:
        config = Config.from_env()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    setup_logging(config.log_dir)
    app = build_application(config)
    app.run_polling(
        allowed_updates=["message", "callback_query"],
        bootstrap_retries=5,
    )


if __name__ == "__main__":
    main()
