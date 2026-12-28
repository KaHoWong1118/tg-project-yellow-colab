"""Inline button callbacks: rules accept, settings, model/LoRA pickers, and result actions."""

from __future__ import annotations

import random

from telegram import Update
from telegram.ext import ContextTypes

from ..context import BotContext
from ..jobs import CooldownError, Job, QueueFullError, UserLimitError
from .commands import HELP_TEXT, settings_text_and_keyboard


def _get_ctx(context: ContextTypes.DEFAULT_TYPE) -> BotContext:
    return context.application.bot_data["ctx"]


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = _get_ctx(context)
    query = update.callback_query
    uid = update.effective_user.id
    data = query.data or ""

    if not ctx.is_authorized(uid):
        await query.answer("Not authorised.", show_alert=True)
        return

    if data == "rules:accept":
        ctx.store.accept_rules(uid)
        await query.answer("Rules accepted!")
        await query.edit_message_text("Rules accepted. You're ready to go!\n\n" + HELP_TEXT)
        return

    if data.startswith("set:"):
        _, key, val = data.split(":", 2)
        if key == "ar":
            ctx.store.update_user_settings(uid, ar=val)
        elif key == "n":
            ctx.store.update_user_settings(uid, n=int(val))
        elif key == "steps":
            ctx.store.update_user_settings(uid, steps=int(val))
        elif key == "strength":
            ctx.store.update_user_settings(uid, strength=float(val))
        elif key == "reset":
            ctx.store.update_user_settings(
                uid, ar="1:1", steps=None, cfg=None, negative="", model=None, lora=None,
                lora_strength=0.8, strength=0.65, n=1,
            )
        text, kb = settings_text_and_keyboard(ctx, uid)
        await query.answer("Updated")
        await query.edit_message_text(text, reply_markup=kb)
        return

    if data == "menu:model":
        await query.answer()
        ckpts = await ctx.comfy.list_checkpoints()
        ctx.config.extra["last_checkpoints"] = ckpts[:20]
        if not ckpts:
            await query.message.reply_text("No checkpoints found in Drive yet.")
            return
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup

        current = ctx.store.get_user_settings(uid).model or ctx.config.default_checkpoint
        rows = [
            [InlineKeyboardButton(f"✓ {n}" if n == current else n, callback_data=f"model:{i}")]
            for i, n in enumerate(ckpts[:20])
        ]
        await query.message.reply_text(
            f"Choose a default model (current: {current}):",
            reply_markup=InlineKeyboardMarkup(rows),
        )
        return

    if data == "menu:lora":
        await query.answer()
        loras = await ctx.comfy.list_loras()
        ctx.config.extra["last_loras"] = loras[:20]
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup

        current = ctx.store.get_user_settings(uid).lora
        rows = [[InlineKeyboardButton("✓ None" if not current else "None", callback_data="lora:none")]]
        for i, n in enumerate(loras[:20]):
            rows.append([InlineKeyboardButton(f"✓ {n}" if n == current else n, callback_data=f"lora:{i}")])
        await query.message.reply_text(
            f"Choose a default LoRA (current: {current or 'none'}):",
            reply_markup=InlineKeyboardMarkup(rows),
        )
        return

    if data.startswith("model:"):
        idx_str = data.split(":", 1)[1]
        ckpts = ctx.config.extra.get("last_checkpoints") or []
        try:
            chosen = ckpts[int(idx_str)]
        except (ValueError, IndexError):
            await query.answer("Button expired. Run /model again.", show_alert=True)
            return
        ctx.store.update_user_settings(uid, model=chosen)
        await query.answer(f"Model set: {chosen}")
        await query.edit_message_text(f"Default model set to: {chosen}")
        return

    if data.startswith("lora:"):
        arg = data.split(":", 1)[1]
        if arg == "none":
            ctx.store.update_user_settings(uid, lora=None)
            await query.answer("LoRA cleared")
            await query.edit_message_text("Default LoRA cleared.")
            return
        loras = ctx.config.extra.get("last_loras") or []
        try:
            chosen = loras[int(arg)]
        except (ValueError, IndexError):
            await query.answer("Button expired. Run /lora again.", show_alert=True)
            return
        ctx.store.update_user_settings(uid, lora=chosen)
        await query.answer(f"LoRA set: {chosen}")
        await query.edit_message_text(f"Default LoRA set to: {chosen}")
        return

    if data.startswith("act:"):
        parts = data.split(":", 2)
        if len(parts) != 3:
            await query.answer("Unknown action.", show_alert=True)
            return
        _, action, result_key = parts
        cached = ctx.cache.get(result_key)
        if not cached:
            await query.answer(
                "This button expired (the bot restarted or cache filled). Please send the prompt again.",
                show_alert=True,
            )
            return
        prev_job, prev_image = cached

        if action == "regen":
            new_job = Job(
                chat_id=query.message.chat_id,
                reply_to=query.message.message_id,
                user_id=uid,
                kind="img2img" if prev_job.input_image_bytes else "txt2img",
                prompt=prev_job.prompt,
                negative=prev_job.negative,
                width=prev_job.width,
                height=prev_job.height,
                steps=prev_job.steps,
                cfg=prev_job.cfg,
                seed=random.randint(0, 2**32 - 1),
                batch_size=1,
                checkpoint=prev_job.checkpoint,
                effective_mode=prev_job.effective_mode,
                lora=prev_job.lora,
                lora_strength=prev_job.lora_strength,
                strength=prev_job.strength,
                input_image_bytes=prev_job.input_image_bytes,
                face_downgraded=prev_job.face_downgraded,
            )
            label = "regenerate"
        elif action == "var":
            new_job = Job(
                chat_id=query.message.chat_id,
                reply_to=query.message.message_id,
                user_id=uid,
                kind="variation",
                prompt=prev_job.prompt,
                negative=prev_job.negative,
                width=prev_job.width,
                height=prev_job.height,
                steps=prev_job.steps,
                cfg=prev_job.cfg,
                seed=random.randint(0, 2**32 - 1),
                batch_size=1,
                checkpoint=prev_job.checkpoint,
                effective_mode=prev_job.effective_mode,
                lora=prev_job.lora,
                lora_strength=prev_job.lora_strength,
                strength=0.45,
                input_image_bytes=prev_image,
                face_downgraded=prev_job.face_downgraded,
            )
            label = "variation"
        elif action == "up":
            new_job = Job(
                chat_id=query.message.chat_id,
                reply_to=query.message.message_id,
                user_id=uid,
                kind="upscale",
                prompt=prev_job.prompt,
                negative=prev_job.negative,
                width=prev_job.width,
                height=prev_job.height,
                steps=prev_job.steps,
                cfg=prev_job.cfg,
                seed=prev_job.seed,
                batch_size=1,
                checkpoint=prev_job.checkpoint,
                effective_mode=prev_job.effective_mode,
                source_image_bytes=prev_image,
            )
            label = "upscale"
        else:
            await query.answer("Unknown action.", show_alert=True)
            return

        try:
            pos = ctx.queue.submit(new_job, bypass_cooldown=True)
        except (CooldownError, UserLimitError, QueueFullError) as exc:
            await query.answer(str(exc), show_alert=True)
            return
        await query.answer(f"Queued {label} (position {pos})")
        return

    await query.answer()
