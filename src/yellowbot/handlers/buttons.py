"""Inline button callbacks: rules accept, settings, model/LoRA pickers, and result actions."""

from __future__ import annotations

import random

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import ContextTypes

from ..comfy.client import ComfyUnreachableError
from ..context import BotContext, safe_edit_text
from ..jobs import CooldownError, Job, QueueFullError, UserLimitError
from ..safety.prompt_filter import build_negative_prompt, check_prompt
from .commands import HELP_TEXT, settings_text_and_keyboard


def _get_ctx(context: ContextTypes.DEFAULT_TYPE) -> BotContext:
    return context.application.bot_data["ctx"]


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = _get_ctx(context)
    query = update.callback_query
    if query is None or update.effective_user is None:
        return
    uid = update.effective_user.id
    data = query.data or ""

    if not ctx.is_authorized(uid):
        await query.answer("Not authorised.", show_alert=True)
        return

    if data == "rules:accept":
        ctx.store.accept_rules(uid)
        await query.answer("Rules accepted!")
        await safe_edit_text(query, "Rules accepted. You're ready to go!\n\n" + HELP_TEXT)
        return

    if data.startswith("set:"):
        parts = data.split(":", 2)
        if len(parts) != 3:
            await query.answer("Invalid setting.", show_alert=True)
            return
        _, key, val = parts
        if key == "ar":
            ctx.store.update_user_settings(uid, ar=val)
        elif key == "n":
            ctx.store.update_user_settings(uid, n=max(1, min(int(val), ctx.config.max_batch)))
        elif key == "steps":
            if val == "auto":
                ctx.store.update_user_settings(uid, steps=None)
            else:
                ctx.store.update_user_settings(uid, steps=max(1, min(int(val), ctx.config.max_steps)))
        elif key == "strength":
            ctx.store.update_user_settings(uid, strength=float(val))
        elif key == "reset":
            ctx.store.update_user_settings(
                uid, ar="1:1", steps=None, cfg=None, negative="", model=None, lora=None,
                lora_strength=0.8, strength=0.65, n=1,
            )
        text, kb = settings_text_and_keyboard(ctx, uid)
        await query.answer("Updated")
        await safe_edit_text(query, text, reply_markup=kb)
        return

    if data == "menu:model":
        await query.answer()
        if query.message is None:
            return
        try:
            ckpts = await ctx.comfy.list_checkpoints()
        except ComfyUnreachableError:
            await query.message.reply_text("ComfyUI is not responding right now. Please try again shortly.")
            return
        if not ckpts:
            await query.message.reply_text("No checkpoints found in storage yet.")
            return
        shown = ckpts[:20]
        ctx.picker_checkpoints[uid] = shown
        from ..comfy.model_profiles import format_model_label
        current = ctx.store.get_user_settings(uid).model or ctx.config.default_checkpoint
        rows = [
            [
                InlineKeyboardButton(
                    f"✓ {format_model_label(n)}" if n == current else format_model_label(n),
                    callback_data=f"model:{i}",
                )
            ]
            for i, n in enumerate(shown)
        ]
        await query.message.reply_text(
            f"Choose a default model (current: {format_model_label(current)}):",
            reply_markup=InlineKeyboardMarkup(rows),
        )
        return

    if data == "menu:lora":
        await query.answer()
        if query.message is None:
            return
        try:
            loras = await ctx.comfy.list_loras()
        except ComfyUnreachableError:
            await query.message.reply_text("ComfyUI is not responding right now. Please try again shortly.")
            return
        shown = loras[:20]
        ctx.picker_loras[uid] = shown
        current = ctx.store.get_user_settings(uid).lora
        rows = [[InlineKeyboardButton("✓ None" if not current else "None", callback_data="lora:none")]]
        for i, n in enumerate(shown):
            rows.append([InlineKeyboardButton(f"✓ {n}" if n == current else n, callback_data=f"lora:{i}")])
        await query.message.reply_text(
            f"Choose a default LoRA (current: {current or 'none'}):",
            reply_markup=InlineKeyboardMarkup(rows),
        )
        return

    if data.startswith("model:"):
        idx_str = data.split(":", 1)[1]
        ckpts = ctx.picker_checkpoints.get(uid) or []
        try:
            chosen = ckpts[int(idx_str)]
        except (ValueError, IndexError):
            await query.answer("Button expired. Run /model again.", show_alert=True)
            return
        from ..comfy.model_profiles import format_model_label, get_model_profile
        ctx.store.update_user_settings(uid, model=chosen)
        prof = get_model_profile(
            chosen,
            fallback_resolution=ctx.config.base_resolution,
            fallback_steps=ctx.config.default_steps,
            fallback_cfg=ctx.config.default_cfg,
        )
        label = format_model_label(chosen)
        await query.answer(f"Model set: {label}")
        prefs = ctx.store.get_user_settings(uid)
        override_note = (
            f"\n(Note: your saved /settings steps={prefs.steps} will override the recommended {prof.default_steps} steps. Tap Auto in /settings to use each model's default.)"
            if prefs.steps is not None and prefs.steps != prof.default_steps
            else ""
        )
        await safe_edit_text(
            query,
            f"Default model set to: {label}\n"
            f"Recommended profile: {prof.base_resolution}px · {prof.default_steps} steps · cfg={prof.default_cfg}"
            + override_note,
        )
        return

    if data.startswith("lora:"):
        arg = data.split(":", 1)[1]
        if arg == "none":
            ctx.store.update_user_settings(uid, lora=None)
            await query.answer("LoRA cleared")
            await safe_edit_text(query, "Default LoRA cleared.")
            return
        loras = ctx.picker_loras.get(uid) or []
        try:
            chosen = loras[int(arg)]
        except (ValueError, IndexError):
            await query.answer("Button expired. Run /lora again.", show_alert=True)
            return
        ctx.store.update_user_settings(uid, lora=chosen)
        await query.answer(f"LoRA set: {chosen}")
        await safe_edit_text(query, f"Default LoRA set to: {chosen}")
        return

    if data.startswith("act:"):
        if not ctx.is_ready(uid):
            await query.answer("Please run /start and accept the rules first.", show_alert=True)
            return
        if query.message is None:
            await query.answer("Original message is no longer available.", show_alert=True)
            return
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

        # Never bypass current global SFW mode or face-check downgrade via old buttons.
        global_mode = ctx.store.get_global_mode()
        effective_mode = "sfw" if (global_mode == "sfw" or prev_job.face_downgraded) else "adult"
        negative = prev_job.negative
        if effective_mode == "sfw" and prev_job.effective_mode != "sfw":
            negative = build_negative_prompt(prev_job.negative, mode="sfw")

        if action in ("regen", "var"):
            refusal = check_prompt(
                prev_job.prompt, mode=effective_mode, max_length=ctx.config.max_prompt_len
            )
            if refusal:
                await query.answer(refusal, show_alert=True)
                return

        if action == "regen":
            new_job = Job(
                chat_id=query.message.chat_id,
                reply_to=query.message.message_id,
                user_id=uid,
                kind="img2img" if prev_job.input_image_bytes else "txt2img",
                prompt=prev_job.prompt,
                negative=negative,
                width=prev_job.width,
                height=prev_job.height,
                steps=prev_job.steps,
                cfg=prev_job.cfg,
                seed=random.randint(0, 2**32 - 1),
                batch_size=1,
                checkpoint=prev_job.checkpoint,
                effective_mode=effective_mode,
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
                negative=negative,
                width=prev_job.width,
                height=prev_job.height,
                steps=prev_job.steps,
                cfg=prev_job.cfg,
                seed=random.randint(0, 2**32 - 1),
                batch_size=1,
                checkpoint=prev_job.checkpoint,
                effective_mode=effective_mode,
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
                negative=negative,
                width=prev_job.width,
                height=prev_job.height,
                steps=prev_job.steps,
                cfg=prev_job.cfg,
                seed=prev_job.seed,
                batch_size=1,
                checkpoint=prev_job.checkpoint,
                effective_mode=effective_mode,
                source_image_bytes=prev_image,
                face_downgraded=prev_job.face_downgraded,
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
