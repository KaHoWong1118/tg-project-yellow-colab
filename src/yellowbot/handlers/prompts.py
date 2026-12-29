"""Handlers for text prompts (/create), model comparisons (/compare), and photos (img2img)."""

from __future__ import annotations

import logging
import random
import re

from telegram import Update
from telegram.ext import ContextTypes

from ..comfy.client import ComfyUnreachableError
from ..comfy.model_profiles import format_model_label, get_model_profile
from ..comfy.models import resolve_model_name
from ..context import RULES_TEXT, BotContext, rules_keyboard
from ..flags import FlagError, parse_prompt_flags, resolve_dimensions
from ..jobs import CooldownError, Job, QueueFullError, UserLimitError
from ..safety.prompt_filter import build_negative_prompt, check_prompt

log = logging.getLogger("yellowbot.handlers.prompts")

MAX_COMPARE_MODELS = 12


def _get_ctx(context: ContextTypes.DEFAULT_TYPE) -> BotContext:
    return context.application.bot_data["ctx"]


async def _ensure_ready(update: Update, ctx: BotContext) -> bool:
    if update.effective_user is None or update.message is None:
        return False
    uid = update.effective_user.id
    if not ctx.is_authorized(uid):
        await update.message.reply_text(
            f"Not authorised. Your Telegram user ID is {uid}.\n"
            "Ask an admin to run /allow with this ID."
        )
        return False
    if not ctx.store.has_accepted_rules(uid):
        await update.message.reply_text(RULES_TEXT, reply_markup=rules_keyboard())
        return False
    return True


def _safe_dimensions(ar: str, base_resolution: int) -> tuple[str, int, int]:
    try:
        w, h = resolve_dimensions(ar, base_resolution)
        return ar, w, h
    except FlagError:
        w, h = resolve_dimensions("1:1", base_resolution)
        return "1:1", w, h


async def _resolve_model_and_lora(
    ctx: BotContext,
    req_model: str | None,
    req_lora: str | None,
) -> tuple[str, str | None, str | None]:
    """Return (checkpoint, lora, error_message)."""
    ckpt = req_model or ctx.config.default_checkpoint
    try:
        available_ckpts = await ctx.comfy.list_checkpoints()
        if available_ckpts and req_model:
            matched = resolve_model_name(req_model, available_ckpts)
            if not matched:
                return "", None, f"Model '{req_model}' not found. Use /model to see available checkpoints."
            ckpt = matched
        elif available_ckpts and ckpt not in available_ckpts:
            ckpt = available_ckpts[0]
    except Exception:
        # Let the worker surface ComfyUI unreachable clearly if it's truly down.
        pass

    lora = req_lora
    if lora:
        try:
            available_loras = await ctx.comfy.list_loras()
            if available_loras:
                matched_lora = resolve_model_name(lora, available_loras)
                if not matched_lora:
                    return "", None, f"LoRA '{lora}' not found. Use /lora to see available LoRAs."
                lora = matched_lora
            else:
                return "", None, "No LoRAs are installed in storage yet."
        except Exception:
            pass

    return ckpt, lora, None


async def handle_text_prompt(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = _get_ctx(context)
    if not await _ensure_ready(update, ctx):
        return
    uid = update.effective_user.id
    msg = update.message
    raw_text = (msg.text or "").strip()
    raw_text = re.sub(r"^/create(?:@\w+)?(?:\s+|$)", "", raw_text, count=1, flags=re.IGNORECASE).strip()
    if not raw_text:
        await msg.reply_text(
            "Usage: /create <description>\nExample: /create a red fox in a snowy forest --ar 16:9"
        )
        return

    try:
        parsed = parse_prompt_flags(
            raw_text,
            max_steps=ctx.config.max_steps,
            max_batch=ctx.config.max_batch,
        )
    except FlagError as exc:
        await msg.reply_text(str(exc))
        return

    mode = ctx.store.get_global_mode()
    refusal = check_prompt(parsed.prompt, mode=mode, max_length=ctx.config.max_prompt_len)
    if refusal:
        await msg.reply_text(refusal)
        return

    prefs = ctx.store.get_user_settings(uid)
    req_model = parsed.model or prefs.model
    req_lora = parsed.lora if parsed.lora is not None else prefs.lora
    lora_strength = parsed.lora_strength if parsed.lora_strength is not None else prefs.lora_strength

    checkpoint, lora, err = await _resolve_model_and_lora(ctx, req_model, req_lora)
    if err:
        await msg.reply_text(err)
        return

    # Use recommended defaults for the chosen model (e.g. 512px for SD1.5, 4 steps / cfg 1.0 for Turbo).
    profile = get_model_profile(
        checkpoint,
        fallback_resolution=ctx.config.base_resolution,
        fallback_steps=ctx.config.default_steps,
        fallback_cfg=ctx.config.default_cfg,
    )
    ar, width, height = _safe_dimensions(parsed.ar or prefs.ar, profile.base_resolution)
    raw_steps = parsed.steps if parsed.steps is not None else (prefs.steps or profile.default_steps)
    steps = max(1, min(raw_steps, ctx.config.max_steps))
    cfg = parsed.cfg if parsed.cfg is not None else (prefs.cfg if prefs.cfg is not None else profile.default_cfg)
    seed = parsed.seed if parsed.seed is not None else random.randint(0, 2**32 - 1)
    n = max(1, min(parsed.n if parsed.n is not None else prefs.n, ctx.config.max_batch))
    user_neg = parsed.negative if parsed.negative is not None else prefs.negative
    negative = build_negative_prompt(user_neg, mode=mode)

    job = Job(
        chat_id=msg.chat_id,
        reply_to=msg.message_id,
        user_id=uid,
        kind="txt2img",
        prompt=parsed.prompt,
        negative=negative,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=seed,
        batch_size=n,
        checkpoint=checkpoint,
        effective_mode=mode,
        lora=lora,
        lora_strength=lora_strength,
    )
    try:
        pos = ctx.queue.submit(job)
    except (CooldownError, UserLimitError, QueueFullError) as exc:
        await msg.reply_text(str(exc))
        return
    await msg.reply_text(
        f"Queued (position {pos}) · {format_model_label(checkpoint)} · {ar} · {steps} steps · cfg={cfg} · n={n}"
    )


async def handle_compare_prompt(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Run the exact same prompt & seed across up to 4 installed models for comparison."""
    ctx = _get_ctx(context)
    if not await _ensure_ready(update, ctx):
        return
    uid = update.effective_user.id
    msg = update.message
    raw_text = (msg.text or "").strip()
    raw_text = re.sub(r"^/compare(?:@\w+)?(?:\s+|$)", "", raw_text, count=1, flags=re.IGNORECASE).strip()
    if not raw_text:
        await msg.reply_text(
            "Usage: /compare <description>\n"
            "Runs the same prompt and seed across your installed models so you can compare prompt-following and speed.\n"
            "Example: /compare a glass teapot on a wooden desk, morning sun --ar 16:9"
        )
        return

    try:
        parsed = parse_prompt_flags(
            raw_text,
            max_steps=ctx.config.max_steps,
            max_batch=ctx.config.max_batch,
        )
    except FlagError as exc:
        await msg.reply_text(str(exc))
        return

    mode = ctx.store.get_global_mode()
    refusal = check_prompt(parsed.prompt, mode=mode, max_length=ctx.config.max_prompt_len)
    if refusal:
        await msg.reply_text(refusal)
        return

    try:
        available = await ctx.comfy.list_checkpoints()
    except ComfyUnreachableError:
        await msg.reply_text("ComfyUI is not responding right now. Please try again shortly.")
        return

    if not available:
        await msg.reply_text("No checkpoints found in storage yet.")
        return

    prefs = ctx.store.get_user_settings(uid)
    active_ckpt = prefs.model or ctx.config.default_checkpoint
    ordered = [c for c in available if c == active_ckpt] + [c for c in available if c != active_ckpt]
    targets = ordered[:MAX_COMPARE_MODELS]
    skipped_cap = max(0, len(ordered) - len(targets))

    ar_req = parsed.ar or prefs.ar
    seed = parsed.seed if parsed.seed is not None else random.randint(0, 2**32 - 1)
    user_neg = parsed.negative if parsed.negative is not None else prefs.negative
    negative = build_negative_prompt(user_neg, mode=mode)

    notes: list[str] = []
    if parsed.lora is not None or prefs.lora:
        notes.append("LoRA skipped in /compare so mixed SD 1.5/SDXL models don't mismatch.")
    if parsed.n is not None and parsed.n != 1:
        notes.append("--n ignored in /compare (1 image per model).")
    if parsed.model:
        notes.append("--model ignored in /compare (compares installed models).")
    if skipped_cap:
        notes.append(f"{skipped_cap} extra model(s) skipped (max {MAX_COMPARE_MODELS} per /compare).")

    queued_labels: list[str] = []
    dropped_full = 0
    for idx, ckpt in enumerate(targets):
        profile = get_model_profile(
            ckpt,
            fallback_resolution=ctx.config.base_resolution,
            fallback_steps=ctx.config.default_steps,
            fallback_cfg=ctx.config.default_cfg,
        )
        _, width, height = _safe_dimensions(ar_req, profile.base_resolution)
        raw_steps = parsed.steps if parsed.steps is not None else profile.default_steps
        steps = max(1, min(raw_steps, ctx.config.max_steps))
        cfg = parsed.cfg if parsed.cfg is not None else profile.default_cfg
        label = format_model_label(ckpt)
        job = Job(
            chat_id=msg.chat_id,
            reply_to=msg.message_id,
            user_id=uid,
            kind="txt2img",
            prompt=parsed.prompt,
            negative=negative,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            batch_size=1,
            checkpoint=ckpt,
            effective_mode=mode,
            compare_label=label,
        )
        try:
            ctx.queue.submit(job, bypass_cooldown=(idx > 0), bypass_user_limit=(idx > 0))
            queued_labels.append(f"• {label} ({width}×{height}, s={steps}, cfg={cfg})")
        except (CooldownError, UserLimitError, QueueFullError) as exc:
            if not queued_labels:
                await msg.reply_text(str(exc))
                return
            dropped_full = len(targets) - len(queued_labels)
            break

    if dropped_full:
        notes.append(f"{dropped_full} model(s) skipped because the queue is full.")

    reply = f"Comparing {len(queued_labels)} model(s) with seed {seed}:\n" + "\n".join(queued_labels)
    if notes:
        reply += "\n\nNote: " + " ".join(notes)
    await msg.reply_text(reply)


async def handle_photo_prompt(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = _get_ctx(context)
    if not await _ensure_ready(update, ctx):
        return
    uid = update.effective_user.id
    msg = update.message
    caption = (msg.caption or "").strip()
    caption = re.sub(r"^/create(?:@\w+)?(?:\s+|$)", "", caption, count=1, flags=re.IGNORECASE).strip()

    try:
        parsed = parse_prompt_flags(
            caption,
            max_steps=ctx.config.max_steps,
            max_batch=ctx.config.max_batch,
        )
    except FlagError as exc:
        await msg.reply_text(str(exc))
        return

    # Fail fast on empty/overlong caption or always-on safety block before downloading the photo.
    global_mode = ctx.store.get_global_mode()
    pre_refusal = check_prompt(parsed.prompt, mode=global_mode, max_length=ctx.config.max_prompt_len)
    if pre_refusal:
        await msg.reply_text(pre_refusal)
        return

    if not msg.photo:
        await msg.reply_text("Could not find a photo in that message.")
        return
    try:
        tg_file = await msg.photo[-1].get_file()
        image_bytes = bytes(await tg_file.download_as_bytearray())
    except Exception:
        log.exception("Failed to download Telegram photo")
        await msg.reply_text("Could not download that photo from Telegram. Please try again.")
        return

    effective_mode = global_mode
    face_downgraded = False
    if global_mode == "adult" and ctx.face_checker.has_face(image_bytes):
        effective_mode = "sfw"
        face_downgraded = True

    if face_downgraded:
        refusal = check_prompt(parsed.prompt, mode="sfw", max_length=ctx.config.max_prompt_len)
        if refusal:
            refusal += "\n(Human face detected in the uploaded photo, so this request ran in SFW mode.)"
            await msg.reply_text(refusal)
            return

    prefs = ctx.store.get_user_settings(uid)
    req_model = parsed.model or prefs.model
    req_lora = parsed.lora if parsed.lora is not None else prefs.lora
    lora_strength = parsed.lora_strength if parsed.lora_strength is not None else prefs.lora_strength

    checkpoint, lora, err = await _resolve_model_and_lora(ctx, req_model, req_lora)
    if err:
        await msg.reply_text(err)
        return

    profile = get_model_profile(
        checkpoint,
        fallback_resolution=ctx.config.base_resolution,
        fallback_steps=ctx.config.default_steps,
        fallback_cfg=ctx.config.default_cfg,
    )
    ar, width, height = _safe_dimensions(parsed.ar or prefs.ar, profile.base_resolution)
    raw_steps = parsed.steps if parsed.steps is not None else (prefs.steps or profile.default_steps)
    steps = max(1, min(raw_steps, ctx.config.max_steps))
    cfg = parsed.cfg if parsed.cfg is not None else (prefs.cfg if prefs.cfg is not None else profile.default_cfg)
    seed = parsed.seed if parsed.seed is not None else random.randint(0, 2**32 - 1)
    n = max(1, min(parsed.n if parsed.n is not None else prefs.n, ctx.config.max_batch))
    strength = parsed.strength if parsed.strength is not None else prefs.strength
    user_neg = parsed.negative if parsed.negative is not None else prefs.negative
    negative = build_negative_prompt(user_neg, mode=effective_mode)

    job = Job(
        chat_id=msg.chat_id,
        reply_to=msg.message_id,
        user_id=uid,
        kind="img2img",
        prompt=parsed.prompt,
        negative=negative,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=seed,
        batch_size=n,
        checkpoint=checkpoint,
        effective_mode=effective_mode,
        lora=lora,
        lora_strength=lora_strength,
        strength=strength,
        input_image_bytes=image_bytes,
        face_downgraded=face_downgraded,
    )
    try:
        pos = ctx.queue.submit(job)
    except (CooldownError, UserLimitError, QueueFullError) as exc:
        await msg.reply_text(str(exc))
        return

    note = " (face detected → SFW mode)" if face_downgraded else ""
    await msg.reply_text(
        f"Queued img2img (position {pos}) · {format_model_label(checkpoint)} · strength={strength:.2f} · {steps} steps · n={n}{note}"
    )
