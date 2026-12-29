"""User commands: /start, /help, /id, /settings, /model, /lora, /status, /cancel."""

from __future__ import annotations

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import ContextTypes

from ..comfy.client import ComfyUnreachableError
from ..comfy.model_profiles import format_model_label
from ..context import RULES_TEXT, BotContext, rules_keyboard
from ..flags import ASPECT_RATIOS_1024

HELP_TEXT = (
    "Use /create <description> to generate an image, /compare <description> to test all installed models with the same seed, "
    "or send a photo with a caption for image-to-image.\n"
    "Plain text messages without /create or /compare are ignored.\n\n"
    "Examples:\n"
    "  /create a red fox in a snowy forest --ar 16:9\n"
    "  /compare a glass teapot on a wooden desk --ar 16:9\n\n"
    "Inline flags (override your /settings defaults):\n"
    "  --ar 1:1 | 4:3 | 3:4 | 16:9 | 9:16 | 3:2 | 2:3 | 21:9\n"
    "  --steps 1-60   --cfg 1-20   --seed <num>   --n 1-4\n"
    "  --no \"negative prompt\"   --strength 0.05-1.0\n"
    "  --model <name>   --lora <name>:<weight>\n\n"
    "Commands:\n"
    "  /create <description> — generate an image\n"
    "  /compare <description> — compare up to 4 installed models\n"
    "  /settings — view or change your defaults\n"
    "  /model — pick a checkpoint\n"
    "  /lora — pick or clear a LoRA\n"
    "  /status — queue status and current mode\n"
    "  /cancel — cancel your pending jobs\n"
    "  /id — show your Telegram user ID\n"
    "  /help — show this message"
)


def _get_ctx(context: ContextTypes.DEFAULT_TYPE) -> BotContext:
    return context.application.bot_data["ctx"]


def _valid_update(update: Update) -> bool:
    return update.effective_user is not None and update.message is not None


def settings_text_and_keyboard(ctx: BotContext, user_id: int) -> tuple[str, InlineKeyboardMarkup]:
    s = ctx.store.get_user_settings(user_id)
    steps = s.steps if s.steps is not None else ctx.config.default_steps
    cfg = s.cfg if s.cfg is not None else ctx.config.default_cfg
    model = s.model or ctx.config.default_checkpoint
    lora = f"{s.lora} ({s.lora_strength:.2f})" if s.lora else "none"
    text = (
        "Your default settings (inline flags override these):\n"
        f"• Aspect ratio: {s.ar}\n"
        f"• Steps: {steps}\n"
        f"• CFG: {cfg}\n"
        f"• Batch (--n): {s.n}\n"
        f"• Img2img strength: {s.strength:.2f}\n"
        f"• Model: {model}\n"
        f"• LoRA: {lora}"
    )
    ar_buttons = [
        InlineKeyboardButton(
            f"✓ {ar}" if ar == s.ar else ar,
            callback_data=f"set:ar:{ar}",
        )
        for ar in ("1:1", "4:3", "3:4", "16:9", "9:16")
    ]
    batch_buttons = [
        InlineKeyboardButton(
            f"✓ n={n}" if n == s.n else f"n={n}",
            callback_data=f"set:n:{n}",
        )
        for n in range(1, min(ctx.config.max_batch, 4) + 1)
    ]
    step_buttons = [
        InlineKeyboardButton(
            "✓ Auto" if s.steps is None else "Auto",
            callback_data="set:steps:auto",
        ),
        *[
            InlineKeyboardButton(
                f"✓ {st}" if s.steps == st else str(st),
                callback_data=f"set:steps:{st}",
            )
            for st in (15, 25, 35)
        ],
    ]
    strength_buttons = [
        InlineKeyboardButton(
            f"✓ str={v}" if abs(v - s.strength) < 0.01 else f"str={v}",
            callback_data=f"set:strength:{v}",
        )
        for v in (0.4, 0.55, 0.65, 0.8)
    ]
    extra_buttons = [
        InlineKeyboardButton("Model", callback_data="menu:model"),
        InlineKeyboardButton("LoRA", callback_data="menu:lora"),
        InlineKeyboardButton("Reset", callback_data="set:reset:1"),
    ]
    kb = InlineKeyboardMarkup(
        [ar_buttons, batch_buttons, step_buttons, strength_buttons, extra_buttons]
    )
    return text, kb


async def cmd_id(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _valid_update(update):
        return
    uid = update.effective_user.id
    await update.message.reply_text(f"Your Telegram user ID is {uid}")


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _valid_update(update):
        return
    ctx = _get_ctx(context)
    uid = update.effective_user.id
    if not ctx.is_authorized(uid):
        await update.message.reply_text(
            f"You are not authorised yet.\nYour Telegram user ID is {uid}.\n"
            "Ask an admin to run /allow with this ID."
        )
        return
    if not ctx.store.has_accepted_rules(uid):
        await update.message.reply_text(RULES_TEXT, reply_markup=rules_keyboard())
        return
    await update.message.reply_text(HELP_TEXT)


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _valid_update(update):
        return
    ctx = _get_ctx(context)
    uid = update.effective_user.id
    if not ctx.is_authorized(uid):
        await update.message.reply_text(f"Not authorised. Your Telegram user ID is {uid}.")
        return
    await update.message.reply_text(HELP_TEXT)


async def cmd_settings(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _valid_update(update):
        return
    ctx = _get_ctx(context)
    uid = update.effective_user.id
    if not ctx.is_authorized(uid):
        await update.message.reply_text(f"Not authorised. Your Telegram user ID is {uid}.")
        return
    text, kb = settings_text_and_keyboard(ctx, uid)
    await update.message.reply_text(text, reply_markup=kb)


async def cmd_model(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _valid_update(update):
        return
    ctx = _get_ctx(context)
    uid = update.effective_user.id
    if not ctx.is_authorized(uid):
        await update.message.reply_text(f"Not authorised. Your Telegram user ID is {uid}.")
        return
    try:
        ckpts = await ctx.comfy.list_checkpoints()
    except ComfyUnreachableError:
        await update.message.reply_text("ComfyUI is not responding right now. Please try again shortly.")
        return
    if not ckpts:
        await update.message.reply_text("No checkpoints found in storage yet.")
        return
    current = ctx.store.get_user_settings(uid).model or ctx.config.default_checkpoint
    shown = ckpts[:20]
    ctx.picker_checkpoints[uid] = shown
    rows = [
        [
            InlineKeyboardButton(
                f"✓ {format_model_label(name)}" if name == current else format_model_label(name),
                callback_data=f"model:{i}",
            )
        ]
        for i, name in enumerate(shown)
    ]
    await update.message.reply_text(
        f"Available models (current: {format_model_label(current)}):",
        reply_markup=InlineKeyboardMarkup(rows),
    )


async def cmd_lora(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _valid_update(update):
        return
    ctx = _get_ctx(context)
    uid = update.effective_user.id
    if not ctx.is_authorized(uid):
        await update.message.reply_text(f"Not authorised. Your Telegram user ID is {uid}.")
        return
    try:
        loras = await ctx.comfy.list_loras()
    except ComfyUnreachableError:
        await update.message.reply_text("ComfyUI is not responding right now. Please try again shortly.")
        return
    current = ctx.store.get_user_settings(uid).lora
    shown = loras[:20]
    ctx.picker_loras[uid] = shown
    rows = [[InlineKeyboardButton("✓ None" if not current else "None", callback_data="lora:none")]]
    for i, name in enumerate(shown):
        rows.append(
            [
                InlineKeyboardButton(
                    f"✓ {name}" if name == current else name,
                    callback_data=f"lora:{i}",
                )
            ]
        )
    msg = (
        f"Available LoRAs (current: {current or 'none'}):"
        if loras
        else "No LoRAs found in Drive (MyDrive/tg-project-yellow/models/loras/)."
    )
    await update.message.reply_text(msg, reply_markup=InlineKeyboardMarkup(rows))


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _valid_update(update):
        return
    ctx = _get_ctx(context)
    uid = update.effective_user.id
    if not ctx.is_authorized(uid):
        await update.message.reply_text(f"Not authorised. Your Telegram user ID is {uid}.")
        return
    active = ctx.queue.active_job
    pending = ctx.queue.pending_count
    mode = ctx.store.get_global_mode()
    comfy_status = "online"
    try:
        await ctx.comfy.health()
    except ComfyUnreachableError:
        comfy_status = "unreachable"
    active_str = f"running ({active.kind})" if active else "idle"
    await update.message.reply_text(
        f"Status:\n• ComfyUI: {comfy_status}\n• Mode: {mode}\n"
        f"• Active job: {active_str}\n• Pending jobs: {pending}\n"
        f"• Aspect ratios: {', '.join(ASPECT_RATIOS_1024)}"
    )


async def cmd_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _valid_update(update):
        return
    ctx = _get_ctx(context)
    uid = update.effective_user.id
    if not ctx.is_authorized(uid):
        return
    removed = ctx.queue.cancel_user_pending(uid)
    if removed:
        await update.message.reply_text(f"Cancelled {removed} pending job(s).")
    else:
        await update.message.reply_text("You have no pending jobs to cancel.")
