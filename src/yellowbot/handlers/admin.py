"""Admin commands: /allow, /revoke, /users, /mode, /stop."""

from __future__ import annotations

from telegram import Update
from telegram.ext import ContextTypes

from ..config import MODES
from ..context import BotContext


def _get_ctx(context: ContextTypes.DEFAULT_TYPE) -> BotContext:
    return context.application.bot_data["ctx"]


async def _require_admin(update: Update, ctx: BotContext) -> bool:
    if update.effective_user is None or update.message is None:
        return False
    uid = update.effective_user.id
    if not ctx.store.is_admin(uid):
        await update.message.reply_text("Admin only.")
        return False
    return True


async def cmd_allow(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = _get_ctx(context)
    if not await _require_admin(update, ctx):
        return
    if not context.args:
        await update.message.reply_text("Usage: /allow <telegram_user_id> [note]")
        return
    try:
        target_id = int(context.args[0])
    except ValueError:
        await update.message.reply_text("User ID must be an integer.")
        return
    if target_id <= 0:
        await update.message.reply_text("User ID must be a positive integer.")
        return
    note = " ".join(context.args[1:]) if len(context.args) > 1 else ""
    ctx.store.allow_user(target_id, added_by=update.effective_user.id, note=note)
    await update.message.reply_text(f"Allowed user {target_id}.")


async def cmd_revoke(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = _get_ctx(context)
    if not await _require_admin(update, ctx):
        return
    if not context.args:
        await update.message.reply_text("Usage: /revoke <telegram_user_id>")
        return
    try:
        target_id = int(context.args[0])
    except ValueError:
        await update.message.reply_text("User ID must be an integer.")
        return
    if target_id <= 0:
        await update.message.reply_text("User ID must be a positive integer.")
        return
    if ctx.store.revoke_user(target_id):
        cancelled = ctx.queue.cancel_user_pending(target_id)
        suffix = f" (cancelled {cancelled} pending job(s))" if cancelled else ""
        await update.message.reply_text(f"Revoked user {target_id}{suffix}.")
    else:
        await update.message.reply_text(
            f"Could not revoke {target_id} (either not listed or an admin)."
        )


async def cmd_users(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = _get_ctx(context)
    if not await _require_admin(update, ctx):
        return
    users = ctx.store.list_users()
    lines = ["Allowed users:"]
    for u in users:
        role = " (admin)" if ctx.store.is_admin(u.user_id) else ""
        accepted = "✓ rules" if u.accepted_rules else "pending rules"
        note = f" — {u.note}" if u.note else ""
        lines.append(f"• {u.user_id}{role} [{accepted}]{note}")

    chunk: list[str] = []
    size = 0
    for line in lines:
        if chunk and size + len(line) + 1 > 3800:
            await update.message.reply_text("\n".join(chunk))
            chunk = []
            size = 0
        chunk.append(line)
        size += len(line) + 1
    if chunk:
        await update.message.reply_text("\n".join(chunk))


async def cmd_mode(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = _get_ctx(context)
    if not await _require_admin(update, ctx):
        return
    if not context.args:
        await update.message.reply_text(
            f"Current mode: {ctx.store.get_global_mode()}\nUsage: /mode adult | sfw"
        )
        return
    requested = context.args[0].lower()
    if requested not in MODES:
        await update.message.reply_text("Usage: /mode adult | sfw")
        return
    mode = ctx.store.set_global_mode(requested)
    await update.message.reply_text(f"Global mode set to: {mode}")


async def cmd_stop(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ctx = _get_ctx(context)
    if not await _require_admin(update, ctx):
        return
    await update.message.reply_text("Shutting down bot cleanly…")
    ctx.stop_event.set()
    context.application.stop_running()
