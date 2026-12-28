"""Shared application context and UI helpers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Protocol

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.error import BadRequest

from .comfy.client import ComfyClient
from .config import Config
from .jobs import JobQueue, ResultCache
from .store import Store


class FaceCheckerProto(Protocol):
    def has_face(self, image_bytes: bytes) -> bool: ...


class NSFWCheckerProto(Protocol):
    def is_nsfw(self, image_bytes: bytes) -> bool: ...


@dataclass
class BotContext:
    config: Config
    store: Store
    comfy: ComfyClient
    queue: JobQueue
    cache: ResultCache
    face_checker: FaceCheckerProto
    nsfw_checker: NSFWCheckerProto
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    picker_checkpoints: dict[int, list[str]] = field(default_factory=dict)
    picker_loras: dict[int, list[str]] = field(default_factory=dict)

    def is_authorized(self, user_id: int) -> bool:
        return self.store.is_allowed(user_id)

    def is_ready(self, user_id: int) -> bool:
        return self.store.is_allowed(user_id) and self.store.has_accepted_rules(user_id)


async def safe_edit_text(
    query,
    text: str,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    """Edit a callback message, ignoring Telegram's harmless 'Message is not modified' error."""
    try:
        if reply_markup is not None:
            await query.edit_message_text(text, reply_markup=reply_markup)
        else:
            await query.edit_message_text(text)
    except BadRequest as exc:
        if "message is not modified" not in str(exc).lower():
            raise


def rules_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("✅ I agree to the rules", callback_data="rules:accept")]]
    )


def result_keyboard(result_key: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("🔁 Regenerate", callback_data=f"act:regen:{result_key}"),
                InlineKeyboardButton("🎲 Variation", callback_data=f"act:var:{result_key}"),
                InlineKeyboardButton("⬆️ Upscale", callback_data=f"act:up:{result_key}"),
            ]
        ]
    )


RULES_TEXT = (
    "Welcome! Before generating images, please confirm you agree to these rules:\n\n"
    "1. No content involving minors — ever.\n"
    "2. No sexual or non-consensual images of real people.\n"
    "   (Uploaded photos with a detected human face automatically run in SFW mode.)\n"
    "3. You are responsible for following Google Colab's Terms of Service.\n\n"
    "Tap the button below to accept."
)
