"""Job model, per-user queue limits, cancellation, and LRU result cache."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Literal

JobKind = Literal["txt2img", "img2img", "variation", "upscale"]


@dataclass
class Job:
    chat_id: int
    reply_to: int
    user_id: int
    kind: JobKind
    prompt: str
    negative: str
    width: int
    height: int
    steps: int
    cfg: float
    seed: int
    batch_size: int
    checkpoint: str
    effective_mode: str  # "adult" or "sfw"
    lora: str | None = None
    lora_strength: float = 0.8
    strength: float = 0.65
    input_image_bytes: bytes | None = None
    source_image_bytes: bytes | None = None
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    created_at: float = field(default_factory=time.monotonic)
    cancelled: bool = False
    face_downgraded: bool = False
    compare_label: str | None = None


class ResultCache:
    """Bounded LRU cache storing metadata and last image bytes for inline buttons."""

    def __init__(self, max_size: int = 200) -> None:
        self.max_size = max_size
        self._items: OrderedDict[str, tuple[Job, bytes]] = OrderedDict()

    def put(self, key: str, job: Job, image_bytes: bytes) -> None:
        if key in self._items:
            self._items.move_to_end(key)
        self._items[key] = (job, image_bytes)
        while len(self._items) > self.max_size:
            self._items.popitem(last=False)

    def get(self, key: str) -> tuple[Job, bytes] | None:
        item = self._items.get(key)
        if item is None:
            return None
        self._items.move_to_end(key)
        return item


class QueueFullError(RuntimeError):
    pass


class UserLimitError(RuntimeError):
    pass


class CooldownError(RuntimeError):
    def __init__(self, wait_seconds: float) -> None:
        super().__init__(f"Please wait {wait_seconds:.0f}s before sending another request.")
        self.wait_seconds = wait_seconds


class JobQueue:
    """Single-worker async queue with per-user pending limit, cooldown, and /cancel."""

    def __init__(
        self,
        *,
        max_size: int = 0,
        max_pending_per_user: int = 0,
        cooldown_seconds: float = 0.0,
    ) -> None:
        self.max_size = max_size
        self.max_pending_per_user = max_pending_per_user
        self.cooldown_seconds = cooldown_seconds
        self._queue: asyncio.Queue[Job] = asyncio.Queue()
        self._pending: list[Job] = []
        self._active: Job | None = None
        self._last_submit: dict[int, float] = {}

    def submit(
        self,
        job: Job,
        *,
        bypass_cooldown: bool = False,
        bypass_user_limit: bool = False,
    ) -> int:
        now = time.monotonic()
        if not bypass_cooldown and self.cooldown_seconds > 0:
            last = self._last_submit.get(job.user_id)
            if last is not None and now - last < self.cooldown_seconds:
                raise CooldownError(self.cooldown_seconds - (now - last))

        if not bypass_user_limit and self.max_pending_per_user > 0:
            user_pending = sum(
                1 for j in self._pending if j.user_id == job.user_id and not j.cancelled
            )
            if user_pending >= self.max_pending_per_user:
                raise UserLimitError(
                    f"You already have {user_pending} pending job(s). "
                    "Wait for one to finish or use /cancel."
                )

        if self.max_size > 0 and self.pending_count >= self.max_size:
            raise QueueFullError("The queue is full. Please try again in a moment.")

        self._pending.append(job)
        self._queue.put_nowait(job)
        self._last_submit[job.user_id] = now
        return self.pending_count

    async def next_job(self) -> Job:
        while True:
            job = await self._queue.get()
            if job in self._pending:
                self._pending.remove(job)
            if job.cancelled:
                self._queue.task_done()
                continue
            self._active = job
            return job

    def mark_done(self) -> None:
        self._active = None
        self._queue.task_done()

    def cancel_user_pending(self, user_id: int) -> int:
        count = 0
        for job in self._pending:
            if job.user_id == user_id and not job.cancelled:
                job.cancelled = True
                count += 1
        return count

    @property
    def active_job(self) -> Job | None:
        return self._active

    @property
    def pending_count(self) -> int:
        return sum(1 for j in self._pending if not j.cancelled)
