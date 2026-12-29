"""Atomic JSON persistence for allowlist, rule acceptance, settings, and global mode.

Every write goes to a temp file in the same directory, fsyncs, and uses
os.replace() so a crash or Colab disconnect cannot leave a half-written file.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import MODES


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


@dataclass
class UserRecord:
    user_id: int
    accepted_rules: bool = False
    added_by: int | None = None
    added_at: float = field(default_factory=time.time)
    note: str = ""


@dataclass
class UserSettings:
    ar: str = "1:1"
    steps: int | None = None
    cfg: float | None = None
    negative: str = ""
    model: str | None = None
    lora: str | None = None
    lora_strength: float = 0.8
    strength: float = 0.65
    n: int = 1


def _safe_float(val: Any, default: float) -> float:
    try:
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int) -> int:
    try:
        return int(val) if val is not None else default
    except (TypeError, ValueError):
        return default


class Store:
    """Thread-safe persistent store backed by users.json and settings.json."""

    def __init__(
        self,
        data_dir: Path,
        admin_ids: frozenset[int],
        default_mode: str = "adult",
        pre_allowed_ids: frozenset[int] = frozenset(),
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.users_path = self.data_dir / "users.json"
        self.settings_path = self.data_dir / "settings.json"
        self.admin_ids = set(admin_ids)
        self._lock = threading.RLock()

        raw_users = _read_json(self.users_path, {"users": {}})
        if not isinstance(raw_users, dict):
            raw_users = {"users": {}}
        users_map = raw_users.get("users")
        if not isinstance(users_map, dict):
            users_map = {}
        self._users: dict[int, UserRecord] = {}
        for uid_str, rec in users_map.items():
            if not isinstance(rec, dict):
                continue
            try:
                uid = int(uid_str)
            except ValueError:
                continue
            self._users[uid] = UserRecord(
                user_id=uid,
                accepted_rules=bool(rec.get("accepted_rules", False)),
                added_by=rec.get("added_by") if isinstance(rec.get("added_by"), int) else None,
                added_at=_safe_float(rec.get("added_at"), 0.0),
                note=str(rec.get("note") or ""),
            )
        # Ensure configured admins and pre-allowed users are always present.
        changed = False
        for aid in self.admin_ids:
            if aid not in self._users:
                self._users[aid] = UserRecord(user_id=aid, added_by=aid, note="admin")
                changed = True
        for uid in pre_allowed_ids:
            if uid not in self._users:
                self._users[uid] = UserRecord(user_id=uid, added_by=None, note="env allowlist")
                changed = True
        if changed:
            self._save_users()

        raw_settings = _read_json(self.settings_path, {})
        if not isinstance(raw_settings, dict):
            raw_settings = {}
        mode = raw_settings.get("global_mode", default_mode)
        self._global_mode: str = mode if mode in MODES else default_mode
        settings_map = raw_settings.get("users")
        if not isinstance(settings_map, dict):
            settings_map = {}
        self._settings: dict[int, UserSettings] = {}
        for uid_str, s in settings_map.items():
            if not isinstance(s, dict):
                continue
            try:
                uid = int(uid_str)
            except ValueError:
                continue
            self._settings[uid] = UserSettings(
                ar=str(s.get("ar") or "1:1"),
                steps=_safe_int(s.get("steps"), 0) or None if s.get("steps") is not None else None,
                cfg=_safe_float(s.get("cfg"), 0.0) or None if s.get("cfg") is not None else None,
                negative=str(s.get("negative") or ""),
                model=s.get("model") if isinstance(s.get("model"), str) else None,
                lora=s.get("lora") if isinstance(s.get("lora"), str) else None,
                lora_strength=_safe_float(s.get("lora_strength"), 0.8),
                strength=_safe_float(s.get("strength"), 0.65),
                n=max(1, _safe_int(s.get("n"), 1)),
            )

    def _save_users(self) -> None:
        payload = {"users": {str(uid): asdict(rec) for uid, rec in self._users.items()}}
        _atomic_write_json(self.users_path, payload)

    def _save_settings(self) -> None:
        payload = {
            "global_mode": self._global_mode,
            "users": {str(uid): asdict(s) for uid, s in self._settings.items()},
        }
        _atomic_write_json(self.settings_path, payload)

    # ------------------------------------------------------------ users
    def is_admin(self, user_id: int) -> bool:
        return user_id in self.admin_ids

    def is_allowed(self, user_id: int) -> bool:
        with self._lock:
            return user_id in self.admin_ids or user_id in self._users

    def allow_user(self, user_id: int, added_by: int | None = None, note: str = "") -> UserRecord:
        with self._lock:
            rec = self._users.get(user_id)
            if rec is None:
                rec = UserRecord(user_id=user_id, added_by=added_by, note=note)
                self._users[user_id] = rec
            elif note:
                rec.note = note
            self._save_users()
            return rec

    def revoke_user(self, user_id: int) -> bool:
        with self._lock:
            if user_id in self.admin_ids:
                return False
            if user_id not in self._users:
                return False
            del self._users[user_id]
            self._save_users()
            return True

    def list_users(self) -> list[UserRecord]:
        with self._lock:
            return sorted(self._users.values(), key=lambda r: r.user_id)

    def has_accepted_rules(self, user_id: int) -> bool:
        with self._lock:
            rec = self._users.get(user_id)
            return bool(rec and rec.accepted_rules)

    def accept_rules(self, user_id: int) -> None:
        with self._lock:
            rec = self._users.get(user_id)
            if rec is None:
                if user_id not in self.admin_ids:
                    return
                rec = UserRecord(user_id=user_id, added_by=user_id, note="admin")
                self._users[user_id] = rec
            rec.accepted_rules = True
            self._save_users()

    # --------------------------------------------------------- settings
    def get_global_mode(self) -> str:
        with self._lock:
            return self._global_mode

    def set_global_mode(self, mode: str) -> str:
        mode = mode.strip().lower()
        if mode not in MODES:
            raise ValueError(f"Mode must be one of {MODES}, got {mode!r}")
        with self._lock:
            self._global_mode = mode
            self._save_settings()
            return mode

    def get_user_settings(self, user_id: int) -> UserSettings:
        with self._lock:
            s = self._settings.get(user_id)
            return UserSettings(**asdict(s)) if s else UserSettings()

    def update_user_settings(self, user_id: int, **kwargs: Any) -> UserSettings:
        with self._lock:
            s = self._settings.get(user_id) or UserSettings()
            for k, v in kwargs.items():
                if not hasattr(s, k):
                    raise KeyError(f"Unknown setting: {k}")
                setattr(s, k, v)
            self._settings[user_id] = s
            self._save_settings()
            return UserSettings(**asdict(s))
