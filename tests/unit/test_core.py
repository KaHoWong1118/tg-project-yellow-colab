"""Unit tests for config, store, flags, prompt filter, workflows, model resolver, and job queue."""

from __future__ import annotations

import pytest

from yellowbot.comfy.models import resolve_model_name
from yellowbot.comfy.workflows import (
    build_img2img_workflow,
    build_txt2img_workflow,
    build_upscale_workflow,
    validate_workflow,
)
from yellowbot.config import Config, ConfigError, parse_id_list
from yellowbot.flags import FlagError, parse_prompt_flags, resolve_dimensions
from yellowbot.jobs import CooldownError, Job, JobQueue, QueueFullError, ResultCache, UserLimitError
from yellowbot.safety.prompt_filter import build_negative_prompt, check_prompt
from yellowbot.store import Store


# ---------------------------------------------------------------- config
def test_parse_id_list():
    assert parse_id_list("123, 456;789") == frozenset({123, 456, 789})
    assert parse_id_list("") == frozenset()
    with pytest.raises(ConfigError):
        parse_id_list("123, abc")


def test_config_from_env_validation():
    with pytest.raises(ConfigError, match="TELEGRAM_BOT_TOKEN"):
        Config.from_env({"ADMIN_USER_IDS": "1"})
    with pytest.raises(ConfigError, match="looks wrong"):
        Config.from_env({"TELEGRAM_BOT_TOKEN": "badtoken", "ADMIN_USER_IDS": "1"})
    with pytest.raises(ConfigError, match="ADMIN_USER_IDS"):
        Config.from_env({"TELEGRAM_BOT_TOKEN": "123:abc"})
    with pytest.raises(ConfigError, match="DEFAULT_MODE"):
        Config.from_env(
            {"TELEGRAM_BOT_TOKEN": "123:abc", "ADMIN_USER_IDS": "1", "DEFAULT_MODE": "other"}
        )
    with pytest.raises(ConfigError, match="multiple of 64"):
        Config.from_env(
            {"TELEGRAM_BOT_TOKEN": "123:abc", "ADMIN_USER_IDS": "1", "BASE_RESOLUTION": "500"}
        )
    cfg = Config.from_env(
        {
            "TELEGRAM_BOT_TOKEN": "123:abc",
            "ADMIN_USER_IDS": "1, 2",
            "DEFAULT_MODE": "sfw",
            "BASE_RESOLUTION": "512",
        }
    )
    assert cfg.admin_ids == frozenset({1, 2})
    assert cfg.default_mode == "sfw"
    assert cfg.base_resolution == 512


# ---------------------------------------------------------------- store
def test_store_persistence_and_allowlist(tmp_path):
    store = Store(tmp_path, frozenset({1}), default_mode="adult")
    assert store.is_admin(1)
    assert store.is_allowed(1)
    assert not store.is_allowed(2)
    assert not store.has_accepted_rules(1)

    store.accept_rules(1)
    store.allow_user(2, added_by=1, note="supervisor")
    store.set_global_mode("sfw")
    store.update_user_settings(2, ar="16:9", steps=30, n=2, lora="style.safetensors")

    # Reload from disk to verify atomic persistence.
    reloaded = Store(tmp_path, frozenset({1}), default_mode="adult")
    assert reloaded.has_accepted_rules(1)
    assert reloaded.is_allowed(2)
    assert reloaded.get_global_mode() == "sfw"
    s2 = reloaded.get_user_settings(2)
    assert (s2.ar, s2.steps, s2.n, s2.lora) == ("16:9", 30, 2, "style.safetensors")

    assert not reloaded.revoke_user(1)  # cannot revoke admin
    assert reloaded.revoke_user(2)
    assert not reloaded.is_allowed(2)


# ---------------------------------------------------------------- flags
def test_parse_prompt_flags_full():
    parsed = parse_prompt_flags(
        'a castle at dusk --ar 16:9 --steps 30 --cfg 7.5 --seed 42 --n 2 '
        '--no "blurry, text" --strength 0.6 --model sdxl --lora detail:0.7'
    )
    assert parsed.prompt == "a castle at dusk"
    assert parsed.ar == "16:9"
    assert parsed.steps == 30
    assert parsed.cfg == 7.5
    assert parsed.seed == 42
    assert parsed.n == 2
    assert parsed.negative == "blurry, text"
    assert parsed.strength == 0.6
    assert parsed.model == "sdxl"
    assert parsed.lora == "detail"
    assert parsed.lora_strength == 0.7


@pytest.mark.parametrize(
    "bad",
    [
        "cat --ar 5:4",
        "cat --steps 999",
        "cat --steps abc",
        "cat --cfg 99",
        "cat --n 5",
        "cat --seed -1",
        "cat --strength 0.01",
        "cat --lora :0.5",
        "cat --lora foo:9.0",
        "cat --ar",
    ],
)
def test_parse_prompt_flags_errors(bad):
    with pytest.raises(FlagError):
        parse_prompt_flags(bad, max_steps=60, max_batch=4)


def test_resolve_dimensions():
    assert resolve_dimensions("16:9", 1024) == (1344, 768)
    w, h = resolve_dimensions("16:9", 512)
    assert w % 64 == 0 and h % 64 == 0 and w > h
    with pytest.raises(FlagError):
        resolve_dimensions("7:3", 1024)


# ---------------------------------------------------------------- safety
def test_prompt_filter_modes():
    assert check_prompt("a red fox in snow", mode="adult") is None
    assert check_prompt("a red fox in snow", mode="sfw") is None
    assert check_prompt("   ", mode="adult") is not None
    assert check_prompt("x" * 2000, mode="adult", max_length=1000) is not None

    # Always blocked in every mode
    for p in ["a child on a swing", "loli anime", "16yo girl", "schoolgirl outfit", "little boy"]:
        assert check_prompt(p, mode="adult") is not None, p
        assert check_prompt(p, mode="sfw") is not None, p

    # Explicit terms blocked only in SFW mode
    assert check_prompt("artistic nude portrait", mode="sfw") is not None
    assert check_prompt("artistic nude portrait", mode="adult") is None

    neg_adult = build_negative_prompt("blurry", mode="adult")
    assert "blurry" in neg_adult and "child" in neg_adult and "nsfw" not in neg_adult
    neg_sfw = build_negative_prompt("blurry", mode="sfw")
    assert "blurry" in neg_sfw and "child" in neg_sfw and "nsfw" in neg_sfw


# ---------------------------------------------------------------- workflows & models
def test_workflows_valid():
    wf1 = build_txt2img_workflow(
        prompt="cat", negative="bad", checkpoint="m.safetensors",
        width=1024, height=1024, steps=20, cfg=7.0, seed=1, batch_size=2,
        lora="l.safetensors", lora_strength=0.7,
    )
    assert validate_workflow(wf1) == []
    assert "10" in wf1  # LoraLoader attached

    wf2 = build_img2img_workflow(
        image_filename="in.png", prompt="cat", negative="bad",
        checkpoint="m.safetensors", steps=20, cfg=7.0, seed=1,
        denoise=0.6, batch_size=2,
    )
    assert validate_workflow(wf2) == []
    assert "13" in wf2  # RepeatLatentBatch attached for batch>1

    wf3 = build_upscale_workflow(image_filename="in.png")
    assert validate_workflow(wf3) == []


def test_resolve_model_name():
    avail = ["sd_xl_base_1.0.safetensors", "AnimeStyle_v2.safetensors"]
    assert resolve_model_name("sd_xl_base_1.0.safetensors", avail) == "sd_xl_base_1.0.safetensors"
    assert resolve_model_name("animestyle_v2", avail) == "AnimeStyle_v2.safetensors"
    assert resolve_model_name("base_1.0", avail) == "sd_xl_base_1.0.safetensors"
    assert resolve_model_name("missing", avail) is None


# ---------------------------------------------------------------- queue & cache
def _job(user_id: int = 1) -> Job:
    return Job(
        chat_id=10, reply_to=1, user_id=user_id, kind="txt2img",
        prompt="cat", negative="", width=512, height=512,
        steps=10, cfg=7.0, seed=1, batch_size=1,
        checkpoint="m.safetensors", effective_mode="adult",
    )


async def test_queue_limits_cooldown_and_cancel():
    q = JobQueue(max_size=3, max_pending_per_user=2, cooldown_seconds=10.0)
    assert q.submit(_job(1)) == 1
    with pytest.raises(CooldownError):
        q.submit(_job(1))
    assert q.submit(_job(1), bypass_cooldown=True) == 2
    with pytest.raises(UserLimitError):
        q.submit(_job(1), bypass_cooldown=True)
    assert q.submit(_job(2)) == 3
    with pytest.raises(QueueFullError):
        q.submit(_job(3))

    assert q.cancel_user_pending(1) == 2
    j = await q.next_job()
    assert j.user_id == 2
    q.mark_done()


def test_result_cache_lru():
    cache = ResultCache(max_size=2)
    cache.put("a", _job(), b"1")
    cache.put("b", _job(), b"2")
    assert cache.get("a") is not None  # touch a
    cache.put("c", _job(), b"3")  # evicts b
    assert cache.get("b") is None
    assert cache.get("a") is not None
    assert cache.get("c") is not None
