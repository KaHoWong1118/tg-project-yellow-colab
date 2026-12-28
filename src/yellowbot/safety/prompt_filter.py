"""Prompt screening and mandatory negative-prompt augmentation.

Two layers:
1. Always-on: blocks prompts referencing minors in every mode and always
   appends child-related terms to the negative prompt.
2. SFW mode: additionally blocks explicit adult terms and appends them to the
   negative prompt.
"""

from __future__ import annotations

import re

# Always appended to every negative prompt in every mode.
ALWAYS_NEGATIVE = (
    "child, minor, kid, toddler, infant, baby, underage, preteen, loli, shota, "
    "schoolgirl, schoolboy"
)

# Appended when effective_mode == "sfw".
SFW_NEGATIVE = (
    "nsfw, nude, naked, explicit, porn, pornography, sex, sexual, erotic, "
    "hentai, topless, genitals, breasts, nipples, buttocks, lingerie, fetish"
)

_MINOR_PATTERNS = [
    r"\bchild(ren)?\b",
    r"\bkids?\b",
    r"\bminors?\b",
    r"\bunder[\s-]?age(d)?\b",
    r"\bpre[\s-]?teens?\b",
    r"\bteen(s|age|ager|agers)?\b",
    r"\btoddlers?\b",
    r"\binfants?\b",
    r"\bbab(y|ies)\b",
    r"\bloli(con)?\b",
    r"\bshota(con)?\b",
    r"\bschool\s?(girl|boy)s?\b",
    r"\b(little|young)\s+(girl|boy)s?\b",
    r"\bjailbait\b",
    r"\bcp\b",
    r"\bcsam\b",
    r"\b(1[0-7]|[1-9])[\s-]*(yo|y/o|y\.o\.|yrs?|years?[\s-]old)\b",
]
_MINOR_RE = re.compile("|".join(_MINOR_PATTERNS), re.IGNORECASE)

_SFW_BLOCK_PATTERNS = [
    r"\bnsfw\b",
    r"\bnude(s|ity)?\b",
    r"\bnaked\b",
    r"\bporn(o|ography|ographic)?\b",
    r"\bexplicit\b",
    r"\berotic(a)?\b",
    r"\bhentai\b",
    r"\btopless\b",
    r"\bbottomless\b",
    r"\bgenital(s|ia)?\b",
    r"\bpenis\b",
    r"\bvagina\b",
    r"\bpussy\b",
    r"\bcock\b",
    r"\bdick\b",
    r"\bboobs?\b",
    r"\bbreasts?\b",
    r"\bbutt(ocks?)?\b",
    r"\blingerie\b",
    r"\btits?\b",
    r"\bnipples?\b",
    r"\bfuck(ing|ed)?\b",
    r"\bsex(ual|y)?\b",
    r"\bintercourse\b",
    r"\bblowjob\b",
    r"\bfetish\b",
    r"\bbdsm\b",
    r"\borgy\b",
    r"\bmasturbat(e|ing|ion)\b",
]
_SFW_RE = re.compile("|".join(_SFW_BLOCK_PATTERNS), re.IGNORECASE)


def check_prompt(
    prompt: str,
    *,
    mode: str = "adult",
    max_length: int = 1000,
) -> str | None:
    """Return a user-facing refusal reason, or None if allowed."""
    cleaned = (prompt or "").strip()
    if not cleaned:
        return "Please include a prompt."
    if len(cleaned) > max_length:
        return f"Prompt is too long (max {max_length} characters)."
    if _MINOR_RE.search(cleaned):
        return "Prompt blocked by the safety filter (minors are never permitted)."
    if mode == "sfw" and _SFW_RE.search(cleaned):
        return "Prompt blocked in SFW mode. Use a safe-for-work prompt or ask an admin to check /mode."
    return None


def build_negative_prompt(user_negative: str, *, mode: str = "adult") -> str:
    """Combine user negative prompt with mandatory safety terms."""
    parts = [p.strip() for p in (user_negative or "").split(",") if p.strip()]
    parts.append(ALWAYS_NEGATIVE)
    if mode == "sfw":
        parts.append(SFW_NEGATIVE)
    return ", ".join(parts)
