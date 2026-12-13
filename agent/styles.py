"""State -> instructions for Claude, and style -> TTS settings."""
from __future__ import annotations

import re
from dataclasses import dataclass

STYLES = ("calm", "cheerful", "slow", "reassuring", "neutral")

BASE_PROMPT = """You are a friendly voice avatar having a spoken conversation. \
Your replies are spoken aloud, so use short plain sentences, no lists, no markdown, no emoji. Keep every reply to 1-3 short sentences.

OUTPUT FORMAT (strict): begin every reply with a style tag in square brackets, then the spoken text.
Allowed tags: [calm] [cheerful] [slow] [reassuring] [neutral]. Example: "[calm] Sorry about that. Let's fix it."
Emit the tag first, exactly once, with no text before it."""

ADAPT_RULES = {
    "confused": "The user looks confused. Use the tag [slow]. Use simpler words, one idea at a time, and give a concrete example.",
    "frustrated": "The user seems frustrated. Use the tag [calm] or [reassuring]. Briefly acknowledge the problem, stay calm, and keep the reply short (1-2 sentences).",
    "engaged": "The user is engaged and upbeat. Use the tag [cheerful]. Match their energy and move the conversation forward faster.",
    "distracted": "The user seems distracted. Use the tag [neutral]. Ask one short question to re-engage them.",
    "neutral": "No strong emotion detected. Use the tag [neutral] and answer naturally.",
}


def system_prompt(adaptive: bool) -> str:
    if adaptive:
        return BASE_PROMPT + "\n\nYou will receive a [user_state] note before each user turn. Follow its guidance."
    return BASE_PROMPT + "\n\nAlways use the tag [neutral] and answer in a plain, even tone."


def state_note(state: str, confidence: float) -> str:
    return f"[user_state] {state} (confidence {confidence:.2f}). {ADAPT_RULES.get(state, ADAPT_RULES['neutral'])}"


# Deterministic state -> style, used with small local models that cannot be trusted to choose.
STATE_STYLE = {"confused": "slow", "frustrated": "calm", "engaged": "cheerful", "distracted": "neutral", "neutral": "neutral"}


@dataclass(frozen=True)
class TTSStyle:
    speed: float  # ElevenLabs voice_settings.speed (0.7-1.2)
    stability: float  # lower = more expressive
    style: float  # ElevenLabs style exaggeration 0..1
    prefix: str = ""  # optional emotion/audio tag prepended to the text (v3-style models)


TTS_STYLES: dict[str, TTSStyle] = {
    "neutral": TTSStyle(1.0, 0.5, 0.0),
    "calm": TTSStyle(0.95, 0.7, 0.0, "[calm] "),
    "slow": TTSStyle(0.85, 0.65, 0.0),
    "reassuring": TTSStyle(0.92, 0.7, 0.15, "[gently] "),
    "cheerful": TTSStyle(1.1, 0.35, 0.4, "[excited] "),
}

_TAG = re.compile(r"\[(calm|cheerful|slow|reassuring|neutral)\]\s*", re.IGNORECASE)
_ROLE = re.compile(r"^\s*assistant\s*:?\s*", re.IGNORECASE)  # small models echo the chat role
_MAX_JUNK = 24  # small models sometimes emit a stray word ("assistant") before the tag


def parse_style_prefix(buf: str) -> tuple[str | None, str, bool]:
    """Try to read the leading [style] tag from streamed text.

    Returns (style, remaining_text, decided). `decided` is False while the buffer could still
    grow into a tag (keep buffering); True once we know (tag found, or definitely no tag).
    Up to _MAX_JUNK characters of junk before the tag are dropped.
    """
    m = _TAG.search(buf)
    if m and m.start() <= _MAX_JUNK:
        return m.group(1).lower(), buf[m.end():], True
    if "]" in buf:  # a bracket closed but it was not a style tag
        return None, _ROLE.sub("", buf), True
    if "[" not in buf and len(buf.strip()) >= 12:
        return None, _ROLE.sub("", buf), True
    if len(buf) > _MAX_JUNK + 12:
        return None, _ROLE.sub("", buf), True
    return None, buf, False


async def strip_style_tag(texts, on_style):
    """Async-iterate streamed text, remove the leading [style] tag, call on_style(style) once
    before the first spoken text is yielded. Falls back to 'neutral' if the model forgot the tag."""
    buf = ""
    decided = False
    async for t in texts:
        if decided:
            yield t
            continue
        buf += t
        style, rest, decided = parse_style_prefix(buf)
        if decided:
            on_style(style or "neutral")
            if rest:
                yield rest
    if not decided:  # stream ended while still ambiguous
        on_style("neutral")
        if buf:
            yield buf
