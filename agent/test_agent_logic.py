from emotion_fusion import ACT_THRESHOLD, Reading, actionable_state, fuse, voice_reading_from_scores
from styles import parse_style_prefix, state_note, system_prompt


def test_agreement_boosts_confidence():
    r = fuse(Reading("confused", 0.6), Reading("confused", 0.5))
    assert r.state == "confused" and r.confidence > 0.6


def test_neutral_never_overrides_signal():
    assert fuse(Reading("neutral", 0.9), Reading("frustrated", 0.7)).state == "frustrated"
    assert fuse(Reading("engaged", 0.7), Reading("neutral", 0.9)).state == "engaged"


def test_disagreement_discounts_winner():
    r = fuse(Reading("engaged", 0.8), Reading("frustrated", 0.6))
    assert r.state == "engaged" and r.confidence < 0.8


def test_single_modality_discounted_and_missing_both_neutral():
    assert fuse(Reading("engaged", 1.0), None).confidence < 1.0
    assert fuse(None, None).state == "neutral"


def test_low_confidence_is_not_actionable():
    assert actionable_state(Reading("frustrated", ACT_THRESHOLD - 0.01)) == "neutral"
    assert actionable_state(Reading("frustrated", ACT_THRESHOLD)) == "frustrated"


def test_hume_mapping():
    r = voice_reading_from_scores({"Anger": 0.7, "Joy": 0.1, "Unknown": 0.99})
    assert r.state == "frustrated" and r.confidence == 0.7


def test_style_prefix_parsing_streamed():
    assert parse_style_prefix("[") == (None, "[", False)
    assert parse_style_prefix("[sl") == (None, "[sl", False)
    assert parse_style_prefix("[slow] Hi there") == ("slow", "Hi there", True)
    assert parse_style_prefix("Hello") == (None, "Hello", False)
    assert parse_style_prefix("Hello there my friend")[2] is True
    assert parse_style_prefix("assistant\n\n[neutral] Hi") == ("neutral", "Hi", True)
    assert parse_style_prefix("[unknown stuff here] x")[2] is True


def test_prompts():
    assert "[user_state]" in system_prompt(True)
    assert "[neutral]" in system_prompt(False)
    assert "slow" in state_note("confused", 0.8)


import asyncio


async def _agen(parts):
    for p in parts:
        yield p


def _run(parts):
    seen, out = [], []

    async def go():
        async for t in __import__("styles").strip_style_tag(_agen(parts), seen.append):
            out.append(t)

    asyncio.run(go())
    return seen, "".join(out)


def test_strip_tag_across_chunks():
    assert _run(["[sl", "ow] Take it ", "easy."]) == (["slow"], "Take it easy.")


def test_strip_tag_missing_defaults_neutral():
    assert _run(["Hello ", "there"]) == (["neutral"], "Hello there")
    assert _run(["["]) == (["neutral"], "[")
    assert _run(["assistant\n\n[calm] Ok."]) == (["calm"], "Ok.")


def test_role_word_stripped_when_no_tag():
    assert parse_style_prefix("assistant\n\nDid you know that space is big?")[1].startswith("Did you know")
