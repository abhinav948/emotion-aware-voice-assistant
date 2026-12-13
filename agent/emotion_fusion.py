"""Fuse the browser's face state with a voice-emotion reading into one state + confidence.

Pure functions, no I/O, so they are unit-tested (test_fusion.py).
"""
from __future__ import annotations

from dataclasses import dataclass

STATES = ("confused", "frustrated", "engaged", "distracted", "neutral")

# Hume prosody emotion names -> our states. Weights are starting points to tune in eval.
HUME_MAP: dict[str, str] = {
    "Confusion": "confused",
    "Doubt": "confused",
    "Realization": "confused",
    "Anger": "frustrated",
    "Annoyance": "frustrated",
    "Distress": "frustrated",
    "Contempt": "frustrated",
    "Joy": "engaged",
    "Amusement": "engaged",
    "Interest": "engaged",
    "Excitement": "engaged",
    "Boredom": "distracted",
    "Tiredness": "distracted",
    "Calmness": "neutral",
}


@dataclass(frozen=True)
class Reading:
    state: str
    confidence: float  # 0..1


def voice_reading_from_scores(scores: dict[str, float]) -> Reading:
    """Collapse a {emotion_name: score} dict (Hume prosody) to a single Reading."""
    agg: dict[str, float] = {}
    for name, v in scores.items():
        s = HUME_MAP.get(name)
        if s:
            agg[s] = max(agg.get(s, 0.0), v)
    if not agg:
        return Reading("neutral", 0.0)
    state, v = max(agg.items(), key=lambda kv: kv[1])
    return Reading(state, min(1.0, v))


def voice_reading_from_prosody(pitch_var: float, rms: float, speech_rate: float, baseline_rms: float = 0.05) -> Reading:
    """Cheap no-API fallback: loud + fast -> frustrated, flat + quiet -> distracted."""
    if rms > baseline_rms * 1.8 and speech_rate > 3.5:
        return Reading("frustrated", min(1.0, 0.4 + (rms / baseline_rms - 1.8) * 0.2))
    if pitch_var < 0.15 and rms < baseline_rms * 0.7:
        return Reading("distracted", 0.5)
    return Reading("neutral", 0.3)


def fuse(face: Reading | None, voice: Reading | None, agree_bonus: float = 0.2) -> Reading:
    """Combine two readings.

    - Agreement: state kept, confidence boosted.
    - Disagreement: the more confident one wins but is discounted, and a neutral
      reading never overrides a non-neutral one (neutral is the weakest claim).
    - Missing modality: fall back to the other, discounted (single source = less sure).
    """
    if face is None and voice is None:
        return Reading("neutral", 0.0)
    if face is None or voice is None:
        only = face or voice
        assert only is not None
        return Reading(only.state, only.confidence * 0.7)
    if face.state == voice.state:
        return Reading(face.state, min(1.0, max(face.confidence, voice.confidence) + agree_bonus))
    if face.state == "neutral":
        return Reading(voice.state, voice.confidence * 0.6)
    if voice.state == "neutral":
        return Reading(face.state, face.confidence * 0.6)
    win, lose = (face, voice) if face.confidence >= voice.confidence else (voice, face)
    return Reading(win.state, max(0.0, win.confidence - 0.5 * lose.confidence))


# Below this the agent treats the user as neutral rather than acting on a shaky read
# ("require face and voice to agree" fallback from the plan).
ACT_THRESHOLD = 0.45


def actionable_state(r: Reading) -> str:
    return r.state if r.confidence >= ACT_THRESHOLD else "neutral"
