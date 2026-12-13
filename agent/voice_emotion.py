"""Voice emotion for each user utterance.

Two layers:
  1. Local prosody heuristics (RMS + speech rate), always available, ~0 ms.
  2. Hume Expression Measurement (prosody) over its streaming WebSocket, if HUME_API_KEY is set.

The Hume wire format below follows their streaming docs but has NOT been exercised against a
live key in this repo yet -- verify in Week 3 (see docs/weekly-checklist.md).
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import wave

import aiohttp
import numpy as np

from emotion_fusion import Reading, voice_reading_from_prosody, voice_reading_from_scores

log = logging.getLogger("voice_emotion")
HUME_WS = "wss://api.hume.ai/v0/stream/models"
MAX_SECONDS = 5  # Hume streaming accepts short chunks


class UtteranceBuffer:
    """Collects mono int16 PCM for the current utterance."""

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self._chunks: list[np.ndarray] = []
        self.recording = False

    def start(self):
        self._chunks = []
        self.recording = True

    def stop(self) -> np.ndarray:
        self.recording = False
        if not self._chunks:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(self._chunks)

    def push(self, pcm: np.ndarray):
        if self.recording:
            self._chunks.append(pcm)


def to_wav_bytes(pcm: np.ndarray, sr: int) -> bytes:
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.astype(np.int16).tobytes())
    return bio.getvalue()


def local_reading(pcm: np.ndarray, sr: int, words: int = 0) -> Reading:
    if pcm.size < sr // 4:
        return Reading("neutral", 0.0)
    x = pcm.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(x**2)))
    seconds = pcm.size / sr
    rate = words / seconds if words else 2.5  # words/sec; assume normal if transcript count unknown
    # crude pitch-variation proxy: variation of short-window energy
    win = sr // 50
    frames = x[: len(x) // win * win].reshape(-1, win)
    e = np.sqrt((frames**2).mean(axis=1))
    var = float(e.std() / (e.mean() + 1e-6))
    return voice_reading_from_prosody(pitch_var=var, rms=rms, speech_rate=rate)


async def hume_reading(pcm: np.ndarray, sr: int, api_key: str, timeout: float = 0.6) -> Reading | None:
    pcm = pcm[-sr * MAX_SECONDS :]
    if pcm.size < sr // 2:
        return None
    payload = {
        "models": {"prosody": {}},
        "raw_text": False,
        "data": base64.b64encode(to_wav_bytes(pcm, sr)).decode(),
    }
    try:
        async with aiohttp.ClientSession() as s:
            async with s.ws_connect(HUME_WS, headers={"X-Hume-Api-Key": api_key}, timeout=timeout) as ws:
                await ws.send_str(json.dumps(payload))
                msg = await asyncio.wait_for(ws.receive_json(), timeout)
        preds = msg.get("prosody", {}).get("predictions", [])
        if not preds:
            return None
        scores: dict[str, float] = {}
        for p in preds:
            for emo in p.get("emotions", []):
                scores[emo["name"]] = max(scores.get(emo["name"], 0.0), emo["score"])
        return voice_reading_from_scores(scores)
    except Exception as e:  # network/timeout/format: degrade to local heuristics
        log.warning("hume failed: %r", e)
        return None


async def analyze(pcm: np.ndarray, sr: int, words: int = 0) -> Reading:
    """Hume if configured and fast enough, otherwise local prosody."""
    key = os.getenv("HUME_API_KEY")
    if key:
        r = await hume_reading(pcm, sr, key)
        if r is not None:
            return r
    return local_reading(pcm, sr, words)
