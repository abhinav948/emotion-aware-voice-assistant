"""Integration test: Piper speaks, faster-whisper listens. Skipped if models are missing."""
import asyncio
import time

import numpy as np
import pytest
from livekit import rtc
from livekit.agents import utils

from local_models import MODELS_DIR, LocalSTT, LocalTTS

pytestmark = pytest.mark.skipif(not (MODELS_DIR / "en_US-lessac-medium.onnx").exists(), reason="run download_models.py")


def test_tts_then_stt_roundtrip():
    async def go():
        t = LocalTTS()
        t0 = time.time()
        stream = t.synthesize("Hello, how are you doing today?")
        frames = [ev.frame async for ev in stream]
        print("tts s:", round(time.time() - t0, 2), "frames", len(frames))
        merged = utils.merge_frames(frames)
        s = LocalSTT()
        t1 = time.time()
        ev = await s._recognize_impl([merged], conn_options=__import__("livekit.agents", fromlist=["APIConnectOptions"]).APIConnectOptions())
        print("stt s:", round(time.time() - t1, 2), "->", ev.alternatives[0].text)
        return ev.alternatives[0].text.lower()

    text = asyncio.run(go())
    assert "hello" in text and "today" in text
