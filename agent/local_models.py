"""Free, offline STT (faster-whisper) and TTS (Piper) as LiveKit Agents plugins.

STT is non-streaming; AgentSession gets it through stt.StreamAdapter(vad) which cuts utterances.
TTS is per-sentence; tts.StreamAdapter feeds it sentences as Claude/Ollama text streams in.
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

import numpy as np
from livekit import rtc
from livekit.agents import APIConnectOptions, stt, tts, utils
from livekit.agents.types import NOT_GIVEN, NotGivenOr

log = logging.getLogger("local_models")

MODELS_DIR = Path(os.getenv("MODELS_DIR", Path(__file__).parent / "models"))


class LocalSTT(stt.STT):
    def __init__(self, model_size: str = "base.en", compute_type: str = "int8"):
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model_size, device="cpu", compute_type=compute_type)

    @property
    def model(self) -> str:
        return "faster-whisper"

    @property
    def provider(self) -> str:
        return "local"

    def _transcribe(self, audio: np.ndarray) -> str:
        segs, _ = self._model.transcribe(audio, language="en", beam_size=1, vad_filter=False, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip()

    async def _recognize_impl(
        self, buffer, *, language: NotGivenOr[str] = NOT_GIVEN, conn_options: APIConnectOptions
    ) -> stt.SpeechEvent:
        frame = utils.merge_frames(buffer)
        audio = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
        if frame.num_channels > 1:
            audio = audio.reshape(-1, frame.num_channels).mean(axis=1)
        if frame.sample_rate != 16000:  # linear resample; fine for speech recognition
            n = int(len(audio) * 16000 / frame.sample_rate)
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
        text = await asyncio.to_thread(self._transcribe, audio)
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language="en", text=text)],
        )


class LocalTTS(tts.TTS):
    """Piper voice. `speed` > 1 is faster (Piper's length_scale = 1 / speed)."""

    def __init__(self, voice_path: str | Path | None = None):
        from piper import PiperVoice

        path = Path(voice_path or os.getenv("PIPER_VOICE", MODELS_DIR / "en_US-lessac-medium.onnx"))
        if not path.exists():
            raise FileNotFoundError(f"Piper voice not found at {path}. Run: python download_models.py")
        self._voice = PiperVoice.load(str(path))
        sr = self._voice.config.sample_rate
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=sr, num_channels=1)
        self.speed = 1.0

    @property
    def model(self) -> str:
        return "piper"

    @property
    def provider(self) -> str:
        return "local"

    def update_options(self, *, speed: float | None = None) -> None:
        if speed is not None:
            self.speed = max(0.6, min(1.5, speed))

    def synthesize(self, text: str, *, conn_options: APIConnectOptions = APIConnectOptions()) -> tts.ChunkedStream:
        return _PiperStream(tts=self, input_text=text, conn_options=conn_options)


class _PiperStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        t: LocalTTS = self._tts  # type: ignore[assignment]
        from piper import SynthesisConfig

        cfg = SynthesisConfig(length_scale=1.0 / t.speed)
        output_emitter.initialize(
            request_id=utils.shortuuid(), sample_rate=t.sample_rate, num_channels=1, mime_type="audio/pcm"
        )

        def synth() -> list[bytes]:
            return [c.audio_int16_bytes for c in t._voice.synthesize(self._input_text, syn_config=cfg)]

        for pcm in await asyncio.to_thread(synth):
            output_emitter.push(pcm)
        output_emitter.flush()
