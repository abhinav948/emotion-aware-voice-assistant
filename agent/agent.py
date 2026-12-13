"""Emotion-aware voice agent (LiveKit Agents 1.x).

Loop: Deepgram STT -> Claude -> ElevenLabs TTS, with
  * face state arriving from the browser as LiveKit data messages (topic emotion.face)
  * voice emotion computed per utterance from the user's mic track
  * fusion -> a [user_state] note injected into the LLM context each turn
  * Claude replies with a leading [style] tag; we strip it, apply TTS settings, notify the browser
Run:  python agent.py dev
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import time

import numpy as np
from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli, llm, stt, tts as lk_tts
from livekit.agents import JobProcess
from livekit.plugins import anthropic, deepgram, elevenlabs, openai, silero

import voice_emotion
from local_models import LocalSTT, LocalTTS
from emotion_fusion import Reading, actionable_state, fuse
from styles import STATE_STYLE, TTS_STYLES, state_note, strip_style_tag, system_prompt
from turn_log import TurnRecord, write_turn

load_dotenv()
log = logging.getLogger("agent")

TOPIC_FACE = "emotion.face"
TOPIC_TURN = "agent.turn"
FACE_STALE_S = 3.0
VOICE_WAIT_S = 0.5  # never hold up a reply longer than this waiting for voice emotion
SR = 16000


class EmotionAgent(Agent):
    def __init__(self, room: rtc.Room, tts, adaptive: bool, session_id: str):
        super().__init__(instructions=system_prompt(adaptive))
        self.room, self.eleven, self.adaptive, self.session_id = room, tts, adaptive, session_id
        self.face: tuple[Reading, float] | None = None  # (reading, monotonic time)
        self.voice_task: asyncio.Task[Reading] | None = None
        self.user_stop_t: float | None = None
        self.turn_no = 0
        self.rec: TurnRecord | None = None
        self.use_tags = "v3" in os.getenv("ELEVEN_MODEL", "eleven_turbo_v2_5")  # audio tags need v3

    # ---- inputs -------------------------------------------------------------------------
    def on_face(self, payload: bytes):
        try:
            m = json.loads(payload)
            self.face = (Reading(m["state"], float(m["confidence"])), time.monotonic())
        except Exception:
            log.warning("bad face message")

    def current_face(self) -> Reading | None:
        if self.face and time.monotonic() - self.face[1] < FACE_STALE_S:
            return self.face[0]
        return None

    # ---- turn hooks ---------------------------------------------------------------------
    async def on_user_turn_completed(self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage) -> None:
        self.turn_no += 1
        t0 = time.monotonic()
        voice: Reading | None = None
        if self.voice_task:
            try:
                voice = await asyncio.wait_for(asyncio.shield(self.voice_task), VOICE_WAIT_S)
            except Exception:
                voice = None
        voice_ms = int((time.monotonic() - t0) * 1000)
        face = self.current_face()
        fused = fuse(face, voice)
        state = actionable_state(fused)
        self.rec = TurnRecord(
            session_id=self.session_id,
            turn_no=self.turn_no,
            adaptive=self.adaptive,
            fused_state=fused.state,
            fused_conf=round(fused.confidence, 3),
            face_state=face.state if face else None,
            face_conf=face.confidence if face else None,
            voice_state=voice.state if voice else None,
            voice_conf=voice.confidence if voice else None,
            user_text=new_message.text_content,
            latency_voice_ms=voice_ms,
        )
        self._acted_state = state if self.adaptive else "neutral"
        if self.adaptive:
            turn_ctx.add_message(role="system", content=state_note(state, fused.confidence))

    async def llm_node(self, chat_ctx, tools, model_settings):
        t_llm = time.monotonic()
        since_stop = (t_llm - self.user_stop_t) if self.user_stop_t else -1
        stream = Agent.default.llm_node(self, chat_ctx, tools, model_settings)
        if inspect.isawaitable(stream):
            stream = await stream

        async def texts():
            async for chunk in stream:
                if isinstance(chunk, str):
                    yield chunk
                elif isinstance(chunk, llm.ChatChunk) and chunk.delta and chunk.delta.content:
                    yield chunk.delta.content

        style_box = {"style": "neutral"}
        turn_id = f"{self.session_id}-{self.turn_no}"
        reply: list[str] = []

        def on_style(s: str):
            if not self.adaptive:
                s = "neutral"
            elif os.getenv("PROVIDER", "local") == "local":
                s = STATE_STYLE.get(self._acted_state, "neutral")  # small models pick styles unreliably
            style_box["style"] = s
            self._apply_tts(style_box["style"])
            self._publish(turn_id, style_box["style"], "")

        async for t in strip_style_tag(texts(), on_style):
            if not reply:
                log.info("timing: llm started %.0f ms after user stopped; first text after %.0f ms more",
                         since_stop * 1000, (time.monotonic() - t_llm) * 1000)
            reply.append(t)
            prefix = ""
            if self.use_tags and len(reply) == 1:
                prefix = TTS_STYLES[style_box["style"]].prefix
            yield prefix + t

        full = "".join(reply).strip()
        if self.rec:
            self.rec.chosen_style, self.rec.reply_text = style_box["style"], full
        self._publish(turn_id, style_box["style"], full)

    # ---- outputs ------------------------------------------------------------------------
    def _apply_tts(self, style: str):
        s = TTS_STYLES.get(style, TTS_STYLES["neutral"])
        if isinstance(self.eleven, LocalTTS):
            self.eleven.update_options(speed=s.speed)
        else:
            self.eleven.update_options(
                voice_settings=elevenlabs.VoiceSettings(stability=s.stability, similarity_boost=0.75, style=s.style, speed=s.speed)
            )

    def _publish(self, turn_id: str, style: str, reply: str):
        face = self.rec
        msg = {
            "turnId": turn_id,
            "style": style,
            "state": face.fused_state if face else "neutral",
            "confidence": face.fused_conf if face else 0,
            "reply": reply,
        }
        asyncio.create_task(
            self.room.local_participant.publish_data(json.dumps(msg).encode(), reliable=True, topic=TOPIC_TURN)
        )

    async def flush_turn(self):
        if self.rec:
            rec, self.rec = self.rec, None
            await write_turn(rec)


def _warm_ollama():
    """Load the model into memory now so the first user turn is not a 30 s cold start."""
    import httpx

    try:
        httpx.post(
            os.getenv("OLLAMA_URL", "http://localhost:11434/v1").replace("/v1", "") + "/api/generate",
            json={"model": os.getenv("OLLAMA_MODEL", "llama3.2:1b"), "prompt": "hi", "stream": False, "keep_alive": "30m", "options": {"num_predict": 1}},
            timeout=180,
        )
    except Exception as e:
        log.warning("could not warm Ollama (is it running?): %r", e)


def prewarm(proc: JobProcess):
    """Load heavy models once per worker process, not per call."""
    proc.userdata["vad"] = silero.VAD.load()
    if os.getenv("PROVIDER", "local") == "local":
        proc.userdata["local_stt"] = LocalSTT(os.getenv("WHISPER_MODEL", "tiny.en"))
        proc.userdata["local_tts"] = LocalTTS()
        _warm_ollama()


async def entrypoint(ctx: JobContext):
    await ctx.connect()
    participant = await ctx.wait_for_participant()
    adaptive = True
    try:
        adaptive = json.loads(participant.metadata or "{}").get("adaptive", True)
    except Exception:
        pass

    vad = ctx.proc.userdata["vad"]
    if os.getenv("PROVIDER", "local") == "local":
        # Free, offline: faster-whisper + Ollama + Piper (see README "Run locally")
        eleven = ctx.proc.userdata["local_tts"]
        session = AgentSession(
            vad=vad,
            stt=stt.StreamAdapter(stt=ctx.proc.userdata["local_stt"], vad=vad),
            llm=openai.LLM.with_ollama(model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"), base_url=os.getenv("OLLAMA_URL", "http://localhost:11434/v1")),
            tts=lk_tts.StreamAdapter(tts=eleven),
            turn_detection="vad",
            min_endpointing_delay=0.25,
        )
    else:
        eleven = elevenlabs.TTS(
            model=os.getenv("ELEVEN_MODEL", "eleven_turbo_v2_5"),
            voice_id=os.getenv("ELEVEN_VOICE_ID", "hpp4J3VqNfWAUOO0d1Us"),
        )
        session = AgentSession(
            vad=vad,
            stt=deepgram.STT(model="nova-3"),
            llm=anthropic.LLM(model=os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")),
            tts=eleven,
            turn_detection="vad",
            min_endpointing_delay=0.25,  # latency budget: default is higher
        )
    agent = EmotionAgent(ctx.room, eleven, adaptive, session_id=ctx.room.name)

    @ctx.room.on("data_received")
    def _data(pkt: rtc.DataPacket):
        if pkt.topic == TOPIC_FACE:
            agent.on_face(pkt.data)

    # Tap the user's mic for voice emotion (separate AudioStream; the session keeps its own).
    buf = voice_emotion.UtteranceBuffer(SR)

    async def pump(track: rtc.Track):
        async for ev in rtc.AudioStream(track, sample_rate=SR, num_channels=1):
            buf.push(np.frombuffer(ev.frame.data, dtype=np.int16))

    @ctx.room.on("track_subscribed")
    def _track(track: rtc.Track, pub, p: rtc.RemoteParticipant):
        if track.kind == rtc.TrackKind.KIND_AUDIO and p.identity == participant.identity:
            asyncio.create_task(pump(track))

    @session.on("user_input_transcribed")
    def _tr(ev):
        if ev.is_final:
            log.info("user said: %s", ev.transcript)

    @session.on("user_state_changed")
    def _user(ev):
        log.info("user %s -> %s", ev.old_state, ev.new_state)
        if ev.new_state == "speaking":
            buf.start()
        elif ev.old_state == "speaking":
            pcm = buf.stop()
            agent.user_stop_t = time.monotonic()
            agent.voice_task = asyncio.create_task(voice_emotion.analyze(pcm, SR))

    @session.on("agent_state_changed")
    def _agent(ev):
        if ev.new_state == "speaking" and agent.rec and agent.user_stop_t:
            agent.rec.latency_total_ms = int((time.monotonic() - agent.user_stop_t) * 1000)
        if ev.old_state == "speaking":
            asyncio.create_task(agent.flush_turn())

    await session.start(room=ctx.room, agent=agent)
    await session.say("Hi! I'm here. What would you like to talk about?", allow_interruptions=True)


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm, initialize_process_timeout=180))
