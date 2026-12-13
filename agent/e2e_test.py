"""End-to-end smoke test without a browser: join as a user, say a sentence, send a face state,
and report what the agent says back and how long it took.

  python e2e_test.py "Can you explain how photosynthesis works?" confused
"""
import asyncio
import json
import sys
import time

import numpy as np
from dotenv import load_dotenv
from livekit import api, rtc

from local_models import LocalTTS

load_dotenv()
SR = 24000


async def main(text: str, face_state: str):
    import os

    room_name = f"e2e-{int(time.time())}"
    token = (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity("tester")
        .with_metadata(json.dumps({"adaptive": True}))
        .with_grants(api.VideoGrants(room_join=True, room=room_name))
        .to_jwt()
    )
    room = rtc.Room()
    turns: list[dict] = []
    agent_audio_t: list[float] = []
    agent_audio_bytes = 0
    last_audio = [time.time()]

    @room.on("data_received")
    def _d(pkt: rtc.DataPacket):
        if pkt.topic == "agent.turn":
            turns.append(json.loads(pkt.data))
            print(f"[{time.time() - t0:5.1f}s] agent.turn", turns[-1])

    @room.on("track_subscribed")
    def _t(track, pub, p):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            async def drain():
                nonlocal agent_audio_bytes
                async for ev in rtc.AudioStream(track):
                    x = np.frombuffer(ev.frame.data, dtype=np.int16).astype(np.float32)
                    if x.size and float(np.sqrt((x**2).mean())) < 150:  # silence frames flow continuously
                        continue
                    if not agent_audio_t:
                        agent_audio_t.append(time.time())
                    agent_audio_bytes += len(ev.frame.data)
                    last_audio[0] = time.time()
            asyncio.create_task(drain())

    await room.connect(os.environ["LIVEKIT_URL"], token)
    src = rtc.AudioSource(SR, 1)
    await room.local_participant.publish_track(rtc.LocalAudioTrack.create_audio_track("mic", src), rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
    t0 = time.time()
    # wait for the greeting to start, then to finish (1.5 s of silence from the agent)
    for _ in range(80):
        await asyncio.sleep(0.5)
        if agent_audio_t and time.time() - last_audio[0] > 1.5:
            break
    async def heartbeat():  # the browser sends this every second
        while True:
            await room.local_participant.publish_data(json.dumps({"state": face_state, "confidence": 0.8, "t": int(time.time() * 1000)}), topic="emotion.face")
            await asyncio.sleep(1)

    hb = asyncio.create_task(heartbeat())

    # synthesize the user's sentence with Piper and stream it as "mic" audio
    tts = LocalTTS()
    frames = [ev.frame async for ev in tts.synthesize(text)]
    pcm = np.concatenate([np.frombuffer(f.data, dtype=np.int16) for f in frames])
    # resample to SR
    if tts.sample_rate != SR:
        n = int(len(pcm) * SR / tts.sample_rate)
        pcm = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.int16)
    pcm = np.concatenate([pcm, np.zeros(SR, dtype=np.int16)])  # trailing silence so VAD ends the turn
    agent_audio_t.clear()
    t_say = time.time()
    chunk = SR // 100
    for i in range(0, len(pcm), chunk):
        c = pcm[i : i + chunk]
        await src.capture_frame(rtc.AudioFrame(c.tobytes(), SR, 1, len(c)))
    t_end = time.time()
    print(f"[{t_end - t0:5.1f}s] finished speaking; waiting for reply...")
    for _ in range(120):
        await asyncio.sleep(0.5)
        if turns and turns[-1]["reply"] and agent_audio_t and time.time() - agent_audio_t[0] > 3:
            break
    if agent_audio_t:
        print(f"first agent audio {agent_audio_t[0] - t_end:+.2f}s after user stopped (greeting excluded)")
    print("agent audio bytes:", agent_audio_bytes)
    print("FINAL:", turns[-1] if turns else "no reply")
    hb.cancel()
    await room.disconnect()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "Can you explain how photosynthesis works?", sys.argv[2] if len(sys.argv) > 2 else "confused"))
