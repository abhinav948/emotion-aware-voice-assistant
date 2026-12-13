# Emotion-Aware Voice Assistant

A voice assistant in the browser that adapts to how you seem to feel. When you look confused, it slows down and uses
simpler words. When you look frustrated, it stays calm and acknowledges the problem. It runs locally with free,
pretrained models: no API keys and no training.

```
Browser (Next.js)                                LiveKit (local)     Agent worker (Python)
 camera -> MediaPipe -> state+confidence -----data(emotion.face)----> fuse(face, voice)
 mic ------------------------------audio----------------------------> faster-whisper (speech-to-text)
                                                                     Llama 3.2 1B via Ollama
 speaker + style orb <---- audio + data(agent.turn) <--------------- Piper (speech, speed set by style)
                                                                     turn log -> turns.jsonl / Postgres
```

## Status
- Verified with a scripted client (synthetic speech, simulated face state): 5/5 use cases, median latency ~3.4 s on CPU.
- Not yet measured: emotion detection accuracy with real users. The optional cloud path (Claude, Deepgram,
  ElevenLabs), Hume voice emotion and Postgres logging are written but untested.

## Run locally
Developed on Windows 11 with Python 3.11 and Node 24.

1. Install [Ollama](https://ollama.com/download), then `ollama pull llama3.2:1b`.
2. Download [livekit-server](https://github.com/livekit/livekit/releases) and put it on your PATH.
3. Web: `cd web && npm install`, then create `web/.env.local`:
   ```
   LIVEKIT_URL=ws://localhost:7880
   LIVEKIT_API_KEY=devkey
   LIVEKIT_API_SECRET=secret
   ```
4. Agent:
   ```
   cd agent
   python -m venv .venv
   .venv/Scripts/pip install -r requirements.txt     # Linux/mac: .venv/bin/pip
   .venv/Scripts/python download_models.py
   ```
   Create `agent/.env` with the same three `LIVEKIT_*` values.
5. Start everything: `powershell -File scripts/run-local.ps1`, then open http://localhost:3000.

`devkey` / `secret` are the public defaults of `livekit-server --dev`. Do not use them on a public server.

## Privacy
Video never leaves the browser; only `{state, confidence}` is sent to the agent. With the local setup, audio and text
stay on your machine. Each turn (transcript, reply, detected state, style, latency) is logged to `agent/turns.jsonl`.
If you set `HUME_API_KEY` or `PROVIDER=cloud`, audio and text are sent to those services.

## Tests
- `cd web && npm test`: face rules and smoothing.
- `cd agent && .venv/Scripts/python -m pytest` (install `requirements-dev.txt` first): fusion, prompts, parsing.
- `cd agent && .venv/Scripts/python scenarios.py`: end-to-end use cases, with the stack running.
- Manual cases: [docs/test-cases.md](docs/test-cases.md).

## Design notes
- Face and voice readings are fused; a low-confidence result (< 0.45) is treated as neutral.
- The 1B model picks styles unreliably, so local runs set the style from the detected state in code.
- Replies start with a `[style]` tag, not JSON, so speech can start on the first sentence.
