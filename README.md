# Emotion-Aware Voice Assistant

A general-purpose voice assistant in the browser that adapts to how you seem to feel. It reads your face with your
camera, listens to what you say and changes how it answers: slower and simpler when you look confused, calm when you
look frustrated, upbeat when you are smiling, and a short re-engaging question when you look away. It runs locally
with free, pretrained models: no API keys and no training.

## Model architecture

```
Browser (Next.js)                                LiveKit (local)     Agent worker (Python)
 camera -> MediaPipe -> state+confidence -----data(emotion.face)----> fuse(face, voice)
 mic ------------------------------audio----------------------------> Silero VAD -> faster-whisper (speech-to-text)
                                                                     Llama 3.2 1B via Ollama
 speaker + style orb <---- audio + data(agent.turn) <--------------- Piper (speech, speed set by style)
                                                                     turn log -> turns.jsonl / Postgres
```

| Task | Model | Runs on |
|---|---|---|
| Face emotion | MediaPipe Face Landmarker (blendshapes) + rules, smoothed over 2.5 s | Browser |
| Voice activity detection | Silero VAD | Agent, CPU |
| Speech-to-text | faster-whisper `tiny.en` | Agent, CPU |
| Voice emotion | Loudness and pace heuristics (Hume optional, untested) | Agent, CPU |
| Reply generation | Llama 3.2 1B | Ollama, CPU |
| Text-to-speech | Piper `en_US-lessac-medium` | Agent, CPU |

| Detected state | How the assistant responds |
|---|---|
| Confused | Slower voice, simpler words, an example |
| Frustrated | Calm voice, acknowledges the problem, short reply |
| Engaged | Cheerful, slightly faster |
| Distracted | Short question to re-engage |
| Neutral | Plain answer |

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

## Test cases

### Automated: `python agent.py dev` running, then `python scenarios.py` (in `agent/`)
A scripted user speaks each line (Piper -> mic) while sending a face state; the runner checks the style the agent chose
and the latency from `turns.jsonl`. Last run (llama3.2:1b, whisper tiny.en, Piper, CPU only): **5/5 pass, median 3.4 s**.

| # | Use case | User says | Face state | Expected style | Why it matters |
|---|---|---|---|---|---|
| 1 | Confused student | "I really don't get this. What is a prime number?" | confused | slow | Simpler words, one idea, an example |
| 2 | Frustrated customer | "This is the third time my order is late..." | frustrated | calm / reassuring | Acknowledge the problem, short reply |
| 3 | Happy and engaged | "That's great! Tell me something fun about space." | engaged | cheerful | Match energy, faster pace |
| 4 | Distracted user | "Hmm, yeah, okay. What were we talking about?" | distracted | neutral | Short question to re-engage |
| 5 | Neutral question | "What is the capital of France?" | neutral | neutral | No false adaptation |

### Manual (real browser + microphone) at http://localhost:3000
Start everything: `powershell -File scripts/run-local.ps1`, click "Allow & start (adaptive)", then:

| # | Do this | Expect |
|---|---|---|
| M1 | Smile and say "Tell me a joke" | Badge "Engaged"; orb turns gold; reply is upbeat, voice slightly faster |
| M2 | Furrow brows, press lips, say "This still doesn't work" | Badge "Frustrated"; calm, short, apologetic reply, voice slower |
| M3 | Raise inner brows, say "Wait, what does that mean?" | Badge "Confused"; orb purple; simple wording, slower voice |
| M4 | Look away from the screen for ~3 s, then say "okay" | Badge "Distracted"; a short re-engaging question |
| M5 | Neutral face, ask a plain factual question | Badge "Neutral"; plain answer |
| M6 | Click "Start without adaptation" and repeat M2 | Style stays neutral (baseline for the A/B comparison) |
| M7 | Interrupt the assistant mid-sentence | It stops and listens |
| M8 | Block the camera permission | Clear error shown, no crash |
| M9 | Leave the face still for 60 s and talk neutrally | State should not flicker (false-switch check) |

## Design notes
- Face and voice readings are fused; a low-confidence result (< 0.45) is treated as neutral.
- The 1B model picks styles unreliably, so local runs set the style from the detected state in code.
- Replies start with a `[style]` tag, not JSON, so speech can start on the first sentence.
