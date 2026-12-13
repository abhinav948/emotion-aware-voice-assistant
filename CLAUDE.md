# Emotion-Aware Avatar

Portfolio project: a web avatar that talks live and adapts tone/pace/expression to the user's face + voice emotion
within ~1.5 s. Pretrained models/APIs only, no training. Source plan: `../Emotion-Aware Avatar Build Plan.docx`.

## Layout
- `web/` Next.js 16 app. `src/lib/emotion.ts` (blendshapes -> state, smoothing; unit-tested), `useFaceEmotion.ts`
  (MediaPipe), `useSession.ts` (LiveKit), `components/Avatar.tsx` (TalkingHead.js, loaded from CDN), `/api/token`.
- `agent/` Python LiveKit agent. `agent.py` (loop, hooks), `emotion_fusion.py`, `styles.py` (prompts, TTS settings,
  style-tag stripping), `voice_emotion.py` (Hume + local fallback), `turn_log.py`.
- `db/schema.sql` Postgres `turns` table. `eval/report.py` computes the evaluation table from the turn log.

## Commands
- web: `cd web && npm run dev | test | typecheck | build`
- agent: `cd agent && .venv/Scripts/python -m pytest` ; run `python agent.py dev` (needs `.env`)

## Rules
- Video never leaves the browser; only `{state, confidence, t}` goes over LiveKit data (topic `emotion.face`).
- Wire protocol lives in `web/src/lib/protocol.ts` and `agent.py` (`emotion.face`, `agent.turn`) -- keep in sync.
- Claude replies start with a `[style]` tag (not JSON) so TTS can start on the first sentence; deviation from the plan, on purpose.
- onnxruntime 1.20.1 and ctranslate2 4.4.0 must stay pinned: newer builds crash on this Windows machine.
- Each week's "done when" test in the plan must pass before adding features. Update this file as things change.

## Status
Voice only (avatar removed). Local stack: faster-whisper tiny.en + Ollama llama3.2:1b + Piper + local LiveKit, verified with
`agent/scenarios.py`: 5/5 use cases pass, median latency ~3.4 s on CPU (was ~10 s with the 3B model / base.en).
Local runs map state -> style in code (`STATE_STYLE`) because the 1B model ignores style instructions; the cloud provider path
lets Claude choose. Test cases: `docs/test-cases.md`. NOT yet verified: real browser + mic session, Hume, cloud path, Postgres.
Start everything: `powershell -File scripts/run-local.ps1`.
