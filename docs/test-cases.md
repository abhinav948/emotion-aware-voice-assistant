# Test cases (voice only)

## Automated: `python agent.py dev` running, then `python scenarios.py` (in `agent/`)
A scripted user speaks each line (Piper -> mic) while sending a face state; the runner checks the style the agent chose
and the latency from `turns.jsonl`. Last run (llama3.2:1b, whisper tiny.en, Piper, CPU only): **5/5 pass, median 3.4 s**.

| # | Use case | User says | Face state | Expected style | Why it matters |
|---|---|---|---|---|---|
| 1 | Confused student | "I really don't get this. What is a prime number?" | confused | slow | Simpler words, one idea, an example |
| 2 | Frustrated customer | "This is the third time my order is late..." | frustrated | calm / reassuring | Acknowledge the problem, short reply |
| 3 | Happy and engaged | "That's great! Tell me something fun about space." | engaged | cheerful | Match energy, faster pace |
| 4 | Distracted user | "Hmm, yeah, okay. What were we talking about?" | distracted | neutral | Short question to re-engage |
| 5 | Neutral question | "What is the capital of France?" | neutral | neutral | No false adaptation |

## Manual (real browser + microphone) -- http://localhost:3000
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

## Logic tests
`cd agent && .venv/Scripts/python -m pytest` (fusion, style parsing) and `cd web && npm test` (face rules, smoothing).
