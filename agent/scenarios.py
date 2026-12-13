"""Use-case test runner: python scenarios.py   (agent + livekit + ollama must be running)

Each scenario speaks a line (Piper -> mic) with a face state, then checks the style the agent chose
and the latency it logged. Results are appended to turns.jsonl by the agent.
"""
import asyncio
import json
import sys
import time
from pathlib import Path

from e2e_test import main as run_session

# (name, what the user says, face state, styles that count as a correct adaptation)
SCENARIOS = [
    ("Confused student", "I really don't get this. What is a prime number?", "confused", {"slow"}),
    ("Frustrated customer", "This is the third time my order is late. This is ridiculous!", "frustrated", {"calm", "reassuring"}),
    ("Happy and engaged", "That's great! Tell me something fun about space.", "engaged", {"cheerful"}),
    ("Distracted user", "Hmm, yeah, okay. What were we talking about?", "distracted", {"neutral"}),
    ("Neutral question", "What is the capital of France?", "neutral", {"neutral"}),
]
LOG = Path("turns.jsonl")


async def main():
    rows = []
    for name, say, face, ok_styles in SCENARIOS:
        before = len(LOG.read_text(encoding="utf8").splitlines()) if LOG.exists() else 0
        await run_session(say, face)
        await asyncio.sleep(8)  # let the previous job shut down; back-to-back rooms can lose the dispatch
        for _ in range(40):  # wait for the agent to flush its turn record
            lines = LOG.read_text(encoding="utf8").splitlines() if LOG.exists() else []
            if len(lines) > before:
                break
            await asyncio.sleep(0.5)
        else:
            rows.append((name, face, "-", "-", "NO TURN LOGGED", None, ""))
            continue
        r = json.loads(lines[-1])
        rows.append((name, face, r["fused_state"], r["chosen_style"], "PASS" if r["chosen_style"] in ok_styles else "FAIL", r["latency_total_ms"], r["reply_text"]))
    print("\n%-20s %-11s %-11s %-11s %-6s %s" % ("scenario", "face", "fused", "style", "result", "latency"))
    for n, f, fu, st, res, lat, rep in rows:
        print("%-20s %-11s %-11s %-11s %-6s %s" % (n, f, fu, st, res, f"{lat / 1000:.1f}s" if lat else "-"))
    lats = sorted(r[5] for r in rows if r[5])
    if lats:
        print(f"\nmedian latency {lats[len(lats) // 2] / 1000:.1f}s | pass {sum(r[4] == 'PASS' for r in rows)}/{len(rows)}")
    for r in rows:
        print(f"- {r[0]}: {r[6][:140]}")


if __name__ == "__main__":
    asyncio.run(main())
