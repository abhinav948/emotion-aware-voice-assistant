"""Compute the evaluation table from turns.jsonl.

Scripted sessions: add an "acted_state" (what you were acting) and "style_fit" (1/0) to each
turn by editing the JSONL, or set them via SQL if you use Postgres. Then:

    python eval/report.py agent/turns.jsonl
"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import Counter

STATES = ["confused", "frustrated", "engaged", "distracted"]


def main(path: str) -> None:
    rows = [json.loads(l) for l in open(path, encoding="utf8") if l.strip()]
    adaptive = [r for r in rows if r["adaptive"]]
    lat = [r["latency_total_ms"] for r in adaptive if r.get("latency_total_ms")]
    print(f"turns: {len(rows)} (adaptive {len(adaptive)})")
    if lat:
        print(f"latency median: {st.median(lat) / 1000:.2f}s  p90: {sorted(lat)[int(len(lat) * 0.9) - 1] / 1000:.2f}s  (target < 1.5s)")

    labeled = [r for r in adaptive if r.get("acted_state") in STATES]
    if labeled:
        ok = sum(r["fused_state"] == r["acted_state"] for r in labeled)
        print(f"detection accuracy: {ok}/{len(labeled)} = {ok / len(labeled):.0%}  (target >= 70%)")
        conf = Counter((r["acted_state"], r["fused_state"]) for r in labeled)
        print("confusion (acted -> detected):")
        for a in STATES:
            print(f"  {a:11}", {d: conf[(a, d)] for d in STATES + ["neutral"] if conf[(a, d)]})

    fit = [r["style_fit"] for r in adaptive if r.get("style_fit") in (0, 1)]
    if fit:
        print(f"correct adaptation: {sum(fit)}/{len(fit)} = {sum(fit) / len(fit):.0%}  (target >= 80%)")

    # false switches: fused-state changes between consecutive turns in sessions labeled neutral
    by_session: dict[str, list[dict]] = {}
    for r in adaptive:
        if r.get("acted_state") == "neutral":
            by_session.setdefault(r["session_id"], []).append(r)
    if by_session:
        switches = sum(
            sum(a["fused_state"] != b["fused_state"] for a, b in zip(v, v[1:])) for v in by_session.values()
        )
        print(f"false switches (per-turn, neutral sessions): {switches} over {sum(map(len, by_session.values()))} turns (target < 1/min)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "agent/turns.jsonl")
