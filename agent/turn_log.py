"""Per-turn logging: Postgres if DATABASE_URL is set, always a local JSONL file as well."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path

log = logging.getLogger("turn_log")
JSONL = Path(os.getenv("TURN_LOG", "turns.jsonl"))


@dataclass
class TurnRecord:
    session_id: str
    turn_no: int
    adaptive: bool
    fused_state: str
    fused_conf: float
    face_state: str | None = None
    face_conf: float | None = None
    voice_state: str | None = None
    voice_conf: float | None = None
    chosen_style: str | None = None
    user_text: str | None = None
    reply_text: str | None = None
    latency_total_ms: int | None = None
    latency_voice_ms: int | None = None


_pool = None


async def _get_pool():
    global _pool
    url = os.getenv("DATABASE_URL")
    if not url:
        return None
    if _pool is None:
        import asyncpg

        _pool = await asyncpg.create_pool(url, min_size=1, max_size=3)
    return _pool


async def write_turn(rec: TurnRecord) -> None:
    d = asdict(rec)
    with JSONL.open("a", encoding="utf8") as f:
        f.write(json.dumps(d) + "\n")
    try:
        pool = await _get_pool()
        if pool is None:
            return
        cols = ", ".join(d)
        ph = ", ".join(f"${i + 1}" for i in range(len(d)))
        await pool.execute(f"INSERT INTO turns ({cols}) VALUES ({ph})", *d.values())
    except Exception as e:
        log.warning("db write failed (kept in JSONL): %r", e)
