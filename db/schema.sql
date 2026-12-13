-- One row per conversational turn. Run once: psql "$DATABASE_URL" -f db/schema.sql
CREATE TABLE IF NOT EXISTS turns (
    id              BIGSERIAL PRIMARY KEY,
    session_id      TEXT        NOT NULL,
    turn_no         INT         NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    adaptive        BOOLEAN     NOT NULL,
    face_state      TEXT,
    face_conf       REAL,
    voice_state     TEXT,
    voice_conf      REAL,
    fused_state     TEXT        NOT NULL,
    fused_conf      REAL        NOT NULL,
    chosen_style    TEXT,
    user_text       TEXT,
    reply_text      TEXT,
    -- all latencies in milliseconds
    latency_total_ms  INT,   -- user stopped speaking -> agent audio starts
    latency_voice_ms  INT,   -- voice-emotion analysis time
    -- evaluation fields, filled in by eval/ scripts
    acted_state     TEXT,    -- ground truth in scripted sessions
    style_fit       SMALLINT -- 1 = reply style fit the state, 0 = did not
);
CREATE INDEX IF NOT EXISTS turns_session_idx ON turns (session_id, turn_no);
