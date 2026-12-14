CREATE TABLE laps (
  id TEXT PRIMARY KEY NOT NULL,
  created_at TEXT NOT NULL,
  nickname TEXT,
  finished INTEGER NOT NULL CHECK (finished IN (0, 1)),
  end_reason TEXT NOT NULL,
  adjusted_time REAL NOT NULL,
  raw_time REAL NOT NULL,
  cones_hit INTEGER NOT NULL,
  off_track_seconds REAL NOT NULL,
  steps INTEGER NOT NULL,
  seed INTEGER NOT NULL,
  game_version TEXT NOT NULL,
  record TEXT NOT NULL,
  ip_hash TEXT NOT NULL,
  verified INTEGER NOT NULL DEFAULT 0 CHECK (verified IN (-1, 0, 1)),
  hidden INTEGER NOT NULL DEFAULT 0 CHECK (hidden IN (0, 1))
);

CREATE INDEX laps_visible_by_time ON laps (adjusted_time) WHERE finished = 1 AND hidden = 0;
CREATE INDEX laps_visible_by_nickname ON laps (nickname, adjusted_time) WHERE finished = 1 AND hidden = 0;
CREATE INDEX laps_by_ip_and_time ON laps (ip_hash, created_at);
CREATE INDEX laps_by_timestamp ON laps (created_at);
CREATE INDEX laps_by_verification ON laps (verified);
CREATE INDEX laps_by_finished ON laps (finished);
