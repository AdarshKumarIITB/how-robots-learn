const DEFAULT_ORIGINS =
  "https://adarshkumariitb.github.io,http://localhost:8000,http://127.0.0.1:8000,http://localhost:8765,http://127.0.0.1:8765";
const MAX_BODY_BYTES = 850 * 1024;
const STEP_SECONDS = 0.02;
const MAX_STEPS = 10_000;
const TIMING_TOLERANCE = 0.001;
const MIN_FINISH_SECONDS = 30;
const MAX_LAPS_PER_HOUR = 60;
const END_REASONS = ["lap", "restart", "barrier", "off_track", "step_limit"];
const LAP_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const ISO_TIMESTAMP = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$/;
const encoder = new TextEncoder();

// The limit check and insert are one statement so concurrent requests share the same limit.
const INSERT_LAP = `
  INSERT INTO laps (
    id, created_at, nickname, finished, end_reason, adjusted_time, raw_time, cones_hit,
    off_track_seconds, steps, seed, game_version, record, ip_hash
  )
  SELECT ?1, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), ?2, ?3, ?4, ?5, ?6, ?7, ?8,
         ?9, ?10, ?11, ?12, ?13
  WHERE (
    SELECT COUNT(*) FROM laps
    WHERE ip_hash = ?13 AND created_at > strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-1 hour')
  ) < ?14
`;

const LAP_RANK = `
  SELECT 1 + (
    SELECT COUNT(*) FROM laps AS faster
    WHERE faster.finished = 1 AND faster.hidden = 0
      AND (faster.adjusted_time, faster.rowid) < (lap.adjusted_time, lap.rowid)
  ) AS rank
  FROM laps AS lap WHERE lap.id = ?
`;

const LEADERBOARD = `
  SELECT COALESCE(lap.nickname, 'anonymous') AS nickname, lap.adjusted_time, lap.raw_time,
         lap.cones_hit, lap.off_track_seconds, lap.created_at
  FROM laps AS lap
  WHERE lap.finished = 1 AND lap.hidden = 0
    AND (lap.nickname IS NULL OR NOT EXISTS (
      SELECT 1 FROM laps AS better
      WHERE better.finished = 1 AND better.hidden = 0 AND better.nickname = lap.nickname
        AND (better.adjusted_time, better.rowid) < (lap.adjusted_time, lap.rowid)
    ))
  ORDER BY lap.adjusted_time, lap.rowid
  LIMIT ?
`;

const LAP_COUNTS = `
  SELECT (SELECT COUNT(*) FROM laps) AS total_laps,
         (SELECT COUNT(*) FROM laps WHERE finished = 1) AS finished_laps
`;

class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function readJson(request) {
  if (Number(request.headers.get("Content-Length")) > MAX_BODY_BYTES) {
    throw new HttpError(413, "Request body exceeds 850 KiB.");
  }
  if (!request.body) throw new HttpError(400, "Send a JSON object.");

  const reader = request.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let bytes = 0;
  let text = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      bytes += value.byteLength;
      if (bytes > MAX_BODY_BYTES) throw new HttpError(413, "Request body exceeds 850 KiB.");
      text += decoder.decode(value, { stream: true });
    }
    return JSON.parse(text + decoder.decode());
  } catch (error) {
    if (error instanceof HttpError) {
      await reader.cancel().catch(() => {});
      throw error;
    }
    throw new HttpError(400, "Request body must be valid UTF-8 JSON.");
  } finally {
    reader.releaseLock();
  }
}

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function hasFields(value, fields) {
  return isObject(value) && Object.keys(value).length === fields.length &&
    fields.every((field) => Object.hasOwn(value, field));
}

function normalizeNickname(value) {
  if (value === undefined || value === null) return null;
  if (typeof value === "string") {
    const nickname = value.normalize("NFC").trim().replace(/\s+/gu, " ");
    if (/^[\p{L}\p{Nd} _-]{2,20}$/u.test(nickname)) return nickname;
  }
  throw new HttpError(400, "Nickname must be 2–20 characters using only letters, digits, spaces, underscores or hyphens.");
}

function validInteger(value, max = Number.MAX_SAFE_INTEGER) {
  return Number.isSafeInteger(value) && value >= 0 && value <= max;
}

function validateLap(lap) {
  const fields = ["schema_version", "game_version", "timestamp", "seed", "world_seed",
    "settings", "commands", "result", "final_state"];
  if (!hasFields(lap, fields) || lap.schema_version !== 1 ||
      typeof lap.game_version !== "string" || !/^sha256:[0-9a-f]{64}$/.test(lap.game_version) ||
      typeof lap.timestamp !== "string" || !ISO_TIMESTAMP.test(lap.timestamp) ||
      !Number.isFinite(Date.parse(lap.timestamp)) || !validInteger(lap.seed) ||
      !validInteger(lap.world_seed, 2 ** 31 - 2)) {
    throw new HttpError(400, "Lap metadata must match the browser's schema version 1.");
  }

  const { settings, result, commands, final_state: finalState } = lap;
  if (!hasFields(settings, ["dt", "max_steps", "max_off_track_steps"]) ||
      settings.dt !== STEP_SECONDS || settings.max_steps !== MAX_STEPS ||
      settings.max_off_track_steps !== 150) {
    throw new HttpError(400, "Lap has unsupported simulation settings.");
  }
  if (!Array.isArray(finalState) || finalState.length !== 7 || !finalState.every(Number.isFinite)) {
    throw new HttpError(400, "Lap final_state must contain seven finite numbers.");
  }
  if (!Array.isArray(commands) || commands.length < 1 || commands.length > MAX_STEPS) {
    throw new HttpError(400, "Lap must contain between 1 and 10,000 commands.");
  }
  if (!hasFields(result, ["finished", "reason", "adjusted_time", "raw_time", "cones_hit", "off_track_seconds"]) ||
      !END_REASONS.includes(result.reason) || result.finished !== (result.reason === "lap") ||
      !validInteger(result.cones_hit) || !Number.isFinite(result.off_track_seconds) ||
      result.off_track_seconds < 0 ||
      !Number.isFinite(result.raw_time) || result.raw_time <= 0 ||
      !Number.isFinite(result.adjusted_time) || result.adjusted_time < result.raw_time) {
    throw new HttpError(400, "Lap result must include a valid finish status, reason, penalties and times.");
  }
  if (result.finished && result.adjusted_time < MIN_FINISH_SECONDS) {
    throw new HttpError(400, "Finished laps must have an adjusted time of at least 30 seconds.");
  }

  let firstMotionInput = commands.length;
  let firstTimedInput = commands.length;
  for (let index = 0; index < commands.length; index++) {
    const command = commands[index];
    if (!Array.isArray(command) || command.length !== 4) {
      throw new HttpError(400, "Each command must contain steering, throttle, brake and gear.");
    }
    const [steering, throttle, brake, gear] = command;
    if (!Number.isFinite(steering) || Math.abs(steering) > 1 ||
        !Number.isFinite(throttle) || throttle < 0 || throttle > 1 ||
        !Number.isFinite(brake) || brake < 0 || brake > 1 || (gear !== "D" && gear !== "R")) {
      throw new HttpError(400, "Lap contains a command outside the allowed input range.");
    }
    const input = Math.max(Math.abs(steering), throttle, brake);
    if (input > 0 && firstMotionInput === commands.length) firstMotionInput = index;
    if (input > 0.001 && firstTimedInput === commands.length) firstTimedInput = index;
  }

  // Zero controls keep the reset car stationary. Tiny inputs may start the timer through motion.
  const maxRawTime = (commands.length - firstMotionInput) * STEP_SECONDS;
  const minRawTime = (commands.length - firstTimedInput) * STEP_SECONDS;
  const roundedTime = Math.round(result.raw_time / STEP_SECONDS) * STEP_SECONDS;
  if (Math.abs(result.raw_time - roundedTime) > TIMING_TOLERANCE ||
      result.raw_time < STEP_SECONDS - TIMING_TOLERANCE ||
      result.raw_time < minRawTime - TIMING_TOLERANCE ||
      result.raw_time > maxRawTime + TIMING_TOLERANCE) {
    throw new HttpError(400, "Raw time is inconsistent with the command count at 50 steps per second.");
  }
}

function readLimit(url, defaultValue, maximum) {
  const value = url.searchParams.get("limit");
  if (value === null) return defaultValue;
  if (!/^\d+$/.test(value) || Number(value) < 1) {
    throw new HttpError(400, "Limit must be a positive integer.");
  }
  return Math.min(Number(value), maximum);
}

async function submitLap(request, env, headers) {
  if (!env.IP_SALT) throw new HttpError(503, "Lap submissions are unavailable.");
  const ip = request.headers.get("CF-Connecting-IP");
  if (!ip) throw new HttpError(400, "Client IP is unavailable.");

  const body = await readJson(request);
  if (!isObject(body)) throw new HttpError(400, "Send an object containing a lap and optional nickname.");
  const nickname = normalizeNickname(body.nickname);
  const { lap } = body;
  validateLap(lap);

  const ipHash = await crypto.subtle.digest("SHA-256", encoder.encode(JSON.stringify([env.IP_SALT, ip])));
  const ipHex = Array.from(new Uint8Array(ipHash), (byte) => byte.toString(16).padStart(2, "0")).join("");
  const id = crypto.randomUUID();
  const result = lap.result;
  const insert = env.DB.prepare(INSERT_LAP).bind(
    id, nickname, Number(result.finished), result.reason, result.adjusted_time,
    result.raw_time, result.cones_hit, result.off_track_seconds, lap.commands.length,
    lap.seed, lap.game_version, JSON.stringify(lap), ipHex, MAX_LAPS_PER_HOUR,
  );

  let saved;
  let rank = null;
  if (result.finished) {
    const [write, ranking] = await env.DB.batch([insert, env.DB.prepare(LAP_RANK).bind(id)]);
    saved = write;
    rank = ranking.results[0]?.rank ?? null;
  } else {
    saved = await insert.run();
  }
  if (!saved.meta.changes) throw new HttpError(429, "Lap limit reached. Try again in an hour.");
  return Response.json({ id, rank }, { status: 201, headers });
}

async function getLeaderboard(url, env, headers) {
  const limit = readLimit(url, 20, 100);
  const [leaderboard, counts] = await env.DB.batch([
    env.DB.prepare(LEADERBOARD).bind(limit),
    env.DB.prepare(LAP_COUNTS),
  ]);
  const laps = leaderboard.results.map((lap, index) => ({ rank: index + 1, ...lap }));
  return Response.json({ laps, ...counts.results[0] }, { headers });
}

async function getLap(id, env, headers) {
  if (!LAP_ID.test(id)) throw new HttpError(404, "Lap not found.");
  const stored = await env.DB.prepare("SELECT record FROM laps WHERE id = ?").bind(id).first();
  if (!stored) throw new HttpError(404, "Lap not found.");
  headers.set("Content-Type", "application/json; charset=utf-8");
  return new Response(stored.record, { headers });
}

async function authorizeExport(request, secret) {
  const match = /^Bearer ([^\s]+)$/i.exec(request.headers.get("Authorization") ?? "");
  if (secret && match) {
    const [received, expected] = await Promise.all([
      crypto.subtle.digest("SHA-256", encoder.encode(match[1])),
      crypto.subtle.digest("SHA-256", encoder.encode(secret)),
    ]);
    if (crypto.subtle.timingSafeEqual(received, expected)) return;
  }
  throw new HttpError(401, "A valid export bearer token is required.");
}

async function exportLaps(request, url, env, headers) {
  await authorizeExport(request, env.EXPORT_TOKEN);
  const limit = readLimit(url, 10, 10);
  const after = url.searchParams.get("after");
  const unverifiedOnly = url.searchParams.get("unverified") === "1";
  const filters = unverifiedOnly ? ["verified = 0"] : [];
  const bindings = [];
  if (after !== null) {
    if (LAP_ID.test(after)) {
      const cursor = await env.DB.prepare("SELECT rowid AS position FROM laps WHERE id = ?").bind(after).first();
      if (!cursor) throw new HttpError(400, "Export cursor lap was not found.");
      filters.push("rowid > ?");
      bindings.push(cursor.position);
    } else if (ISO_TIMESTAMP.test(after) && Number.isFinite(Date.parse(after))) {
      filters.push("created_at > ?");
      bindings.push(new Date(after).toISOString());
    } else {
      throw new HttpError(400, "After must be a lap ID or an ISO timestamp with a time zone.");
    }
  }
  const where = filters.length ? `WHERE ${filters.join(" AND ")}` : "";
  const { results } = await env.DB.prepare(`
    SELECT * FROM laps ${where} ORDER BY rowid LIMIT ?
  `).bind(...bindings, limit + 1).all();
  const laps = results.slice(0, limit).map((lap) => ({ ...lap, record: JSON.parse(lap.record) }));
  const nextAfter = results.length > limit ? laps.at(-1).id : null;
  return Response.json({ laps, next_after: nextAfter }, { headers });
}

export default {
  async fetch(request, env) {
    const headers = new Headers({ "Cache-Control": "no-store", Vary: "Origin" });
    try {
      const origin = request.headers.get("Origin");
      if (origin !== null) {
        const allowed = (env.ALLOWED_ORIGINS ?? DEFAULT_ORIGINS).split(",").map((entry) => entry.trim());
        if (!allowed.includes(origin)) throw new HttpError(403, "Origin is not allowed.");
        headers.set("Access-Control-Allow-Origin", origin);
      }

      const url = new URL(request.url);
      const { pathname } = url;
      const isLapRead = /^\/laps\/[^/]+$/.test(pathname);
      if (request.method === "OPTIONS") {
        headers.set("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        headers.set("Access-Control-Allow-Headers", "Content-Type, Authorization");
        headers.set("Access-Control-Max-Age", "600");
        return new Response(null, { status: 204, headers });
      }
      if (request.method === "GET") {
        if (pathname === "/") return Response.json({ status: "ok" }, { headers });
        if (pathname === "/leaderboard") return await getLeaderboard(url, env, headers);
        if (pathname === "/export") return await exportLaps(request, url, env, headers);
        if (isLapRead) return await getLap(pathname.slice("/laps/".length), env, headers);
      }
      if (request.method === "POST" && pathname === "/laps") {
        return await submitLap(request, env, headers);
      }
      if (["/", "/laps", "/leaderboard", "/export"].includes(pathname) || isLapRead) {
        headers.set("Allow", pathname === "/laps" ? "POST, OPTIONS" : "GET, OPTIONS");
        throw new HttpError(405, "Method not allowed.");
      }
      throw new HttpError(404, "Route not found.");
    } catch (error) {
      if (error instanceof HttpError) {
        if (error.status === 401) headers.set("WWW-Authenticate", "Bearer");
        if (error.status === 429) headers.set("Retry-After", "3600");
        return Response.json({ error: error.message }, { status: error.status, headers });
      }
      return Response.json({ error: "Internal server error." }, { status: 500, headers });
    }
  },
};
