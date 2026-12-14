import assert from "node:assert/strict";
import { createHash, timingSafeEqual } from "node:crypto";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import worker from "./worker.mjs";

const MIGRATION = readFileSync(new URL("./migrations/0001_create_laps.sql", import.meta.url), "utf8");
const ORIGIN = "https://adarshkumariitb.github.io";
const IP = "192.0.2.1";
const EXPORT_TOKEN = "test-export";

// Workers extends SubtleCrypto with timingSafeEqual. Node exposes it separately.
crypto.subtle.timingSafeEqual = (left, right) =>
  timingSafeEqual(new Uint8Array(left), new Uint8Array(right));

function setup(testContext) {
  const sqlite = new DatabaseSync(":memory:");
  testContext.after(() => sqlite.close());
  sqlite.exec(MIGRATION);

  const db = {
    prepare(sql) {
      const statement = sqlite.prepare(sql);
      let bindings = [];
      return {
        bind(...values) {
          bindings = /\?\d/.test(sql) ? [Object.fromEntries(values.map((value, index) => [index + 1, value]))] : values;
          return this;
        },
        async first() {
          return statement.get(...bindings) ?? null;
        },
        async all() {
          return { results: statement.all(...bindings) };
        },
        async run() {
          return { meta: { changes: statement.run(...bindings).changes } };
        },
        execute() {
          if (statement.columns().length) return { results: statement.all(...bindings) };
          return { meta: { changes: statement.run(...bindings).changes } };
        },
      };
    },
    async batch(statements) {
      sqlite.exec("BEGIN");
      try {
        const results = statements.map((statement) => statement.execute());
        sqlite.exec("COMMIT");
        return results;
      } catch (error) {
        sqlite.exec("ROLLBACK");
        throw error;
      }
    },
  };

  const env = { DB: db, IP_SALT: "test-salt", EXPORT_TOKEN };
  const request = (path, options = {}) => worker.fetch(new Request(`https://apex.example${path}`, options), env);
  const submit = (lap, nickname = null, ip = IP) => request("/laps", {
    method: "POST",
    headers: { "Content-Type": "application/json", "CF-Connecting-IP": ip, Origin: ORIGIN },
    body: JSON.stringify({ lap, nickname, rank: 999, verified: 1 }),
  });
  const exportPage = (query = "") => request(`/export${query}`, {
    headers: { Authorization: `Bearer ${EXPORT_TOKEN}` },
  });
  return { sqlite, request, submit, exportPage, env };
}

function lapRecord(rawTime = 40, { penalty = 0, finished = true, idleSteps = 0 } = {}) {
  return {
    schema_version: 1,
    game_version: `sha256:${"0".repeat(64)}`,
    timestamp: "2026-12-14T12:00:00.123456+00:00",
    seed: 987,
    world_seed: 123,
    settings: { dt: 0.02, max_steps: 10_000, max_off_track_steps: 150 },
    commands: [
      ...Array(idleSteps).fill([0, 0, 0, "D"]),
      ...Array(Math.round(rawTime * 50)).fill([0.2, 1, 0, "D"]),
    ],
    result: {
      finished, reason: finished ? "lap" : "restart", adjusted_time: rawTime + penalty,
      raw_time: rawTime, cones_hit: 0, off_track_seconds: 0,
    },
    final_state: [0, 0, 0, 0, 0, 0, 0],
  };
}

async function expectError(response, status, message) {
  assert.equal(response.status, status);
  const body = await response.json();
  assert.deepEqual(Object.keys(body), ["error"]);
  assert.match(body.error, message);
}

test("stores and ranks a finished lap, and returns its unchanged replay record", async (t) => {
  const { request, submit, sqlite } = setup(t);
  const lap = lapRecord(40, { idleSteps: 500 });
  const response = await submit(lap, "  Élan   42  ");
  const saved = await response.json();
  assert.equal(response.status, 201, JSON.stringify(saved));
  assert.equal(saved.rank, 1);
  assert.match(saved.id, /^[\w-]{36}$/);
  const replay = await request(`/laps/${saved.id}`);
  assert.deepEqual(await replay.json(), lap);
  const row = sqlite.prepare("SELECT nickname, ip_hash, verified, hidden, steps FROM laps").get();
  assert.equal(row.nickname, "Élan 42");
  assert.equal(row.verified, 0);
  assert.equal(row.hidden, 0);
  assert.equal(row.steps, 2500);
  assert.equal(row.ip_hash, createHash("sha256").update(JSON.stringify(["test-salt", IP])).digest("hex"));
});

test("stores an unfinished attempt without a rank", async (t) => {
  const { request, submit } = setup(t);
  const response = await submit(lapRecord(0.02, { finished: false, idleSteps: 75 }));
  assert.equal(response.status, 201);
  assert.equal((await response.json()).rank, null);
  assert.deepEqual(await (await request("/leaderboard")).json(), { laps: [], total_laps: 1, finished_laps: 0 });
});

test("rejects invalid nicknames", async (t) => {
  const { submit } = setup(t);
  for (const nickname of ["bad!", "", "🦊", "A", "x".repeat(21), 123]) {
    await expectError(await submit(lapRecord(), nickname), 400, /Nickname/);
  }
});

test("rejects an oversized body with or without Content-Length", async (t) => {
  const { request } = setup(t);
  const body = '"é'.padEnd(440_000, "é") + '"';
  for (const length of [null, "900000"]) {
    const headers = { "CF-Connecting-IP": IP };
    if (length) headers["Content-Length"] = length;
    await expectError(await request("/laps", { method: "POST", headers, body }), 413, /exceeds/);
  }
});

test("rejects inconsistent timing, command counts and command shapes", async (t) => {
  const { submit } = setup(t);
  const lap = lapRecord();
  await expectError(await submit({ ...lap, commands: lap.commands.slice(0, -2) }), 400, /inconsistent/);
  await expectError(await submit({ ...lap, commands: [...lap.commands, ...lap.commands] }), 400, /inconsistent/);
  await expectError(await submit({ ...lap, commands: [] }), 400, /commands/);
  await expectError(await submit({ ...lap, commands: [[0, 0, 0, "X"]] }), 400, /input range/);
  await expectError(await submit({ ...lap, result: { ...lap.result, adjusted_time: 39 } }), 400, /times/);
});

test("rejects a finished lap below 30 adjusted seconds", async (t) => {
  const { submit } = setup(t);
  await expectError(await submit(lapRecord(28)), 400, /at least 30/);
});

test("orders visible results by adjusted time and keeps one lap per nickname", async (t) => {
  const { request, submit, sqlite } = setup(t);
  await submit(lapRecord(46), "River");
  await submit(lapRecord(39, { penalty: 3 }), "River");
  await submit(lapRecord(40), "Sparrow");
  const slower = await (await submit(lapRecord(50), "River")).json();
  assert.equal(slower.rank, 4);
  await submit(lapRecord(41));
  await submit(lapRecord(41));
  const hidden = await (await submit(lapRecord(30), "Outlier")).json();
  sqlite.prepare("UPDATE laps SET hidden = 1 WHERE id = ?").run(hidden.id);
  await submit(lapRecord(1, { finished: false }));

  const board = await (await request("/leaderboard?limit=1000")).json();
  assert.equal(board.total_laps, 8);
  assert.equal(board.finished_laps, 7);
  assert.deepEqual(board.laps.map(({ rank, nickname, adjusted_time, raw_time }) =>
    [rank, nickname, adjusted_time, raw_time]), [
    [1, "Sparrow", 40, 40], [2, "anonymous", 41, 41], [3, "anonymous", 41, 41], [4, "River", 42, 39],
  ]);
  assert.equal((await (await request("/leaderboard?limit=1")).json()).laps.length, 1);
});

test("answers allowed CORS preflights and rejects other browser origins before writing", async (t) => {
  const { request, env, sqlite } = setup(t);
  const headers = {
    Origin: ORIGIN,
    "Access-Control-Request-Method": "POST",
    "Access-Control-Request-Headers": "content-type",
  };
  const preflight = await request("/laps", { method: "OPTIONS", headers });
  assert.equal(preflight.status, 204);
  assert.equal(preflight.headers.get("Access-Control-Allow-Origin"), ORIGIN);
  assert.match(preflight.headers.get("Access-Control-Allow-Methods"), /POST/);
  assert.match(preflight.headers.get("Access-Control-Allow-Headers"), /Content-Type/);
  const localhost = await request("/", { headers: { Origin: "http://127.0.0.1:8765" } });
  assert.equal(localhost.status, 200);
  assert.equal(localhost.headers.get("Access-Control-Allow-Origin"), "http://127.0.0.1:8765");

  const denied = await request("/laps", { method: "OPTIONS", headers: { ...headers, Origin: "https://other.example" } });
  assert.equal(denied.headers.get("Access-Control-Allow-Origin"), null);
  await expectError(denied, 403, /Origin/);
  await expectError(await request("/laps", {
    method: "POST", headers: { Origin: "null", "CF-Connecting-IP": IP }, body: JSON.stringify({ lap: lapRecord() }),
  }), 403, /Origin/);
  assert.equal(sqlite.prepare("SELECT COUNT(*) AS count FROM laps").get().count, 0);

  env.ALLOWED_ORIGINS = " https://other.example ";
  assert.equal((await request("/", { headers: { Origin: "https://other.example" } })).status, 200);
  await expectError(await request("/", { headers: { Origin: ORIGIN } }), 403, /Origin/);
});

test("protects full exports and paginates by ID or timestamp", async (t) => {
  const { request, submit, exportPage, sqlite } = setup(t);
  await expectError(await request("/export"), 401, /bearer/);
  await expectError(await request("/export", { headers: { Authorization: "Bearer wrong" } }), 401, /bearer/);
  const lap = lapRecord(1, { finished: false });
  const first = await (await submit(lap)).json();
  const second = await (await submit(lap)).json();
  sqlite.prepare("UPDATE laps SET created_at = ?").run("2026-12-14T12:00:00.000Z");
  const page = await (await exportPage("?limit=1")).json();
  assert.equal(page.laps[0].id, first.id);
  assert.deepEqual(page.laps[0].record, lap);
  assert.equal(page.next_after, first.id);
  const following = await (await exportPage(`?after=${page.next_after}&limit=1`)).json();
  assert.equal(following.laps[0].id, second.id);
  assert.equal(following.next_after, null);
  sqlite.prepare("UPDATE laps SET verified = 1 WHERE id = ?").run(first.id);
  const pending = await (await exportPage("?after=2026-12-14T11:59:59Z&unverified=1")).json();
  assert.deepEqual(pending.laps.map(({ id }) => id), [second.id]);
  assert.deepEqual((await (await exportPage("?after=2026-12-14T12:00:00Z")).json()).laps, []);
  const offsetCursor = encodeURIComponent("2026-12-14T17:30:00.000001+05:30");
  assert.deepEqual((await (await exportPage(`?after=${offsetCursor}`)).json()).laps, []);
});

test("limits each salted IP hash to 60 stored laps in a rolling hour", async (t) => {
  const { submit, sqlite } = setup(t);
  const lap = lapRecord(0.02, { finished: false });
  const responses = await Promise.all(Array.from({ length: 61 }, () => submit(lap)));
  assert.equal(responses.filter(({ status }) => status === 201).length, 60);
  const denied = responses.find(({ status }) => status === 429);
  assert.ok(denied);
  assert.equal(denied.headers.get("Retry-After"), "3600");
  await expectError(denied, 429, /limit/);
  assert.equal((await submit(lap, null, "192.0.2.2")).status, 201);
  sqlite.exec("UPDATE laps SET created_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-61 minutes')");
  assert.equal((await submit(lap)).status, 201);
});
