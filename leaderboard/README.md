# Apex leaderboard

This Cloudflare Worker stores attempts from the [Apex browser game](https://adarshkumariitb.github.io/how-robots-learn/play/) in D1. It publishes the fastest finished laps and lets the author download finished and unfinished attempts for native replay.

## API

| Request | Response |
| --- | --- |
| `GET /` | `{"status":"ok"}` |
| `POST /laps` | Send `{"nickname":null,"lap":{…}}`, using the full `window.apexLastLap` object. Returns HTTP 201 with `{"id":"…","rank":1}`. |
| `GET /leaderboard?limit=20` | Returns `{"laps":[…],"total_laps":0,"finished_laps":0}`. The limit is capped at 100. |
| `GET /laps/:id` | Returns the lap JSON in the format accepted by [the replay script](../web/replay_lap.py). |
| `GET /export?after=<id-or-timestamp>&limit=10` | With `Authorization: Bearer <EXPORT_TOKEN>`, returns `{"laps":[…],"next_after":null}`. |

The submission rank is the lap’s position among all visible finished attempts at the time of submission. Unfinished attempts return `"rank":null`. The leaderboard ranks the best visible finished lap per normalized, case-sensitive nickname. Anonymous laps appear individually as `anonymous`. Both ranks order by adjusted time and put the earliest submission first when times tie. Counts include all stored attempts, including hidden ones. Each leaderboard row has `rank`, `nickname`, `adjusted_time`, `raw_time`, `cones_hit`, `off_track_seconds`, and `created_at`. All times are in seconds and `created_at` is a UTC timestamp assigned by D1.

Nicknames are optional. The Worker trims and collapses whitespace and accepts 2–20 characters made of Unicode letters, decimal digits, spaces, underscores, or hyphens. Submissions are limited to 850 KiB, 10,000 commands, and 60 stored attempts per client IP in a rolling hour. The Worker checks the 50 Hz timing and applies a 30-second minimum adjusted time to finished laps. A lap can appear on the leaderboard before it has been replayed. Errors are JSON objects with an `error` string.

The Worker allows requests from the GitHub Pages origin and the local development origins listed under `ALLOWED_ORIGINS` in [wrangler.jsonc](wrangler.jsonc). Configure that variable to change the browser allowlist. Command-line clients can call the API without an `Origin` header.

## Deploy with Wrangler 4

From the repository root, use a Wrangler session signed in to the target Cloudflare account.

```sh
cd leaderboard
npx wrangler d1 create apex-leaderboard
```

Replace the placeholder `database_id` in `wrangler.jsonc` with the UUID Cloudflare returns, then run the migration.

```sh
npx wrangler d1 migrations apply apex-leaderboard --remote
```

Generate two independent random values with `openssl rand -hex 32`. Save them in your password manager and put them in a private file outside the repository with permissions `0600`, one line per value.

```dotenv
IP_SALT=<first random value>
EXPORT_TOKEN=<second random value>
```

Set both Worker secrets with the first deployment. Replace the example path with the location of your private file.

```sh
npx wrangler deploy --secrets-file /path/to/private/apex-leaderboard.env
```

Use the `workers.dev` URL printed by Wrangler as the game’s API base URL. Confirm the deployment with `curl -fsS https://apex-leaderboard.<your-subdomain>.workers.dev/`. Keep `IP_SALT` stable so the rate limit can recognize the same client over time. [Cloudflare D1 setup](https://developers.cloudflare.com/d1/get-started/) · [Worker secrets](https://developers.cloudflare.com/workers/configuration/secrets/#upload-secrets-alongside-code)

## Export and replay

Set `EXPORT_TOKEN` in your shell environment and use the Worker’s HTTPS base URL.

```sh
curl -fsS -H "Authorization: Bearer $EXPORT_TOKEN" "$LEADERBOARD_URL/export?limit=10"
```

Export returns up to 10 rows per page in insertion order, including each complete lap under `record` and its stored metadata. Pass the returned `next_after` as `after` to fetch the next page. A null cursor means the export has reached the end. You can start after an exclusive UTC timestamp such as `2026-12-14T12:00:00Z`. Add `unverified=1` to export pending rows.

Install the [game dependencies](../requirements.txt) in your Python environment and run this from `leaderboard/`.

```sh
python3 -B verify_laps.py "$LEADERBOARD_URL"
```

The script replays each pending recording against the current game code. It prints a Wrangler command to mark a match as `verified=1` or to mark a mismatch as `verified=-1, hidden=1`. Review and run the commands from `leaderboard/` to apply them. Laps recorded with a different code fingerprint stay pending until they can be replayed with the corresponding version. Use `--after <id-or-timestamp>` to resume after a cursor.

## Visitor data

D1 stores the optional nickname, the full lap recording, server submission time, a salted SHA-256 hash of the client IP for rate limiting, and verification and visibility flags. The Worker uses neither cookies nor accounts. The leaderboard displays nicknames and timing results publicly. Anyone with a lap ID can retrieve its recording. The export token protects bulk downloads and IP hashes.

## Local tests

From `leaderboard/`, run `node --test` with Node.js 22.18 or later. The test runner calls the Worker and runs the migration and SQL against in-memory SQLite through a small D1 adapter.
