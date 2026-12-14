"""Replay unverified leaderboard laps and print D1 updates for the operator."""

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import shlex
import sys
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "web"))
from replay_lap import code_version, replay, sources

LAP_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def unverified_laps(base_url, token, after):
    while True:
        params = {"unverified": "1", "limit": 10}
        if after is not None:
            params["after"] = after
        request = Request(
            f"{base_url.rstrip('/')}/export?{urlencode(params)}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        )
        with urlopen(request, timeout=30) as response:
            page = json.load(response)
        yield from page["laps"]
        next_after = page["next_after"]
        if next_after is None:
            return
        if next_after == after or not LAP_ID.fullmatch(next_after):
            raise ValueError("Export returned an invalid pagination cursor.")
        after = next_after


def update_command(lap_id, verified):
    change = "verified = 1" if verified else "verified = -1, hidden = 1"
    sql = f"UPDATE laps SET {change} WHERE id = '{lap_id}' AND verified = 0;"
    return shlex.join([
        "npx", "wrangler", "d1", "execute", "apex-leaderboard", "--remote", "--command", sql,
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Base URL of the leaderboard Worker.")
    parser.add_argument("--after", help="Resume after a lap ID or UTC timestamp.")
    args = parser.parse_args()
    token = os.environ.get("EXPORT_TOKEN")
    if not token:
        parser.error("Set the EXPORT_TOKEN environment variable.")
    if urlsplit(args.base_url).scheme != "https":
        parser.error("Use an HTTPS Worker URL.")

    game_dir = ROOT / "game"
    matched = mismatched = skipped = 0
    try:
        version = code_version(sources(game_dir))
        for row in unverified_laps(args.base_url, token, args.after):
            lap_id, record = row["id"], row["record"]
            if not LAP_ID.fullmatch(lap_id):
                raise ValueError("Export returned an invalid lap ID.")
            if record["game_version"] != version:
                print(f"SKIP {lap_id} — requires game version {record['game_version']}")
                skipped += 1
                continue
            try:
                with redirect_stdout(io.StringIO()):
                    replay(record, game_dir, sensors=False)
            except ValueError as error:
                print(f"MISMATCH {lap_id} — {error}")
                print(update_command(lap_id, verified=False))
                mismatched += 1
            else:
                print(f"MATCH {lap_id}")
                print(update_command(lap_id, verified=True))
                matched += 1
    except (OSError, ImportError, KeyError, TypeError, ValueError) as error:
        print(f"Verification stopped: {error}", file=sys.stderr)
        return 2

    print(f"{matched} matched, {mismatched} mismatched, {skipped} skipped.")
    return 2 if skipped else int(bool(mismatched))


if __name__ == "__main__":
    sys.exit(main())
