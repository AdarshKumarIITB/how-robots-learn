# Apex in the browser

From the repository root, serve the Pages directory over HTTP.

```sh
python3 -B -m http.server 8000 --directory site
```

Open [the game](http://localhost:8000/play/) with a keyboard. The first load needs internet access to jsDelivr and PyPI. Use [the seeded autodrive run](http://localhost:8000/play/?autodrive=1&seed=42) to test without a keyboard. The seed selects the first race. Subsequent races draw fresh conditions.

A walkthrough explains the game while it loads. Press **Start driving** and wait for the three start lights to go out. Hold a drive key during the lights to use it at Go. With reduced motion, Go appears immediately. The `autodrive=1` mode starts and restarts by itself.

At the end of each attempt, the race freezes for two visible, unpaused seconds, then restarts once any eligible save has settled. Press a fresh drive key, **R**, or **New race** to skip the countdown. Keep a drive key held during the next start sequence to drive at Go. If a save fails or times out, the next race starts and **Retry** stays available on your last timing sheet. During an active race, **R** or **New race** starts another attempt immediately.

Lap saving and the leaderboard use the [leaderboard Worker](../leaderboard/README.md). Set its base URL in `LEADERBOARD_URL` near the top of the script in `site/play/index.html`; while it is empty, both stay off. For local testing, `?lb=http://127.0.0.1:<port>` points the page at a local server instead (only localhost URLs are accepted).

## How it works

The page in `site/play/index.html` loads Pyodide 314.0.8 and unpacks `site/play/game.zip`. Python runs the desktop environment and keyboard controller at the desktop's 50 Hz step size. The page uses Canvas 2D to draw the same track geometry, surfaces, cones and car. Pygame CE supplies the desktop controller's key constants. Lidar and the bird's-eye picture are disabled in the browser.

The page exposes `window.apexStatus` with the current stage, loading seconds, frame rate, recent step mean and 95th percentile in milliseconds, and any error. `lapsCompleted` counts terminal attempts, including crashes and time limits. `simSeconds` accumulates 20 ms per physics step across races after Start. The walkthrough and background tabs pause physics, lights and the result countdown.

## Rebuild

After changing the Python game or the browser bridge, run this from the repository root.

```sh
python3 -B web/build.py
```

The script collects the Python files needed for play and writes a versioned, reproducible `site/play/game.zip`. HTML, CSS and JavaScript are edited directly in `site/play/index.html`.

## Save and replay a lap

The last completed or stopped attempt is available as `window.apexLastLap` and through **Download this lap** on the timing sheet. It stays available across resets until another attempt is recorded. The JSON contains the reset and world seeds, settings, code fingerprint, timestamp, result, final vehicle state and one command per physics step. The four values in each command are steering, throttle, brake and gear. The download stays local.

With the desktop Python dependencies installed, replay a download using the matching version of the game.

```sh
python3 -B web/replay_lap.py path/to/apex-lap.json
```

The script prints the native result and compares it with the recorded result and final vehicle state. Add `--sensors` to compute lidar and bird's-eye observations while replaying.
