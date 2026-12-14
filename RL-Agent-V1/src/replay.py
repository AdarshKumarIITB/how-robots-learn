"""Replay tool (PLAN_v3 section 7, task 5): drive a trained car on given seeds and show how and where it fails.

    python3 src/replay.py --model runs/<id> --seeds sel30
    python3 src/replay.py --model runs/<id>/checkpoints/ckpt_1000000_steps.zip --seeds 30005,30007 --fail-only
    python3 src/replay.py --model runs/<id> --seeds 10000,10001 --dev

The car is driven exactly as evaluate.py drives it: same model loader, same frozen input normalisation, mean action,
and the env built by envs._make_one with the input set, action repeat k and reward taken from the run's config.json.
Per agent step it records: track position s, sideways offset e_y, speed, steer and pedal command, grip and surface
under the car, cone hits, off-track flag, adjusted time. Only the last 5 s of each episode are kept unless --full.

Output: one JSON (default <run>/replay/<model label>_<seeds>.json) and a plain-words summary printed and saved beside
it (.txt). Seeds: picking seeds 30000-30099 are free; dev seeds 10000-10099 need --dev; final seeds 20000-20199 are
always refused (select_ckpt.check_seeds).
"""
from __future__ import annotations
import argparse, collections, json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import paths  # noqa: E402  (sets sys.path, blocks the old rl package)
from select_ckpt import check_seeds, seed_block  # noqa: E402

KEEP_S = 5.0          # seconds of trace kept before the end of each episode
LOOK_BACK_S = 3.0     # "speed three seconds earlier"
CONE_AHEAD_M, CONE_BEHIND_M = 10.0, 3.0   # a cone this close to where the car ended is named in the summary
TRACK_LEN = 844.1638980012087  # ReferenceTrack().total_length, default track (game/env/track.py)
# Track sections by arc length s (start of each section, metres). Checked by projecting the default waypoints
# (game/env/track.py:121-180): straight ends at 175.0, hairpin exit 231.5, short straight 251.6-271.6,
# chicane 286.6-349.3, sweep starts 370.3, last sweep waypoint 829.2.
SECTIONS = (("straight", 0.0), ("hairpin", 175.0), ("short straight", 240.0), ("chicane", 275.0),
            ("sweep", 370.0), ("return to the line", 800.0))
REASON_WORDS = {"off_track": "off track", "barrier": "hit the barrier", "stall": "stalled",
                "step_limit": "ran out of time", "lap": "finished", "": "ended for no stated reason"}
SURFACE_WORDS = {"wet_patch": "wet patch under the car", "tarmac": "dry tarmac under the car",
                 "kerb": "on the kerb", "grass": "on the grass", "sand": "in the sand"}
TRACE_FIELDS = ("t", "s", "e_y", "speed", "steer", "pedal", "grip", "surface", "cone_hits", "off_track", "adjusted")


def section_name(s: float, track_len: float = TRACK_LEN) -> str:
    """Name of the track section at arc length s (wrapped onto one lap)."""
    s = float(s) % float(track_len)
    name = SECTIONS[0][0]
    for sec, start in SECTIONS:
        if s >= start:
            name = sec
    return name


def steer_words(x: float) -> str:
    """Steering command (+1 = full left, as the hairpin, a left turn, shows) in words."""
    side, m = ("left" if x > 0 else "right"), abs(float(x))
    if m >= 0.9: return f"steering full {side}"
    if m >= 0.5: return f"steering hard {side}"
    if m >= 0.15: return f"steering a little {side}"
    return "steering straight"


def pedal_words(p: float) -> str:
    p = float(p)
    if p >= 0.9: return "full throttle"
    if p > 0.05: return f"{p:.0%} throttle"
    if p <= -0.9: return "full brake"
    if p < -0.05: return f"braking {-p:.0%}"
    return "off both pedals"


def _run_dir_and_label(model_path) -> tuple[pathlib.Path, str]:
    """Run folder and a short label: 'final' for a run dir or model.zip, 'ckpt_<N>' for checkpoints/ckpt_<N>_steps.zip."""
    p = pathlib.Path(model_path)
    if p.is_dir():
        return p, "final"
    stem = p.name[:-4] if p.name.endswith(".zip") else p.name
    if p.parent.name == "checkpoints":
        return p.parent.parent, stem[:-len("_steps")] if stem.endswith("_steps") else stem
    return p.parent, "final" if stem == "model" else stem


def _env_settings(model_path) -> dict:
    """Input set, action repeat and reward from the run's config.json (as select_ckpt.py:96-97 and evaluate.py:89)."""
    from evaluate import _run_config
    run_dir, _ = _run_dir_and_label(model_path)
    if not (run_dir / "config.json").is_file():
        raise FileNotFoundError(f"config.json missing in {run_dir}: the input set is unknown, refusing to guess")
    cfg = _run_config(model_path)
    return {"set_name": cfg.get("set_name", "realistic"), "k": int(cfg.get("k", 1)), "reward": cfg.get("reward", "v0")}


def replay_seed(model, obs_norm, seed: int, set_name: str, k: int, reward: str, full: bool = False,
                max_steps: int = 4000) -> dict:
    """Drive one episode with the mean action; return its outcome and the trace (last KEEP_S seconds unless full)."""
    import numpy as np
    from envs import _make_one
    env = _make_one(set_name, k, seed, reward=reward)()
    try:
        obs, _ = env.reset(seed=seed)            # same double reset as evaluate.py:93-95
        base = env.unwrapped
        dt = float(getattr(base, "dt", 0.02))
        step_dt = k * dt
        keep = None if full else int(round(KEEP_S / step_dt)) + 1
        trace = collections.deque(maxlen=keep)
        sf, track = base.surface_field, base.track
        world = {"tarmac_grip": round(float(sf.tarmac_mu), 3), "wet_grip": round(float(sf.wet_mu), 3),
                 "wet_from_m": round(float(sf.wet_s_range[0]), 1), "wet_to_m": round(float(sf.wet_s_range[1]), 1),
                 "cones_at_m": sorted(round(float(track.project(o.pos[0], o.pos[1], 0.0).s), 1)
                                      for o in base.obstacle_manager.obstacles)}
        info, reason, finished, n_steps = {}, "", False, 0
        for n_steps in range(1, max_steps + 1):
            action, _ = model.predict(obs if obs_norm is None else obs_norm.normalize_obs(obs), deterministic=True)
            a = np.clip(np.asarray(action, dtype=np.float64).ravel(), -1.0, 1.0)
            obs, _r, terminated, truncated, info = env.step(action)
            fr, surf = base._latest_frenet, base._latest_surface
            timing = info.get("timing") or {}
            trace.append((round(base.step_count * dt, 2), round(float(fr.s), 2), round(float(info.get("e_y", fr.e_y)), 3),
                          round(float(info.get("speed", 0.0)), 2), round(float(a[0]), 3), round(float(a[1]), 3),
                          round(float(surf.mu), 3), str(getattr(surf.surface_type, "value", surf.surface_type)),
                          int(info.get("cone_hits", 0)), bool(info.get("off_track", False)),
                          round(float(timing.get("adjusted_time", 0.0)), 2)))
            finished = bool(info.get("lap_completed", False))
            reason = info.get("termination_reason") or reason
            if terminated or truncated:
                break
        timing = info.get("timing") or {}
        cols = {f: [row[i] for row in trace] for i, f in enumerate(TRACE_FIELDS)}
        last = {f: cols[f][-1] for f in TRACE_FIELDS} if trace else {}
        rec = {"seed": int(seed), "finished": finished, "outcome": "finished" if finished else (reason or "unknown"),
               "final_s": last.get("s"), "final_section": section_name(last["s"], track.total_length) if trace else None,
               "progress_m": round(float(base.cumulative_progress), 1),
               "time_s": round(base.step_count * dt, 2),
               "adjusted_time": round(float(timing.get("adjusted_time", 0.0)), 2),
               "raw_time": round(float(timing.get("raw_time", 0.0)), 2),
               "cone_hits": int(info.get("cone_hits", 0)),
               "speed_at_end": last.get("speed"),
               "speed_3s_before_end": _value_back(cols, "speed", LOOK_BACK_S),
               "left_track": _left_track(cols, track.total_length),
               "wet_seconds_before_end": _wet_seconds_before_end(cols),
               "cone_near_m": _cone_near_m(last.get("s"), world["cones_at_m"], track.total_length),
               "world": world, "trace_seconds": None if full else KEEP_S, "trace": cols}
        return rec
    finally:
        env.close()


def _value_back(cols: dict, field: str, seconds: float):
    """Value of `field` `seconds` before the last kept step (None if the trace is shorter)."""
    t = cols["t"]
    if not t:
        return None
    target = t[-1] - seconds
    for i in range(len(t) - 1, -1, -1):
        if t[i] <= target + 1e-9:
            return cols[field][i]
    return None


def _wet_seconds_before_end(cols: dict):
    """Seconds between the last step on the wet patch and the end, within the last KEEP_S s (0 = on it at the end)."""
    t, surf = cols["t"], cols["surface"]
    for i in range(len(t) - 1, -1, -1):
        if t[-1] - t[i] > KEEP_S + 1e-9:
            break
        if surf[i] == "wet_patch":
            return round(t[-1] - t[i], 2)
    return None


def _cone_near_m(s_end, cones_at_m, track_len: float):
    """Signed distance along the track (+ ahead, - behind) from s_end to the nearest cone (start-of-lap position)
    lying between CONE_BEHIND_M behind and CONE_AHEAD_M ahead; None if there is none."""
    if s_end is None:
        return None
    near = []
    for c in cones_at_m:
        d = (c - s_end) % track_len
        d = d - track_len if d > track_len / 2 else d
        if -CONE_BEHIND_M <= d <= CONE_AHEAD_M:
            near.append(d)
    return round(min(near, key=abs), 1) if near else None


def _left_track(cols: dict, track_len: float):
    """If the car is off track at the end: where its last off-track stretch began (within the kept trace)."""
    off = cols["off_track"]
    if not off or not off[-1]:
        return None
    i = len(off) - 1
    while i > 0 and off[i - 1]:
        i -= 1
    if i == 0:
        return {"s": cols["s"][0], "section": section_name(cols["s"][0], track_len), "seconds_before_end": None,
                "speed": cols["speed"][0], "steer": cols["steer"][0], "pedal": cols["pedal"][0],
                "surface_before": None, "note": "already off track when the kept trace starts"}
    j = i - 1  # last step still on track
    return {"s": cols["s"][i], "section": section_name(cols["s"][i], track_len),
            "seconds_before_end": round(cols["t"][-1] - cols["t"][i], 2), "speed": cols["speed"][j],
            "steer": cols["steer"][j], "pedal": cols["pedal"][j], "surface_before": cols["surface"][j]}


def where_it_went_wrong(rec: dict) -> str:
    """Section where the failure started: where the car left the track, else where it ended."""
    lt = rec.get("left_track")
    return lt["section"] if lt else rec["final_section"]


def failure_line(rec: dict) -> str:
    c = rec["trace"]
    words = REASON_WORDS.get(rec["outcome"], rec["outcome"])
    v3 = rec["speed_3s_before_end"]
    parts = [f"seed {rec['seed']}: {words} in the {rec['final_section']} at {rec['final_s']:.0f} m",
             f"{rec['speed_at_end']:.1f} m/s when it ended",
             (f"{v3:.1f} m/s three seconds earlier" if v3 is not None else "ran under three seconds"),
             steer_words(c["steer"][-1]), pedal_words(c["pedal"][-1]),
             SURFACE_WORDS.get(c["surface"][-1], c["surface"][-1])]
    lt = rec.get("left_track")
    if lt and lt.get("seconds_before_end") is not None:
        parts.append(f"it left the track {lt['seconds_before_end']:.1f} s before the end, at {lt['s']:.0f} m in the "
                     f"{lt['section']}, at {lt['speed']:.1f} m/s, {steer_words(lt['steer'])}, {pedal_words(lt['pedal'])}, "
                     f"{SURFACE_WORDS.get(lt['surface_before'], lt['surface_before'])}")
    wet = rec.get("wet_seconds_before_end")
    if wet is not None and c["surface"][-1] != "wet_patch":
        parts.append(f"last on the wet patch {wet:.1f} s before the end")
    d = rec.get("cone_near_m")
    if d is not None:
        parts.append("a cone beside where it ended" if abs(d) < 0.5 else
                     f"a cone {abs(d):.0f} m {'ahead of' if d > 0 else 'behind'} where it ended")
    if rec["cone_hits"]:
        parts.append(f"{rec['cone_hits']} cone{'s' if rec['cone_hits'] != 1 else ''} hit in the lap")
    return ", ".join(parts)


def summary_text(records: list[dict], title: str) -> str:
    fails = [r for r in records if not r["finished"]]
    fins = [r for r in records if r["finished"]]
    lines = [title, f"{len(records)} seeds: {len(fins)} finished, {len(fails)} failed."]
    if fins:
        adj = sorted(r["adjusted_time"] for r in fins)
        lines.append(f"Finished laps: mean adjusted time {sum(adj) / len(adj):.1f} s, best {adj[0]:.1f} s, worst {adj[-1]:.1f} s.")
    if fails:
        lines += ["", "Each failure:"] + [failure_line(r) for r in fails]
        by_sec: dict = {}
        for r in fails:
            by_sec.setdefault(where_it_went_wrong(r), []).append(r)
        order = [name for name, _ in SECTIONS]
        lines += ["", "Failures per section (where the car left the track; if it stayed on, where it ended):"]
        for name in order:
            if name in by_sec:
                lines.append(f"  {name}: {len(by_sec[name])}")
        by_reason: dict = {}
        for r in fails:
            by_reason[r["outcome"]] = by_reason.get(r["outcome"], 0) + 1
        lines += ["", "Failures per reason:"]
        lines += [f"  {REASON_WORDS.get(k, k)}: {v}" for k, v in sorted(by_reason.items(), key=lambda kv: -kv[1])]
        lines += ["", "Mean speed three seconds before the end, per section:"]
        for name in order:
            v = [r["speed_3s_before_end"] for r in by_sec.get(name, []) if r["speed_3s_before_end"] is not None]
            if v:
                lines.append(f"  {name}: {sum(v) / len(v):.1f} m/s over {len(v)} failure{'s' if len(v) != 1 else ''}")
        n_wet = sum(r.get("wet_seconds_before_end") is not None for r in fails)
        n_cone = sum(r.get("cone_near_m") is not None for r in fails)
        lines += ["", f"Failures with the wet patch under the car in the last {KEEP_S:.0f} s: {n_wet} of {len(fails)}.",
                  f"Failures that ended near a cone ({CONE_BEHIND_M:.0f} m past it to {CONE_AHEAD_M:.0f} m before it): "
                  f"{n_cone} of {len(fails)}."]
    return "\n".join(lines) + "\n"


def _parse_seeds(text: str, dev: bool) -> tuple[list[int], str]:
    text = str(text).strip()
    if text in ("sel30", "sel100", "dev100"):
        return check_seeds(seed_block(text), allow_dev=dev), text
    seeds = check_seeds([int(s) for s in text.split(",") if s.strip()], allow_dev=dev)
    return seeds, (f"seed{seeds[0]}" if len(seeds) == 1 else f"seeds{seeds[0]}-{seeds[-1]}_n{len(seeds)}")


def replay(model_path, seeds, full: bool = False, fail_only: bool = False, out_path=None, seeds_tag: str = "custom",
           progress=print) -> dict:
    """Replay `seeds`; write the JSON and the summary; return {"json", "summary_path", "summary", "records"}."""
    from evaluate import _load_model, load_obs_norm
    model_path = paths.check_inside_rl2(model_path)
    settings = _env_settings(model_path)
    run_dir, label = _run_dir_and_label(model_path)
    model, obs_norm = _load_model(model_path), load_obs_norm(model_path)
    records = []
    for seed in seeds:
        rec = replay_seed(model, obs_norm, int(seed), settings["set_name"], settings["k"], settings["reward"], full=full)
        records.append(rec)
        if progress:
            where = "" if rec["finished"] else f" at {rec['final_s']:.0f} m"
            progress(f"seed {seed}: {REASON_WORDS.get(rec['outcome'], rec['outcome'])}{where}, "
                     f"adjusted {rec['adjusted_time']:.1f} s")
    out = pathlib.Path(out_path) if out_path else run_dir / "replay" / f"{label}_{seeds_tag}.json"
    out = paths.check_inside_rl2(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    title = f"Replay of {run_dir.name} ({label}) on {seeds_tag}, mean action, input set {settings['set_name']}."
    summary = summary_text(records, title)
    kept = [r for r in records if not (fail_only and r["finished"])]
    doc = {"model": str(model_path), "run": run_dir.name, "label": label, "seeds": seeds_tag, **settings,
           "trace_fields": list(TRACE_FIELDS), "sections_m": {n: s for n, s in SECTIONS},
           "n": len(records), "n_finished": sum(r["finished"] for r in records), "fail_only": bool(fail_only),
           "episodes": kept}
    out.write_text(json.dumps(doc, separators=(",", ":")) + "\n")   # compact: traces make it large
    summary_path = out.with_suffix(".txt")
    summary_path.write_text(summary)
    return {"json": out, "summary_path": summary_path, "summary": summary, "records": records}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="run folder, model.zip, or checkpoints/ckpt_<N>_steps.zip")
    ap.add_argument("--seeds", default="sel30", help="sel30 | sel100 | comma list of seeds")
    ap.add_argument("--dev", action="store_true", help="allow dev seeds 10000-10099")
    ap.add_argument("--out", default=None, help="JSON path (summary .txt is saved beside it)")
    ap.add_argument("--fail-only", action="store_true", help="keep only failed seeds in the JSON")
    ap.add_argument("--full", action="store_true", help="keep every step, not only the last 5 s")
    a = ap.parse_args(argv)
    seeds, tag = _parse_seeds(a.seeds, a.dev)
    res = replay(a.model, seeds, full=a.full, fail_only=a.fail_only, out_path=a.out, seeds_tag=tag)
    print("\n" + res["summary"], end="")
    print(f"saved: {res['json']}\nsaved: {res['summary_path']}")
    return res


if __name__ == "__main__":
    main()
