"""Records a driven race to disk, one 50 Hz step at a time.

Each recording writes three outputs in the output folder:
- <name>.npz        one array per field, one row per step (keys, commands, states...)
- <name>_meta.json  labels, settings and the world snapshot needed to replay the race
- <name>_full/      raw sensor chunks, a copy of the source code and a manifest
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import queue
import threading
import time
from typing import Any
import uuid
import zipfile

import numpy as np

from game.dynamics.bicycle_model import VehicleCommand
from game.sensors.telemetry import FEATURE_NAMES


def json_value(value: Any) -> Any:
    """Copy supported data into finite, portable JSON values; never use pickle."""
    if is_dataclass(value) and not isinstance(value, type):
        return json_value(asdict(value))
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported recorded value: {type(value).__name__}")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, default=json_value, sort_keys=True, allow_nan=False).encode()


def capture_context(env: Any) -> dict[str, Any]:
    """Capture the lap timing, random-number state and latest physics telemetry."""
    return json_value({
        "timing": vars(env.timing),
        "rng": env.np_random.bit_generator.state,
        "physics_telemetry": env.model.latest_telemetry,
    })


def capture_driver(controller: Any, env: Any) -> dict[str, Any]:
    """Preserve actual input samples, controller configuration and camera state."""
    import pygame
    driver = {k: v for k, v in vars(controller).items() if k != "_held"}
    renderer = env._renderer
    camera = None if renderer is None else {
        k: getattr(renderer, k) for k in (
            "cam_x", "cam_y", "cam_lerp", "scale_follow", "screen_width", "screen_height")
    }
    return json_value({
        "controller": driver, "camera": camera,
        "keyboard_focus": bool(pygame.key.get_focused()) if pygame.get_init() else False,
        "window_active": bool(pygame.display.get_active()) if pygame.display.get_init() else False,
    })


# One entry per array in the .npz: (name, dtype, shape of one row).
ARRAYS = (
    ("step_indices", np.int32, ()),
    ("sim_times", np.float32, ()),
    ("keys_pressed", bool, (4,)),
    ("actions", np.float32, (2,)),
    ("frenet", np.float32, (5,)),
    ("telemetry", np.float32, (16,)),
    ("accelerations", np.float32, (2,)),
    ("slip_angles", np.float32, (3,)),
    ("commands", np.float64, (4,)),
    ("pre_states", np.float64, (7,)),
    ("post_states", np.float64, (7,)),
    ("terminated", bool, ()),
    ("truncated", bool, ()),
    ("termination_reasons", str, ()),
    ("integration_surfaces", np.float64, (3,)),
    ("current_surfaces", np.float64, (3,)),
    ("collision_events", str, ()),
    ("observation_before_hashes", "<U64", ()),
    ("observation_after_hashes", "<U64", ()),
)


class TrajectoryRecorder:
    """50 Hz demonstration recorder with a background writer for the raw sensor chunks."""

    # Canonical order of driving keystrokes: [W, S, A, D]
    KEY_ORDER = ("W", "S", "A", "D")
    ACTION_LABELS = ("delta_cmd", "u_long")
    STATE_LABELS = ("x", "y", "psi", "v_x", "v_y", "omega", "delta")
    FRENET_LABELS = ("s", "e_y", "e_psi", "psi_track", "kappa")
    ACCEL_LABELS = ("a_x", "a_y")
    SLIP_LABELS = ("alpha_f", "alpha_r", "beta")
    COMMAND_LABELS = ("steering", "throttle", "brake", "gear_code")
    SCHEMA_VERSION = 4
    GEAR_CODES = {"D": 0, "R": 1}
    CHUNK_SIZE = 16  # steps per raw sensor chunk

    def __init__(self, dt: float, output_dir: str) -> None:
        self.dt = float(dt)
        self.output_dir = Path(output_dir)
        self.collection_session_id = str(uuid.uuid4())
        self.is_recording = False
        self.step_count = 0
        self._worker: threading.Thread | None = None
        self._error: BaseException | None = None

    @staticmethod
    def _runtime_identity() -> dict[str, str]:
        """Return the Python and library versions this recording was made with."""
        result = {"python": platform.python_version()}
        for package in ("numpy", "scipy", "gymnasium", "pygame", "shapely"):
            try:
                result[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                result[package] = "unavailable"
        return result

    @staticmethod
    def observation_hash(observation: dict[str, Any]) -> str:
        """Hash observation arrays without keeping the large LiDAR/BEV tensors."""
        digest = hashlib.sha256()
        for name in sorted(observation):
            arr = np.ascontiguousarray(np.asarray(observation[name]))
            digest.update(name.encode("utf-8"))
            digest.update(str(arr.dtype).encode("ascii"))
            digest.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
            digest.update(arr.tobytes())
        return digest.hexdigest()

    @staticmethod
    def _surface_vector(surface: dict[str, Any]) -> list[float]:
        """Turn a surface dict into [grip mu, extra drag, type code]."""
        type_codes = {"tarmac": 0.0, "wet_patch": 1.0, "kerb": 2.0, "grass": 3.0, "sand": 4.0}
        return [
            float(surface["mu"]),
            float(surface["extra_drag"]),
            type_codes.get(str(surface["type"]), -1.0),
        ]

    def start(self, session_name: str, metadata: dict[str, Any]) -> None:
        """Start a new recording: empty buffers, source copy, session.json, writer thread."""
        self.session_name = session_name
        self.metadata = dict(metadata, collection_session_id=self.collection_session_id)
        self.segment_id = str(uuid.uuid4())
        self.runtime_identity = self._runtime_identity()
        self.step_count = 0
        self._columns: dict[str, list] = {name: [] for name, _, _ in ARRAYS}
        self._rows: list[dict[str, Any]] = []
        self._observations: list[dict[str, np.ndarray]] = []
        self._chunks: list[dict[str, Any]] = []
        self._submitted = 0
        self._error = None
        self._queue: queue.Queue = queue.Queue()

        self.sidecar = self.output_dir / (session_name + "_full")
        self.sidecar.mkdir(parents=True, exist_ok=False)
        # Copy the simulator source next to the recording.
        source_root = Path(__file__).resolve().parents[2]
        with zipfile.ZipFile(self.sidecar / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted((source_root / "game").rglob("*.py")):
                archive.writestr(str(path.relative_to(source_root)), path.read_bytes())
        (self.sidecar / "session.json").write_bytes(_json_bytes({
            "format": "apex-full-observations", "schema_version": 2,
            "segment_id": self.segment_id, "session_name": session_name,
            "collection_session_id": self.collection_session_id,
            "dt": self.dt, "started_utc_ns": time.time_ns(),
            "started_monotonic_ns": time.monotonic_ns(),
            "runtime": self.runtime_identity, "platform": platform.platform(),
            "machine": platform.machine(),
            "chunk_size": self.CHUNK_SIZE,
            "observation_alignment": "N+1 observations; action i maps observation i to i+1",
            "capture_scope": "all Gym sensor arrays, macro state/world, commands, controls, timing",
            "not_captured": ["rendered RGB pixels", "OS hardware event creation times",
                             "internal RK4 stage arrays (reconstruct from source/state/command)"],
        }))
        self._worker = threading.Thread(target=self._writer, name="apex-recorder", daemon=True)
        self._worker.start()
        self.is_recording = True

    def _writer(self) -> None:
        """Compress finished chunks in the background (one chunk takes longer than one tick)."""
        while True:
            item = self._queue.get()
            if item is None:
                return
            if self._error is not None:
                continue
            try:
                index, observations, rows = item
                target = self.sidecar / f"chunk-{index:06d}.npz"
                arrays = {f"obs_{key}": np.stack([o[key] for o in observations])
                          for key in observations[0]}
                arrays["records_json"] = np.asarray([row["_encoded_json"] for row in rows])
                np.savez_compressed(target, **arrays)
                self._chunks.append({
                    "file": target.name, "index": index, "steps": len(rows),
                    "first_step": rows[0]["step_idx"], "last_step": rows[-1]["step_idx"],
                    "before_hash": rows[0]["observation_before_hash"],
                    "after_hash": rows[-1]["observation_after_hash"],
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                })
            except BaseException as exc:
                self._error = exc

    def _flush(self) -> None:
        """Hand the finished rows to the writer thread; keep the last observation."""
        if not self._rows:
            return
        self._queue.put((self._submitted, self._observations, self._rows))
        self._submitted += 1
        self._rows = []
        self._observations = [self._observations[-1]]

    def record_step(
        self,
        keys: dict[str, bool],
        action: Any,
        state: Any,
        frenet: Any,
        telemetry: Any,
        a_x: float,
        a_y: float,
        alpha_f: float,
        alpha_r: float,
        step_idx: int,
        sim_time: float,
        command: VehicleCommand,
        pre_state: Any,
        post_state: Any,
        terminated: bool,
        truncated: bool,
        termination_reason: str,
        integration_surface: dict[str, Any],
        current_surface: dict[str, Any],
        collision_event: dict[str, Any],
        observation_before: dict[str, Any],
        observation_after: dict[str, Any],
        full: dict[str, Any],
    ) -> None:
        """Record one 50 Hz step.

        Args:
            keys: dict of the held keys 'w', 's', 'a', 'd'.
            action: [delta_cmd, u_long].
            state: VehicleState after the step (its sideslip angle is recorded).
            frenet: FrenetPose (s, e_y, e_psi, psi_track, kappa).
            telemetry: the 16 telemetry values.
            a_x, a_y: body accelerations (m/s^2).
            alpha_f, alpha_r: front and rear tire slip angles (rad).
            step_idx, sim_time: step number and simulation time (s).
            command: the VehicleCommand that was applied.
            pre_state, post_state: 7-value vehicle state before and after the step.
            terminated, truncated, termination_reason: how the step ended.
            integration_surface, current_surface, collision_event: dicts from the environment.
            observation_before, observation_after: sensor arrays around the step.
            full: dict with 'info', 'driver' and 'timestamps' for the raw sensor chunks.
        """
        if not self.is_recording:
            return
        if self._error:
            raise RuntimeError("Recording writer failed") from self._error
        before_hash = self.observation_hash(observation_before)
        after_hash = self.observation_hash(observation_after)
        pre = json_value(pre_state)
        post = json_value(post_state)
        collision = json.dumps(json_value(collision_event), sort_keys=True)

        values = {
            "step_indices": int(step_idx),
            "sim_times": float(sim_time),
            "keys_pressed": [bool(keys[k]) for k in ("w", "s", "a", "d")],
            "actions": [float(action[0]), float(action[1])],
            "frenet": [float(frenet.s), float(frenet.e_y), float(frenet.e_psi),
                       float(frenet.psi_track), float(frenet.kappa)],
            "telemetry": [float(t) for t in telemetry],
            "accelerations": [float(a_x), float(a_y)],
            "slip_angles": [float(alpha_f), float(alpha_r), float(state.beta)],
            "commands": [command.steering, command.throttle, command.brake,
                         self.GEAR_CODES[command.gear]],
            "pre_states": pre,
            "post_states": post,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "termination_reasons": str(termination_reason),
            "integration_surfaces": self._surface_vector(integration_surface),
            "current_surfaces": self._surface_vector(current_surface),
            "collision_events": collision,
            "observation_before_hashes": before_hash,
            "observation_after_hashes": after_hash,
        }
        for name, value in values.items():
            self._columns[name].append(value)

        row = json_value(full)
        row.update({
            "step_idx": int(step_idx), "sim_time": float(sim_time),
            "command": command.to_dict(), "pre_state": pre, "post_state": post,
            "terminated": bool(terminated), "truncated": bool(truncated),
            "reason": str(termination_reason),
            "observation_before_hash": before_hash, "observation_after_hash": after_hash,
            "integration_surface": integration_surface,
            "current_surface": current_surface, "collision": collision_event,
        })
        # Encode on the caller so the writer thread has no JSON work to compete for the GIL.
        row["_encoded_json"] = _json_bytes(row).decode()
        if not self._observations:
            self._observations.append({k: np.asarray(v).copy() for k, v in observation_before.items()})
        self._observations.append({k: np.asarray(v).copy() for k, v in observation_after.items()})
        self._rows.append(row)
        self.step_count += 1
        if len(self._rows) >= self.CHUNK_SIZE:
            self._flush()

    def get_data(self) -> dict[str, np.ndarray]:
        """Return the recorded columns as NumPy arrays (see ARRAYS for dtypes and shapes)."""
        return {
            name: np.asarray(self._columns[name], dtype=dtype).reshape((-1, *shape))
            for name, dtype, shape in ARRAYS
        }

    def stop(self) -> tuple[str, str]:
        """Stop recording, write the .npz and _meta.json, then finish the _full folder."""
        self.is_recording = False
        self.output_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.output_dir / f"{self.session_name}.npz"
        json_path = self.output_dir / f"{self.session_name}_meta.json"
        np.savez_compressed(npz_path, **self.get_data())
        json_path.write_text(json.dumps({
            "schema_version": self.SCHEMA_VERSION,
            "segment_id": self.segment_id,
            "runtime": self.runtime_identity,
            "session_name": self.session_name,
            "step_count": int(self.step_count),
            "sim_duration_sec": float(self.step_count * self.dt),
            "dt": float(self.dt),
            "frequency_hz": float(1.0 / self.dt) if self.dt > 0 else 0.0,
            "timestamp": datetime.datetime.now().isoformat(),
            "keys_order": list(self.KEY_ORDER),
            "action_labels": list(self.ACTION_LABELS),
            "command_labels": list(self.COMMAND_LABELS),
            "gear_codes": self.GEAR_CODES,
            "state_labels": list(self.STATE_LABELS),
            "frenet_labels": list(self.FRENET_LABELS),
            "telemetry_labels": list(FEATURE_NAMES),
            "acceleration_labels": list(self.ACCEL_LABELS),
            "slip_angle_labels": list(self.SLIP_LABELS),
            "metadata": json_value(self.metadata),
        }, indent=2), encoding="utf-8")

        self._flush()
        self._queue.put(None)
        self._worker.join()
        if self._error:
            raise RuntimeError("Raw sensor chunks incomplete; the .npz and meta files were kept") from self._error
        terminated, truncated = self._columns["terminated"], self._columns["truncated"]
        (self.sidecar / "manifest.json").write_bytes(_json_bytes({
            "schema_version": 2, "complete": True, "steps": self.step_count,
            "chunks": self._chunks, "legacy_archive": npz_path.name,
            "ended_terminal": bool(terminated and (terminated[-1] or truncated[-1])),
            "closed_utc_ns": time.time_ns(),
        }))
        return str(npz_path), str(json_path)

    @classmethod
    def load(cls, filepath: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Load a recording from its `<name>.npz` path; returns (arrays, meta)."""
        npz_path = Path(filepath)
        with np.load(npz_path) as loaded:
            data = {k: loaded[k] for k in loaded.files}
        meta = json.loads((npz_path.parent / f"{npz_path.stem}_meta.json").read_text(encoding="utf-8"))
        return data, meta

    @classmethod
    def replay(cls, filepath: str | Path) -> dict[str, Any]:
        """Re-drive a recording through the simulator and check every step matches."""
        data, metadata = cls.load(filepath)
        if int(metadata.get("schema_version", 1)) != cls.SCHEMA_VERSION:
            raise ValueError("Exact replay requires a schema-v4 recording")
        user_metadata = metadata.get("metadata", {})
        migrated = metadata.get("migrated")
        # Migrated episodes: stored observation hashes cover the old observation
        # schema / older BEV raster, which current code cannot reproduce exactly.
        # Replay still enforces pre/post states and terminal flags on every step;
        # only the observation-hash check is skipped, and it is reported.
        check_obs_hashes = not migrated

        snapshot = user_metadata["initial_snapshot"]
        from game.env.racecar_env import RacecarGymEnv

        # Every recording uses the default car, track and sensors (checked across data/demonstrations).
        env = RacecarGymEnv(
            dt=float(snapshot["dt"]),
            max_steps=int(snapshot["max_steps"]),
            max_off_track_steps=int(snapshot["max_off_track_steps"]),
        )
        observation = env.restore_replay_snapshot(snapshot)
        failures: list[dict[str, Any]] = []
        gear_names = {code: name for name, code in cls.GEAR_CODES.items()}
        try:
            for index, row in enumerate(data["commands"]):
                if check_obs_hashes and cls.observation_hash(observation) != str(data["observation_before_hashes"][index]):
                    failures.append({"index": index, "field": "observation_before"})
                if not np.allclose(env.model.get_state_array(), data["pre_states"][index], atol=1e-10, rtol=0.0):
                    failures.append({"index": index, "field": "pre_state"})
                command = VehicleCommand(
                    steering=float(row[0]),
                    throttle=float(row[1]),
                    brake=float(row[2]),
                    gear=gear_names[int(row[-1])],
                )
                observation, terminated, truncated, _ = env.step(command)
                if not np.allclose(env.model.get_state_array(), data["post_states"][index], atol=1e-10, rtol=0.0):
                    failures.append({"index": index, "field": "post_state"})
                if check_obs_hashes and cls.observation_hash(observation) != str(data["observation_after_hashes"][index]):
                    failures.append({"index": index, "field": "observation_after"})
                if terminated != bool(data["terminated"][index]) or truncated != bool(data["truncated"][index]):
                    failures.append({"index": index, "field": "terminal_flags"})
        finally:
            env.close()
        return {"steps": int(len(data["commands"])), "failures": failures, "exact": not failures, "migrated": bool(migrated), "observation_hashes_checked": bool(check_obs_hashes)}
