"""The clone's driving part as plain numpy arrays: names, loading, a numpy forward pass, and back to an SB3 model folder.

Layout (the same one the weight dump and the edit language use):
  conv1.W (16, 1, 5), conv2.W (32, 16, 5), conv3.W (32, 32, 3): PyTorch Conv1d layout (out channel, in channel, tap)
  lidar.W (512, 128), fc1.W (174, 256), fc2.W (256, 256), head.W (256, 2): (inputs, outputs), so y = x @ W + b
  every .b is one number per output; log_std (2) only sets the spread of practice noise, never the scored action.
Source layers: RL-Agent-V1/src/extractors.py:43-52 (lidar block), SB3 mlp_extractor.policy_net (Linear, Tanh, Linear, Tanh)
and action_net (Linear), checked against the loaded model in tests/test_net.py.
"""
from __future__ import annotations
import hashlib, io, json, pathlib, pickle, shutil
from typing import Dict, Tuple

import numpy as np

import common

# name -> (key in the SB3 policy state dict, shape in this layout, True if stored transposed in SB3)
TENSORS = {
    "conv1.W": ("features_extractor.conv.0.weight", (16, 1, 5), False),
    "conv1.b": ("features_extractor.conv.0.bias", (16,), False),
    "conv2.W": ("features_extractor.conv.2.weight", (32, 16, 5), False),
    "conv2.b": ("features_extractor.conv.2.bias", (32,), False),
    "conv3.W": ("features_extractor.conv.4.weight", (32, 32, 3), False),
    "conv3.b": ("features_extractor.conv.4.bias", (32,), False),
    "lidar.W": ("features_extractor.head.0.weight", (512, 128), True),
    "lidar.b": ("features_extractor.head.0.bias", (128,), False),
    "fc1.W": ("mlp_extractor.policy_net.0.weight", (174, 256), True),
    "fc1.b": ("mlp_extractor.policy_net.0.bias", (256,), False),
    "fc2.W": ("mlp_extractor.policy_net.2.weight", (256, 256), True),
    "fc2.b": ("mlp_extractor.policy_net.2.bias", (256,), False),
    "head.W": ("action_net.weight", (256, 2), True),
    "head.b": ("action_net.bias", (2,), False),
    "log_std": ("log_std", (2,), False),
}
NAMES = tuple(TENSORS)
N_WEIGHTS = sum(int(np.prod(s)) for _, s, _ in TENSORS.values())     # 182,564
LIDAR = slice(30, 158)            # RL-Agent-V1/src/obs_valid.py:61, :93
REST = np.r_[0:30, 158:174]       # inputs passed straight to fc1 (extractors.py:35-42), in this order
MAX_ABS = 1e6                     # the edit language's value limit (SOURCE_NOTES.md section 3.3)
CONV = (("conv1", 2, 2), ("conv2", 2, 2), ("conv3", 2, 1))   # (layer, stride, padding), extractors.py:44-46


# ---- loading ----------------------------------------------------------------------------------------------------
def _policy_state(model_zip) -> Dict[str, np.ndarray]:
    from stable_baselines3.common.save_util import load_from_zip_file
    _, params, _ = load_from_zip_file(str(model_zip), device="cpu", load_data=False)
    return {k: v.detach().cpu().numpy() for k, v in params["policy"].items()}


def from_state(state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    out = {}
    for name, (key, shape, transposed) in TENSORS.items():
        a = np.asarray(state[key], dtype=np.float32)
        a = a.T if transposed else a
        if a.shape != shape: raise ValueError(f"{name}: shape {a.shape}, expected {shape}")
        out[name] = np.ascontiguousarray(a)
    return out


def load_original() -> Dict[str, np.ndarray]:
    """The clone's driving weights, exactly as stored in frozen/cut_1s_mask/model.zip."""
    common.check_frozen()
    return from_state(_policy_state(common.FROZEN / "model.zip"))


def load_norm() -> Dict[str, np.ndarray]:
    """The stored input statistics (frozen/cut_1s_mask/vecnormalize.pkl). SB3 VecNormalize.normalize_obs:
    clip((obs - mean) / sqrt(var + epsilon), -clip_obs, clip_obs)."""
    vn = pickle.loads((common.FROZEN / "vecnormalize.pkl").read_bytes())
    if not vn.norm_obs or vn.norm_reward: raise ValueError("unexpected VecNormalize flags")
    return {"mean": np.asarray(vn.obs_rms.mean, np.float64), "var": np.asarray(vn.obs_rms.var, np.float64),
            "epsilon": float(vn.epsilon), "clip": float(vn.clip_obs)}


def rescale(raw: np.ndarray, norm: Dict) -> np.ndarray:
    """Same arithmetic as SB3 VecNormalize._normalize_obs (float64 statistics, result cast to float32)."""
    x = np.clip((np.asarray(raw) - norm["mean"]) / np.sqrt(norm["var"] + norm["epsilon"]), -norm["clip"], norm["clip"])
    return x.astype(np.float32)


# ---- forward pass -----------------------------------------------------------------------------------------------
def _conv1d(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int, pad: int) -> np.ndarray:
    """x (N, C, L), w (O, C, K): cross-correlation with replicate padding, as torch Conv1d(padding_mode="replicate")."""
    n, c, length = x.shape
    o, c2, k = w.shape
    assert c == c2
    xp = np.concatenate([np.repeat(x[:, :, :1], pad, axis=2), x, np.repeat(x[:, :, -1:], pad, axis=2)], axis=2)
    out_len = (length + 2 * pad - k) // stride + 1
    idx = np.arange(out_len)[:, None] * stride + np.arange(k)[None, :]          # (T, K)
    patches = xp[:, :, idx]                                                      # (N, C, T, K)
    return np.einsum("nctk,ock->not", patches, w, optimize=True) + b[None, :, None]


def forward(p: Dict[str, np.ndarray], x: np.ndarray, hidden: bool = False):
    """x: rescaled inputs (N, 174) float32. Returns the mean action (N, 2) before clipping; with hidden=True also the layers."""
    x = np.asarray(x, np.float32)
    if x.ndim == 1: x = x[None]
    a = x[:, None, LIDAR]
    layers = {}
    for name, stride, pad in CONV:
        a = np.maximum(_conv1d(a, p[f"{name}.W"], p[f"{name}.b"], stride, pad), 0.0).astype(np.float32)
        layers[name] = a
    z = np.maximum(a.reshape(len(x), -1) @ p["lidar.W"] + p["lidar.b"], 0.0).astype(np.float32)
    u = np.concatenate([z, x[:, REST]], axis=1)
    h1 = np.tanh(u @ p["fc1.W"] + p["fc1.b"]).astype(np.float32)
    h2 = np.tanh(h1 @ p["fc2.W"] + p["fc2.b"]).astype(np.float32)
    m = (h2 @ p["head.W"] + p["head.b"]).astype(np.float32)
    if hidden:
        layers.update(lidar=z, fc1_in=u, fc1=h1, fc2=h2)
        return m, layers
    return m


def act(p, norm, raw_obs) -> np.ndarray:
    """The scored action: mean action clipped to [-1, 1], as SB3 predict(deterministic=True) for a Box action space."""
    return np.clip(forward(p, rescale(raw_obs, norm)), -1.0, 1.0)


# ---- weight files -----------------------------------------------------------------------------------------------
def check(p: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """All 15 tensors, right shapes, finite, |value| <= 1e6. Returns float32 copies. Raises ValueError otherwise."""
    missing = [n for n in NAMES if n not in p]
    extra = [n for n in p if n not in TENSORS]
    if missing or extra: raise ValueError(f"tensor names: missing {missing}, unknown {extra}")
    out = {}
    for name in NAMES:
        a = np.asarray(p[name])
        if a.dtype.kind not in "fiu": raise ValueError(f"{name}: not numbers ({a.dtype})")
        if a.shape != TENSORS[name][1]: raise ValueError(f"{name}: shape {a.shape}, expected {TENSORS[name][1]}")
        a = a.astype(np.float32)
        if not np.isfinite(a).all(): raise ValueError(f"{name}: not finite")
        if np.abs(a).max() > MAX_ABS: raise ValueError(f"{name}: a value is above {MAX_ABS:g} in size")
        out[name] = a
    return out


def save_npz(path, p) -> pathlib.Path:
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    common.refuse_frozen(path)
    np.savez(path, **check(p))
    return path


def load_npz(path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return check({k: z[k] for k in z.files})


def load_npz_bytes(data: bytes) -> Dict[str, np.ndarray]:
    """The same as load_npz, from bytes already read (common.read_workspace_file)."""
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return check({k: z[k] for k in z.files})


def digest(p) -> str:
    """Hash of the values in a fixed order: the same weights give the same digest whatever file holds them."""
    h = hashlib.sha256()
    for name in NAMES:
        h.update(name.encode()); h.update(np.ascontiguousarray(p[name], dtype=np.float32).tobytes())
    return h.hexdigest()


def count_changed(base, new) -> Dict:
    per = {n: int(np.sum(base[n] != new[n])) for n in NAMES}
    return {"changed": int(sum(per.values())), "of": N_WEIGHTS, "by_tensor": {n: c for n, c in per.items() if c}}


# ---- back to a model folder the existing scorers read -----------------------------------------------------------
def model_folder(p, root=None) -> pathlib.Path:
    """A folder with model.zip, vecnormalize.pkl, config.json and weights.npz (what RL-Agent-V1/src/evaluate.py:8-66 reads).
    model.zip is the frozen clone with the driving tensors replaced; the input statistics and config are copied unchanged.
    The extractor is shared with the critic in this model, so the critic's view changes too; it never drives."""
    import torch
    from evaluate import _load_model
    p = check(p)
    d = pathlib.Path(root or common.CACHE / "models") / digest(p)[:20]
    if (d / "done.json").is_file():
        if not (d / "weights.npz").is_file(): np.savez(d / "weights.npz", **p)
        return d
    common.refuse_frozen(d)
    common.check_frozen()
    model = _load_model(common.FROZEN)
    if not model.policy.share_features_extractor: raise RuntimeError("expected a shared extractor")
    state = model.policy.state_dict()
    for name, (key, _, transposed) in TENSORS.items():
        v = p[name].T if transposed else p[name]
        state[key] = torch.from_numpy(np.ascontiguousarray(v)).to(state[key].dtype)
        for alias in ("pi_features_extractor.", "vf_features_extractor."):   # the shared extractor's other names
            if key.startswith("features_extractor."): state[alias + key[len("features_extractor."):]] = state[key]
    model.policy.load_state_dict(state)
    tmp = d.with_name(d.name + ".tmp"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    model.save(str(tmp / "model"))
    for n in ("vecnormalize.pkl", "config.json"): shutil.copyfile(common.FROZEN / n, tmp / n)
    back = from_state(_policy_state(tmp / "model.zip"))
    if digest(back) != digest(p): raise RuntimeError("model folder does not hold the given weights")
    np.savez(tmp / "weights.npz", **p)          # the drivers read this copy, never the submitted file
    (tmp / "done.json").write_text(json.dumps({"digest": digest(p), "from": str(common.FROZEN)}) + "\n")
    shutil.rmtree(d, ignore_errors=True); tmp.replace(d)
    return d
