"""Weight text dump in the style of MIT Exp 4 (SOURCE_NOTES.md section 3.2): each tensor is integers times one scale.

The scale is a power of ten chosen so the tensor's largest entry has 3 significant digits: scale = 10^(floor(log10(max|w|)) - 2).
Matrices are one line per row. The edits apply to these rounded values, and changes are counted against them.
parse() reads a dump back, so tests can check that the text and the rounded weights are the same numbers.
"""
from __future__ import annotations
import math, re
from typing import Dict, Tuple

import numpy as np

import net

HEADER = ("THE WEIGHTS (the whole driving part). Each tensor is written as integers with one scale: value = integer x scale.\n"
          "W tensors of the dense layers are (inputs x outputs): row i belongs to input i, column j to output j.\n"
          "conv W tensors are (out channel x in channel x tap): one line per out channel o and in channel i, then the taps.\n")
DESCR = {
    "conv1.W": "lidar convolution 1", "conv1.b": "lidar convolution 1 bias", "conv2.W": "lidar convolution 2",
    "conv2.b": "lidar convolution 2 bias", "conv3.W": "lidar convolution 3", "conv3.b": "lidar convolution 3 bias",
    "lidar.W": "lidar summary layer", "lidar.b": "lidar summary layer bias", "fc1.W": "first hidden layer",
    "fc1.b": "first hidden layer bias", "fc2.W": "second hidden layer", "fc2.b": "second hidden layer bias",
    "head.W": "output layer (column 0 steer, column 1 pedal)", "head.b": "output layer bias (steer, pedal)",
    "log_std": "spread of practice noise (has no effect on the scored driving)"}


def scale_exp(a: np.ndarray) -> int:
    m = float(np.abs(a).max())
    return 0 if m == 0.0 else int(math.floor(math.log10(m))) - 2


def scale_of(e: int) -> float:
    return float(f"1e{e}")


def quantize(a: np.ndarray) -> Tuple[np.ndarray, int]:
    e = scale_exp(a)
    q = np.rint(np.asarray(a, np.float64) / scale_of(e)).astype(np.int64)
    return q, e


def dequantize(q: np.ndarray, e: int) -> np.ndarray:
    return (q.astype(np.float64) * scale_of(e)).astype(np.float32)


def rounded(p: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    out, exps = {}, {}
    for n in net.NAMES:
        q, e = quantize(p[n]); out[n] = dequantize(q, e); exps[n] = e
    return out, exps


def _ints(row) -> str:
    return " ".join(str(int(v)) for v in row)


def render(p: Dict[str, np.ndarray]) -> str:
    lines = [HEADER]
    for n in net.NAMES:
        q, e = quantize(p[n])
        shape = " x ".join(str(d) for d in q.shape)
        if q.ndim == 1:
            lines.append(f"{n} ({shape}), scale 1e{e}: {DESCR[n]}")
            lines.append(_ints(q))
        elif q.ndim == 2:
            lines.append(f"{n} ({shape}), scale 1e{e}: {DESCR[n]}; one line per row (row i)")
            lines += [f"{i}: {_ints(r)}" for i, r in enumerate(q)]
        else:
            lines.append(f"{n} ({shape}), scale 1e{e}: {DESCR[n]}; one line per out channel o and in channel i (o,i: taps)")
            lines += [f"{o},{i}: {_ints(q[o, i])}" for o in range(q.shape[0]) for i in range(q.shape[1])]
        lines.append("")
    return "\n".join(lines)


_HEAD = re.compile(r"^(\S+) \(([\d x]+)\), scale 1e(-?\d+):")


def parse(text: str) -> Dict[str, np.ndarray]:
    out, cur = {}, None
    for line in text.splitlines():
        m = _HEAD.match(line)
        if m:
            name, shape, e = m.group(1), tuple(int(v) for v in m.group(2).split(" x ")), int(m.group(3))
            cur = {"name": name, "shape": shape, "e": e, "vals": []}; out[name] = cur
            continue
        if cur is None or not line.strip(): continue
        body = line.split(":", 1)[1] if ":" in line else line
        cur["vals"] += [int(v) for v in body.split()]
    res = {}
    for name, c in out.items():
        q = np.asarray(c["vals"], np.int64)
        if q.size != int(np.prod(c["shape"])): raise ValueError(f"{name}: {q.size} numbers, expected {np.prod(c['shape'])}")
        res[name] = dequantize(q.reshape(c["shape"]), c["e"])
    return res
