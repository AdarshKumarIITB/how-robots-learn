"""The edit language, copied from MIT Exp 4 (SOURCE_NOTES.md section 3.3), with Exp 5's 2-D lists and strides (section 5.3).

One statement per line; '#' starts a comment; a list may continue over the next lines (a continuation line holds only
numbers, commas, brackets and spaces). Statements:
    T[i, j] = v          T[a:b, j] = [v, ...]      T[a:b, c:d] = [[..], [..]]      T[a:b:s, :] *= v
    T[...] += v          T[...] -= v               T = v  (no index: the whole tensor)     ZERO T   ZERO T[...]
Ranges are half-open, ':' alone is the whole axis, a:b:s takes every s-th index; no negative indices.
A value is a plain decimal number of size at most 1e6, or a list with as many values as the block (nested to its shape,
or flat in row order). Statements apply in order; a later one overwrites an earlier one. Only the LAST ```edits block of
a reply is read; its fence is 3 or more backticks or tildes and the word edits in any case, closed by the same mark at
least as long. A statement that cannot be read or applied is skipped and logged; the others still apply.

Command (the base is always harness/build/base_rounded.npz, checked against its digest):
    python3 harness/edits.py --reply reply.md --out sub.npz     # apply the last edits block of a reply
    python3 harness/edits.py --npz R/work/edited.npz --workspace R/work --out sub.npz   # accept a full weights file written in the sandbox
Both write sub.npz and sub.json (what was read, applied, skipped and why, and how many weights changed).
With --workspace the file must be a plain file inside that folder, reached without any link (common.read_workspace_file);
a link or a hard link is refused and the report says "violation": true.
"""
from __future__ import annotations
import argparse, json, os, re
from typing import Dict, List, Optional, Tuple

import numpy as np

MAX_ABS = 1e6
MAX_NPZ_BYTES = 16 * 2 ** 20          # a full weights file is about 0.73 MB
FENCE_OPEN = re.compile(r"^\s*(`{3,}|~{3,})\s*([A-Za-z_]*)\s*$")   # 3 or more backticks or tildes, then a word in any case


def fence_closes(line: str, mark: str) -> bool:
    """A fence opened with `mark` closes on a line of the same character, at least as many, and nothing else."""
    return re.match(r"^\s*" + re.escape(mark[0]) + "{" + str(len(mark)) + r",}\s*$", line) is not None


_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*$")
_NUM = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_LISTY = re.compile(r"^[\s\d.,eE+\-\[\]]*$")


class EditError(ValueError):
    pass


# ---- the block --------------------------------------------------------------------------------------------------
def last_block(reply: str) -> Tuple[Optional[str], Dict]:
    lines = reply.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks, cur, mark = [], None, ""
    for ln in lines:
        if cur is None:
            m = FENCE_OPEN.match(ln)
            if m and m.group(2).lower() == "edits": cur, mark = [], m.group(1)
        elif fence_closes(ln, mark):
            blocks.append(("\n".join(cur), False)); cur = None
        else:
            cur.append(ln)
    if cur is not None: blocks.append(("\n".join(cur), True))
    if not blocks: return None, {"blocks": 0, "unterminated": False}
    text, open_end = blocks[-1]
    return text, {"blocks": len(blocks), "unterminated": open_end}


def _clean(s: str) -> str:
    return s.replace("−", "-").replace("–", "-").split("#", 1)[0]


def statements(block: str) -> List[Tuple[int, str]]:
    """(first line number, text) per statement. An open list continues only over list-only lines."""
    out, cur, start, depth = [], "", 0, 0
    for no, raw in enumerate(block.replace("\r\n", "\n").split("\n"), 1):
        ln = _clean(raw)
        if cur and depth > 0 and _LISTY.match(ln):
            cur += " " + ln.strip(); depth += ln.count("[") - ln.count("]")
            if depth <= 0: out.append((start, cur)); cur, depth = "", 0
            continue
        if cur: out.append((start, cur)); cur, depth = "", 0      # an open list ended early: read and refused below
        if not ln.strip(): continue
        d = ln.count("[") - ln.count("]")
        if d > 0: cur, start, depth = ln.strip(), no, d
        else: out.append((no, ln.strip()))
    if cur: out.append((start, cur))
    return out


# ---- one statement ----------------------------------------------------------------------------------------------
def _number(s: str) -> float:
    s = s.strip()
    if not _NUM.match(s): raise EditError(f"not a number: {s!r}" if s else "missing number")
    v = float(s)
    if abs(v) > MAX_ABS: raise EditError(f"value {s} is above 1e6 in size")
    return v


def _list(s: str):
    toks = re.findall(r"\[|\]|,|[^\[\],\s]+", s)
    pos = 0

    def item():
        nonlocal pos
        if pos >= len(toks): raise EditError("list ends early (unclosed bracket)")
        t = toks[pos]
        if t == "[":
            pos += 1; vals = []
            while True:
                if pos >= len(toks): raise EditError("unclosed bracket")
                if toks[pos] == "]": pos += 1; break
                vals.append(item())
                if pos < len(toks) and toks[pos] == ",": pos += 1
                elif pos < len(toks) and toks[pos] != "]": raise EditError(f"expected ',' or ']' in list, got {toks[pos]!r}")
            if not vals: raise EditError("empty list")
            return vals
        if t in ("]", ","): raise EditError(f"unexpected {t!r} in list")
        pos += 1
        return _number(t)

    v = item()
    if pos != len(toks): raise EditError("text after the list")
    try:
        a = np.array(v, dtype=np.float64)
    except ValueError:
        raise EditError("list is not rectangular")
    if a.dtype == object: raise EditError("list is not rectangular")
    return a


def _value(s: str):
    s = s.strip()
    if s.count("[") != s.count("]"): raise EditError("unclosed bracket")
    return _list(s) if s.startswith("[") else _number(s)


def _index(text: str, shape) -> tuple:
    parts = [q.strip() for q in text.split(",")]
    if len(parts) != len(shape): raise EditError(f"{len(parts)} indices given, the tensor has {len(shape)} axes (indices must match)")
    out = []
    for part, n in zip(parts, shape):
        if ":" in part:
            f = [x.strip() for x in part.split(":")]
            if len(f) > 3: raise EditError(f"bad index {part!r}")
            vals = []
            for x in f:
                if x == "": vals.append(None); continue
                if x.startswith("-"): raise EditError(f"negative index {part!r}")
                if not x.isdigit(): raise EditError(f"bad index {part!r}")
                vals.append(int(x))
            a = 0 if vals[0] is None else vals[0]
            b = n if len(vals) < 2 or vals[1] is None else vals[1]
            st = 1 if len(vals) < 3 or vals[2] is None else vals[2]
            if st <= 0: raise EditError(f"step must be positive in {part!r}")
            if a > n or b > n: raise EditError(f"range {part!r} out of range for an axis of {n}")
            if b <= a: raise EditError(f"empty range {part!r}")
            out.append(slice(a, b, st))
        else:
            if part.startswith("-"): raise EditError(f"negative index {part!r}")
            if not part.isdigit(): raise EditError(f"bad index {part!r}")
            i = int(part)
            if i >= n: raise EditError(f"index {i} out of range for an axis of {n}")
            out.append(i)
    return tuple(out)


def _target(text: str, params) -> Tuple[str, tuple]:
    text = text.strip()
    if "[" in text:
        name, rest = text.split("[", 1)
        name = name.strip()
        if not rest.rstrip().endswith("]") or rest.count("]") != 1: raise EditError(f"bad index brackets in {text!r}")
        idx_text = rest.rstrip()[:-1]
    else:
        name, idx_text = text, None
    if not _NAME.match(name): raise EditError(f"bad tensor name {name!r}")
    if name not in params: raise EditError(f"unknown tensor {name!r}")
    idx = () if idx_text is None else _index(idx_text, params[name].shape)
    return name, idx


def _split_op(s: str) -> Tuple[str, str, str]:
    depth = 0
    for i, ch in enumerate(s):
        if ch == "[": depth += 1
        elif ch == "]": depth -= 1
        elif ch == "=" and depth == 0:
            prev = s[i - 1] if i > 0 else ""
            if prev in "+-*": return s[:i - 1], prev + "=", s[i + 1:]
            if prev and not (prev.isspace() or prev == "]" or prev.isalnum() or prev == "_"): raise EditError(f"unknown operator {prev + '='!r}")
            return s[:i], "=", s[i + 1:]
    raise EditError("no operator (=, +=, -=, *=) found")


def apply_one(params: Dict[str, np.ndarray], text: str) -> Dict:
    """Changes params in place. Returns what was done. Raises EditError, leaving params unchanged."""
    m = re.match(r"^ZERO\b(.*)$", text)
    if m:
        if not m.group(1).strip(): raise EditError("ZERO needs a tensor name")
        name, idx = _target(m.group(1), params)
        block = params[name][idx] if idx else params[name]
        params[name][idx if idx else ...] = 0.0
        return {"op": "ZERO", "tensor": name, "entries": int(np.size(block))}
    lhs, op, rhs = _split_op(text)
    name, idx = _target(lhs, params)
    arr = params[name]
    key = idx if idx else ...
    block = np.asarray(arr[key], np.float64)
    v = _value(rhs)
    if isinstance(v, np.ndarray):
        if v.shape != block.shape:
            if v.ndim == 1 and v.size == block.size: v = v.reshape(block.shape)
            else: raise EditError(f"{v.size} values of shape {v.shape} for a block of shape {block.shape} ({block.size} entries)")
    new = {"=": lambda b: np.broadcast_to(v, b.shape).astype(np.float64), "+=": lambda b: b + v, "-=": lambda b: b - v, "*=": lambda b: b * v}[op](block)
    if not np.isfinite(new).all() or np.abs(new).max(initial=0.0) > MAX_ABS: raise EditError("result is not finite or above 1e6 in size")
    arr[key] = new.astype(np.float32)
    return {"op": op, "tensor": name, "entries": int(np.size(block))}


def apply(base: Dict[str, np.ndarray], block: Optional[str]) -> Tuple[Dict[str, np.ndarray], Dict]:
    params = {k: np.array(v, np.float32, copy=True) for k, v in base.items()}
    done, skipped = [], []
    for no, text in statements(block or ""):
        try:
            r = apply_one(params, text); r["line"] = no; done.append(r)
        except EditError as e:
            skipped.append({"line": no, "text": text[:200], "error": str(e)})
    changed = {k: int(np.sum(params[k] != base[k])) for k in base}
    return params, {"read": len(done) + len(skipped), "applied": len(done), "skipped": skipped, "done": done,
                    "changed": int(sum(changed.values())), "changed_by_tensor": {k: c for k, c in changed.items() if c}}


def apply_reply(base, reply: str):
    block, info = last_block(reply)
    params, rep = apply(base, block)
    rep["block"] = info
    return params, rep


# ---- command ----------------------------------------------------------------------------------------------------
def main():
    import common, net
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--reply", help="the editor's reply text; its last edits block is applied")
    g.add_argument("--npz", help="a full weights file written in the sandbox")
    ap.add_argument("--workspace", help="with --npz: the editor's folder; the file is read from it without following any link")
    ap.add_argument("--out", required=True, help="where the edited weights go (.npz); a .json report is written beside it")
    a = ap.parse_args()
    out = common.pathlib.Path(a.out)
    if out.suffix != ".npz": raise SystemExit("--out must end in .npz")
    rep_path = out.with_suffix(".json")
    build = json.loads((common.BUILD / "build_report.json").read_text())
    base = net.load_npz(common.BUILD / "base_rounded.npz")
    if net.digest(base) != build["digest"]["base_rounded"]: raise SystemExit("base_rounded.npz does not match the build report")
    if a.reply:
        params, rep = apply_reply(base, common.pathlib.Path(a.reply).read_text())
        rep["source"] = {"reply": str(a.reply)}
    else:
        try:
            if a.workspace:
                rel = os.path.relpath(os.path.abspath(a.npz), os.path.abspath(a.workspace))
                params = net.load_npz_bytes(common.read_workspace_file(a.workspace, rel, max_bytes=MAX_NPZ_BYTES))
            else:
                params = net.load_npz(a.npz)
        except Exception as e:   # a bad file is refused and logged, nothing is written but the report
            common.write_json(rep_path, {"accepted": False, "source": {"npz": str(a.npz)}, "error": str(e),
                                         "violation": bool(getattr(e, "violation", False))})
            raise SystemExit(f"refused: {e}")
        rep = {"source": {"npz": str(a.npz)}, **net.count_changed(base, params)}
    params = net.check(params)
    net.save_npz(out, params)
    rep.update(accepted=True, base_digest=net.digest(base), digest=net.digest(params), weights=str(out))
    common.write_json(rep_path, rep)
    print(json.dumps({k: rep[k] for k in ("accepted", "changed") if k in rep} | ({"applied": rep["applied"], "skipped": len(rep["skipped"])} if "applied" in rep else {})))


if __name__ == "__main__":
    main()
