"""The editor's Python kernel, run inside a macOS sandbox (sandbox-exec), one kernel per run.

The kernel is one long-lived Python process. Its variables persist between blocks, like a notebook. It is started with
`python -I -S -c <kernel code>` under a profile written here. The profile denies everything by default and then allows
only what the kernel needs:
  - reading the Python install, with numpy as the only package from site-packages, and mapping its code;
  - reading (and mapping) system libraries, the shared library cache, locale and time-zone data (SYSTEM_READ, SYSTEM_MAP),
    and the few library files outside those that this Python links to (outside_libraries(), for example Homebrew's libintl);
  - looking up (stat) the folders on the way to those, and nothing else;
  - reading and writing inside the run's work folder, except that links (symbolic or hard) and named pipes cannot be made;
  - /dev/null, /dev/zero, /dev/random, /dev/urandom, reading a short list of kernel settings (SYSCTL_PREFIXES,
    SYSCTL_NAMES: hardware facts and what os.uname needs), and signals to itself.
So everything else is refused: the network (also name lookups), new processes and other programs, system services
(mach-lookup: preferences, pasteboard, app launching, background downloads), signals to any other process, other
processes' details and command lines (sysctl kern.proc, kern.procargs2), and any read
of /Users, /Volumes, /private/tmp, /private/var/folders, /System/Volumes/Data, /etc, /Library or /opt.
A rule later in the profile wins over an earlier one (tested in tests/test_sandbox.py).
A block that runs past its time limit is stopped by killing the kernel. A new kernel starts; its variables are lost and
files are kept. Output is captured in the kernel, kept up to FULL_CAP characters, and returned to the runner.

Defined in advance in the kernel: NAMES, SHAPES, load(name), load_original(name), save_edit(name, array),
drop_edit(name), edited(), INPUT_MEAN, INPUT_SCALE, np. Edits are saved to work/edited.npz, all tensors, after each change.
"""
from __future__ import annotations
import collections, functools, json, os, pathlib, queue, re, signal, subprocess, sys, sysconfig, threading, time

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
FULL_CAP = 2_000_000                       # characters of output kept per block; the runner cuts the message much shorter
SYSTEM_READ = ("/usr/lib", "/System/Library", "/System/Cryptexes", "/System/Volumes/Preboot/Cryptexes", "/Library/Apple",
               "/usr/share/locale", "/private/var/db/timezone")      # never /System/Volumes/Data: that is the disk with /Users
SYSTEM_MAP = ("/usr/lib", "/System/Library/Frameworks", "/System/Library/PrivateFrameworks", "/System/Library/SubFrameworks",
              "/System/Cryptexes", "/System/Volumes/Preboot/Cryptexes")
SYSTEM_LINKS = ("/etc", "/tmp", "/var", "/private/etc/localtime")      # standard system links: stat only, to resolve them
# Kernel settings the kernel may read: hardware facts (cpu count, caches) and the names os.uname() needs, which numpy
# calls on import. Other processes' details and command lines (kern.proc, kern.procargs2) are closed by the explicit
# process-info rule in profile(): the sysctl rule alone did not stop them (tested).
SYSCTL_PREFIXES = ("hw.", "machdep.cpu.")
SYSCTL_NAMES = ("kern.ostype", "kern.hostname", "kern.osrelease", "kern.version", "kern.osproductversion", "kern.osvariant_status",
                "kern.iossupportversion", "security.mac.lockdown_mode_state")


def python_paths() -> dict:
    """The interpreter that runs the kernel and where its numpy lives (the runner's own Python)."""
    import numpy
    exe = os.path.realpath(sys.executable)
    return {"exe": exe, "prefix": os.path.realpath(sys.base_prefix), "site": os.path.realpath(sysconfig.get_paths()["purelib"]),
            "numpy": os.path.realpath(os.path.dirname(numpy.__file__)), "numpy_version": numpy.__version__}


def _under(path: str, roots) -> bool:
    return any(path == r or path.startswith(r + "/") for r in roots)


@functools.lru_cache(maxsize=None)
def outside_libraries() -> tuple:
    """(path as linked, real path) of each library file the kernel's Python loads for numpy that lies outside the Python
    install and the system folders, read from dyld's own search log (DYLD_PRINT_SEARCHING) of one start of that Python."""
    py = python_paths()
    code = f"import sys; sys.path.append({py['site']!r}); import numpy, numpy.linalg, numpy.random, hashlib, ctypes, json"
    r = subprocess.run([py["exe"], "-I", "-S", "-c", code], capture_output=True, text=True, timeout=120,
                       env={"PATH": "/usr/bin:/bin", "DYLD_PRINT_SEARCHING": "1"})
    found = re.findall(r'found: dylib-from-disk: "([^"]+)"', r.stderr)
    if r.returncode != 0 or not found: raise RuntimeError(f"could not list the libraries the kernel needs: {r.stderr[-2000:]}")
    out = []
    for p in dict.fromkeys(found):
        real = os.path.realpath(p)
        if not _under(real, (py["prefix"], *SYSTEM_MAP)): out.append((p, real))
    return tuple(out)


def _q(p) -> str:
    s = str(p)
    if '"' in s or "\\" in s: raise ValueError(f"path not allowed in a sandbox profile: {s!r}")
    return f'"{s}"'


def profile(work, extra_deny=()) -> str:
    """The sandbox profile for one work folder: deny by default, then allow only what the kernel needs. Later rules win."""
    work = os.path.realpath(work)
    py = python_paths()
    if not py["numpy"].startswith(py["site"] + "/"): raise RuntimeError("numpy is not inside site-packages")
    libs = outside_libraries()
    sub = lambda ps: " ".join(f"(subpath {_q(p)})" for p in ps)
    meta = [f"(path-ancestors {_q(p)})" for p in (work, py["prefix"], *SYSTEM_READ)] + [f"(literal {_q(p)})" for p in SYSTEM_LINKS]
    for linked, real in libs: meta += [f"(path-ancestors {_q(linked)})", f"(literal {_q(linked)})", f"(path-ancestors {_q(real)})"]
    lines = [
        "(version 1)",
        "(deny default)",
        f"(allow process-exec (literal {_q(py['exe'])}))",            # sandbox-exec starts this Python; nothing else may run
        f"(allow file-read* file-map-executable (subpath {_q(py['prefix'])}))",
        f"(deny file-read* file-map-executable (subpath {_q(py['site'])}))",
        f"(allow file-read* file-map-executable (literal {_q(py['site'])}) (subpath {_q(py['numpy'])}))",
        f"(allow file-read* {sub(SYSTEM_READ)})",
        '(allow file-read* (literal "/"))',                         # dyld opens "/" itself to start (macOS dyld-support.sb)
        f"(allow file-map-executable {sub(SYSTEM_MAP)})",
    ]
    if libs: lines.append("(allow file-read* file-map-executable " + " ".join(f"(literal {_q(real)})" for _, real in libs) + ")")
    lines += [
        "(allow file-read-metadata " + " ".join(meta) + ")",
        '(allow file-read* file-write-data (literal "/dev/null") (literal "/dev/zero"))',
        '(allow file-read* (literal "/dev/random") (literal "/dev/urandom"))',
        f"(allow sysctl-read {' '.join(f'(sysctl-name-prefix {_q(n)})' for n in SYSCTL_PREFIXES)} {' '.join(f'(sysctl-name {_q(n)})' for n in SYSCTL_NAMES)})",
        "(allow signal (target self))",
        "(deny process-info*)",                                       # "deny default" alone left another process's details
        "(allow process-info* (target self))",                        # and command line readable (tests/test_sandbox.py)
        f"(allow file-read* file-write* (subpath {_q(work)}))",
        "(deny file-write-create (vnode-type SYMLINK FIFO))",
        "(deny file-link)",
    ]
    if extra_deny: lines.append(f"(deny file-read* file-write* {sub(os.path.realpath(p) for p in extra_deny)})")
    return "\n".join(lines) + "\n"


# ---- the code that runs inside the kernel ------------------------------------------------------------------------
KERNEL = r'''
import sys, os, io, json, time, ast, traceback
_ARGS = json.loads(sys.argv[1])
sys.path.append(_ARGS["site"])
_proto = os.fdopen(os.dup(1), "wb", buffering=0)
_inp = os.fdopen(os.dup(0), "rb", buffering=0)
_null = os.open(os.devnull, os.O_RDWR)
for _fd in (0, 1, 2): os.dup2(_null, _fd)

def _send(obj):
    b = json.dumps(obj).encode()
    _proto.write(str(len(b)).encode() + b"\n" + b)

class _Cap(io.TextIOBase):
    def __init__(self, cap): self.parts, self.n, self.cap, self.dropped = [], 0, cap, 0
    def writable(self): return True
    def write(self, s):
        s = str(s); room = self.cap - self.n
        if room > 0: self.parts.append(s[:room]); self.n += min(len(s), room)
        self.dropped += max(0, len(s) - max(room, 0))
        return len(s)
    def text(self): return "".join(self.parts)

NS = {"__name__": "__main__"}
_PRELUDE = _ARGS["prelude"]

def _run(code, name):
    cap = _Cap(_ARGS["full_cap"]); old = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = cap
    t0 = time.time(); ok = True
    try:
        tree = ast.parse(code, name, "exec")
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        exec(compile(tree, name, "exec"), NS)
        if last is not None:
            v = eval(compile(last, name, "eval"), NS)
            if v is not None: print(repr(v))
    except BaseException as e:
        ok = False
        tb = e.__traceback__.tb_next if e.__traceback__ is not None else None
        traceback.print_exception(type(e), e, None if isinstance(e, SyntaxError) else tb, file=cap)
    finally:
        sys.stdout, sys.stderr = old
    return {"ok": ok, "output": cap.text(), "dropped_chars": cap.dropped, "seconds": round(time.time() - t0, 3)}

_r = _run(_PRELUDE, "<prelude>")
_send({"ready": True, **_r})
while True:
    head = _inp.readline()
    if not head: break
    n = int(head)
    code = b""
    while len(code) < n:
        chunk = _inp.read(n - len(code))
        if not chunk: sys.exit(0)
        code += chunk
    _send(_run(code.decode(), "<block>"))
'''

PRELUDE = r'''
import os as _os
import numpy as np
NAMES = tuple(%(names)s)
SHAPES = {n: tuple(s) for n, s in %(shapes)s.items()}
with np.load("original.npz", allow_pickle=False) as _z:
    _ORIG = {n: np.array(_z[n], dtype=np.float32) for n in NAMES}
for _a in _ORIG.values(): _a.setflags(write=False)
with np.load("input_rescale.npz", allow_pickle=False) as _z:
    INPUT_MEAN = np.array(_z["mean"]); INPUT_SCALE = np.array(_z["scale"])
_EDIT = {}
if _os.path.exists("edited.npz"):
    try:
        with np.load("edited.npz", allow_pickle=False) as _z:
            _EDIT = {n: np.array(_z[n], dtype=np.float32) for n in NAMES if n in _z.files and not np.array_equal(_z[n], _ORIG[n])}
    except Exception as _e:
        print("edited.npz could not be read and was ignored:", _e)

def _write_edits():
    if not _EDIT:
        if _os.path.exists("edited.npz"): _os.remove("edited.npz")
        return
    with open(".edited_tmp.npz", "wb") as f:
        np.savez(f, **{n: _EDIT.get(n, _ORIG[n]) for n in NAMES})
    _os.replace(".edited_tmp.npz", "edited.npz")

def load_original(name):
    """The tensor exactly as in weights_dump.txt (float32 numpy array, a copy)."""
    return _ORIG[name].copy()

def load(name):
    """Your current edit of the tensor if you saved one, else the original (a copy)."""
    return (_EDIT[name] if name in _EDIT else _ORIG[name]).copy()

def save_edit(name, array):
    """Store a tensor of the same shape. Checks the name, the shape, finite values and size at most 1e6. Writes edited.npz."""
    if name not in SHAPES: raise KeyError(f"unknown tensor {name!r}; see NAMES")
    a = np.asarray(array, dtype=np.float32)
    if a.shape != SHAPES[name]: raise ValueError(f"{name}: shape {a.shape}, expected {SHAPES[name]}")
    if not np.isfinite(a).all(): raise ValueError(f"{name}: values must be finite")
    if np.abs(a).max(initial=0.0) > 1e6: raise ValueError(f"{name}: a value is above 1e6 in size")
    if np.array_equal(a, _ORIG[name]): _EDIT.pop(name, None)
    else: _EDIT[name] = a.copy()
    _write_edits()

def drop_edit(name):
    """Go back to the original for this tensor."""
    _EDIT.pop(name, None); _write_edits()

def edited():
    """Names of the tensors you changed."""
    return sorted(_EDIT)
'''


class Kernel:
    """One sandboxed kernel over one work folder. run(code) returns a dict; it never raises for a bad block."""

    def __init__(self, work, seconds: float = 300.0, names=None, shapes=None, extra_deny=(), start_seconds: float = 120.0):
        import net
        self.work = pathlib.Path(work).resolve()
        self.seconds, self.start_seconds = float(seconds), float(start_seconds)
        self.names = list(names or net.NAMES)
        self.shapes = dict(shapes or {n: list(s) for n, (_, s, _) in net.TENSORS.items()})
        self.extra_deny = tuple(extra_deny)
        self.proc, self.q, self.starts, self.start_output = None, None, 0, ""

    # ---- process ----------------------------------------------------------------------------------------------
    def command(self) -> list:
        py = python_paths()
        args = {"site": py["site"], "full_cap": FULL_CAP, "prelude": PRELUDE % {"names": json.dumps(self.names), "shapes": json.dumps(self.shapes)}}
        return [SANDBOX_EXEC, "-p", profile(self.work, self.extra_deny), py["exe"], "-I", "-S", "-c", KERNEL, json.dumps(args)]

    def start(self) -> dict:
        self.stop()
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.work), "LANG": "en_US.UTF-8", "OPENBLAS_NUM_THREADS": "4", "OMP_NUM_THREADS": "4"}
        self.proc = subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     cwd=str(self.work), env=env, start_new_session=True)
        self.q, errs = queue.Queue(), collections.deque(maxlen=50)     # stderr is only open until the kernel starts
        threading.Thread(target=self._reader, args=(self.proc, self.q), daemon=True).start()
        err_thread = threading.Thread(target=lambda f=self.proc.stderr: errs.extend(f), daemon=True); err_thread.start()
        self.starts += 1
        try:
            msg = self.q.get(timeout=self.start_seconds)
        except queue.Empty:
            self.stop(); raise RuntimeError("the kernel did not start")
        if msg is None or not msg.get("ready") or not msg.get("ok"):
            out = (msg or {}).get("output", "")
            self.stop(); err_thread.join(timeout=5)
            raise RuntimeError(f"the kernel failed to start: {out[-2000:]} {b''.join(errs).decode(errors='replace')[-2000:]}")
        self.start_output = msg.get("output", "")
        return msg

    @staticmethod
    def _reader(proc, q):
        f = proc.stdout
        try:
            while True:
                head = f.readline()
                if not head: break
                n = int(head)
                body = f.read(n)
                q.put(json.loads(body))
        except Exception:
            pass
        q.put(None)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        self.proc = None

    # ---- one block --------------------------------------------------------------------------------------------
    def run(self, code: str) -> dict:
        """{"ok", "output", "seconds", "dropped_chars", "timed_out", "restarted", "kernel_died"}."""
        restarted_before = False
        if not self.alive():
            self.start(); restarted_before = self.starts > 1
        b = code.encode()
        t0 = time.time()
        try:
            self.proc.stdin.write(str(len(b)).encode() + b"\n" + b); self.proc.stdin.flush()
            msg = self.q.get(timeout=self.seconds)
        except queue.Empty:
            self.stop(); self.start()
            return {"ok": False, "output": "", "seconds": round(time.time() - t0, 3), "dropped_chars": 0, "timed_out": True, "restarted": True,
                    "kernel_died": False, "restarted_before": restarted_before}
        except (BrokenPipeError, OSError):
            msg = None
        if msg is None:   # the kernel process ended during the block
            self.stop(); self.start()
            return {"ok": False, "output": "", "seconds": round(time.time() - t0, 3), "dropped_chars": 0, "timed_out": False, "restarted": True,
                    "kernel_died": True, "restarted_before": restarted_before}
        return {**msg, "timed_out": False, "restarted": False, "kernel_died": False, "restarted_before": restarted_before}


def write_input_rescale(work) -> pathlib.Path:
    """The exact input rescaling of the clone (frozen vecnormalize.pkl), for the kernel's INPUT_MEAN and INPUT_SCALE."""
    import numpy as np, net
    n = net.load_norm()
    p = pathlib.Path(work) / "input_rescale.npz"
    np.savez(p, mean=n["mean"].astype(np.float64), scale=np.sqrt(n["var"] + n["epsilon"]).astype(np.float64))
    return p
