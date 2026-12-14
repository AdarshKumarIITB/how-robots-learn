"""The scripted turn runner: one run of the weight-edit test, from making the run to its summary. No judgment anywhere.

    python3 harness/turns.py --run R --arm one_shot
    python3 harness/turns.py --run R --arm budgeted --budget 10
      [--editor claude | fake:<replies.json>] [--final-score full|skip] [--workers 8]
      [--python-cap 120 --turn-cap 300 --handoff 40 --block-seconds 300 --output-cap 10000]   (fixed when the run is made)
Run the same command again to resume a stopped run from its files.

What it does, all in code:
  1. Makes the run with run_init.py (its pass budget is fixed there), writes runner_config.json, and adds input_rescale.npz to work/.
  2. Sends the prompt (prompt_build.py) to the editor (editor.py). The editor is the only model call.
  3. one_shot: one reply. Its last edits block is applied with edits.py. Nothing else is read.
     budgeted: each reply must hold exactly one block (python, drive, submit or edits) with an explanation of at least
     MIN_WORDS words before it. Otherwise nothing runs and nothing is counted. A python block goes through rule_check.py:
     a block with a banned name comes back unrun and uncounted (the run stays valid); any other block is logged in
     R/kernel_blocks.jsonl and runs in the sandboxed kernel (sandbox.py). A drive block converts the saved edit with
     edits.py --npz --workspace and calls drive_pass.py. A final submission with passes left gets one reminder. Every
     message back ends with the passes left.
     Every HANDOFF turns, after a harness restart, and after a failed editor call, a new conversation starts with the
     task text and a handoff block. The run ends at a final submission or at the turn cap.
  4. Applies the submission (R/sub/final.npz), calls score_final.py and, if the pass rule is locked, verdict.py, and
     writes R/run_summary.json. A turn with any tool use marks the run invalid in the ledger, and so does a link the
     harness finds where it reads the editor's folder (a sandbox violation: the sandbox refuses to make links).
Every read from R/work/ (notes.md, edited.npz, a pass summary after a restart) goes through common.read_workspace_file,
which follows no link. One runner per run: R/runner.lock is held for the whole run; a second runner is refused.
Files per turn, R/turns/tNNN/: meta.json, prompt.txt, events.jsonl, stderr.txt, reply.md, editor.json, action.json, and
for a python block block.py, check.json and output_full.txt; for a drive block request.json. A failed call is kept in fail_K/.
"""
from __future__ import annotations
import argparse, datetime, fcntl, hashlib, json, os, pathlib, re, shutil, subprocess, sys, time, tempfile
from typing import Dict, List, Optional

import common, ledger

PY = sys.executable
H = common.HARNESS
MIN_WORDS = 30                      # an explanation is at least this many words of plain text before the block
ACTION_KINDS = ("python", "drive", "submit", "edits")
DEFAULTS = {"python_cap": 120, "turn_cap": 300, "handoff_every": 40, "block_seconds": 300, "output_cap": 10000, "notes_chars": 8000,
            "editor_retries": 3, "retry_wait_seconds": [60, 300, 900], "editor_timeout_seconds": 3 * 3600}

# ---- fixed messages; wording copied from MIT Exp 8 where it exists (SOURCE_NOTES.md sections 4.4, 4.7) -------------
EXPLAIN = ("EXPLAIN EVERY STEP. In every reply, before your block, explain in plain English (about 3 to 8 sentences): what the last result "
           "showed, what you conclude from it, what you will do now and why, and what outcome would confirm or refute your current hypothesis. "
           "In your final submission, also summarize the path that led to your edits. These explanations are read by the experimenters.")
MSG = {
    "python": "OUTPUT of Python run {k} of at most {cap}:\n```\n{out}\n```",
    "cut": "[output cut to {cap:,} characters: the first {head:,} and the last {tail:,} of {n:,}]",
    "timeout": "The run was stopped at the time limit of {s} seconds. The kernel was restarted: its variables are lost; your files and saved edits are kept.",
    "died": "The kernel stopped during the run. A new kernel was started: its variables are lost; your files and saved edits are kept.",
    "pass": "Test-drive pass {k} of {n} done; results in pass_{k:03d}/. Summary:\n```json\n{summary}\n```",
    "pass_refused": "The test-drive pass was refused and was not counted: {why}",
    "pass_failed": "The test-drive pass failed and was not counted: {why}",
    "edit_refused": "Your saved edit (edited.npz) could not be read, so no test-drive pass was run or counted: {why}",
    "no_explanation": ("Your reply had no explanation, so its block was NOT run (no Python run or test-drive pass was used). " + EXPLAIN +
                       " Send the block again, preceded by your explanation."),
    "no_block": "Your reply had no block, so nothing was run. Reply with exactly one block: ```python, ```drive, or your final submission (```submit or ```edits).",
    "many_blocks": "Your reply had {n} blocks, so nothing was run (no Python run or test-drive pass was used). Reply with exactly one block.",
    "rule_refused": ("Your block was NOT run and was not counted as a Python run: it uses a banned name ({flags}). Nothing else changes; "
                     "send a block without it."),
    "python_cap": "You have used all {cap} Python runs, so the block was NOT run. Test-drive passes and your final submission are still available.",
    "budget_end": "All test-drive passes are used. Make your final choice of edits (Python is still available), then send your final submission.",
    "reminder": "You still have {n} test-drive passes left. Use them, or send your final submission again to finish now.",
    "submit_failed": "Your final submission could not be used, so nothing was submitted: {why} Send a final submission again.",
    "zero_change": ("Your final submission changes no weight{detail}, so it was NOT taken and nothing was counted. Send the same final "
                    "submission again to confirm it, or send a corrected one."),
    "summary_unread": "Test-drive pass {k} of {n} was done and counted, but its summary in pass_{k:03d}/ could not be read: {why}",
    "left": "Test-drive passes left: {n}.",
}
HANDOFF = """THIS IS A RESTARTED CONVERSATION. You have been working on this task; the earlier conversation was closed {why}. {kernel}
State now: test-drive passes used {used} of {budget} ({left} left); Python runs used {py} of {pycap}; replies so far {turns} of at most {turncap}.
Your saved edit (edited.npz): {edited}.
Files in your folder: {files}.
The last {nchars:,} characters of notes.md:
```
{notes}
```
The result of your last step:
{last}"""


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def jread(p, default=None):
    p = pathlib.Path(p)
    return json.loads(p.read_text()) if p.is_file() else default


# ---- reading a reply -----------------------------------------------------------------------------------------------
def blocks(reply: str) -> List[Dict]:
    """Every fenced block: kind (the word after the fence, lower case), body, first and last line. The fence rule is the edit
    reader's (edits.FENCE_OPEN, edits.fence_closes): 3 or more backticks or tildes. An open block runs to the end."""
    from edits import FENCE_OPEN, fence_closes
    lines = reply.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out, cur = [], None
    for i, ln in enumerate(lines):
        if cur is None:
            m = FENCE_OPEN.match(ln)
            if m: cur = {"kind": m.group(2).lower(), "mark": m.group(1), "start": i, "body": []}
        elif fence_closes(ln, cur["mark"]):
            out.append({"kind": cur["kind"], "start": cur["start"], "end": i, "body": "\n".join(cur["body"]), "closed": True}); cur = None
        else:
            cur["body"].append(ln)
    if cur is not None: out.append({"kind": cur["kind"], "start": cur["start"], "end": len(lines) - 1, "body": "\n".join(cur["body"]), "closed": False})
    return out


def explanation_words(reply: str, blk: Dict, all_blocks: List[Dict]) -> int:
    """Words of plain text before the block, outside any other block."""
    lines = reply.replace("\r\n", "\n").replace("\r", "\n").split("\n")[:blk["start"]]
    inside = set()
    for b in all_blocks:
        if b["start"] < blk["start"]: inside.update(range(b["start"], b["end"] + 1))
    text = " ".join(ln for i, ln in enumerate(lines) if i not in inside)
    return len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text))


def cut(text: str, cap: int) -> str:
    if len(text) <= cap: return text
    head, tail = int(cap * 0.8), cap - int(cap * 0.8)
    return text[:head] + "\n...\n" + text[-tail:] + "\n" + MSG["cut"].format(cap=cap, head=head, tail=tail, n=len(text))


# ---- calling the harness commands ------------------------------------------------------------------------------------
def cmd(args: List[str], timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    return subprocess.run([PY, *map(str, args)], capture_output=True, text=True, cwd=str(common.WEIGHT_EDIT), timeout=timeout)


def json_head(stdout: str) -> Optional[dict]:
    """The JSON object a harness command prints, ignoring the lines after it."""
    s = stdout.strip()
    end = s.find("\nPasses left:")
    s = s[:end] if end >= 0 else s
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        try:
            return json.loads(s[s.find("{"):s.rfind("}") + 1])
        except Exception:
            return None


# ---- the runner ------------------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, run, cfg: Dict, editor=None):
        self.R = pathlib.Path(run).resolve()
        self.cfg = cfg
        self.editor = editor
        self.kernel = None
        self.fresh_process = True
        self.T = self.R / "turns"

    # -- run folder ------------------------------------------------------------------------------------------------
    def log(self, text: str):
        with open(self.R / "runner.log", "a") as f: f.write(f"{now()} {text}\n")

    def make(self):
        """Make the run once; afterwards check that the fixed settings were not changed."""
        cfg_path = self.R / "runner_config.json"
        if cfg_path.is_file():
            old = jread(cfg_path)
            for k in ("arm", "budget"):
                if self.cfg.get(k) is not None and self.cfg[k] != old[k]: raise SystemExit(f"refused: this run was made with {k}={old[k]!r}")
            self.cfg = {**old, **{k: v for k, v in self.cfg.items() if k in ("editor", "final_score", "workers") and v is not None}}
            return
        budget = self.cfg["budget"] if self.cfg["arm"] == "budgeted" else 0
        if ledger.path(self.R).is_file():           # made by run_init.py before a stop; its budget must match
            if ledger.read(self.R)["budget"] != budget: raise SystemExit(f"refused: the ledger's budget differs from {budget}")
        else:
            r = cmd([H / "run_init.py", "--run", self.R, "--budget", budget])
            if r.returncode != 0: raise SystemExit(f"run_init.py failed: {r.stdout}{r.stderr}")
        import sandbox
        sandbox.write_input_rescale(self.R / "work")
        self.cfg["budget"] = budget
        self.cfg["created"] = now()
        self.cfg["editor_cwd"] = self.cfg.get("editor_cwd") or str((pathlib.Path(tempfile.gettempdir()) / "weight-edit-editor") /
                                                                  f"{self.R.name}-{hashlib.sha256(str(self.R).encode()).hexdigest()[:8]}")
        common.write_json(cfg_path, self.cfg)
        self.T.mkdir(exist_ok=True)
        self.log(f"made the run: {json.dumps(self.cfg)}")

    def prompt(self) -> str:
        import prompt_build
        c = self.cfg
        return prompt_build.build(c["arm"], c["budget"], c["python_cap"], c["block_seconds"], c["output_cap"], c["handoff_every"], c["turn_cap"])

    # -- state, all read back from files -----------------------------------------------------------------------------
    def turn_dirs(self) -> List[pathlib.Path]:
        return sorted(p for p in self.T.glob("t[0-9][0-9][0-9]") if p.is_dir()) if self.T.is_dir() else []

    def state(self) -> Dict:
        st = {"turns": 0, "python_runs": 0, "final": None, "conversation": 0, "session_id": None, "turns_in_conv": 0, "last_action": None, "pending": None}
        for d in self.turn_dirs():
            meta, act = jread(d / "meta.json"), jread(d / "action.json")
            ed = jread(d / "editor.json")
            if meta is None: continue
            if act is None:
                if st["pending"] is not None: raise SystemExit(f"refused: two turns without a recorded action ({st['pending']['dir'].name}, {d.name})")
                st["pending"] = {"dir": d, "meta": meta, "replied": ed is not None and not ed.get("error")}
                continue
            if st["pending"] is not None: raise SystemExit(f"refused: {st['pending']['dir'].name} has no recorded action but {d.name} has one")
            st["turns"] += 1
            st["python_runs"] += int(act.get("python_run", False))
            if meta["conversation"] != st["conversation"]: st["conversation"], st["turns_in_conv"] = meta["conversation"], 0
            st["session_id"] = meta["session_id"]; st["turns_in_conv"] += 1
            st["last_action"] = act
            if act.get("final"): st["final"] = act
        return st

    def ledger(self) -> Dict:
        return ledger.read(self.R)

    def passes_left(self) -> int:
        st = self.ledger()
        return st["budget"] - st["passes_used"]

    # -- the editor call ------------------------------------------------------------------------------------------
    def call(self, d: pathlib.Path, meta: Dict, prompt: str) -> Dict:
        """One editor call with fixed retries. A failed attempt is moved to fail_K/ and retried in a new conversation."""
        import editor as ed_mod
        for attempt in range(self.cfg["editor_retries"] + 1):
            common.write_json(d / "meta.json", meta)
            rec = self.editor.call(prompt, d, meta["session_id"], meta["resume"])
            if rec.get("tool_items") or (not rec.get("error") and not rec.get("tool_free", False)):
                self.mark_invalid(f"turn {d.name}: the editor's event stream shows tool use or a setup problem: {rec.get('tool_items')} {rec.get('problems')}")
            if not rec.get("error"): return rec
            self.log(f"{d.name}: editor call failed (attempt {attempt + 1}): {rec['error']}")
            self.keep_failed(d)
            if attempt == self.cfg["editor_retries"]: break
            waits = self.cfg["retry_wait_seconds"]
            time.sleep(waits[min(attempt, len(waits) - 1)])
            if self.cfg["arm"] == "budgeted": prompt = self.handoff_prompt("because the experimenters' connection to you failed")
            meta = {**meta, "kind": "handoff" if self.cfg["arm"] == "budgeted" else "retry", "resume": False, "session_id": ed_mod.new_session_id(), "conversation": meta["conversation"] + 1,
                    "attempt": attempt + 2}
        return {"error": rec.get("error"), "failed": True}

    def keep_failed(self, d: pathlib.Path):
        k = 1
        while (d / f"fail_{k}").exists(): k += 1
        f = d / f"fail_{k}"; f.mkdir()
        for p in list(d.iterdir()):
            if p.is_file(): shutil.move(str(p), f / p.name)

    def mark_invalid(self, why: str, kind: str = "editor"):
        with ledger.locked(self.R) as st:
            st["invalid"] = True
            st["invalid_reasons"].append({"at": ledger.now(), kind: why[:2000]})
        self.log(f"run marked invalid: {why[:300]}")

    def read_work(self, name: str, **kw) -> bytes:
        """A file from the editor's folder, never through a link. A link found there marks the run invalid (sandbox violation)."""
        try:
            return common.read_workspace_file(self.R / "work", name, **kw)
        except common.WorkspaceReadError as e:
            if e.violation: self.mark_invalid(f"the harness found a link in the editor's folder: {e}", kind="sandbox_violation")
            raise

    def check_edit_report(self, rep: dict):
        if rep.get("violation"): self.mark_invalid(f"the harness found a link in the editor's folder: {rep.get('error')}", kind="sandbox_violation")

    # -- handoff ----------------------------------------------------------------------------------------------------
    def edited_summary(self) -> str:
        import net
        if not os.path.lexists(self.R / "work" / "edited.npz"): return "none saved"
        try:
            e = net.load_npz_bytes(self.read_work("edited.npz", max_bytes=16 * 2 ** 20))
        except Exception as ex:
            return f"edited.npz cannot be read ({ex})"
        base = net.load_npz(common.BUILD / "base_rounded.npz")
        ch = net.count_changed(base, e)
        return ", ".join(f"{n} ({c} weights changed)" for n, c in ch["by_tensor"].items()) or "no weight differs from the original"

    def handoff_prompt(self, why: str, kernel_restarted: Optional[bool] = None) -> str:
        st, lg = self.state(), self.ledger()
        work = self.R / "work"
        n = self.cfg["notes_chars"]
        try:
            notes = self.read_work("notes.md", tail=4 * n).decode("utf-8", errors="replace")[-n:]
        except FileNotFoundError:
            notes = "(no notes.md)"
        except (OSError, common.WorkspaceReadError) as e:
            notes = f"(notes.md was not read: {e})"
        with os.scandir(work) as it:
            files = sorted(f.name + ("/" if f.is_dir(follow_symlinks=False) else "") for f in it if f.name != common.WORKSPACE_MARK)
        last = (st["last_action"] or {}).get("message") or "(none yet)"
        if kernel_restarted is None: kernel_restarted = self.fresh_process
        kernel = ("The kernel was restarted: its variables are lost; your files and saved edits are kept." if kernel_restarted
                  else "The kernel kept running: your variables are still there.")
        h = HANDOFF.format(why=why, kernel=kernel, used=lg["passes_used"], budget=lg["budget"], left=lg["budget"] - lg["passes_used"],
                           py=st["python_runs"], pycap=self.cfg["python_cap"], turns=st["turns"], turncap=self.cfg["turn_cap"],
                           edited=self.edited_summary(), files=", ".join(files[:80]) + (" ..." if len(files) > 80 else ""),
                           nchars=self.cfg["notes_chars"], notes=notes, last=last)
        return self.prompt() + "\n\n" + h

    # -- acting on one reply (budgeted) -----------------------------------------------------------------------------
    def act(self, d: pathlib.Path, reply: str, st: Dict) -> Dict:
        t0 = time.time()
        bl = blocks(reply)
        acts = [b for b in bl if b["kind"] in ACTION_KINDS]
        a = {"kind": None, "counted_pass": False, "python_run": False, "final": False}
        if not acts:
            a.update(kind="no_block", message=MSG["no_block"])
        elif len(acts) > 1:
            a.update(kind="many_blocks", blocks=[b["kind"] for b in acts], message=MSG["many_blocks"].format(n=len(acts)))
        else:
            b = acts[0]
            words = explanation_words(reply, b, bl)
            a["block"], a["explanation_words"] = b["kind"], words
            if words < MIN_WORDS:
                a.update(kind="no_explanation", message=MSG["no_explanation"])
            elif b["kind"] == "python":
                self.act_python(d, b, st, a)
            elif b["kind"] == "drive":
                self.act_drive(d, b, a)
            else:
                self.act_submit(d, b, st, a)
        left = self.passes_left()
        msg = a["message"]
        if a.get("counted_pass") and left == 0: msg += "\n" + MSG["budget_end"]
        a["message"] = msg + "\n" + MSG["left"].format(n=left)
        a["passes_left"] = left
        a["seconds"] = round(time.time() - t0, 2)
        a["at"] = now()
        return a

    def act_python(self, d, b, st, a):
        if st["python_runs"] >= self.cfg["python_cap"]:
            a.update(kind="python_cap", message=MSG["python_cap"].format(cap=self.cfg["python_cap"])); return
        (d / "block.py").write_text(b["body"])
        r = cmd([H / "rule_check.py", "--code", d / "block.py", "--run", self.R, "--out", d / "check.json"])
        chk = jread(d / "check.json")
        if chk is None: raise RuntimeError(f"rule_check.py wrote no result: {r.stdout}{r.stderr}")
        a["rule_check"] = {"refused": chk["refused"], "flags": chk["flags"], "warnings": chk["warnings"]}
        if chk["refused"]:
            flags = "; ".join(f"line {f['line']}: {f['rule']}: {f['text']}" for f in chk["flags"][:8])
            a.update(kind="rule_refused", message=MSG["rule_refused"].format(flags=flags)); return
        k = st["python_runs"] + 1
        with open(self.R / "kernel_blocks.jsonl", "a") as f:       # every block the kernel runs, for a later audit
            f.write(json.dumps({"turn": d.name, "python_run": k, "at": now(), "sha256": chk["sha256"], "code": b["body"]}) + "\n")
        res = self.kernel.run(b["body"])
        full = res.get("output", "")
        (d / "output_full.txt").write_text(full + (f"\n[{res.get('dropped_chars', 0)} more characters were not kept]" if res.get("dropped_chars") else ""))
        out = cut(full, self.cfg["output_cap"])
        if res.get("dropped_chars"): out += f"\n[the output had {len(full) + res['dropped_chars']:,} characters]"
        msg = MSG["python"].format(k=k, cap=self.cfg["python_cap"], out=out.rstrip("\n"))
        if res.get("timed_out"): msg += "\n" + MSG["timeout"].format(s=int(self.cfg["block_seconds"]))
        if res.get("kernel_died"): msg += "\n" + MSG["died"]
        a.update(kind="python", python_run=True, run_number=k, ok=res.get("ok"), timed_out=res.get("timed_out"), kernel_died=res.get("kernel_died"),
                 kernel_seconds=res.get("seconds"), output_chars=len(full) + int(res.get("dropped_chars") or 0), message=msg)

    def act_drive(self, d, b, a):
        (d / "request.json").write_text(b["body"])
        work = self.R / "work"
        weights = common.BUILD / "base_rounded.npz"
        if os.path.lexists(work / "edited.npz"):
            out = self.R / "sub" / f"{d.name}.npz"
            r = cmd([H / "edits.py", "--npz", work / "edited.npz", "--workspace", work, "--out", out])
            if r.returncode != 0:
                rep = jread(out.with_suffix(".json"), {})
                self.check_edit_report(rep)
                a.update(kind="drive_edit_refused", message=MSG["edit_refused"].format(why=rep.get("error") or (r.stdout + r.stderr).strip()[-500:])); return
            weights = out
        a["weights"] = str(weights)
        lg = self.ledger()
        expect = lg["passes_used"] + 1
        common.write_json(d / "pass_started.json", {"expect_pass": expect, "weights": str(weights), "at": now()})
        r = cmd([H / "drive_pass.py", "--run", self.R, "--weights", weights, "--request", d / "request.json", "--workers", self.cfg["workers"]])
        (d / "drive_stdout.txt").write_text(r.stdout + ("\n" + r.stderr if r.stderr else ""))
        res = json_head(r.stdout)
        if r.returncode == 0 and res and res.get("pass"):
            summ = json.dumps(res, indent=1)
            a.update(kind="drive", counted_pass=True, pass_number=res["pass"], sim_steps=res["sim_steps"],
                     message=MSG["pass"].format(k=res["pass"], n=res["budget"], summary=cut(summ, self.cfg["output_cap"])))
        elif res and res.get("refused"):
            why = res.get("reason")
            try:
                json.loads(b["body"])
            except json.JSONDecodeError as e:
                why = f"the request is not valid JSON ({e})"
            a.update(kind="drive_refused", message=MSG["pass_refused"].format(why=why))
        else:
            why = (res or {}).get("error") or (r.stdout + r.stderr).strip()[-500:]
            a.update(kind="drive_failed", message=MSG["pass_failed"].format(why=why))

    def resume_drive(self, d) -> Optional[Dict]:
        """A pass that finished before a crash is not driven again: it is read back from the ledger and its summary."""
        started = jread(d / "pass_started.json")
        if not started: return None
        lg = self.ledger()
        if lg["passes_used"] >= started["expect_pass"] and lg["passes"][started["expect_pass"] - 1]["weights"] == started["weights"]:
            k = started["expect_pass"]
            a = {"kind": "drive", "counted_pass": True, "python_run": False, "final": False, "pass_number": k,
                 "sim_steps": lg["passes"][k - 1]["sim_steps"], "weights": started["weights"], "recovered_after_restart": True}
            try:
                res = json.loads(self.read_work(f"pass_{k:03d}/summary.json"))
            except (OSError, ValueError) as e:          # a missing, refused or broken summary: the pass still counts
                return {**a, "message": MSG["summary_unread"].format(k=k, n=lg["budget"], why=e)}
            return {**a, "message": MSG["pass"].format(k=k, n=lg["budget"], summary=cut(json.dumps(res, indent=1), self.cfg["output_cap"]))}
        return None

    def act_submit(self, d, b, st, a):
        if b["kind"] == "submit" and b["body"].strip() != "edited":
            a.update(kind="submit_failed", message=MSG["submit_failed"].format(why="a submit block must hold the single word edited.")); return
        left = self.passes_left()
        prev = (st["last_action"] or {}).get("kind")
        if left > 0 and prev not in ("early_submission", "zero_change_submission"):
            a.update(kind="early_submission", message=MSG["reminder"].format(n=left)); return
        ok, info = self.submit(b["kind"], d)
        if not ok:
            a.update(kind="submit_failed", message=MSG["submit_failed"].format(why=info["error"])); return
        if info["changed"] == 0 and prev != "zero_change_submission":    # sent back once, uncounted; sending it again confirms it
            sub = self.R / "sub"
            for ext in (".npz", ".json"): os.replace(sub / f"final{ext}", sub / f"{d.name}_unconfirmed{ext}")
            info["weights"] = str(sub / f"{d.name}_unconfirmed.npz")
            a.update(kind="zero_change_submission", unconfirmed=info, message=MSG["zero_change"].format(detail=self.zero_detail(info)))
            return
        a.update(kind="final_submission", final=True, submission=info, message="Your final submission was received.")

    @staticmethod
    def zero_detail(info: Dict) -> str:
        if info.get("applied") is None: return " (your saved edit, edited.npz, equals the original weights)"
        why = "; ".join(f"line {s['line']}: {s['error']}" for s in info.get("skip_reasons", [])[:5])
        return (f" ({info.get('read')} edit statements read, {info['applied']} applied, {info.get('skipped')} skipped"
                + (f": {why}" if why else "") + ")")

    def submit(self, kind: str, d: pathlib.Path):
        """kind 'edits': the reply's edits block; 'submit' or 'saved': work/edited.npz. Writes R/sub/final.npz and .json."""
        out = self.R / "sub" / "final.npz"
        out.parent.mkdir(exist_ok=True)
        if kind == "edits":
            r = cmd([H / "edits.py", "--reply", d / "reply.md", "--out", out]); source = f"the edits block of turn {d.name}"
        else:
            p = self.R / "work" / "edited.npz"
            if not os.path.lexists(p): return False, {"error": "there is no saved edit (edited.npz) in your folder."}
            r = cmd([H / "edits.py", "--npz", p, "--workspace", self.R / "work", "--out", out]); source = f"the saved edit (edited.npz) at turn {d.name}"
        rep = jread(out.with_suffix(".json"), {})
        self.check_edit_report(rep)
        if r.returncode != 0 or not rep.get("accepted"):
            return False, {"error": (rep.get("error") or (r.stdout + r.stderr).strip()[-500:]) + "."}
        return True, {"source": source, "weights": str(out), "changed": rep.get("changed"), "read": rep.get("read"), "applied": rep.get("applied"),
                      "skipped": len(rep.get("skipped", [])) if "skipped" in rep else None,
                      "skip_reasons": [{"line": s["line"], "error": s["error"]} for s in rep.get("skipped", [])[:20]], "digest": rep.get("digest")}

    # -- the two arms ------------------------------------------------------------------------------------------------
    def new_meta(self, t: int, kind: str, st: Dict) -> Dict:
        import editor as ed_mod
        if kind == "continue":
            return {"turn": t, "kind": kind, "resume": True, "session_id": st["session_id"], "conversation": st["conversation"], "at": now()}
        return {"turn": t, "kind": kind, "resume": False, "session_id": ed_mod.new_session_id(), "conversation": st["conversation"] + 1, "at": now()}

    def run_one_shot(self) -> str:
        st = self.state()
        if st["final"]: return "submitted"
        d = self.T / "t001"; d.mkdir(parents=True, exist_ok=True)
        if (d / "action.json").is_file(): return "submitted" if jread(d / "action.json").get("final") else "no_submission"
        pend = st["pending"]
        if pend and pend["replied"]:
            rec = jread(d / "editor.json")
        else:
            if pend: self.keep_failed(d)
            rec = self.call(d, self.new_meta(1, "first", st), self.prompt())
            if rec.get("failed"): return "editor_error"
        ok, info = self.submit("edits", d)          # no edits block, or none of its statements applied: the unchanged clone is scored
        a = {"kind": "final_submission" if ok else "submit_failed", "final": ok, "python_run": False, "counted_pass": False,
             "submission": info if ok else None, "error": None if ok else info["error"], "message": None, "at": now(),
             "no_edits_parsed": bool(ok and info.get("applied") == 0)}
        common.write_json(d / "action.json", a)
        return "submitted" if ok else "no_submission"

    def run_budgeted(self) -> str:
        import sandbox
        self.kernel = sandbox.Kernel(self.R / "work", seconds=self.cfg["block_seconds"])
        self.kernel.start()
        try:
            while True:
                st = self.state()
                if st["final"]: return "submitted"
                pend = st["pending"]
                if pend and pend["replied"]:                     # a reply was recorded but not acted on before a stop
                    d = pend["dir"]
                    a = self.resume_drive(d) or self.act(d, (d / "reply.md").read_text(), st)
                    if a.get("recovered_after_restart"):
                        a["message"] += "\n" + MSG["left"].format(n=self.passes_left())
                    common.write_json(d / "action.json", a); self.log(f"{d.name}: {a['kind']} (after a restart)")
                    continue
                if st["turns"] >= self.cfg["turn_cap"]: return "turn_cap"
                t = st["turns"] + 1
                d = self.T / f"t{t:03d}"; d.mkdir(parents=True, exist_ok=True)
                if pend: self.keep_failed(d)                     # a call that never finished: kept, then redone in a new conversation
                if t == 1:
                    meta, prompt = self.new_meta(t, "first", st), self.prompt()
                elif self.fresh_process and (st["turns"] > 0 or pend):
                    meta, prompt = self.new_meta(t, "handoff", st), self.handoff_prompt("because the experimenters' harness was restarted", True)
                elif st["turns_in_conv"] >= self.cfg["handoff_every"]:
                    meta, prompt = self.new_meta(t, "handoff", st), self.handoff_prompt(f"after {self.cfg['handoff_every']} turns", False)
                else:
                    meta, prompt = self.new_meta(t, "continue", st), st["last_action"]["message"]
                self.fresh_process = False
                rec = self.call(d, meta, prompt)
                if rec.get("failed"): return "editor_error"
                a = self.act(d, rec["reply"], self.state())
                common.write_json(d / "action.json", a)
                self.log(f"{d.name}: {a['kind']}")
        finally:
            self.kernel.stop()

    # -- the end ------------------------------------------------------------------------------------------------------
    def finish(self, end: str, t_start: float) -> Dict:
        st = self.state()
        sub = (st["final"] or {}).get("submission")
        if sub is None and self.cfg["arm"] == "budgeted" and end == "turn_cap":
            ok, info = self.submit("saved", self.T / f"t{st['turns']:03d}")
            sub = {**info, "source": "the saved edit (edited.npz) when the turn cap was reached"} if ok else None
        score_path, score = self.R / "final_score.json", None
        t0 = time.time()
        if sub and self.cfg["final_score"] == "full":
            prev = jread(score_path)
            if not (prev and prev.get("digest") == sub.get("digest")):
                r = cmd([H / "score_final.py", "--weights", sub["weights"], "--out", score_path, "--workers", self.cfg["workers"]])
                (self.R / "final_score.log").write_text(r.stdout + r.stderr)
                if r.returncode != 0: raise SystemExit(f"score_final.py failed: {r.stderr[-1000:]}")
            score = jread(score_path)
        score_seconds = round(time.time() - t0, 1)
        verdict = {"run": False, "why": "the pass rule is not locked (harness/PASS_RULE.json.lock is missing)"}
        rule = H / "PASS_RULE.json"
        if score and (H / "PASS_RULE.json.lock").is_file():
            r = cmd([H / "verdict.py", "judge", "--rule", rule, "--score", score_path, "--run", self.R, "--out", self.R / "verdict.json"])
            verdict = jread(self.R / "verdict.json") or {"run": False, "why": (r.stdout + r.stderr)[-500:]}
        summary = self.summary(end, sub, score, verdict, score_seconds, t_start)
        common.write_json(self.R / "run_summary.json", summary)
        self.log(f"finished: {end}")
        return summary

    def summary(self, end, sub, score, verdict, score_seconds, t_start) -> Dict:
        lg, st = self.ledger(), self.state()
        recs = [jread(p) for p in sorted(self.T.rglob("editor.json"))]
        tok = {k: sum(int((r.get("tokens") or {}).get(k, 0)) for r in recs) for k in
               ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens", "total_input")}
        acts = [jread(d / "action.json") for d in self.turn_dirs() if (d / "action.json").is_file()]
        kinds: Dict[str, int] = {}
        for a in acts: kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
        rows = None
        if score:
            keep = ("finished", "pass_240", "reach_178_forwards", "mean_progress", "median_progress", "v170_median_dry", "ends", "n_laps")
            rows = {s: {k: v["row"][k] for k in keep} for s, v in score["sets"].items()}
        score_steps = sum(v["sim_steps"]["total"] for v in score["sets"].values()) if score else 0
        no_edits = bool(self.cfg["arm"] == "one_shot" and sub is not None and sub.get("applied") == 0)
        sessions = [json.loads(l) for l in (self.R / "runner_sessions.jsonl").read_text().splitlines()] if (self.R / "runner_sessions.jsonl").is_file() else []
        runner_wall = round(time.time() - t_start + sum(x["seconds"] for x in sessions), 1)
        return {"run": str(self.R), "arm": self.cfg["arm"], "budget": lg["budget"], "status": "finished" if end in ("submitted", "turn_cap", "no_submission") else "stopped",
                "end": end, "valid": not lg["invalid"], "invalid_reasons": lg["invalid_reasons"],
                "submission": sub, "no_edits_parsed": no_edits, "flags": ["no edits parsed"] if no_edits else [],
                "score": rows, "verdict": verdict,
                "passes_used": lg["passes_used"], "refused_or_failed_requests": len(lg["refused"]) + len(lg["failed"]),
                "python_runs": st["python_runs"], "python_cap": self.cfg["python_cap"] if self.cfg["arm"] == "budgeted" else 0,
                "turns": st["turns"], "conversations": st["conversation"], "reply_kinds": kinds,
                "editor_calls": len(recs), "failed_editor_calls": sum(1 for r in recs if r.get("error")),
                "tool_free_all_turns": all(r.get("tool_free") for r in recs),
                "sim_steps": {"passes": lg["sim_steps_total"], "final_score": score_steps, "total": lg["sim_steps_total"] + score_steps},
                "tokens": tok, "editor": {"kind": self.cfg["editor"].split(":")[0], "model": recs[0].get("model") if recs else None,
                                          "effort": recs[0].get("effort") if recs else None, "cli_version": recs[0].get("cli_version") if recs else None},
                "wall_seconds": {"editor": round(sum(float(r.get("wall_seconds") or 0) for r in recs), 1),
                                 "actions": round(sum(float(a.get("seconds") or 0) for a in acts), 1), "final_score": score_seconds, "runner": runner_wall},
                "config": self.cfg, "finished_at": now()}

    def go(self) -> Dict:
        t_start = time.time()
        self.make()
        with open(self.R / "runner.lock", "a") as lk:              # one runner per run, held until this runner ends
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"refused: another runner is working on this run ({self.R / 'runner.lock'} is held)")
            return self._go(t_start)

    def _go(self, t_start: float) -> Dict:
        self.log(f"start ({'resume' if self.turn_dirs() else 'new'})")
        if self.editor is None: self.editor = make_editor(self.cfg)
        try:
            end = self.run_one_shot() if self.cfg["arm"] == "one_shot" else self.run_budgeted()
            if end == "editor_error":
                s = {"run": str(self.R), "status": "stopped", "end": end, "at": now(), "why": "the editor call failed after its retries; run the same command to resume"}
                common.write_json(self.R / "run_summary.json", s); self.log("stopped: editor_error")
                return s
            return self.finish(end, t_start)
        finally:
            with open(self.R / "runner_sessions.jsonl", "a") as f:
                f.write(json.dumps({"started": datetime.datetime.fromtimestamp(t_start).isoformat(timespec="seconds"), "ended": now(),
                                    "seconds": round(time.time() - t_start, 1)}) + "\n")


def make_editor(cfg: Dict):
    import editor
    spec = cfg["editor"]
    if spec.startswith("fake:"):
        return editor.FakeEditor(spec[5:], effort=cfg["effort"])
    if spec != "claude": raise SystemExit(f"unknown editor {spec!r}")
    return editor.ClaudeEditor(cfg["editor_cwd"], cfg["effort"], timeout=cfg["editor_timeout_seconds"])


def config_from_args(a) -> Dict:
    import editor
    c = dict(DEFAULTS)
    c.update(arm=a.arm, budget=a.budget, editor=a.editor or "claude", final_score=a.final_score or "full", workers=a.workers or 8,
             effort=editor.EFFORT[a.arm] if a.arm else None, model=editor.MODEL, min_explanation_words=MIN_WORDS)
    for k in ("python_cap", "turn_cap", "handoff_every", "block_seconds", "output_cap", "editor_retries"):
        v = getattr(a, k, None)
        if v is not None: c[k] = v
    if a.retry_wait is not None: c["retry_wait_seconds"] = [a.retry_wait]
    if a.editor_cwd: c["editor_cwd"] = a.editor_cwd
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--arm", choices=("one_shot", "budgeted"))
    ap.add_argument("--budget", type=int); ap.add_argument("--editor"); ap.add_argument("--final-score", choices=("full", "skip"))
    ap.add_argument("--workers", type=int); ap.add_argument("--python-cap", type=int); ap.add_argument("--turn-cap", type=int)
    ap.add_argument("--handoff", dest="handoff_every", type=int); ap.add_argument("--block-seconds", type=int); ap.add_argument("--output-cap", type=int)
    ap.add_argument("--editor-retries", type=int); ap.add_argument("--retry-wait", type=float); ap.add_argument("--editor-cwd")
    a = ap.parse_args()
    run = pathlib.Path(a.run).resolve()
    if not (run / "runner_config.json").is_file():
        if a.arm is None: raise SystemExit("--arm is needed to make a new run")
        if a.arm == "budgeted" and a.budget is None: raise SystemExit("--budget is needed for the budgeted arm")
        cfg = config_from_args(a)
    else:
        cfg = {"arm": a.arm, "budget": a.budget, "editor": a.editor, "final_score": a.final_score, "workers": a.workers}
    s = Runner(run, cfg).go()
    print(json.dumps({k: s.get(k) for k in ("status", "end", "valid", "flags", "passes_used", "python_runs", "turns", "sim_steps", "tokens", "score", "submission")}, indent=1))
    sys.exit(0 if s.get("status") == "finished" else 3)


if __name__ == "__main__":
    main()
