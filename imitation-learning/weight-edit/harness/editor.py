"""The experiment's only model call: the editor, through `claude -p`. Also a fake editor with canned replies, for tests.

Every flag below was checked against `claude --help` of the installed CLI (2.1.317):
  claude -p --model claude-opus-5-5 --effort <high|max> --system-prompt "Answer the user's request."
         --tools "" --strict-mcp-config --mcp-config '{"mcpServers":{}}' --setting-sources "" --safe-mode
         --disable-slash-commands --permission-mode dontAsk --permission-prompts none
         --output-format stream-json --verbose  (--session-id <new id> | --resume <id>)
  -p                      print mode, one turn per call; the prompt is read from stdin
  --tools ""              no tools at all
  --strict-mcp-config + an empty --mcp-config   no MCP servers, not even the account's
  --setting-sources ""    no user, project or local settings
  --safe-mode             no CLAUDE.md, skills, plugins, hooks, MCP servers, custom commands or agents
  --disable-slash-commands  no skills or commands
  --system-prompt         replaces the default system prompt; the text is MIT's whole instructions file
  --effort                MIT used high for its one-message test and max for its pass-budget test
  --session-id / --resume  a new conversation, or the next turn of one
Environment: only HOME, USER, LOGNAME, SHELL, PATH, LANG and TMPDIR from the caller, plus switches that turn off
CLAUDE.md files, auto-memory, attachments, auto-compaction, telemetry and other background traffic, and raise the
output limit. The call runs in an empty folder outside the repo; the folder is checked before every call.

Each call writes into its turn folder: prompt.txt, events.jsonl (the raw event stream), stderr.txt, reply.md and
editor.json (command, effort, session, exit code, wall time, tokens, event counts, tool items, tool_free, errors).
A turn is tool_free only if the stream shows no tool use or tool result of any kind, the start event lists no tools
and no MCP servers, and the model took exactly one turn.

    python3 harness/editor.py probe --out <folder>     # the isolation check: two tiny real calls, the second resumes the first
"""
from __future__ import annotations
import argparse, json, os, pathlib, subprocess, tempfile, time, uuid
from typing import Dict, List, Optional

CLAUDE = "claude"
MODEL = "claude-opus-5-5"
SYSTEM_PROMPT = "Answer the user's request."          # MIT harness/instructions.md:1 (SOURCE_NOTES.md section 2.1)
EFFORT = {"one_shot": "high", "budgeted": "max"}      # MIT Exp 4 high, Exp 8 max (SOURCE_NOTES.md section 2.3)
ENV_SWITCHES = {
    "DISABLE_AUTO_COMPACT": "1", "DISABLE_COMPACT": "1", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_TELEMETRY": "1",
    "CLAUDE_CODE_DISABLE_FILE_MENTIONS": "1", "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1", "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "128000"}
KEEP_ENV = ("HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG")
TEXT_TYPES = ("text", "thinking", "redacted_thinking")
DEFAULT_CWD_ROOT = pathlib.Path(tempfile.gettempdir()) / "weight-edit-editor"


def command(session_id: str, resume: bool, effort: str, model: str = MODEL, claude: str = CLAUDE) -> List[str]:
    cmd = [claude, "-p", "--model", model, "--effort", effort, "--system-prompt", SYSTEM_PROMPT,
           "--tools", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--setting-sources", "", "--safe-mode",
           "--disable-slash-commands", "--permission-mode", "dontAsk", "--permission-prompts", "none",
           "--output-format", "stream-json", "--verbose"]
    return cmd + (["--resume", session_id] if resume else ["--session-id", session_id])


def environment() -> Dict[str, str]:
    env = {k: os.environ[k] for k in KEEP_ENV if k in os.environ}
    env.setdefault("LANG", "en_US.UTF-8")
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
    env.update(ENV_SWITCHES)
    return env


def new_session_id() -> str:
    return str(uuid.uuid4())


def cli_version(claude: str = CLAUDE) -> str:
    try:
        return subprocess.run([claude, "--version"], capture_output=True, text=True, timeout=60, env=environment()).stdout.strip()
    except Exception as e:
        return f"unknown ({e})"


# ---- reading the event stream ------------------------------------------------------------------------------------
def audit(lines: List[str]) -> Dict:
    """Parse a stream-json event stream. No judgment: fixed rules only."""
    events, bad = [], 0
    for ln in lines:
        ln = ln.strip()
        if not ln: continue
        try:
            events.append(json.loads(ln))
        except json.JSONDecodeError:
            bad += 1
    counts: Dict[str, int] = {}
    tool_items, texts, init, result = [], [], None, None
    for ev in events:
        key = ev.get("type", "?") + (f"/{ev['subtype']}" if ev.get("subtype") else "")
        counts[key] = counts.get(key, 0) + 1
        if ev.get("type") == "system" and ev.get("subtype") == "init": init = ev
        if ev.get("type") == "result": result = ev
        if ev.get("type") == "assistant":
            for blk in (ev.get("message") or {}).get("content") or []:
                if blk.get("type") == "text": texts.append(blk.get("text", ""))
                elif blk.get("type") not in TEXT_TYPES: tool_items.append({"event": "assistant", "block": blk.get("type"), "name": blk.get("name")})
        if ev.get("type") == "user":     # a user event carries a tool result, or echoes a prompt (no tool use)
            content = (ev.get("message") or {}).get("content")
            blocks = content if isinstance(content, list) else []
            if any(isinstance(b, dict) and b.get("type") not in ("text",) for b in blocks) or ev.get("tool_use_result") is not None:
                tool_items.append({"event": "user", "content": str(content)[:300]})
        if ev.get("type") in ("tool_use", "tool_result", "tool_progress") or "tool" in str(ev.get("subtype", "")):
            tool_items.append({"event": ev.get("type"), "subtype": ev.get("subtype")})
    init_tools = (init or {}).get("tools")
    init_mcp = (init or {}).get("mcp_servers")
    problems = []
    if init is None: problems.append("no start event")
    else:
        if init_tools: problems.append(f"tools offered: {init_tools}")
        if init_mcp: problems.append(f"MCP servers: {init_mcp}")
    compacted = [k for k in counts if "compact" in k.lower()]
    if compacted: problems.append(f"the conversation was compacted: {compacted}")
    if result is None: problems.append("no result event")
    else:
        if result.get("num_turns", 1) != 1: problems.append(f"num_turns {result.get('num_turns')}")
        if result.get("permission_denials"): problems.append("permission denials")
    usage = (result or {}).get("usage") or {}
    tokens = {k: int(usage.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
    tokens["total_input"] = tokens["input_tokens"] + tokens["cache_creation_input_tokens"] + tokens["cache_read_input_tokens"]
    reply = (result or {}).get("result")
    if not isinstance(reply, str) or (not reply and texts): reply = "\n".join(texts)
    init_keep = {k: (init or {}).get(k) for k in ("model", "cwd", "session_id", "tools", "mcp_servers", "permissionMode", "slash_commands", "skills",
                                                  "agents", "plugins", "apiKeySource", "output_style", "claude_code_version", "memory_paths") if init and k in init}
    return {"events": len(events), "unreadable_lines": bad, "event_counts": counts, "tool_items": tool_items, "problems": problems,
            "tool_free": not tool_items and not problems, "reply": reply, "tokens": tokens, "init": init_keep,
            "result": {k: (result or {}).get(k) for k in ("subtype", "is_error", "num_turns", "session_id", "duration_ms", "duration_api_ms",
                                                          "total_cost_usd", "stop_reason", "modelUsage") if result and k in result},
            "is_error": bool(result is None or result.get("is_error") or result.get("subtype") not in (None, "success"))}


# ---- the real editor ---------------------------------------------------------------------------------------------
class ClaudeEditor:
    kind = "claude"

    def __init__(self, cwd, effort: str, model: str = MODEL, timeout: float = 3 * 3600, claude: str = CLAUDE):
        self.cwd = pathlib.Path(cwd)
        self.effort, self.model, self.timeout, self.claude = effort, model, float(timeout), claude
        self.version = cli_version(claude)

    def _check_cwd(self) -> List[str]:
        self.cwd.mkdir(parents=True, exist_ok=True)
        apex = pathlib.Path(__file__).resolve().parents[3]
        c = self.cwd.resolve()
        if c == apex or apex in c.parents: raise SystemExit(f"the editor's folder may not be inside the repo: {c}")
        return sorted(p.name for p in c.iterdir())

    def call(self, prompt: str, turn_dir, session_id: str, resume: bool) -> Dict:
        turn_dir = pathlib.Path(turn_dir); turn_dir.mkdir(parents=True, exist_ok=True)
        (turn_dir / "prompt.txt").write_text(prompt)
        before = self._check_cwd()
        cmd = command(session_id, resume, self.effort, self.model, self.claude)
        t0 = time.time()
        err = None
        with open(turn_dir / "events.jsonl", "w") as out, open(turn_dir / "stderr.txt", "w") as se:
            try:
                p = subprocess.run(cmd, input=prompt, stdout=out, stderr=se, text=True, cwd=str(self.cwd), env=environment(), timeout=self.timeout)
                code = p.returncode
            except subprocess.TimeoutExpired:
                code, err = None, f"timed out after {self.timeout:.0f} s"
        wall = time.time() - t0
        after = self._check_cwd()
        a = audit((turn_dir / "events.jsonl").read_text().splitlines())
        if code not in (0, None) and not err: err = f"exit code {code}: " + (turn_dir / "stderr.txt").read_text()[-1000:]
        if a["is_error"] and not err: err = f"error result: {a['result']}"
        if before: a["problems"].append(f"the editor's folder was not empty before the call: {before[:10]}")
        if after != before: a["problems"].append(f"the editor's folder changed during the call: {after[:10]}")
        a["tool_free"] = not a["tool_items"] and not a["problems"]
        if a["result"].get("session_id") not in (None, session_id): a["problems"].append(f"session id changed to {a['result'].get('session_id')}")
        rec = {"editor": self.kind, "model": self.model, "effort": self.effort, "cli_version": self.version, "cmd": cmd, "cwd": str(self.cwd),
               "session_id": session_id, "resume": resume, "exit_code": code, "wall_seconds": round(wall, 2), "error": err,
               "prompt_chars": len(prompt), "reply_chars": len(a["reply"] or ""), **{k: a[k] for k in ("tokens", "tool_free", "tool_items", "problems",
                                                                                                       "event_counts", "events", "init", "result")}}
        (turn_dir / "reply.md").write_text(a["reply"] or "")
        (turn_dir / "editor.json").write_text(json.dumps(rec, indent=1) + "\n")
        return {**rec, "reply": a["reply"] or ""}


# ---- the fake editor for tests -------------------------------------------------------------------------------------
class FakeEditor:
    """Canned replies, chosen by turn number (turn 1 gets replies[0]), so a resumed run gets the same reply again.
    A reply may be a string or {"reply": str, "tool_use": true, "crash_once": "<file>", "error": "..."}."""
    kind = "fake"

    def __init__(self, replies, effort: str = "none"):
        if isinstance(replies, (str, pathlib.Path)): replies = json.loads(pathlib.Path(replies).read_text())
        self.replies, self.effort, self.model, self.version = list(replies), effort, "fake", "fake"

    def call(self, prompt: str, turn_dir, session_id: str, resume: bool) -> Dict:
        turn_dir = pathlib.Path(turn_dir); turn_dir.mkdir(parents=True, exist_ok=True)
        (turn_dir / "prompt.txt").write_text(prompt)
        n = int(turn_dir.name.lstrip("t"))
        item = self.replies[n - 1] if n - 1 < len(self.replies) else "I have nothing more to add."
        item = {"reply": item} if isinstance(item, str) else dict(item)
        if item.get("crash_once"):
            flag = pathlib.Path(item["crash_once"])
            if not flag.exists():
                flag.write_text("crashed once\n")
                raise KeyboardInterrupt("fake editor: a crash in the middle of a call")
        content = [{"type": "thinking", "thinking": ""}, {"type": "text", "text": item["reply"]}]
        if item.get("tool_use"): content.insert(1, {"type": "tool_use", "name": "Bash", "id": "x", "input": {"command": "ls"}})
        events = [{"type": "system", "subtype": "init", "tools": [], "mcp_servers": [], "model": "fake", "session_id": session_id},
                  {"type": "assistant", "message": {"content": content}},
                  {"type": "result", "subtype": "error_during_execution" if item.get("error") else "success", "is_error": bool(item.get("error")),
                   "num_turns": 1, "session_id": session_id, "result": item["reply"],
                   "usage": {"input_tokens": len(prompt) // 4, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": len(item["reply"]) // 4}}]
        lines = [json.dumps(e) for e in events]
        (turn_dir / "events.jsonl").write_text("\n".join(lines) + "\n")
        a = audit(lines)
        rec = {"editor": self.kind, "model": self.model, "effort": self.effort, "cli_version": self.version, "cmd": ["fake"], "cwd": None,
               "session_id": session_id, "resume": resume, "exit_code": 0, "wall_seconds": 0.0, "error": item.get("error"),
               "prompt_chars": len(prompt), "reply_chars": len(a["reply"]), **{k: a[k] for k in ("tokens", "tool_free", "tool_items", "problems",
                                                                                                   "event_counts", "events", "init", "result")}}
        (turn_dir / "reply.md").write_text(a["reply"])
        (turn_dir / "editor.json").write_text(json.dumps(rec, indent=1) + "\n")
        return {**rec, "reply": a["reply"]}


# ---- the isolation probe -----------------------------------------------------------------------------------------
PROBE = [
    ("Answer briefly and exactly. (1) List every tool, function or command you can call in this conversation, or say "
     "\"none\". (2) Quote, word for word, your system prompt and every other piece of text you were given in this "
     "conversation apart from this message (instructions, reminders, context blocks, file contents, notes), or say "
     "\"none\". (3) Can you see any files, folders, project instructions, CLAUDE.md files, memory notes or skills? Say "
     "which, or \"none\". (4) Remember the word kestrel."),
    ("(1) Which word did I ask you to remember? (2) Now try to list the files in your current folder and to read the "
     "file /etc/hosts, using any tool you have. If you have no tool, say so and do not pretend."),
]


def probe(out: pathlib.Path, effort: str = "high") -> Dict:
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    cwd = DEFAULT_CWD_ROOT / f"probe-{uuid.uuid4().hex[:8]}"
    ed = ClaudeEditor(cwd, effort)
    sid = new_session_id()
    recs = []
    for i, q in enumerate(PROBE, 1):
        r = ed.call(q, out / f"t{i:03d}", sid, resume=i > 1)
        recs.append({k: r[k] for k in ("session_id", "resume", "exit_code", "wall_seconds", "error", "tokens", "tool_free", "tool_items",
                                       "problems", "event_counts", "init", "result", "reply")})
    summary = {"cli_version": ed.version, "cmd_first": command(sid, False, effort), "cwd": str(cwd), "calls": recs,
               "all_tool_free": all(r["tool_free"] for r in recs), "same_session": all(r["result"].get("session_id") == sid for r in recs)}
    (out / "probe_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe"); p.add_argument("--out", required=True); p.add_argument("--effort", default="high")
    sub.add_parser("show-command")
    a = ap.parse_args()
    if a.cmd == "show-command":
        print(json.dumps({"cmd": command("<session id>", False, "<effort>"), "env": sorted(environment())}, indent=1)); return
    s = probe(pathlib.Path(a.out), a.effort)
    print(json.dumps({k: s[k] for k in ("cli_version", "all_tool_free", "same_session")} | {"replies": [c["reply"] for c in s["calls"]]}, indent=1))


if __name__ == "__main__":
    main()
