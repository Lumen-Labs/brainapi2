"""Independent, ephemeral Codex sessions, open only to explicitly provisioned references."""

import json
import os
import re
import subprocess as sp
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL = os.getenv("PILOT_MODEL")


def parse(raw):
    raw = raw.strip()
    if raw.startswith("\x60\x60\x60"):
        raw = re.sub(r"^\x60\x60\x60\w*\s*|\s*\x60\x60\x60$", "", raw)
    return json.loads(raw)


def ask(prompt, model=MODEL, timeout=220, images=()):
    if not model:
        raise ValueError("Supply --model or set PILOT_MODEL to use live review")
    params = {
        "web_search": "disabled",
        "features.shell_tool": False,
        "features.apps": False,
        "features.multi_agent": False,
        "features.memories": False,
        "features.tool_search": False,
        "model_reasoning_effort": "low",
    }
    with tempfile.TemporaryDirectory(prefix="brainagent-") as tmp:
        env = {
            "PATH": os.environ["PATH"],
            "HOME": tmp,
            "CODEX_HOME": os.environ.get("CODEX_HOME", str(Path.home() / ".codex")),
            "LANG": "en_US.UTF-8",
            "TMPDIR": tmp,
        }
        cmd = [
            "codex",
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-m",
            model,
            "--json",
            "-o",
            tmp + "/last",
        ]
        for k, v in params.items():
            cmd += ["-c", k + "=" + json.dumps(v)]
        for img in images:
            cmd += ["-i", str(Path(img).resolve())]
        cmd.append("-")
        start = time.monotonic()
        try:
            p = sp.run(
                cmd,
                check=False,
                input=prompt,
                env=env,
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            msg = p.stdout
            exitcode = p.returncode
            if exitcode and not msg:
                msg = json.dumps({"type": "error", "message": p.stderr[-300:]})
        except sp.TimeoutExpired as e:
            msg = e.stdout or b""
            if isinstance(msg, bytes):
                msg = msg.decode(errors="replace")
            exitcode = 124
        seconds = round(time.monotonic() - start, 3)
        info = {
            "model": model,
            "seconds": seconds,
            "web": False,
            "calls": [],
            "errors": [],
            "usage": {},
            "exit": exitcode,
        }
        for l in msg.splitlines():
            try:
                event = json.loads(l)
            except ValueError:
                continue
            if "usage" in event:
                info["usage"] = event["usage"]
            if event.get("type") in ["error", "turn.failed"]:
                info["errors"].append(event.get("message", str(event.get("error")))[:400])
            if event.get("type") != "item.completed":
                continue
            i = event["item"]
            if i["type"] not in ["agent_message", "reasoning", "error"]:
                info["calls"].append({"type": i["type"]})
        raw = Path(tmp + "/last").read_text() if Path(tmp + "/last").exists() else ""
        info["raw"] = raw
        try:
            info["answer"] = parse(raw)
        except (ValueError, RecursionError):
            info["answer"] = None
        return info
