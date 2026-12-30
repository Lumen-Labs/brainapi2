"""Inspect a draft locally. With --live, let v9 review only drafts with local errors."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from agent import MODEL, ask
from engine.hybrid import prepare
from verification.policy import inspect
from verification.selective import LIMIT, assess, needs_review

FORMATS = {
    "research": "Plain text memo up to 330 words. Use the supplied numerical source markers.",
    "presentation": "Four static 1280 by 720 top-level section.slide elements with inline CSS.",
    "frontend": "One standalone HTML file with inline CSS and JS, for desktop and phone.",
}


class UnmeteredCall(Exception):
    """The host cannot establish how many tokens the provider consumed."""


def writer_prompt(data):
    if "writer_request" in data:
        return data["writer_request"]
    task, material = data["task"], data.get("material", "")
    guide = prepare(task, material)["guide"]
    request = task + "\n\nAttached material\n" + material
    if guide:
        request += "\n\nWorking guidance\n" + guide
    contract = FORMATS[data["domain"]] + " " + data.get("contract", "")
    return request + "\n\nOutput contract\n" + contract.strip()


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true", help="Allow metered calls to the Codex CLI.")
    cli.add_argument("--model", default=MODEL)
    cli.add_argument(
        "--general-editor",
        action="store_true",
        help="Compare against a general editor without detector feedback.",
    )
    cli.add_argument(
        "--draft-tokens", type=int, help="Measured input plus output for the original draft."
    )
    cli.add_argument(
        "--limit", type=int, default=LIMIT, help="Gross token allowance including the draft."
    )
    cli.add_argument(
        "--output-dir", type=Path, help="New directory for private local records and previews."
    )
    opts = cli.parse_args(argv)
    if opts.live and (opts.draft_tokens is None or opts.draft_tokens <= 0):
        cli.error("--live requires a positive --draft-tokens count")
    if opts.limit <= 0:
        cli.error("--limit must be positive")
    try:
        data = json.load(sys.stdin)
    except json.JSONDecodeError:
        cli.error("Expected one JSON object on stdin")
    if not isinstance(data, dict) or data.get("domain") not in tuple(FORMATS):
        cli.error("Expected a JSON object with domain research, presentation or frontend")
    for key in ["task", "draft", "writer_request", "material", "contract"]:
        value = data.get(key, "")
        required = key in ("task", "draft") or (key == "writer_request" and key in data)
        if not isinstance(value, str) or (required and not value.strip()):
            cli.error(f"Invalid or missing text field {key}")
    domain, material, draft = data["domain"], data.get("material", ""), data["draft"]
    if opts.output_dir:
        opts.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    calls = []

    def invoke(phase, prompt, images):
        response = ask(prompt, model=opts.model, images=images, timeout=320)
        usage = response.get("usage") or {}
        calls.append(
            {
                "stage": phase,
                "usage": usage,
                "seconds": response["seconds"],
                "exit": response["exit"],
            }
        )
        if not isinstance(usage, dict):
            raise UnmeteredCall(phase)
        values = [usage.get("input_tokens"), usage.get("output_tokens")]
        if not all(type(v) is int and v >= 0 for v in values) or not sum(values):
            raise UnmeteredCall(phase)
        valid = response["exit"] == 0 and not response["calls"] and not response["web"]
        return (response["answer"] if valid else None), sum(values)

    code = 0
    with tempfile.TemporaryDirectory() as temp:
        dest = opts.output_dir or Path(temp)
        if opts.live:
            try:
                final, trace = assess(
                    domain,
                    writer_prompt(data),
                    material,
                    draft,
                    dest,
                    invoke,
                    draft_tokens=opts.draft_tokens,
                    limit=opts.limit,
                    general=opts.general_editor,
                )
            except UnmeteredCall as error:
                final, code = draft, 1
                trace = {
                    "status": "unmetered",
                    "stage": str(error),
                    "reason": "Incomplete provider usage. Stopped with total tokens unknown.",
                }
        else:
            report = inspect(domain, material, draft, dest / "before.jpg")
            final = draft
            trace = {
                "status": "inspection_only",
                "local": report,
                "would_review": opts.general_editor or needs_review(report),
            }
        result = {"output": final, "trace": trace, "post_draft_calls": calls}
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(run())
