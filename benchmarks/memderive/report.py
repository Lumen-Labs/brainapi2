from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_run(run_dir: Path, payload: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "report.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
    markdown = run_dir / "report.md"
    markdown.write_text(render_markdown(payload), encoding="utf-8")
    return path


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# MemDerive run",
        "",
        f"- world: `{payload.get('world_id')}`",
        f"- suite_version: `{payload.get('suite_version')}`",
        f"- dry_run: `{payload.get('dry_run')}`",
        "",
    ]
    if payload.get("dry_run"):
        lines.extend(
            [
                "**Offline/mock dry run only. Do not treat these numbers as DeriveMem results.**",
                "",
            ]
        )
    lines.extend(
        [
            "| arm | n | ans_acc | wilson | strict | p50_ms | p95_ms | tokens/q | $/q | refresh_explicit | refresh_implicit |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for name, block in (payload.get("arms") or {}).items():
        summary = block.get("summary") or {}
        ans = summary.get("ans_acc") or {}
        maint = summary.get("maintenance") or {}
        expl = (maint.get("refresh_explicit") or {}).get("rate")
        impl = (maint.get("refresh_implicit") or {}).get("rate")
        lat = summary.get("latency") or {}
        tok = summary.get("tokens") or {}
        wilson = ""
        if ans.get("wilson_lo") is not None:
            wilson = f"{ans['wilson_lo']:.3f}–{ans['wilson_hi']:.3f}"
        lines.append(
            "| {arm} | {n} | {acc} | {wilson} | {strict} | {p50} | {p95} | {tok} | {usd} | {ex} | {im} |".format(
                arm=name,
                n=ans.get("n"),
                acc=_fmt(ans.get("rate")),
                wilson=wilson,
                strict=_fmt(summary.get("strict_accuracy")),
                p50=_fmt(lat.get("p50_ms"), digits=1),
                p95=_fmt(lat.get("p95_ms"), digits=1),
                tok=_fmt(tok.get("total_tokens_per_query"), digits=1),
                usd=_fmt(summary.get("usd_per_query"), digits=4),
                ex=_fmt(expl),
                im=_fmt(impl),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)
