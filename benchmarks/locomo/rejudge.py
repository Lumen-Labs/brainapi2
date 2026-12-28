from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import Progress

from locomo.config import Settings
from locomo.ingest import append_jsonl, load_jsonl
from locomo.judge import judge_answer
from locomo.prompts import JUDGE_PROTOCOL_MEM0, prompt_sha256, JUDGE_SYSTEM_MEM0

console = Console()
_write_lock = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _latest_answers(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    latest: dict[tuple[str, int], dict[str, Any]] = {}
    for row in load_jsonl(path):
        sample_id = str(row.get("sample_id") or "")
        try:
            qa_index = int(row.get("qa_index"))
        except (TypeError, ValueError):
            continue
        latest[(sample_id, qa_index)] = row
    return latest


def rejudge_run(
    settings: Settings,
    run_dir: Path,
    *,
    protocol: str = JUDGE_PROTOCOL_MEM0,
    concurrency: int = 1,
    resume: bool = True,
) -> dict[str, Any]:
    settings.require_judge_llm()
    answers_path = run_dir / "answers.jsonl"
    out_path = run_dir / f"protocol_judge_{protocol}.jsonl"
    latest = _latest_answers(answers_path)
    already: set[tuple[str, int]] = set()
    if resume:
        for row in load_jsonl(out_path):
            try:
                already.add((str(row.get("sample_id") or ""), int(row.get("qa_index"))))
            except (TypeError, ValueError):
                continue

    jobs = [
        row
        for key, row in sorted(latest.items())
        if key not in already
        and not row.get("error")
        and str(row.get("prediction") or "").strip()
    ]
    if not jobs:
        console.print("[green]Nothing to rejudge.[/green]")
        scored = load_jsonl(out_path)
        n = len(scored)
        c = sum(1 for row in scored if row.get("protocol_correct"))
        return {
            "n": n,
            "correct": c,
            "accuracy": (c / n) if n else None,
            "out_path": str(out_path),
        }

    console.print(
        f"Rejudging {len(jobs)} predictions with protocol={protocol} "
        f"(concurrency={concurrency})"
    )

    def _one(row: dict[str, Any]) -> dict[str, Any]:
        judged = judge_answer(
            settings,
            str(row.get("question") or ""),
            str(row.get("gold") or ""),
            str(row.get("prediction") or ""),
            adversarial=bool(row.get("is_adversarial")),
            protocol=protocol,
            category=int(row.get("category") or 0),
        )
        record = {
            "sample_id": row.get("sample_id"),
            "qa_index": row.get("qa_index"),
            "category": row.get("category"),
            "question": row.get("question"),
            "gold": row.get("gold"),
            "prediction": row.get("prediction"),
            "strict_correct": row.get("judge_correct"),
            "protocol": protocol,
            "protocol_correct": judged.correct,
            "protocol_reason": judged.reason,
            "protocol_model": judged.model,
            "protocol_prompt_sha256": prompt_sha256(JUDGE_SYSTEM_MEM0)
            if protocol == JUDGE_PROTOCOL_MEM0
            else "",
            "timestamp": _utc_now(),
        }
        with _write_lock:
            append_jsonl(out_path, record)
        return record

    written: list[dict[str, Any]] = []
    with Progress() as progress:
        task = progress.add_task("rejudge", total=len(jobs))
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futures = [pool.submit(_one, row) for row in jobs]
            for future in as_completed(futures):
                written.append(future.result())
                progress.advance(task)

    scored = load_jsonl(out_path)
    n = len(scored)
    c = sum(1 for row in scored if row.get("protocol_correct"))
    acc = (c / n) if n else None
    console.print(
        f"[green]Protocol {protocol}: {c}/{n} = {100 * acc:.1f}%[/green]"
        if acc is not None
        else "[yellow]Protocol rejudge wrote no rows.[/yellow]"
    )
    return {"n": n, "correct": c, "accuracy": acc, "out_path": str(out_path)}
