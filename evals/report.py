from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.arms import HYBRID_METADATA, is_brainapi
from evals.config import PUBLIC_REPORTING_DEFAULT, Settings


def _pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.1f}%"


def _ms(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.0f} ms"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    line = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([line, sep, *body])


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Use-case eval report `{report.get('run_id')}`",
        "",
        f"- Scale: **{report.get('scale')}**",
        f"- Split: `{report.get('split')}`",
        f"- Seed: `{report.get('seed')}`",
        f"- Schema: `{report.get('schema_version')}`",
        f"- Pre-registration: `{report.get('preregistration') or 'evals/PREREGISTRATION.md'}`",
        f"- Baseline tier: `{report.get('baseline_tier') or ('smoke_hash' if report.get('smoke') else 'strong')}`",
        f"- Baseline profile: `{report.get('baseline_profile') or (report.get('env') or {}).get('baseline_profile') or 'sota'}`",
        f"- Dense: `{report.get('embedding_model') or (report.get('env') or {}).get('embedding_model') or ''}`",
        f"- Reranker: `{report.get('reranker_model') or (report.get('env') or {}).get('reranker_model') or ''}`",
        f"- Answerer: `{report.get('answerer')}`",
        f"- LLM provider: `{report.get('llm_provider') or (report.get('env') or {}).get('llm_provider') or ''}`",
        f"- LLM: `{report.get('llm_model') or (report.get('env') or {}).get('llm_model') or ''}` (shared answerer, judge, raw-log agent, and any BrainAPI LLM calls)",
        f"- Raw-log step cap: `{(report.get('rawlog') or {}).get('max_steps')}`",
        (
            "- Extractive scoring is a **retrieval ceiling** (gold facts in the packed window), "
            "not LLM answer quality. Use `--answerer llm` for the shared generative answerer."
            if report.get("answerer") == "extractive"
            else "- LLM answering uses the shared prompt budget for every system."
        ),
        f"- Prompt budget: `{json.dumps(report.get('prompt_budget'))}`",
        f"- Answer prompt sha256: `{report.get('answer_prompt_sha256')}`",
        "",
        report.get("claim_policy") or "",
        "",
        "Local/small-scale numbers are not a staging result and must not be quoted as product quality.",
        "",
        "## Environment (redacted)",
        "",
        "```json",
        json.dumps(report.get("env") or {}, indent=2),
        "```",
        "",
    ]
    for use in report.get("use_cases") or []:
        name = use.get("use_case")
        lines.append(f"## {name}")
        lines.append("")
        lines.append(
            f"Documents: {use.get('n_docs')}. Questions ({use.get('split')}): {use.get('n_questions')}."
        )
        comparison = use.get("comparison") or {}
        lines.append(
            f"Head-to-head: **{comparison.get('verdict', 'n/a')}** — {comparison.get('reason', '')}"
        )
        lines.append("")
        headers = [
            "system",
            "accuracy",
            "Wilson 95%",
            "strict",
            "abstain",
            "p50 e2e",
            "p95 e2e",
            "ingest",
            "tokens",
            "$/query",
            "LLM calls",
            "as_of_mode",
            "capability notes",
        ]
        rows = []
        for sys_name, payload in (use.get("systems") or {}).items():
            metrics = payload.get("metrics") or {}
            lat = metrics.get("latency") or {}
            ingest = payload.get("ingest") or {}
            caps = payload.get("capabilities") or {}
            lo, hi = metrics.get("wilson_lo"), metrics.get("wilson_hi")
            wilson = "n/a" if lo is None or hi is None else f"{_pct(lo)}–{_pct(hi)}"
            cap_note = []
            as_of_mode = payload.get("as_of_mode") or caps.get("as_of_mode") or "—"
            if is_brainapi(sys_name) or sys_name == "brainapi":
                cap_note.append(f"conflicts={caps.get('conflict_mode')}")
            if caps.get("validity_mode"):
                cap_note.append(f"validity={caps.get('validity_mode')}")
            if caps.get("undated_corpus"):
                cap_note.append("undated_corpus")
            extra = metrics.get("conflict_pairs")
            acc = _pct(metrics.get("accuracy"))
            strict = metrics.get("strict_accuracy")
            if strict is not None:
                acc = f"{acc} (strict {_pct(strict)})"
            n_degraded = int(metrics.get("n_degraded") or 0)
            if n_degraded:
                rate = metrics.get("degraded_rate")
                rate_s = "" if rate is None else f", {_pct(rate)}"
                acc = f"{acc} ({n_degraded} degraded{rate_s})"
            if extra:
                if extra.get("unsupported"):
                    acc = f"{acc} (pair F1 unsupported)"
                elif extra.get("f1") is None:
                    acc = f"{acc} (pair F1 n/a)"
                else:
                    acc = f"{acc} (pair F1 {extra.get('f1', 0):.2f})"
            usd = metrics.get("usd_per_query")
            usd_s = "n/a" if usd is None else f"{usd:.6f}"
            rows.append(
                [
                    sys_name,
                    acc,
                    wilson,
                    _pct(metrics.get("strict_accuracy")),
                    _pct(metrics.get("abstention_rate")),
                    _ms(lat.get("p50_ms")),
                    _ms(lat.get("p95_ms")),
                    _ms(ingest.get("ingest_ms")),
                    str(metrics.get("total_tokens") or 0),
                    usd_s,
                    str(metrics.get("llm_calls") or 0),
                    str(as_of_mode),
                    "; ".join(cap_note) or "—",
                ]
            )
        lines.append(_md_table(headers, rows))
        lines.append("")
        if name == "policy_conflicts":
            lines.append("Conflict pair slices (seeded / natural / combined):")
            lines.append("")
            slice_headers = ["system", "slice", "pair F1", "precision", "recall", "n_gold"]
            slice_rows: list[list[str]] = []
            for sys_name, payload in (use.get("systems") or {}).items():
                slices = ((payload.get("metrics") or {}).get("conflict_slices") or {})
                for label in ("seeded", "natural", "combined"):
                    extra_s = slices.get(label) or {}
                    if extra_s.get("unsupported"):
                        f1_s = "unsupported"
                    elif extra_s.get("f1") is None:
                        f1_s = "n/a"
                    else:
                        f1_s = f"{extra_s.get('f1', 0):.2f}"
                    slice_rows.append(
                        [
                            sys_name,
                            label,
                            f1_s,
                            "n/a" if extra_s.get("precision") is None else f"{extra_s.get('precision'):.2f}",
                            "n/a" if extra_s.get("recall") is None else f"{extra_s.get('recall'):.2f}",
                            str(extra_s.get("n_gold") or extra_s.get("n_gold_pairs") or 0),
                        ]
                    )
            if slice_rows:
                lines.append(_md_table(slice_headers, slice_rows))
                lines.append("")
            q_headers = ["system", "slice", "accuracy", "Wilson 95%", "n"]
            q_rows: list[list[str]] = []
            for sys_name, payload in (use.get("systems") or {}).items():
                q_slices = ((payload.get("metrics") or {}).get("question_slices") or {})
                for label in ("seeded", "natural", "combined"):
                    q_s = q_slices.get(label) or {}
                    q_lo, q_hi = q_s.get("wilson_lo"), q_s.get("wilson_hi")
                    q_wilson = "n/a" if q_lo is None or q_hi is None else f"{_pct(q_lo)}–{_pct(q_hi)}"
                    q_rows.append(
                        [
                            sys_name,
                            label,
                            _pct(q_s.get("accuracy")),
                            q_wilson,
                            str(q_s.get("n") or 0),
                        ]
                    )
            if q_rows:
                lines.append("Question slices:")
                lines.append("")
                lines.append(_md_table(q_headers, q_rows))
                lines.append("")
        if name == "decision_precedent" and not (use.get("public_reporting") if "public_reporting" in use else PUBLIC_REPORTING_DEFAULT.get(name, True)):
            lines.append(
                "Excluded from public reporting by default: gold provenance cannot be established beyond synthetic fixtures. See `evals/datasets/decision_precedent/GOLD.md`."
            )
            lines.append("")
        systems = use.get("systems") or {}
        hybrid = (
            systems.get(HYBRID_METADATA)
            or systems.get("hybrid_baseline")
            or systems.get("hybrid_undated")
            or {}
        )
        tuning = hybrid.get("tuning") or {}
        if tuning.get("tuned"):
            lines.append("Hybrid tuning (dev split only):")
            lines.append("")
            lines.append("```json")
            lines.append(
                json.dumps(
                    {
                        "best_config": tuning.get("best_config"),
                        "best_dev_score": tuning.get("best_dev_score"),
                        "n_trials": tuning.get("n_trials"),
                    },
                    indent=2,
                )
            )
            lines.append("```")
            lines.append("")
            trial_rows = []
            for trial in (tuning.get("trials") or [])[:12]:
                cfg = trial.get("config") or {}
                trial_rows.append(
                    [
                        str(cfg.get("fusion")),
                        str(cfg.get("chunk_size")),
                        str(cfg.get("retrieve_k")),
                        str(cfg.get("rerank_depth")),
                        f"{trial.get('score', 0):.3f}",
                    ]
                )
            if trial_rows:
                lines.append("Top trials:")
                lines.append("")
                lines.append(
                    _md_table(
                        ["fusion", "chunk", "k", "rerank", "dev score"],
                        trial_rows,
                    )
                )
                lines.append("")
    agreement = report.get("judge_agreement") or {}
    lines.extend(
        [
            "## Judge agreement (hand-labeled sample)",
            "",
            f"- n = {agreement.get('n')}",
            f"- Cohen's kappa (exact-match vs human): {agreement.get('exact_match_kappa_vs_human')}",
            f"- Cohen's kappa (LLM judge vs human): {agreement.get('llm_judge_kappa_vs_human', 'not run')}",
            "",
            str(agreement.get("note") or ""),
            "",
            "## What this run is not",
            "",
            "- Not a claim about staging or production quality unless `scale` says so and the BrainAPI target is the staging URL.",
            "- Not a claim that BrainAPI beats hybrid search when the verdict is `undecided` or `incomplete`.",
            "- `hybrid+metadata` prefilters by validity dates; `hybrid_undated` does not. `brainapi_undated` omits validity metadata at ingest.",
            "- `rawlog` is an agent over an immutable SQLite FTS5 log (Hatchery-style). Smoke uses an extractive FTS5 shortcut; `--answerer llm` uses the same Bedrock/env chat model.",
            "- Use cases `versioned_rules` and `policy_conflicts` need product as-of / conflict features before BrainAPI numbers are decisive.",
            "- `decision_precedent` is excluded from public reporting by default.",
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def write_report(report: dict[str, Any], run_dir: Path) -> Path:
    path = run_dir / "report.md"
    path.write_text(render_markdown(report), encoding="utf-8")
    return path


def load_report(settings: Settings, run_id: str) -> dict[str, Any]:
    path = settings.runs_dir / run_id / "report.json"
    if not path.exists():
        raise SystemExit(f"No report at {path}")
    return json.loads(path.read_text(encoding="utf-8"))
