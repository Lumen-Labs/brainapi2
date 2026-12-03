from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from memderive.config import ARMS, PAPER_URL, PREREGISTERED_PATH, Settings
from memderive.dataset import download_dataset, load_world
from memderive.evaluate import evaluate_world
from memderive.report import write_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MemDerive harness for BrainAPI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("license", help="Print license findings for DeriveMem data/code")

    dl = sub.add_parser("download", help="Download DeriveMem from the original source")
    dl.add_argument("--dest", type=Path, default=None)

    dry = sub.add_parser("dry-run", help="Offline mock dry run (no live scores)")
    dry.add_argument("--run", default="memderive-dry-run")
    dry.add_argument("--arms", default=",".join(ARMS))

    ev = sub.add_parser("evaluate", help="Live evaluate (Bedrock LLM required)")
    ev.add_argument("--run", default=None)
    ev.add_argument("--world", default="tripops_w1")
    ev.add_argument("--arms", default=",".join(ARMS))
    ev.add_argument("--dry-run", action="store_true")

    sub.add_parser("preregistered", help="Print the pre-registered config")
    return parser


def _parse_arms(raw: str) -> list[str]:
    arms = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise SystemExit(f"Unknown arms {unknown}. Choose from {list(ARMS)}")
    return arms


def cmd_license(_args: argparse.Namespace, settings: Settings) -> int:
    print(json.dumps(license_findings(), indent=2))
    return 0


def license_findings() -> dict[str, Any]:
    return {
        "paper": PAPER_URL,
        "dataset_source": "https://anonymous.4open.science/r/DeriveMem-67C6",
        "eval_framework_source": "https://anonymous.4open.science/r/DerivEval-6799",
        "code_license": {
            "id": "Apache-2.0",
            "where": "https://anonymous.4open.science/r/DeriveMem-67C6/LICENSE and README License section",
            "quote": "Code is licensed under Apache-2.0.",
        },
        "data_license": {
            "id": "CC BY 4.0",
            "where": "https://anonymous.4open.science/r/DeriveMem-67C6 README License section",
            "quote": "Synthetic world data is licensed under CC BY 4.0. Identify the dataset version and source revision when using the release.",
        },
        "paper_statement": {
            "where": "https://arxiv.org/abs/2610.25373 (Reproducibility paragraph)",
            "quote": "The benchmark dataset is available at https://anonymous.4open.science/r/DeriveMem-67C6, and the evaluation framework that runs all experiments is available at https://anonymous.4open.science/r/DerivEval-6799.",
            "license_in_paper": "none found",
        },
        "mirror_terms": {
            "host": "anonymous.4open.science",
            "note": (
                "Anonymous GitHub mirror used for double-blind review. "
                "The README on that mirror is the license grant we found. "
                "Direct automated zip fetch is often blocked by a browser challenge."
            ),
        },
        "redistribution": {
            "code": "Apache-2.0 allows reproduction and distribution of the Work and Derivative Works with the license notice.",
            "data": "CC BY 4.0 allows sharing and adaptation with attribution and license notice.",
            "derived_results": (
                "Publishing benchmark scores and write-ups that use the data is "
                "compatible with CC BY 4.0 if the dataset is attributed (name, source URL, "
                "version/revision, and CC BY 4.0). This harness still does not vendor the "
                "release into git."
            ),
        },
        "harness_policy": (
            "Official worlds are downloaded at run time from the original source. "
            "This harness does not vendor the DeriveMem release into git. "
            "The bundled mock world is original fixture data, not the DeriveMem release."
        ),
    }


def cmd_download(args: argparse.Namespace, settings: Settings) -> int:
    path = download_dataset(settings, dest=args.dest)
    print(f"Dataset ready: {path}")
    return 0


def cmd_preregistered(_args: argparse.Namespace, settings: Settings) -> int:
    print(json.dumps(settings.preregistered, indent=2))
    print(f"path: {PREREGISTERED_PATH}")
    return 0


def cmd_evaluate(args: argparse.Namespace, settings: Settings, *, dry_run: bool) -> int:
    if not dry_run:
        settings.require_live_llm()
    arms = _parse_arms(getattr(args, "arms", ",".join(ARMS)))
    world = load_world(settings, mock=dry_run, world_id=None if dry_run else getattr(args, "world", None))
    client = None
    if not dry_run and any(arm.startswith("brainapi") for arm in arms):
        from memderive.client import BrainAPIClient

        client = BrainAPIClient(settings)
    try:
        payload = evaluate_world(
            settings,
            world,
            dry_run=dry_run,
            client=client,
            selected_arms=arms,
        )
    finally:
        if client is not None:
            client.close()
    run_id = args.run or (
        "memderive-dry-run"
        if dry_run
        else datetime.now(timezone.utc).strftime("memderive-%Y%m%dT%H%M%SZ")
    )
    payload["run_id"] = run_id
    payload["created_at"] = datetime.now(timezone.utc).isoformat()
    payload["license"] = license_findings()
    if dry_run:
        payload["disclaimer"] = (
            "Offline/mock dry run only. Not a DeriveMem result. Do not publish these numbers."
        )
    run_dir = settings.runs_dir / run_id
    path = write_run(run_dir, payload)
    print(f"Wrote {path}")
    if dry_run:
        print("DRY RUN ONLY — no real results claimed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.load()
    if args.command == "license":
        return cmd_license(args, settings)
    if args.command == "download":
        return cmd_download(args, settings)
    if args.command == "preregistered":
        return cmd_preregistered(args, settings)
    if args.command == "dry-run":
        return cmd_evaluate(args, settings, dry_run=True)
    if args.command == "evaluate":
        return cmd_evaluate(args, settings, dry_run=bool(args.dry_run))
    parser.error(f"unknown command {args.command}")
    return 2
