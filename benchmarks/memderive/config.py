from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parent
BENCHMARKS_ROOT = PACKAGE_DIR.parent
REPO_ROOT = BENCHMARKS_ROOT.parent
DATA_DIR = BENCHMARKS_ROOT / "data" / "memderive"
RUNS_DIR = BENCHMARKS_ROOT / "runs"
PREREGISTERED_PATH = PACKAGE_DIR / "preregistered.json"

DATASET_SOURCE = "https://anonymous.4open.science/r/DeriveMem-67C6"
PAPER_URL = "https://arxiv.org/abs/2610.25373"
PAPER_HTML_URL = "https://arxiv.org/html/2610.25373"
FORBIDDEN_BRAIN_PREFIXES = (
    "beam",
    "demorecsys",
    "lme",
    "locomoconv",
    "longmemeval",
    "searchbench",
)
DEFAULT_BRAIN_PREFIX = "memderive"
ARMS = (
    "bm25_event",
    "rawlog_agentic",
    "hybrid",
    "brainapi",
    "brainapi_rawlog",
)


def _first_env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return default


def load_preregistered(path: Path | None = None) -> dict[str, Any]:
    target = path or PREREGISTERED_PATH
    with target.open(encoding="utf-8") as handle:
        return json.load(handle)


def _bool_env(*names: str, default: bool = False) -> bool:
    raw = _first_env(*names).strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _float_env(*names: str, default: float | None = None) -> float | None:
    raw = _first_env(*names).strip()
    if not raw:
        return default
    return float(raw)


@dataclass
class Settings:
    brainapi_url: str
    brainpat_token: str
    llm_provider: str
    llm_api_key: str
    llm_base_url: str | None
    answer_model: str
    judge_model: str
    enable_llm_judge: bool
    embedding_provider: str
    embedding_model: str
    embedding_api_key: str
    embedding_base_url: str | None
    reranker: str
    reranker_model: str
    aws_region: str
    dataset_dir: Path
    dataset_url: str
    runs_dir: Path
    brain_prefix: str
    prompt_budget: dict[str, Any]
    retrieve_k: int
    input_usd_per_1m: float | None
    output_usd_per_1m: float | None
    preregistered: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        env_file: Path | None = None,
        *,
        preregistered_path: Path | None = None,
    ) -> "Settings":
        if env_file is None:
            env_file = BENCHMARKS_ROOT / ".env"
        if env_file.exists():
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)

        prereg = load_preregistered(preregistered_path)
        budget = dict(prereg.get("prompt_budget") or {})
        retrieve_k = int(prereg.get("k") or budget.get("max_passages") or 15)
        return cls(
            brainapi_url=_first_env(
                "MEMDERIVE_BRAINAPI_URL", "BRAINAPI_URL", default="http://localhost:8000"
            ).rstrip("/"),
            brainpat_token=_first_env(
                "MEMDERIVE_BRAINPAT_TOKEN", "BRAINPAT_TOKEN"
            ),
            llm_provider=_first_env("MEMDERIVE_LLM_PROVIDER").lower(),
            llm_api_key=_first_env("MEMDERIVE_LLM_API_KEY"),
            llm_base_url=_first_env("MEMDERIVE_LLM_BASE_URL") or None,
            answer_model=_first_env("MEMDERIVE_ANSWER_MODEL"),
            judge_model=_first_env("MEMDERIVE_JUDGE_MODEL"),
            enable_llm_judge=_bool_env("MEMDERIVE_ENABLE_LLM_JUDGE"),
            embedding_provider=_first_env("MEMDERIVE_EMBEDDING_PROVIDER").lower(),
            embedding_model=_first_env("MEMDERIVE_EMBEDDING_MODEL"),
            embedding_api_key=_first_env("MEMDERIVE_EMBEDDING_API_KEY"),
            embedding_base_url=_first_env("MEMDERIVE_EMBEDDING_BASE_URL") or None,
            reranker=_first_env("MEMDERIVE_RERANKER").lower(),
            reranker_model=_first_env("MEMDERIVE_RERANKER_MODEL"),
            aws_region=_first_env("AWS_REGION", "AWS_DEFAULT_REGION"),
            dataset_dir=Path(
                _first_env("MEMDERIVE_DATASET_DIR", default=str(DATA_DIR))
            ),
            dataset_url=_first_env(
                "MEMDERIVE_DATASET_URL", default=DATASET_SOURCE
            ),
            runs_dir=Path(_first_env("MEMDERIVE_RUNS_DIR", default=str(RUNS_DIR))),
            brain_prefix=_first_env(
                "MEMDERIVE_BRAIN_PREFIX", default=DEFAULT_BRAIN_PREFIX
            ),
            prompt_budget=budget,
            retrieve_k=retrieve_k,
            input_usd_per_1m=_float_env("MEMDERIVE_INPUT_USD_PER_1M"),
            output_usd_per_1m=_float_env("MEMDERIVE_OUTPUT_USD_PER_1M"),
            preregistered=prereg,
        )

    def require_brainapi(self) -> None:
        if not self.brainpat_token:
            raise SystemExit("Set BRAINPAT_TOKEN or MEMDERIVE_BRAINPAT_TOKEN.")

    def require_live_llm(self) -> None:
        if self.llm_provider != "bedrock":
            raise SystemExit(
                "Live MemDerive runs require MEMDERIVE_LLM_PROVIDER=bedrock "
                "for every LLM step (answer model and optional judge). "
                "Use --dry-run for the offline mock. No model id is shipped."
            )
        if not self.answer_model:
            raise SystemExit(
                "Set MEMDERIVE_ANSWER_MODEL to a Bedrock model id. "
                "This harness does not ship a default model name."
            )
        if self.enable_llm_judge and not (self.judge_model or self.answer_model):
            raise SystemExit(
                "MEMDERIVE_ENABLE_LLM_JUDGE is set; also set MEMDERIVE_JUDGE_MODEL "
                "(Bedrock). Paper MemDerive scoring is deterministic exact match; "
                "an LLM judge is an optional overlay."
            )

    def require_live_embeddings(self) -> None:
        provider = self.embedding_provider
        if provider in {"", "hash"}:
            raise SystemExit(
                "Live hybrid runs need MEMDERIVE_EMBEDDING_PROVIDER=bedrock "
                "or local (open weights). Hash embeddings are dry-run only. "
                "Set MEMDERIVE_EMBEDDING_MODEL; no default model name is shipped."
            )
        if provider not in {"bedrock", "local", "sentence-transformers", "openai-compatible"}:
            raise SystemExit(
                "MEMDERIVE_EMBEDDING_PROVIDER must be bedrock, local, "
                "or openai-compatible (for a Bedrock-compatible embeddings endpoint)."
            )
        if not self.embedding_model:
            raise SystemExit(
                "Set MEMDERIVE_EMBEDDING_MODEL. No default embedding model name is shipped."
            )

    def brain_id_for(self, world_id: str) -> str:
        slug = "".join(ch for ch in f"{self.brain_prefix}{world_id}" if ch.isalnum())
        lowered = slug.lower()
        if any(lowered.startswith(prefix) for prefix in FORBIDDEN_BRAIN_PREFIXES):
            raise SystemExit(f"Refusing brain_id={slug!r}.")
        if not lowered.startswith(self.brain_prefix.lower()):
            raise SystemExit(
                f"MemDerive brains must start with {self.brain_prefix!r}."
            )
        return lowered
