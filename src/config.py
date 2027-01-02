"""
File: /config.py
Created Date: Sunday October 19th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Sunday March 29th 2026 3:27:28 am
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

# pylint: disable=too-few-public-methods

import logging
import os
import sys
from typing import Literal
import dotenv
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
_env_name = os.getenv("ENV")
_env_path = _project_root / f".env{'.' + _env_name if _env_name else ''}"
dotenv.load_dotenv(dotenv_path=_env_path)

logger = logging.getLogger(__name__)


def _normalize_openai_base_url(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    normalized = raw.strip().rstrip("/")
    if normalized in ("https://api.openai.com/v1", "https://api.openai.com"):
        return None
    return normalized


def validate_pipeline_mode(mode: str | None) -> Literal["lightweight", "accurate"]:
    if mode not in ("lightweight", "accurate"):
        raise ValueError(
            f"Invalid PIPELINE_MODE: {mode!r}. Expected 'lightweight' or 'accurate'."
        )
    return mode


def validate_ingest_architect_mode(
    mode: str | None,
) -> Literal["tooler", "schema", "batch"]:
    normalized = (mode or "batch").strip().lower()
    aliases = {
        "tooler": "tooler",
        "current": "tooler",
        "schema": "schema",
        "batch": "batch",
    }
    if normalized not in aliases:
        raise ValueError(
            f"Invalid INGEST_ARCHITECT_MODE: {mode!r}. "
            "Expected 'tooler', 'schema', or 'batch'."
        )
    return aliases[normalized]  # type: ignore[return-value]


def validate_ingest_architect_prior_context(
    mode: str | None,
) -> Literal["auto", "scratchpad", "raw"]:
    normalized = (mode or "auto").strip().lower()
    if normalized in ("auto", "scratchpad", "raw"):
        return normalized  # type: ignore[return-value]
    raise ValueError(
        f"Invalid INGEST_ARCHITECT_PRIOR_CONTEXT: {mode!r}. "
        "Expected 'auto', 'scratchpad', or 'raw'."
    )


def validate_search_fusion(value: str | None) -> Literal["rrf", "cc"]:
    normalized = (value or "rrf").strip().lower()
    if normalized in ("rrf", "cc"):
        return normalized  # type: ignore[return-value]
    raise ValueError(
        f"Invalid SEARCH_FUSION: {value!r}. Expected 'rrf' or 'cc'."
    )


def validate_context_passage_mode(
    value: str | None,
) -> Literal["hybrid", "bm25", "dense", "ilike"]:
    normalized = (value or "hybrid").strip().lower()
    if normalized in ("hybrid", "bm25", "dense", "ilike"):
        return normalized  # type: ignore[return-value]
    raise ValueError(
        f"Invalid CONTEXT_PASSAGE_MODE: {value!r}. "
        "Expected 'hybrid', 'bm25', 'dense', or 'ilike'."
    )


def validate_search_config(
    *,
    enabled: bool,
    use_dense: bool,
    use_bm25: bool,
    data_db: str,
    bm25_k1: float,
    bm25_b: float,
) -> None:
    if bm25_k1 <= 0:
        raise ValueError(f"Invalid SEARCH_BM25_K1: {bm25_k1!r}. Must be > 0.")
    if not 0.0 <= bm25_b <= 1.0:
        raise ValueError(
            f"Invalid SEARCH_BM25_B: {bm25_b!r}. Must be between 0 and 1."
        )
    if not enabled:
        return
    if use_bm25 and (data_db or "").strip().lower() != "postgresql":
        raise ValueError(
            "SEARCH_USE_BM25=true requires DATA_DB=postgresql "
            "(BM25 indexes are Postgres-only)."
        )
    if not use_dense and not use_bm25:
        raise ValueError(
            "SEARCH_ENABLED=true requires SEARCH_USE_DENSE=true "
            "and/or SEARCH_USE_BM25=true."
        )


class AzureConfig:
    """
    Configuration class for the Azure configuration.
    """

    def __init__(self):
        self.small_llm_model = os.getenv("AZURE_SMALL_LLM_MODEL", "gpt-4o-mini")
        self.large_llm_model = os.getenv("AZURE_LARGE_LLM_MODEL")
        self.llm_api_version = os.getenv("AZURE_LLM_API_VERSION") or os.getenv(
            "AZURE_LARGE_LLM_API_VERSION"
        )
        self.llm_endpoint = os.getenv("AZURE_LLM_ENDPOINT") or os.getenv(
            "AZURE_LARGE_LLM_ENDPOINT"
        )
        self.llm_subscription_key = os.getenv("AZURE_LLM_SUBSCRIPTION_KEY") or os.getenv(
            "AZURE_LARGE_LLM_SUBSCRIPTION_KEY"
        )
        self.embedding_model = os.getenv("AZURE_EMBEDDING_MODEL", "text-embedding-3-large")
        self.embedding_full_endpoint = os.getenv("AZURE_EMBEDDING_FULL_ENDPOINT")
        self.embedding_key = os.getenv("AZURE_EMBEDDING_KEY")

    def validate_llm(self):
        if [
            self.small_llm_model,
            self.large_llm_model,
            self.llm_api_version,
            self.llm_endpoint,
            self.llm_subscription_key,
        ].count(None) > 0:
            raise ValueError("Azure LLM configuration is not complete")

    def validate_embeddings(self):
        if [self.embedding_full_endpoint, self.embedding_key].count(None) > 0:
            raise ValueError("Azure embeddings configuration is not complete")


class OpenAIConfig:
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.base_url = _normalize_openai_base_url(os.getenv("OPENAI_BASE_URL"))
        self.small_llm_model = os.getenv("OPENAI_SMALL_LLM_MODEL", "gpt-4o-mini")
        self.large_llm_model = os.getenv("OPENAI_LARGE_LLM_MODEL", "gpt-4o")
        self.embedding_model = os.getenv(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"
        )

    def validate_llm(self, require_large: bool):
        if not self.api_key:
            raise ValueError("OpenAI API key is not set")
        if not self.small_llm_model:
            raise ValueError("OpenAI small LLM model is not set")
        if require_large and not self.large_llm_model:
            raise ValueError("OpenAI large LLM model is not set")

    def validate_embeddings(self):
        if not self.api_key:
            raise ValueError("OpenAI API key is not set")
        if not self.embedding_model:
            raise ValueError("OpenAI embedding model is not set")


class AnthropicConfig:
    def __init__(self):
        self.api_key = os.getenv("ANTHROPIC_API_KEY")
        self.small_llm_model = os.getenv(
            "ANTHROPIC_SMALL_LLM_MODEL", "claude-haiku-4-5"
        )
        self.large_llm_model = os.getenv(
            "ANTHROPIC_LARGE_LLM_MODEL", "claude-sonnet-4-6"
        )

    def validate_llm(self, require_large: bool):
        if not self.api_key:
            raise ValueError("Anthropic API key is not set")
        if not self.small_llm_model:
            raise ValueError("Anthropic small LLM model is not set")
        if require_large and not self.large_llm_model:
            raise ValueError("Anthropic large LLM model is not set")


class DeepSeekConfig:
    def __init__(self):
        self.api_key = os.getenv("DEEPSEEK_API_KEY")
        self.base_url = "https://api.deepseek.com"
        self.small_llm_model = os.getenv(
            "DEEPSEEK_SMALL_LLM_MODEL", "deepseek-v4-flash"
        )
        self.large_llm_model = os.getenv(
            "DEEPSEEK_LARGE_LLM_MODEL", "deepseek-v4-pro"
        )

    def validate_llm(self, require_large: bool):
        if not self.api_key:
            raise ValueError("DeepSeek API key is not set")
        if not self.small_llm_model:
            raise ValueError("DeepSeek small LLM model is not set")
        if require_large and not self.large_llm_model:
            raise ValueError("DeepSeek large LLM model is not set")


class GCPConfig:
    """
    Configuration class for the GCP configuration.
    """

    def __init__(self):
        credentials_path = os.getenv("GCP_CREDENTIALS_PATH")
        if not credentials_path:
            credentials_path = str(
                Path(__file__).parent.parent / "gcp_credentials.json"
            )
        else:
            credentials_path = os.path.expanduser(credentials_path)
            if not os.path.isabs(credentials_path):
                credentials_path = str(Path(__file__).parent.parent / credentials_path)

        logger.debug("GCP credentials_path: %s", credentials_path)
        self.credentials_path = credentials_path
        self.project_id = os.getenv("GCP_PROJECT_ID")
        self.location = (
            os.getenv("GCP_VERTEX_REGION") or os.getenv("GCP_LOCATION") or "global"
        )
        self.small_llm_model = os.getenv("GCP_SMALL_LLM_MODEL")
        self.large_llm_model = os.getenv("GCP_LARGE_LLM_MODEL")
        self.embedding_model = os.getenv("GCP_EMBEDDING_MODEL", "text-embedding-005")

    def validate_llm(self, require_large: bool):
        if not os.path.exists(self.credentials_path):
            raise FileNotFoundError(
                f"Credentials file not found at: {self.credentials_path}. "
                "Please set GCP_CREDENTIALS_PATH environment variable or place gcp_credentials.json in the project root."
            )
        required = [self.credentials_path, self.project_id, self.small_llm_model]
        if require_large:
            required.append(self.large_llm_model)
        if required.count(None) > 0:
            raise ValueError("GCP LLM configuration is not complete")

    def validate_embeddings(self):
        if not os.path.exists(self.credentials_path):
            raise FileNotFoundError(
                f"Credentials file not found at: {self.credentials_path}. "
                "Please set GCP_CREDENTIALS_PATH environment variable or place gcp_credentials.json in the project root."
            )
        if [self.credentials_path, self.project_id, self.embedding_model].count(None) > 0:
            raise ValueError("GCP embeddings configuration is not complete")


def _optional_env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None or not str(value).strip():
        return None
    return value


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def validate_vector_table_suffix(suffix: str) -> str:
    if suffix is None:
        return ""
    value = str(suffix)
    if not all(ch.isalnum() or ch == "_" for ch in value):
        raise ValueError(
            f"Invalid VECTOR_TABLE_SUFFIX: {value!r}. "
            "Use only letters, digits, and underscore."
        )
    return value


class BedrockConfig:
    def __init__(self):
        self.region = _optional_env("BEDROCK_REGION")
        self.access_key_id = _optional_env("BEDROCK_ACCESS_KEY_ID")
        self.secret_access_key = _optional_env("BEDROCK_SECRET_ACCESS_KEY")
        self.session_token = _optional_env("BEDROCK_SESSION_TOKEN")
        self.small_llm_model = os.getenv("BEDROCK_SMALL_LLM_MODEL")
        self.large_llm_model = os.getenv("BEDROCK_LARGE_LLM_MODEL")
        self.embedding_model = os.getenv("BEDROCK_EMBEDDING_MODEL")
        self.embedding_max_chars = _env_int("BEDROCK_EMBEDDING_MAX_CHARS", 16000)
        self.embedding_normalize = _env_flag("BEDROCK_EMBEDDING_NORMALIZE", True)

    def _validate_auth(self):
        if not self.region:
            raise ValueError("Bedrock authentication is not complete")
        if bool(self.access_key_id) != bool(self.secret_access_key):
            raise ValueError(
                "Bedrock access key and secret must both be set, "
                "or both unset to use the default AWS credential chain"
            )

    def validate_llm(self, require_large: bool):
        self._validate_auth()
        required = [self.small_llm_model]
        if require_large:
            required.append(self.large_llm_model)
        if required.count(None) > 0:
            raise ValueError("Bedrock LLM configuration is not complete")

    def validate_embeddings(self):
        self._validate_auth()
        if [self.embedding_model].count(None) > 0:
            raise ValueError("Bedrock embeddings configuration is not complete")


class GeminiConfig:
    """
    Configuration class for the Gemini API (API key) embeddings configuration.
    """

    def __init__(self):
        self.api_key = _optional_env("GEMINI_API_KEY")
        self.embedding_model = _optional_env("GEMINI_EMBEDDING_MODEL")
        self._output_dimensionality_raw = _optional_env(
            "GEMINI_EMBEDDING_OUTPUT_DIMENSIONALITY"
        )
        self.output_dimensionality: int | None = None
        if self._output_dimensionality_raw is not None:
            try:
                parsed = int(self._output_dimensionality_raw)
            except (TypeError, ValueError):
                parsed = 0
            self.output_dimensionality = parsed if parsed > 0 else None

    def validate_embeddings(self):
        if not self.api_key:
            raise ValueError("Gemini API key is not set")
        if not self.embedding_model:
            raise ValueError("Gemini embedding model is not set")
        if (
            self._output_dimensionality_raw is not None
            and self.output_dimensionality is None
        ):
            raise ValueError(
                "GEMINI_EMBEDDING_OUTPUT_DIMENSIONALITY must be a positive integer"
            )


class VoyageConfig:
    """
    Configuration class for the Voyage AI embeddings configuration.
    """

    _DEFAULT_BASE_URL = "https://api.voyageai.com/v1"
    _VALID_INPUT_TYPES = frozenset({"query", "document"})

    def __init__(self):
        self.api_key = _optional_env("VOYAGE_API_KEY")
        self.embedding_model = _optional_env("VOYAGE_EMBEDDING_MODEL")
        self.base_url = (_optional_env("VOYAGE_BASE_URL") or self._DEFAULT_BASE_URL).rstrip("/")
        self._output_dimension_raw = _optional_env("VOYAGE_EMBEDDING_OUTPUT_DIMENSION")
        self.output_dimension: int | None = None
        if self._output_dimension_raw is not None:
            try:
                parsed = int(self._output_dimension_raw)
            except (TypeError, ValueError):
                parsed = 0
            self.output_dimension = parsed if parsed > 0 else None
        self.input_type = _optional_env("VOYAGE_EMBEDDING_INPUT_TYPE")

    def validate_embeddings(self):
        """Validate required Voyage AI embeddings settings."""
        if not self.api_key:
            raise ValueError("Voyage API key is not set")
        if not self.embedding_model:
            raise ValueError("Voyage embedding model is not set")
        if not (
            self.base_url.startswith("https://")
            or self.base_url.startswith("http://")
        ):
            raise ValueError("VOYAGE_BASE_URL must start with http:// or https://")
        if (
            self._output_dimension_raw is not None
            and self.output_dimension is None
        ):
            raise ValueError(
                "VOYAGE_EMBEDDING_OUTPUT_DIMENSION must be a positive integer"
            )
        if (
            self.input_type is not None
            and self.input_type not in self._VALID_INPUT_TYPES
        ):
            raise ValueError(
                "VOYAGE_EMBEDDING_INPUT_TYPE must be 'query' or 'document'"
            )


class CohereConfig:
    """
    Configuration class for the Cohere embeddings configuration.
    """

    def __init__(self):
        self.api_key = _optional_env("COHERE_API_KEY")
        self.embedding_model = _optional_env("COHERE_EMBEDDING_MODEL")

    def validate_embeddings(self):
        if not self.api_key:
            raise ValueError("Cohere API key is not set")
        if not self.embedding_model:
            raise ValueError("Cohere embedding model is not set")


class RedisConfig:
    """
    Configuration class for the Redis configuration.
    """

    def __init__(self):
        self.host = os.getenv("REDIS_HOST")
        port_str = os.getenv("REDIS_PORT")
        self.port = int(port_str) if port_str else None
        self.password = os.getenv("REDIS_PASSWORD") or None

        if [self.host, self.port].count(None) > 0:
            raise ValueError("Redis configuration is not complete")


class Neo4jConfig:
    """
    Configuration class for the Neo4j configuration.
    """

    def __init__(self):
        self.host = os.getenv("NEO4J_HOST")
        self.port = os.getenv("NEO4J_PORT")
        self.username = os.getenv("NEO4J_USERNAME")
        self.password = os.getenv("NEO4J_PASSWORD")

        if [self.host, self.port, self.username, self.password].count(None) > 0:
            raise ValueError("Neo4j configuration is not complete")


class PostgreSQLConfig:
    """
    Configuration class for the PostgreSQL graph / data / vector stores.

    BrainAPI uses one Postgres database per brain. Two cluster-level names are
    therefore needed beyond the connection credentials:

      * ``system_database`` — the registry database (mirrors Mongo's
        ``MONGO_SYSTEM_DATABASE``). It stores the ``data_brains`` table that
        catalogs every brain alongside its PAT and metadata.
      * ``maintenance_database`` — the database used solely for
        ``CREATE DATABASE`` statements when a new brain is provisioned. Almost
        every cluster ships with ``postgres`` available for this role.

    ``POSTGRES_DATABASE`` is retained as the source of truth for the system
    database to preserve backwards compatibility with existing deployments.
    ``POSTGRES_SYSTEM_DATABASE`` takes precedence when set explicitly.
    """

    def __init__(self):
        self.host = os.getenv("POSTGRES_HOST")
        port_str = os.getenv("POSTGRES_PORT")
        self.port = int(port_str) if port_str else None
        self.username = os.getenv("POSTGRES_USERNAME")
        self.password = os.getenv("POSTGRES_PASSWORD")

        system_db = os.getenv("POSTGRES_SYSTEM_DATABASE") or os.getenv(
            "POSTGRES_DATABASE"
        )
        self.system_database = system_db
        self.database = system_db
        self.maintenance_database = os.getenv(
            "POSTGRES_MAINTENANCE_DATABASE", "postgres"
        )

    def validate_credentials(self) -> None:
        """Validate only what is required to open a Postgres connection."""
        if [self.host, self.port, self.username, self.password].count(None) > 0:
            raise ValueError("PostgreSQL connection configuration is not complete")

    def validate(self) -> None:
        self.validate_credentials()
        if not self.system_database:
            raise ValueError(
                "PostgreSQL system database is not configured "
                "(set POSTGRES_DATABASE or POSTGRES_SYSTEM_DATABASE)"
            )


class MilvusConfig:
    """
    Configuration class for the Milvus configuration.
    """

    def __init__(self):
        self.host = os.getenv("MILVUS_HOST")
        port_str = os.getenv("MILVUS_PORT")
        self.port = int(port_str) if port_str else None
        self.uri = os.getenv("MILVUS_URI")
        self.token = os.getenv("MILVUS_TOKEN")
        if [self.host, self.port].count(None) > 0 and [self.uri, self.token].count(
            None
        ) > 0:
            raise ValueError("Milvus configuration is not complete")


class EmbeddingsConfig:
    """
    Configuration class for the Embeddings configuration.
    """

    def __init__(self, mode: str):
        self.local_model = os.getenv("EMBEDDINGS_LOCAL_MODEL")
        self.small_model = os.getenv("EMBEDDINGS_SMALL_MODEL")

        self.embedding_nodes_dimension = (
            int(os.getenv("EMBEDDING_NODES_DIMENSION"))
            if os.getenv("EMBEDDING_NODES_DIMENSION")
            else None
        )
        self.embedding_triplets_dimension = (
            int(os.getenv("EMBEDDING_TRIPLETS_DIMENSION"))
            if os.getenv("EMBEDDING_TRIPLETS_DIMENSION")
            else None
        )
        self.embedding_observations_dimension = (
            int(os.getenv("EMBEDDING_OBSERVATIONS_DIMENSION"))
            if os.getenv("EMBEDDING_OBSERVATIONS_DIMENSION")
            else None
        )
        self.embedding_data_dimension = (
            int(os.getenv("EMBEDDING_DATA_DIMENSION"))
            if os.getenv("EMBEDDING_DATA_DIMENSION")
            else None
        )
        self.embedding_relationships_dimension = (
            int(os.getenv("EMBEDDING_RELATIONSHIPS_DIMENSION"))
            if os.getenv("EMBEDDING_RELATIONSHIPS_DIMENSION")
            else None
        )

        if [
            self.local_model,
            self.small_model,
            self.embedding_nodes_dimension,
            self.embedding_triplets_dimension,
            self.embedding_observations_dimension,
            self.embedding_data_dimension,
            self.embedding_relationships_dimension,
        ].count(None) > 0:
            raise ValueError("Embeddings configuration is not complete")


class MongoConfig:
    """
    Configuration class for the Mongo configuration.
    """

    def __init__(self):
        self.host = os.getenv("MONGO_HOST")
        self.port = int(os.getenv("MONGO_PORT")) if os.getenv("MONGO_PORT") else None
        self.username = os.getenv("MONGO_USERNAME")
        self.password = os.getenv("MONGO_PASSWORD")

        self.connection_string = os.getenv("MONGO_CONNECTION_STRING")
        self.system_database = os.getenv("MONGO_SYSTEM_DATABASE", "system")

        if [self.host, self.port, self.username, self.password].count(
            None
        ) > 0 and not self.connection_string:
            raise ValueError("Mongo configuration is not complete")


class CeleryConfig:
    """
    Configuration class for the Celery configuration.
    """

    def __init__(self):
        """
        Initialize CeleryConfig by loading the worker concurrency setting from the environment.

        Sets `self.worker_concurrency` from the `CELERY_WORKER_CONCURRENCY` environment variable and validates its presence.

        Raises:
            ValueError: If `CELERY_WORKER_CONCURRENCY` is not set.
        """
        self.worker_concurrency = os.getenv("CELERY_WORKER_CONCURRENCY")
        if [self.worker_concurrency].count(None) > 0:
            raise ValueError("Celery configuration is not complete")


class OllamaConfig:
    """
    Configuration class for the Ollama configuration.
    """

    def __init__(self):
        self.host = os.getenv("OLLAMA_HOST")
        self.port = os.getenv("OLLAMA_PORT")
        self.llm_small_model = os.getenv("OLLAMA_LLM_SMALL_MODEL")
        self.llm_large_model = os.getenv("OLLAMA_LLM_LARGE_MODEL")
        if [self.host, self.port, self.llm_small_model, self.llm_large_model].count(
            None
        ) > 0:
            raise ValueError("Ollama configuration is not complete")


def _spacy_load_retry_ttl_seconds() -> float:
    """Seconds before a failed spaCy load is retried. Default 300."""
    raw = os.getenv("SPACY_LOAD_RETRY_TTL_SECONDS", "300")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 300.0
    if value < 0:
        return 300.0
    return value


class SpacyConfig:
    """
    Configuration class for the Spacy configuration.
    """

    def __init__(self):
        self.keep_models_in_memory = (
            os.getenv("SPACY_KEEP_MODELS_IN_MEMORY", "true") == "true"
        )
        self.load_retry_ttl_seconds = _spacy_load_retry_ttl_seconds()


SEARCH_FTS_REGCONFIGS = frozenset({"italian", "spanish", "simple"})
_MODES = ("local", "remote")
_PROVIDERS = (
    "ollama",
    "azure",
    "openai",
    "anthropic",
    "anthropic_vertex",
    "deepseek",
    "gcp_vertex",
    "amazon_bedrock",
    "gemini",
    "voyage",
    "cohere",
)


class Config:
    """
    Configuration class for the application.
    """

    def __init__(self):
        """
        Initialize the application's central configuration by composing environment-backed sub-configurations and loading runtime flags.

        This constructor instantiates Azure, Redis, Neo4j, Milvus, Embeddings, Mongo, GCP, and Celery configuration objects, reads the RUN_GRAPH_CONSOLIDATOR flag into `run_graph_consolidator`, and loads the `BRAINPAT_TOKEN` into `brainpat_token`.

        Raises:
            ValueError: If `BRAINPAT_TOKEN` is not set in the environment.
        """
        self.brainpat_token = os.getenv("BRAINPAT_TOKEN")
        if not self.brainpat_token:
            raise ValueError("BrainPAT token is not set")

        self.models_mode = os.getenv("MODELS_MODE")
        if self.models_mode not in _MODES:
            raise ValueError(f"Invalid MODELS_MODE: {self.models_mode}")

        default_small_provider = "ollama" if self.models_mode == "local" else "gcp_vertex"
        default_large_provider = "ollama" if self.models_mode == "local" else "azure"
        default_embeddings_provider = (
            "ollama" if self.models_mode == "local" else "azure"
        )

        self.llm_small_provider = os.getenv("LLM_SMALL_PROVIDER", default_small_provider)
        self.llm_large_provider = os.getenv("LLM_LARGE_PROVIDER", default_large_provider)
        self.embeddings_provider = os.getenv(
            "EMBEDDINGS_PROVIDER", default_embeddings_provider
        )

        for provider in (
            self.llm_small_provider,
            self.llm_large_provider,
            self.embeddings_provider,
        ):
            if provider not in _PROVIDERS:
                raise ValueError(f"Invalid provider: {provider}")

        use_azure_llm = self.llm_small_provider == "azure" or self.llm_large_provider == "azure"
        use_azure_embeddings = self.embeddings_provider == "azure"
        use_gcp_llm = self.llm_small_provider in (
            "gcp_vertex",
            "anthropic_vertex",
        ) or self.llm_large_provider in ("gcp_vertex", "anthropic_vertex")
        use_gcp_large = self.llm_large_provider in ("gcp_vertex", "anthropic_vertex")
        use_gcp_embeddings = self.embeddings_provider == "gcp_vertex"
        use_bedrock_llm = (
            self.llm_small_provider == "amazon_bedrock"
            or self.llm_large_provider == "amazon_bedrock"
        )
        use_bedrock_large = self.llm_large_provider == "amazon_bedrock"
        use_bedrock_embeddings = self.embeddings_provider == "amazon_bedrock"
        use_openai_llm = (
            self.llm_small_provider == "openai" or self.llm_large_provider == "openai"
        )
        use_openai_large = self.llm_large_provider == "openai"
        use_openai_embeddings = self.embeddings_provider == "openai"
        use_gemini_embeddings = self.embeddings_provider == "gemini"
        use_voyage_embeddings = self.embeddings_provider == "voyage"
        use_cohere_embeddings = self.embeddings_provider == "cohere"
        use_anthropic_llm = (
            self.llm_small_provider == "anthropic"
            or self.llm_large_provider == "anthropic"
        )
        use_anthropic_large = self.llm_large_provider == "anthropic"
        use_deepseek_llm = (
            self.llm_small_provider == "deepseek"
            or self.llm_large_provider == "deepseek"
        )
        use_deepseek_large = self.llm_large_provider == "deepseek"
        use_ollama = (
            self.llm_small_provider == "ollama"
            or self.llm_large_provider == "ollama"
            or self.embeddings_provider == "ollama"
        )

        self.azure = AzureConfig() if use_azure_llm or use_azure_embeddings else None
        if self.azure is not None:
            if use_azure_llm:
                self.azure.validate_llm()
            if use_azure_embeddings:
                self.azure.validate_embeddings()

        self.gcp = GCPConfig() if use_gcp_llm or use_gcp_embeddings else None
        if self.gcp is not None:
            if use_gcp_llm:
                self.gcp.validate_llm(require_large=use_gcp_large)
            if use_gcp_embeddings:
                self.gcp.validate_embeddings()

        self.bedrock = BedrockConfig() if use_bedrock_llm or use_bedrock_embeddings else None
        if self.bedrock is not None:
            if use_bedrock_llm:
                self.bedrock.validate_llm(require_large=use_bedrock_large)
            if use_bedrock_embeddings:
                self.bedrock.validate_embeddings()

        self.openai = OpenAIConfig() if use_openai_llm or use_openai_embeddings else None
        if self.openai is not None:
            if use_openai_llm:
                self.openai.validate_llm(require_large=use_openai_large)
            if use_openai_embeddings:
                self.openai.validate_embeddings()

        self.anthropic = AnthropicConfig() if use_anthropic_llm else None
        if self.anthropic is not None:
            self.anthropic.validate_llm(require_large=use_anthropic_large)

        self.deepseek = DeepSeekConfig() if use_deepseek_llm else None
        if self.deepseek is not None:
            self.deepseek.validate_llm(require_large=use_deepseek_large)

        self.gemini = GeminiConfig() if use_gemini_embeddings else None
        if self.gemini is not None:
            self.gemini.validate_embeddings()

        self.voyage = VoyageConfig() if use_voyage_embeddings else None
        if self.voyage is not None:
            self.voyage.validate_embeddings()

        self.cohere = CohereConfig() if use_cohere_embeddings else None
        if self.cohere is not None:
            self.cohere.validate_embeddings()

        self.ollama = OllamaConfig() if use_ollama else None
        self.embeddings = EmbeddingsConfig(mode=self.models_mode)

        self.vector_db = os.getenv("VECTOR_DB", "milvus")
        self.data_db = os.getenv("DATA_DB", "mongo")
        self.graph_db = os.getenv("GRAPH_DB", "neo4j")
        self.vector_table_suffix = validate_vector_table_suffix(
            os.getenv("VECTOR_TABLE_SUFFIX") or ""
        )

        self.redis = RedisConfig()
        self.neo4j = Neo4jConfig()
        self.postgresql = PostgreSQLConfig()
        self.milvus = MilvusConfig()
        self.mongo = MongoConfig()
        self.celery = CeleryConfig()
        self.spacy = SpacyConfig()

        self.run_graph_consolidator = (
            os.getenv("RUN_GRAPH_CONSOLIDATOR", "false") == "true"
        )
        self.run_observations = os.getenv("RUN_OBSERVATIONS", "false") == "true"
        self.janitor_batch_size = int(os.getenv("JANITOR_BATCH_SIZE", "20"))
        self.ingest_max_new_tokens = int(os.getenv("INGEST_MAX_NEW_TOKENS", "8192"))
        if self.ingest_max_new_tokens < 0:
            raise ValueError("INGEST_MAX_NEW_TOKENS must be zero or a positive integer")
        self.ingest_janitor_max_llm_calls = int(
            os.getenv("INGEST_JANITOR_MAX_LLM_CALLS", "2")
        )
        # Accurate-mode hotpath: default to cheap/fast. Set false to restore legacy
        # Architect-full-text + per-create Janitor for A/B measurement.
        self.ingest_architect_per_unit = (
            os.getenv("INGEST_ARCHITECT_PER_UNIT", "true") == "true"
        )
        self.ingest_defer_janitor = (
            os.getenv("INGEST_DEFER_JANITOR", "true") == "true"
        )
        self.ingest_architect_mode: Literal["tooler", "schema", "batch"] = (
            validate_ingest_architect_mode(
                os.getenv("INGEST_ARCHITECT_MODE", "batch")
            )
        )
        self.ingest_architect_max_schema_calls = int(
            os.getenv("INGEST_ARCHITECT_MAX_SCHEMA_CALLS", "3")
        )
        self.ingest_architect_escalate_max_turns = int(
            os.getenv("INGEST_ARCHITECT_ESCALATE_MAX_TURNS", "3")
        )
        self.ingest_architect_escalate = (
            os.getenv("INGEST_ARCHITECT_ESCALATE", "true") == "true"
        )
        self.ingest_architect_dense_entity_threshold = int(
            os.getenv("INGEST_ARCHITECT_DENSE_ENTITY_THRESHOLD", "12")
        )
        self.ingest_architect_dense_max_chars = int(
            os.getenv("INGEST_ARCHITECT_DENSE_MAX_CHARS", "1200")
        )
        self.ingest_architect_prior_context: Literal[
            "auto", "scratchpad", "raw"
        ] = validate_ingest_architect_prior_context(
            os.getenv("INGEST_ARCHITECT_PRIOR_CONTEXT", "auto")
        )
        self.ingest_architect_scratchpad_token_cap = int(
            os.getenv("INGEST_ARCHITECT_SCRATCHPAD_TOKEN_CAP", "500")
        )
        self.ingest_compact_extract = (
            os.getenv("INGEST_COMPACT_EXTRACT", "false") == "true"
        )
        self.docparser_endpoint = os.getenv("DOCPARSER_ENDPOINT")
        self.docparser_token = os.getenv("DOCPARSER_TOKEN")
        self.app_host = os.getenv("APP_HOST")
        self.dashboard_url = os.getenv("DASHBOARD_URL")
        self.crawler_provider = os.getenv("CRAWLER_PROVIDER", "lumen").strip().lower()
        self.lumen_crawler_key = (os.getenv("LUMEN_CRAWLER_KEY") or "").strip()
        self.lumen_crawler_endpoint = (
            os.getenv("LUMEN_CRAWLER_ENDPOINT") or "https://crawler.lumen-labs.ai"
        ).rstrip("/")
        self.crawler_poll_timeout_seconds = int(
            os.getenv("CRAWLER_POLL_TIMEOUT_SECONDS", "900")
        )
        self.help_center_crawl_tick_seconds = int(
            os.getenv("HELP_CENTER_CRAWL_TICK_SECONDS", "900")
        )
        self.help_center_retire_max_ratio = float(
            os.getenv("HELP_CENTER_RETIRE_MAX_RATIO", "0.2")
        )
        self.help_center_retire_max_pages = int(
            os.getenv("HELP_CENTER_RETIRE_MAX_PAGES", "50")
        )
        self.help_center_recheck_max_pages = int(
            os.getenv("HELP_CENTER_RECHECK_MAX_PAGES", "50")
        )
        self.pipeline_mode: Literal["lightweight", "accurate"] = validate_pipeline_mode(
            os.getenv("PIPELINE_MODE", "accurate")
        )
        self.ocr_mode: Literal["docling", "docparser"] = os.getenv(
            "OCR_MODE", "docling"
        )
        self.agentic_architecture: Literal["custom", "langchain"] = os.getenv(
            "AGENTIC_ARCHITECTURE", "custom"
        )
        self.search_enabled = os.getenv("SEARCH_ENABLED", "false") == "true"
        self.conflict_detect_on_ingest = (
            os.getenv("CONFLICT_DETECT_ON_INGEST", "false") == "true"
        )
        self.conflict_detect_force_off = (
            os.getenv("CONFLICT_DETECT_FORCE_OFF", "false") == "true"
        )
        self.conflict_detect_llm = os.getenv("CONFLICT_DETECT_LLM", "false") == "true"
        self.conflict_detect_disallow_scan_llm = (
            os.getenv("CONFLICT_DETECT_DISALLOW_SCAN_LLM", "false") == "true"
        )
        self.conflict_detect_llm_max_pairs = int(
            os.getenv("CONFLICT_DETECT_LLM_MAX_PAIRS", "20")
        )
        self.conflict_detect_max_relationships = int(
            os.getenv("CONFLICT_DETECT_MAX_RELATIONSHIPS", "10000")
        )
        self.graph_raw_write_enabled = (
            os.getenv("GRAPH_RAW_WRITE_ENABLED", "false") == "true"
        )
        self.verified_fact_rank_boost = float(
            os.getenv("VERIFIED_FACT_RANK_BOOST", "0.15")
        )
        self.search_use_dense = os.getenv("SEARCH_USE_DENSE", "true") == "true"
        self.search_use_bm25 = os.getenv("SEARCH_USE_BM25", "true") == "true"
        community_raw = os.getenv("SEARCH_COMMUNITY_LABELS", "TYPE,CLASS,TOPIC")
        community_labels = [
            part.strip() for part in community_raw.split(",") if part.strip()
        ]
        self.search_community_labels = community_labels or [
            "TYPE",
            "CLASS",
            "TOPIC",
        ]
        self.search_neighbor_fanout = int(os.getenv("SEARCH_NEIGHBOR_FANOUT", "50"))
        self.search_fusion: Literal["rrf", "cc"] = validate_search_fusion(
            os.getenv("SEARCH_FUSION", "rrf")
        )
        self.search_fusion_alpha = float(os.getenv("SEARCH_FUSION_ALPHA", "0.5"))
        self.search_literal_fill = os.getenv("SEARCH_LITERAL_FILL", "false") == "true"
        self.search_bm25_k1 = float(os.getenv("SEARCH_BM25_K1", "1.2"))
        self.search_bm25_b = float(os.getenv("SEARCH_BM25_B", "0.75"))
        self.search_fts_regconfig = os.getenv("SEARCH_FTS_REGCONFIG", "").strip().lower()
        self.search_fts_brains = frozenset(
            part.strip()
            for part in os.getenv("SEARCH_FTS_BRAINS", "").split(",")
            if part.strip()
        )
        self.context_passage_mode: Literal[
            "hybrid", "bm25", "dense", "ilike"
        ] = validate_context_passage_mode(
            os.getenv("CONTEXT_PASSAGE_MODE", "hybrid")
        )
        validate_search_config(
            enabled=self.search_enabled,
            use_dense=self.search_use_dense,
            use_bm25=self.search_use_bm25,
            data_db=self.data_db,
            bm25_k1=self.search_bm25_k1,
            bm25_b=self.search_bm25_b,
        )

    @property
    def crawler_is_configured(self) -> bool:
        if self.crawler_provider == "lumen":
            return bool(self.lumen_crawler_key)
        return False

    def search_fts_regconfig_for_brain(self, brain_id: str) -> str | None:
        bid = (brain_id or "").strip()
        if not bid.lower().startswith("searchbench"):
            return None
        if bid not in self.search_fts_brains:
            return None
        if self.search_fts_regconfig not in SEARCH_FTS_REGCONFIGS:
            return None
        return self.search_fts_regconfig


def _build_runtime_config() -> Config:
    try:
        return Config()
    except (FileNotFoundError, ValueError) as exc:
        print(f"[brainapi] Configuration error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


config = _build_runtime_config()
