# Embeddings configuration

This page lists the embeddings providers BrainAPI can use, the environment variables each one reads, and the rules that keep vector dimensions consistent. It is built from `src/core/instances.py` (`_build_embeddings`) and `src/config.py`. Commented examples live in `.env.example`, `deploy/env.light.example` and `deploy/env.heavy.example`.

## How `EMBEDDINGS_PROVIDER` selects a client

`EMBEDDINGS_PROVIDER` is read in `src/config.py`. If it is unset, the default is `ollama` when `MODELS_MODE=local` and `azure` otherwise. The value must be one of the names accepted by the config (`ollama`, `azure`, `openai`, `gcp_vertex`, `amazon_bedrock`, `gemini`, `voyage` for embeddings), or startup fails with `Invalid provider`.

`_build_embeddings` in `src/core/instances.py` then imports the matching client module and registers it as the primary embeddings client. An unsupported name raises `Unsupported embeddings provider`. When `MODELS_MODE=remote`, the same provider is also used for the small embeddings adapter; otherwise the small adapter uses the local `EMBEDDINGS_SMALL_MODEL`.

Only the config for the selected provider is validated, so variables for other providers can stay unset.

Some other names in `src/config.py`'s provider list (`anthropic`, `anthropic_vertex`, `deepseek`) are chat-model providers and are not accepted by `_build_embeddings`.

## Providers

| `EMBEDDINGS_PROVIDER` | Required variables | Optional variables | Client |
|---|---|---|---|
| `ollama` | `OLLAMA_HOST`, `OLLAMA_PORT`, `OLLAMA_LLM_SMALL_MODEL`, `OLLAMA_LLM_LARGE_MODEL`, `EMBEDDINGS_LOCAL_MODEL` | none | `src/lib/embeddings/client_ollama.py` |
| `azure` | `AZURE_EMBEDDING_FULL_ENDPOINT`, `AZURE_EMBEDDING_KEY` | `AZURE_EMBEDDING_MODEL` (default `text-embedding-3-large`) | `src/lib/embeddings/client.py` |
| `openai` | `OPENAI_API_KEY`, `OPENAI_EMBEDDING_MODEL` (has a default of `text-embedding-3-large`) | `OPENAI_BASE_URL` | `src/lib/embeddings/client_openai.py` |
| `gcp_vertex` | `GCP_PROJECT_ID`, a credentials file at `GCP_CREDENTIALS_PATH` (default `gcp_credentials.json` in the project root), `GCP_EMBEDDING_MODEL` (default `text-embedding-005`) | `GCP_VERTEX_REGION` or `GCP_LOCATION` (default `global`) | `src/lib/embeddings/client_vertex.py` |
| `amazon_bedrock` | `BEDROCK_REGION`, `BEDROCK_EMBEDDING_MODEL` | `BEDROCK_ACCESS_KEY_ID` and `BEDROCK_SECRET_ACCESS_KEY` (set both or neither; when neither is set the default AWS credential chain is used), `BEDROCK_SESSION_TOKEN`, `BEDROCK_EMBEDDING_MAX_CHARS` (default `16000`), `BEDROCK_EMBEDDING_NORMALIZE` (default `true`) | `src/lib/embeddings/client_bedrock.py` |
| `gemini` | `GEMINI_API_KEY`, `GEMINI_EMBEDDING_MODEL` | `GEMINI_EMBEDDING_OUTPUT_DIMENSIONALITY` (positive integer) | `src/lib/embeddings/client_gemini.py` |
| `voyage` | `VOYAGE_API_KEY`, `VOYAGE_EMBEDDING_MODEL` | `VOYAGE_BASE_URL` (default `https://api.voyageai.com/v1`), `VOYAGE_EMBEDDING_OUTPUT_DIMENSION` (positive integer), `VOYAGE_EMBEDDING_INPUT_TYPE` (`query` or `document`) | `src/lib/embeddings/client_voyage.py` |

Notes:

- `EMBEDDINGS_LOCAL_MODEL` and `EMBEDDINGS_SMALL_MODEL` are required for every provider. `EmbeddingsConfig` refuses to start if either is missing. `ollama` sends `EMBEDDINGS_LOCAL_MODEL` as the model name; the local SentenceTransformer loader in `src/lib/embeddings/local.py` also reads it.
- Setting `EMBEDDINGS_PROVIDER=ollama` also builds the Ollama config, which requires all four `OLLAMA_*` variables in the table.
- Rows for providers whose pull requests have not merged yet are not listed. They are added when they merge.

## Vector dimensions

Five variables set the vector size for each store:

- `EMBEDDING_NODES_DIMENSION`
- `EMBEDDING_TRIPLETS_DIMENSION`
- `EMBEDDING_OBSERVATIONS_DIMENSION`
- `EMBEDDING_DATA_DIMENSION`
- `EMBEDDING_RELATIONSHIPS_DIMENSION`

All five are required. Each must equal the output size of the embedding model you configured. For the providers with an output-size option (`GEMINI_EMBEDDING_OUTPUT_DIMENSIONALITY`, `VOYAGE_EMBEDDING_OUTPUT_DIMENSION`), the `EMBEDDING_*_DIMENSION` values must match that setting.

BrainAPI does not resize vectors for you. If an existing vector table has a different dimension from the configured one, the PostgreSQL vector store refuses to drop or recreate it and raises `VectorDimensionMismatchError`.

## Switching models on an existing brain: `VECTOR_TABLE_SUFFIX`

Vectors from different models are not comparable, so do not point a new model at old tables. Instead set `VECTOR_TABLE_SUFFIX` to a new value. New vector tables are then created beside the existing ones (named `vectors_<store><suffix>`, in the PostgreSQL vector store) and the old tables are left untouched. The suffix may contain only letters, digits and underscore; anything else raises `Invalid VECTOR_TABLE_SUFFIX`. An empty suffix uses the default `vectors_<store>` tables. The cutover behaviour is covered by `tests/test_vector_table_cutover.py`.

## Re-embedding existing data

To fill the new tables from data you already have, use the re-embed script, `src/scripts/reembed.py`. It embeds with the currently configured provider, writes into the target-suffix tables with the same ids, and never modifies the source tables:

```sh
python -m src.scripts.reembed --brain <id> --source-suffix '' --target-suffix <suffix>
python -m src.scripts.reembed --all --source-suffix '' --target-suffix <suffix> [--batch N] [--dry-run]
```

Run `python -m src.scripts.reembed --help` for the full list of options (`--refresh`, `--force-ids`, `--reconcile`, `--reconcile-only`).
