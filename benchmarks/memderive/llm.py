from __future__ import annotations

import json
import os
import re
from typing import Any

from memderive.config import Settings


class LLMResult:
    def __init__(
        self,
        text: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        model: str = "",
        latency_ms: float = 0.0,
    ) -> None:
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens
        self.model = model
        self.latency_ms = latency_ms


def _messages_to_converse(messages: list[dict[str, str]]) -> tuple[str | None, list[dict[str, Any]]]:
    system = None
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role") or "user")
        content = str(message.get("content") or "")
        if role == "system":
            system = content if system is None else f"{system}\n{content}"
            continue
        mapped = "assistant" if role == "assistant" else "user"
        converted.append({"role": mapped, "content": [{"text": content}]})
    return system, converted


def complete_chat(
    settings: Settings,
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> LLMResult:
    settings.require_live_llm()
    model_id = (model or settings.answer_model).strip()
    if not model_id:
        raise SystemExit("Set MEMDERIVE_ANSWER_MODEL. No default model name is shipped.")
    budget = settings.prompt_budget
    max_out = int(max_tokens if max_tokens is not None else budget.get("max_answer_tokens") or 256)
    temp = float(temperature if temperature is not None else budget.get("temperature") or 0.0)
    if settings.llm_base_url:
        return _complete_openai_compatible(
            settings, messages, model_id=model_id, max_tokens=max_out, temperature=temp
        )
    return _complete_bedrock(
        settings,
        messages,
        model_id=model_id,
        max_tokens=max_out,
        temperature=temp,
        tools=tools,
    )


def _complete_openai_compatible(
    settings: Settings,
    messages: list[dict[str, str]],
    *,
    model_id: str,
    max_tokens: int,
    temperature: float,
) -> LLMResult:
    from openai import OpenAI

    kwargs: dict[str, Any] = {}
    if settings.llm_api_key:
        kwargs["api_key"] = settings.llm_api_key
    if settings.llm_base_url:
        kwargs["base_url"] = settings.llm_base_url
    client = OpenAI(**kwargs)
    response = client.chat.completions.create(
        model=model_id,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    text = (response.choices[0].message.content or "").strip()
    usage = response.usage
    return LLMResult(
        text,
        prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
        completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
        model=getattr(response, "model", None) or model_id,
    )


def _complete_bedrock(
    settings: Settings,
    messages: list[dict[str, str]],
    *,
    model_id: str,
    max_tokens: int,
    temperature: float,
    tools: list[dict[str, Any]] | None,
) -> LLMResult:
    try:
        import boto3
    except ImportError as exc:
        raise SystemExit(
            "Live Bedrock calls need boto3 in the environment. "
            "Install boto3 or set MEMDERIVE_LLM_BASE_URL to a Bedrock-compatible "
            "OpenAI-style endpoint. Dry-run does not need this."
        ) from exc
    kwargs: dict[str, Any] = {}
    if settings.aws_region:
        kwargs["region_name"] = settings.aws_region
    client = boto3.client("bedrock-runtime", **kwargs)
    system, converse_messages = _messages_to_converse(messages)
    body: dict[str, Any] = {
        "modelId": model_id,
        "messages": converse_messages,
        "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
    }
    if system:
        body["system"] = [{"text": system}]
    if tools:
        body["toolConfig"] = {"tools": tools}
    response = client.converse(**body)
    chunks = []
    for item in ((response.get("output") or {}).get("message") or {}).get("content") or []:
        if isinstance(item, dict) and item.get("text"):
            chunks.append(item["text"])
        elif isinstance(item, dict) and item.get("toolUse"):
            chunks.append(json.dumps(item["toolUse"]))
    usage = response.get("usage") or {}
    return LLMResult(
        "\n".join(chunks).strip(),
        prompt_tokens=int(usage.get("inputTokens") or 0),
        completion_tokens=int(usage.get("outputTokens") or 0),
        model=model_id,
    )


class BedrockEmbedder:
    name = "bedrock"

    def __init__(self, settings: Settings) -> None:
        try:
            import boto3
        except ImportError as exc:
            raise SystemExit(
                "Bedrock embeddings need boto3, or set MEMDERIVE_EMBEDDING_BASE_URL "
                "to an OpenAI-compatible embeddings endpoint."
            ) from exc
        if not settings.embedding_model:
            raise SystemExit("Set MEMDERIVE_EMBEDDING_MODEL. No default is shipped.")
        kwargs: dict[str, Any] = {}
        if settings.aws_region:
            kwargs["region_name"] = settings.aws_region
        self._client = boto3.client("bedrock-runtime", **kwargs)
        self.model = settings.embedding_model
        self.family = os.getenv("MEMDERIVE_EMBEDDING_FAMILY", "").strip().lower()
        if not self.family:
            raise SystemExit(
                "Set MEMDERIVE_EMBEDDING_FAMILY to the request shape your Bedrock "
                "embedding model expects (for example titan or cohere). "
                "No family default is shipped."
            )

    def embed(
        self, texts: list[str], *, is_query: bool = False
    ) -> tuple[list[list[float]], dict[str, int]]:
        vectors: list[list[float]] = []
        for text in texts:
            if self.family == "cohere":
                payload = {
                    "texts": [text],
                    "input_type": "search_query" if is_query else "search_document",
                }
            else:
                payload = {"inputText": text}
            response = self._client.invoke_model(
                modelId=self.model, body=json.dumps(payload)
            )
            body = json.loads(response["body"].read())
            vector = body.get("embedding")
            if vector is None:
                embeddings = body.get("embeddings") or body.get("embeddingsByType")
                if isinstance(embeddings, list) and embeddings:
                    vector = embeddings[0]
            if not vector:
                raise RuntimeError("Bedrock embedding response had no vector")
            vectors.append([float(v) for v in vector])
        chars = sum(len(text) for text in texts)
        return vectors, {
            "embedding_calls": len(texts),
            "embedding_tokens": max(1, chars // 4),
            "embedding_backend": 1,
        }


def mock_extractive_answer(
    question: dict[str, Any],
    passages: list[dict[str, Any]],
) -> LLMResult:
    gold = question.get("gold_answer")
    gold_type = str(question.get("gold_type") or "entity")
    context = "\n".join(str(item.get("text") or "") for item in passages)
    if str(question.get("gold_label") or "") == "unknown":
        if not passages:
            return LLMResult("unknown")
        return LLMResult("unknown")
    if gold is None:
        return LLMResult("unknown")
    blob = context.lower()
    if gold_type in {"number", "count", "total"}:
        token = str(gold)
        if re.search(rf"(?<![\w-]){re.escape(token)}(?![\w-])", blob) or (
            gold == 0
            and any(word in blob for word in ("no other", "none", "zero"))
        ):
            return LLMResult(str(gold), model="mock-extractive")
        return LLMResult("unknown", model="mock-extractive")
    aliases = [str(gold), *[str(item) for item in (question.get("aliases") or [])]]
    for alias in aliases:
        if alias and alias.lower() in blob:
            return LLMResult(str(gold), model="mock-extractive")
    return LLMResult("unknown", model="mock-extractive")
