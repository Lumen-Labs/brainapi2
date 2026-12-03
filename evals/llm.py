from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from evals.config import BEDROCK_PROVIDERS, Settings, bedrock_runtime_openai_url


@dataclass
class ChatResult:
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    latency_ms: float = 0.0
    raw: Any = None


def is_anthropic_api_host(host: str) -> bool:
    name = (host or "").lower().rstrip(".")
    return name == "anthropic.com" or name.endswith(".anthropic.com")


def is_bedrock_provider(value: str | None) -> bool:
    return (value or "").strip().lower() in BEDROCK_PROVIDERS


def is_bedrock_host(host: str) -> bool:
    name = (host or "").lower().rstrip(".")
    return name.endswith(".amazonaws.com") and "bedrock" in name


def chat_model(settings: Settings) -> str:
    settings.require_llm()
    return settings.llm_model.strip()


def bedrock_openai_base_url(region: str) -> str:
    return bedrock_runtime_openai_url(region)


def _bearer_token(settings: Settings) -> str:
    return (
        settings.llm_api_key
        or os.getenv("AWS_BEARER_TOKEN_BEDROCK")
        or os.getenv("EVAL_LLM_API_KEY")
        or ""
    ).strip()


def chat_client(settings: Settings):
    from openai import OpenAI

    settings.require_llm()
    provider = (settings.llm_provider or "").strip().lower()
    if is_bedrock_provider(provider) and not settings.llm_base_url:
        if _bearer_token(settings):
            kwargs: dict[str, Any] = {
                "api_key": _bearer_token(settings),
                "base_url": bedrock_openai_base_url(settings.aws_region),
            }
            return OpenAI(**kwargs)
        return BedrockConverseClient(settings)
    kwargs = {"api_key": settings.llm_api_key or _bearer_token(settings) or "none"}
    if settings.llm_base_url:
        kwargs["base_url"] = settings.llm_base_url
    host = urlparse(settings.llm_base_url or "").hostname or ""
    if is_anthropic_api_host(host) or provider == "anthropic":
        kwargs["default_headers"] = {"anthropic-version": "2023-06-01"}
    return OpenAI(**kwargs)


def complete(
    settings: Settings,
    messages: list[dict[str, Any]],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    json_object: bool = False,
) -> ChatResult:
    settings.require_llm()
    model = chat_model(settings)
    temp = (
        float(settings.prompt_budget["temperature"])
        if temperature is None
        else float(temperature)
    )
    limit = (
        int(settings.prompt_budget["max_answer_tokens"])
        if max_tokens is None
        else int(max_tokens)
    )
    client = chat_client(settings)
    if isinstance(client, BedrockConverseClient):
        return client.complete(
            messages,
            temperature=temp,
            max_tokens=limit,
            tools=tools,
            json_object=json_object,
        )
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temp,
        "max_tokens": limit,
    }
    if tools:
        kwargs["tools"] = tools
    if json_object and not is_bedrock_provider(settings.llm_provider):
        host = urlparse(settings.llm_base_url or "").hostname or ""
        if not is_bedrock_host(host):
            kwargs["response_format"] = {"type": "json_object"}
    started = time.perf_counter()
    response = client.chat.completions.create(**kwargs)
    latency_ms = (time.perf_counter() - started) * 1000
    choice = response.choices[0]
    message = choice.message
    text = (getattr(message, "content", None) or "").strip()
    tool_calls = _openai_tool_calls(getattr(message, "tool_calls", None))
    usage = response.usage
    return ChatResult(
        text=text,
        tool_calls=tool_calls,
        prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
        completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0)
        if usage
        else 0,
        total_tokens=int(getattr(usage, "total_tokens", 0) or 0) if usage else 0,
        model=getattr(response, "model", None) or model,
        latency_ms=latency_ms,
        raw=response,
    )


def _openai_tool_calls(raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in raw or []:
        function = getattr(item, "function", None)
        if function is None and isinstance(item, dict):
            function = item.get("function") or {}
            out.append(
                {
                    "id": str(item.get("id") or ""),
                    "type": "function",
                    "function": {
                        "name": str(
                            function.get("name")
                            if isinstance(function, dict)
                            else getattr(function, "name", "")
                        ),
                        "arguments": str(
                            function.get("arguments")
                            if isinstance(function, dict)
                            else getattr(function, "arguments", "")
                            or "{}"
                        ),
                    },
                }
            )
            continue
        out.append(
            {
                "id": str(getattr(item, "id", "") or ""),
                "type": "function",
                "function": {
                    "name": str(getattr(function, "name", "") or ""),
                    "arguments": str(getattr(function, "arguments", "") or "{}"),
                },
            }
        )
    return out


class BedrockConverseClient:
    def __init__(self, settings: Settings) -> None:
        try:
            import boto3
        except ImportError as exc:
            raise SystemExit(
                "boto3 is required for Bedrock Converse when EVAL_LLM_BASE_URL "
                "and a Bedrock API key are unset. Install boto3 or set "
                "EVAL_LLM_BASE_URL to the Bedrock OpenAI-compatible endpoint "
                "and EVAL_LLM_API_KEY / AWS_BEARER_TOKEN_BEDROCK."
            ) from exc
        region = (settings.aws_region or os.getenv("AWS_REGION") or "").strip()
        kwargs: dict[str, Any] = {}
        if region:
            kwargs["region_name"] = region
        self._client = boto3.client("bedrock-runtime", **kwargs)
        self.settings = settings
        self.model = settings.llm_model.strip()

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        json_object: bool = False,
    ) -> ChatResult:
        del json_object
        system, converted = _to_bedrock_messages(messages)
        body: dict[str, Any] = {
            "modelId": self.model,
            "messages": converted,
            "inferenceConfig": {
                "temperature": temperature,
                "maxTokens": max_tokens,
            },
        }
        if system:
            body["system"] = system
        if tools:
            body["toolConfig"] = {"tools": [_bedrock_tool(tool) for tool in tools]}
        started = time.perf_counter()
        response = self._client.converse(**body)
        latency_ms = (time.perf_counter() - started) * 1000
        output = (response.get("output") or {}).get("message") or {}
        text, tool_calls = _from_bedrock_content(output.get("content") or [])
        usage = response.get("usage") or {}
        prompt = int(usage.get("inputTokens") or 0)
        completion = int(usage.get("outputTokens") or 0)
        return ChatResult(
            text=text,
            tool_calls=tool_calls,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=int(usage.get("totalTokens") or (prompt + completion)),
            model=self.model,
            latency_ms=latency_ms,
            raw=response,
        )


def _bedrock_tool(tool: dict[str, Any]) -> dict[str, Any]:
    function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = str(function.get("name") or tool.get("name") or "")
    description = str(function.get("description") or tool.get("description") or "")
    parameters = function.get("parameters") or tool.get("input_schema") or {
        "type": "object",
        "properties": {},
    }
    return {
        "toolSpec": {
            "name": name,
            "description": description,
            "inputSchema": {"json": parameters},
        }
    }


def _to_bedrock_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    system: list[dict[str, str]] = []
    converted: list[dict[str, Any]] = []
    pending_tool_results: list[dict[str, Any]] = []

    def flush_tools() -> None:
        nonlocal pending_tool_results
        if pending_tool_results:
            converted.append({"role": "user", "content": pending_tool_results})
            pending_tool_results = []

    for message in messages:
        role = str(message.get("role") or "")
        content = message.get("content")
        if role == "system":
            if content:
                system.append({"text": str(content)})
            continue
        if role == "tool":
            pending_tool_results.append(
                {
                    "toolResult": {
                        "toolUseId": str(message.get("tool_call_id") or ""),
                        "content": [{"text": str(content or "")}],
                    }
                }
            )
            continue
        flush_tools()
        blocks: list[dict[str, Any]] = []
        if content:
            blocks.append({"text": str(content)})
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else {}
            raw_args = (
                function.get("arguments") if isinstance(function, dict) else "{}"
            )
            try:
                payload = json.loads(raw_args or "{}")
            except json.JSONDecodeError:
                payload = {"raw": raw_args}
            blocks.append(
                {
                    "toolUse": {
                        "toolUseId": str(call.get("id") or ""),
                        "name": str(
                            (function or {}).get("name") if function else ""
                        ),
                        "input": payload if isinstance(payload, dict) else {"value": payload},
                    }
                }
            )
        if not blocks:
            continue
        converted.append(
            {"role": "assistant" if role == "assistant" else "user", "content": blocks}
        )
    flush_tools()
    return system, converted


def _from_bedrock_content(
    blocks: list[Any],
) -> tuple[str, list[dict[str, Any]]]:
    texts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("text"):
            texts.append(str(block["text"]))
        tool_use = block.get("toolUse")
        if isinstance(tool_use, dict):
            tool_calls.append(
                {
                    "id": str(tool_use.get("toolUseId") or ""),
                    "type": "function",
                    "function": {
                        "name": str(tool_use.get("name") or ""),
                        "arguments": json.dumps(tool_use.get("input") or {}),
                    },
                }
            )
    return "\n".join(texts).strip(), tool_calls
