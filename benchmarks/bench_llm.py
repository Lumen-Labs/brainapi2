from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import boto3
from openai import AzureOpenAI, OpenAI


def env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes"}


def answer_uses_bedrock() -> bool:
    return env_flag("BENCH_ANSWER_USE_BEDROCK")


def judge_uses_bedrock() -> bool:
    return env_flag("BENCH_JUDGE_USE_BEDROCK")


@dataclass
class _Usage:
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


@dataclass
class _Message:
    content: str


@dataclass
class _Choice:
    message: _Message


@dataclass
class ChatResponse:
    choices: list[_Choice]
    model: str
    usage: _Usage | None


class BedrockChatClient:
    def __init__(
        self,
        *,
        model: str,
        region: str,
        profile: str | None,
        api: str,
        max_tokens: int,
        reasoning_effort: str,
    ) -> None:
        self.model = model
        self.api = (api or "converse").strip().lower()
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        session_kwargs: dict[str, Any] = {"region_name": region}
        if profile:
            session_kwargs["profile_name"] = profile
        self._runtime = boto3.Session(**session_kwargs).client("bedrock-runtime")
        self.chat = _ChatNamespace(self)

    @classmethod
    def from_env(cls, *, role: str) -> "BedrockChatClient":
        if role == "judge":
            model = (
                os.getenv("BENCH_JUDGE_BEDROCK_MODEL")
                or os.getenv("BENCH_JUDGE_MODEL")
                or os.getenv("BENCH_BEDROCK_MODEL")
                or "us.amazon.nova-micro-v1:0"
            )
            api = os.getenv("BENCH_JUDGE_BEDROCK_API") or os.getenv(
                "BENCH_BEDROCK_API", "converse"
            )
        else:
            model = (
                os.getenv("BENCH_BEDROCK_MODEL")
                or os.getenv("BENCH_ANSWER_MODEL")
                or "us.moonshotai.kimi-k3"
            )
            api = os.getenv("BENCH_BEDROCK_API", "openai")
        return cls(
            model=model,
            region=os.getenv("BENCH_BEDROCK_REGION")
            or os.getenv("AWS_REGION")
            or "us-east-1",
            profile=os.getenv("BENCH_BEDROCK_PROFILE")
            or os.getenv("AWS_PROFILE")
            or None,
            api=api,
            max_tokens=int(os.getenv("BENCH_BEDROCK_MAX_TOKENS", "2048")),
            reasoning_effort=os.getenv("BENCH_BEDROCK_REASONING_EFFORT", "none"),
        )

    def complete(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResponse:
        model_id = model or self.model
        limit = int(max_tokens or self.max_tokens)
        if self.api == "openai":
            return self._complete_openai(
                model_id,
                messages,
                temperature=temperature,
                max_tokens=limit,
                response_format=response_format,
            )
        return self._complete_converse(
            model_id,
            messages,
            temperature=temperature,
            max_tokens=limit,
            response_format=response_format,
        )

    def _complete_openai(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None,
    ) -> ChatResponse:
        body: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if response_format:
            body["response_format"] = response_format
        response = self._runtime.invoke_model(
            modelId=model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body),
        )
        payload = json.loads(response["body"].read())
        content = ""
        choices = payload.get("choices") or []
        if choices:
            message = choices[0].get("message") or {}
            raw = message.get("content")
            if isinstance(raw, str):
                content = raw
            elif isinstance(raw, list):
                content = "".join(
                    part.get("text", "")
                    for part in raw
                    if isinstance(part, dict)
                )
        usage = payload.get("usage") or {}
        return ChatResponse(
            choices=[_Choice(_Message(content.strip()))],
            model=str(payload.get("model") or model_id),
            usage=_Usage(
                prompt_tokens=_as_int(usage.get("prompt_tokens")),
                completion_tokens=_as_int(usage.get("completion_tokens")),
                total_tokens=_as_int(usage.get("total_tokens")),
            ),
        )

    def _complete_converse(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None,
    ) -> ChatResponse:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []
        for message in messages:
            role = str(message.get("role") or "user")
            text = str(message.get("content") or "")
            if role == "system":
                system_parts.append(text)
                continue
            mapped = "assistant" if role == "assistant" else "user"
            converted.append({"role": mapped, "content": [{"text": text}]})
        if response_format and response_format.get("type") == "json_object":
            system_parts.append("Respond with a JSON object only. No markdown.")
        kwargs: dict[str, Any] = {
            "modelId": model_id,
            "messages": converted
            or [{"role": "user", "content": [{"text": ""}]}],
            "inferenceConfig": {
                "maxTokens": max_tokens,
                "temperature": float(temperature),
            },
        }
        if system_parts:
            kwargs["system"] = [{"text": "\n\n".join(system_parts)}]
        response = self._runtime.converse(**kwargs)
        content = ""
        for block in (response.get("output") or {}).get("message", {}).get(
            "content"
        ) or []:
            content += block.get("text") or ""
        usage = response.get("usage") or {}
        return ChatResponse(
            choices=[_Choice(_Message(content.strip()))],
            model=model_id,
            usage=_Usage(
                prompt_tokens=_as_int(usage.get("inputTokens")),
                completion_tokens=_as_int(usage.get("outputTokens")),
                total_tokens=_as_int(usage.get("totalTokens")),
            ),
        )


class _Completions:
    def __init__(self, client: BedrockChatClient) -> None:
        self._client = client

    def create(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        **_: Any,
    ) -> ChatResponse:
        return self._client.complete(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )


class _ChatNamespace:
    def __init__(self, client: BedrockChatClient) -> None:
        self.completions = _Completions(client)


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def make_chat_client(settings: Any, *, role: str) -> Any:
    if role == "judge":
        if judge_uses_bedrock():
            return BedrockChatClient.from_env(role="judge")
        settings.require_judge_llm()
        if getattr(settings, "judge_azure_endpoint", None):
            return AzureOpenAI(
                api_key=settings.judge_api_key,
                azure_endpoint=settings.judge_azure_endpoint,
                api_version=settings.judge_azure_api_version,
            )
        kwargs: dict[str, Any] = {"api_key": settings.judge_api_key}
        if settings.judge_base_url:
            kwargs["base_url"] = settings.judge_base_url
        return OpenAI(**kwargs)

    if answer_uses_bedrock():
        return BedrockChatClient.from_env(role="answer")
    settings.require_llm()
    if getattr(settings, "answer_azure_endpoint", None):
        return AzureOpenAI(
            api_key=settings.openai_api_key,
            azure_endpoint=settings.answer_azure_endpoint,
            api_version=settings.answer_azure_api_version,
        )
    kwargs = {"api_key": settings.openai_api_key}
    if settings.llm_base_url:
        kwargs["base_url"] = settings.llm_base_url
    return OpenAI(**kwargs)
