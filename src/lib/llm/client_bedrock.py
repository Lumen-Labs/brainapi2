import json
from typing import Any

import boto3
from botocore.config import Config as BotoConfig
from langchain_aws import ChatBedrock

from src.adapters.interfaces.llm import LLM
from src.config import config


def _bedrock_boto_config() -> BotoConfig:
    return BotoConfig(
        connect_timeout=10,
        read_timeout=180,
        retries={"max_attempts": 2, "mode": "standard"},
    )


def _bedrock_session_kwargs() -> dict:
    kwargs = {"region_name": config.bedrock.region}
    if config.bedrock.access_key_id and config.bedrock.secret_access_key:
        kwargs["aws_access_key_id"] = config.bedrock.access_key_id
        kwargs["aws_secret_access_key"] = config.bedrock.secret_access_key
        if config.bedrock.session_token:
            kwargs["aws_session_token"] = config.bedrock.session_token
    elif config.bedrock.aws_profile:
        kwargs["profile_name"] = config.bedrock.aws_profile
    return kwargs


def _model_kwargs(max_new_tokens: int | None = None, model: str = "") -> dict:
    payload = {
        "max_tokens": int(max_new_tokens or config.bedrock.max_tokens),
    }
    effort = (config.bedrock.reasoning_effort or "").strip()
    if "anthropic" in model:
        payload["thinking"] = {"type": "disabled"}
    elif effort:
        payload["reasoning_effort"] = effort
    return payload


def _usage_from_invoke_body(body: dict | None) -> dict | None:
    if not isinstance(body, dict):
        return None
    usage = body.get("usage") or {}
    prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
    completion = usage.get("completion_tokens", usage.get("output_tokens"))
    if prompt is None and completion is None:
        return None
    details = usage.get("prompt_tokens_details") or {}
    return {
        "prompt_tokens": int(prompt or 0),
        "completion_tokens": int(completion or 0),
        "cache_read_input_tokens": int(usage.get("cache_read_input_tokens") or details.get("cached_tokens") or 0),
        "cache_write_input_tokens": int(usage.get("cache_creation_input_tokens") or details.get("cache_write_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0)
        or int(prompt or 0) + int(completion or 0),
    }


def _merge_body_usage(llm_output: dict | None, body: dict | None) -> dict:
    merged = dict(llm_output or {})
    body_usage = _usage_from_invoke_body(body)
    if body_usage:
        merged["usage"] = body_usage
    return merged


class KimiChatBedrock(ChatBedrock):
    def _prepare_input_and_invoke(self, *args, **kwargs):
        text, tool_calls, llm_output, body = super()._prepare_input_and_invoke(
            *args, **kwargs
        )
        metadata = _merge_body_usage(llm_output, body)
        if isinstance(body, dict):
            choices = body.get("choices") or []
            reason = body.get("stop_reason") or (choices[0].get("finish_reason") if choices else None)
            if reason:
                metadata.setdefault("finish_reason", reason)
        return text, tool_calls, metadata, body


class _BedrockLLMBase(LLM):
    def __init__(self, model: str):
        self.model = model
        session = boto3.Session(**_bedrock_session_kwargs())
        boto_cfg = _bedrock_boto_config()
        self.client = session.client("bedrock-runtime", config=boto_cfg)
        converse_kwargs = {
            "model_id": model,
            "provider": "anthropic" if "anthropic" in model else config.bedrock.chat_provider,
            "region_name": config.bedrock.region,
            "model_kwargs": _model_kwargs(model=model),
            "config": boto_cfg,
        }
        if config.bedrock.access_key_id and config.bedrock.secret_access_key:
            converse_kwargs["aws_access_key_id"] = config.bedrock.access_key_id
            converse_kwargs["aws_secret_access_key"] = config.bedrock.secret_access_key
            if config.bedrock.session_token:
                converse_kwargs["aws_session_token"] = config.bedrock.session_token
        elif config.bedrock.aws_profile:
            converse_kwargs["credentials_profile_name"] = config.bedrock.aws_profile
        self.langchain_model = KimiChatBedrock(**converse_kwargs)

    def _invoke(self, prompt: str, max_new_tokens: int = None) -> str:
        body = {
            "messages": [{"role": "user", "content": prompt}],
            **_model_kwargs(max_new_tokens, model=self.model),
        }
        if "anthropic" in self.model:
            body["anthropic_version"] = "bedrock-2023-05-31"
        response = self.client.invoke_model(
            modelId=self.model,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body),
        )
        payload = json.loads(response["body"].read())
        from src.core.saving.pipeline_runtime import record_call
        normalized_usage = _usage_from_invoke_body(payload)
        if normalized_usage and "input_tokens" in (payload.get("usage") or {}) and "prompt_tokens" not in payload["usage"]:
            normalized_usage = {**normalized_usage, "input_tokens":normalized_usage["prompt_tokens"] + normalized_usage["cache_read_input_tokens"] + normalized_usage["cache_write_input_tokens"]}
        record_call({"usage_metadata": normalized_usage}, identity=("amazon_bedrock", self.model))
        usage = payload.get("usage") or {}
        if usage:
            from src.core.saving.ingest_cost import record_usage_from_response

            record_usage_from_response(
                {
                    "usage_metadata": {
                        "input_tokens": int(
                            usage.get("prompt_tokens") or usage.get("input_tokens") or usage.get("inputTokens") or 0
                        ),
                        "output_tokens": int(
                            usage.get("completion_tokens")
                            or usage.get("output_tokens")
                            or usage.get("outputTokens")
                            or 0
                        ),
                    }
                }
            )
        if "anthropic" in self.model:
            return "".join(
                part.get("text", "")
                for part in payload.get("content", [])
                if isinstance(part, dict) and part.get("type") == "text"
            ).strip()
        choices = payload.get("choices") or []
        if choices:
            message = choices[0].get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                texts = [
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                ]
                return "".join(texts).strip()
        return ""

    def generate_text(self, prompt: str, max_new_tokens: int = None) -> str:
        return self._invoke(prompt, max_new_tokens=max_new_tokens)

    def generate_json(
        self, prompt: str, max_new_tokens: int = None, max_retries: int = 3
    ) -> dict:
        while max_retries > 0:
            try:
                response = self._invoke(prompt, max_new_tokens=max_new_tokens)
                raw = response.strip().strip("```json").strip("```").strip()
                return json.loads(raw)
            except Exception:
                max_retries -= 1
                if max_retries <= 0:
                    raise
        return {}


class BedrockLLMClientSmall(_BedrockLLMBase):
    def __init__(self):
        super().__init__(config.bedrock.small_llm_model)


class BedrockLLMClientLarge(_BedrockLLMBase):
    def __init__(self):
        super().__init__(config.bedrock.large_llm_model)


class _LazyBedrockLLM:
    def __init__(self, factory):
        self._factory = factory
        self._client = None

    def _resolve(self):
        if self._client is None:
            self._client = self._factory()
        return self._client

    def __getattr__(self, name):
        return getattr(self._resolve(), name)


_llm_small_client_bedrock = _LazyBedrockLLM(BedrockLLMClientSmall)
_llm_large_client_bedrock = _LazyBedrockLLM(BedrockLLMClientLarge)
