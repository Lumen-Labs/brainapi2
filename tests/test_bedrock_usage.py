from src.lib.llm.client_bedrock import (
    _bedrock_boto_config,
    _merge_body_usage,
    _usage_from_invoke_body,
    _model_kwargs,
)


def test_haiku_uses_anthropic_parameters_and_usage(monkeypatch):
    from types import SimpleNamespace
    from src.lib.llm import client_bedrock
    monkeypatch.setattr(client_bedrock.config, "bedrock", SimpleNamespace(max_tokens=8192, reasoning_effort="none"))
    kwargs = _model_kwargs(256, model="us.anthropic.claude-haiku-5-5")
    assert kwargs == {"max_tokens": 256, "thinking": {"type": "disabled"}}
    usage = _usage_from_invoke_body({"usage": {
        "input_tokens": 40, "output_tokens": 12,
        "cache_read_input_tokens": 10, "cache_creation_input_tokens": 5,
    }})
    assert usage["prompt_tokens"] == 40
    assert usage["completion_tokens"] == 12
    assert usage["cache_read_input_tokens"] == 10
    assert usage["cache_write_input_tokens"] == 5


def test_bedrock_boto_config_read_timeout_allows_long_architect_calls():
    cfg = _bedrock_boto_config()
    assert cfg.read_timeout == 180
    assert cfg.connect_timeout == 10


def test_usage_from_invoke_body_prefers_prompt_tokens():
    usage = _usage_from_invoke_body(
        {
            "usage": {
                "prompt_tokens": 412,
                "completion_tokens": 88,
                "total_tokens": 500,
                "prompt_tokens_details": {
                    "cached_tokens": 12,
                    "cache_write_tokens": 4,
                },
            }
        }
    )
    assert usage == {
        "prompt_tokens": 412,
        "completion_tokens": 88,
        "cache_read_input_tokens": 12,
        "cache_write_input_tokens": 4,
        "total_tokens": 500,
    }


def test_merge_body_usage_overrides_header_counts():
    merged = _merge_body_usage(
        {"usage": {"prompt_tokens": 7, "completion_tokens": 181}},
        {"usage": {"prompt_tokens": 1548, "completion_tokens": 181}},
    )
    assert merged["usage"]["prompt_tokens"] == 1548
    assert merged["usage"]["completion_tokens"] == 181
