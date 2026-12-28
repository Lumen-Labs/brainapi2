import time

from src.adapters.llm import LLMAdapter
from src.core.saving.provider_limiter import call_with_limit


class _ThrottleThenOk:
    model = "test-model"

    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def generate_text(self, prompt, max_new_tokens=None):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("429 rate limit throttled")
        return "ok"

    def generate_json(self, prompt, max_new_tokens=None, max_retries=3):
        return {"ok": True}


def test_throttle_storm_delays_without_failing(monkeypatch):
    monkeypatch.setenv("LLM_REQUESTS_PER_MINUTE", "1000")
    monkeypatch.setenv("LLM_MAX_CONCURRENCY", "4")
    client = _ThrottleThenOk(failures=3)
    adapter = LLMAdapter()
    adapter.add_client(client)
    started = time.perf_counter()
    assert adapter.generate_text("hello") == "ok"
    elapsed = time.perf_counter() - started
    assert client.calls == 4
    assert elapsed >= 0.05


def test_limiter_retries_injected_throttles():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("Too many requests")
        return "done"

    assert call_with_limit("llm", "test", "model", 4, flaky) == "done"
    assert calls["n"] == 3
