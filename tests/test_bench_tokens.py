import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_tokens import (
    count_reader_tokens,
    reader_memory_text,
    reader_tokens_from_context,
    summarize_reader_tokens,
)


def test_reader_memory_text_joins_context_and_history():
    text = reader_memory_text(
        {
            "text_context": "[passage] current timeout is 30s",
            "historical_context": ["old timeout was 15s", ""],
        }
    )
    assert "current timeout is 30s" in text
    assert "old timeout was 15s" in text


def test_count_reader_tokens_is_positive_for_context():
    tokens = reader_tokens_from_context(
        {"text_context": "Session time: 2024/03/15. The timeout is 30 seconds."}
    )
    assert tokens > 0
    assert count_reader_tokens("") == 0


def test_summarize_reader_tokens_empty_and_mean():
    empty = summarize_reader_tokens([])
    assert empty["n"] == 0
    assert empty["mean"] is None
    stats = summarize_reader_tokens([100, 200, 300])
    assert stats["n"] == 3
    assert stats["mean"] == 200
