from pathlib import Path


def test_filtered_lists_outranks_enumeration():
    text = Path(__file__).resolve().parents[1].joinpath(
        "benchmarks/locomo/prompts.py"
    ).read_text()
    filtered = text.index("FILTERED LISTS:")
    enum = text.index("ENUMERATION:")
    assert filtered < enum
    assert "outranks completeness" in text
    assert "two alternatives joined by" in text
    assert "FILTERED LISTS does not apply" in text
    assert "most recent session" in text
    assert "bought or purchased" in text
    assert "destress" in text
    assert "Do not pad that list" in text
    assert "help children" in text
    assert "talent shows" in text
    assert "transgender-specific" in text
    assert "guest or audience" in text
    assert "delivered or hosted" in text
    assert "omit it" in text
    assert "Never leave" in text
    assert "If you are unsure whether an item satisfies the restriction" in text
    assert 'Never leave "last year"' in text
    assert "the week before D" in text
    assert "weekday-only answer" in text
    assert "DISCUSSED:" in text
    assert "agenda items" in text
    assert "session_N" in text
    assert "PHOTO REPRESENT:" in text
    assert "OPEN-DOMAIN DATED SPAN:" in text
