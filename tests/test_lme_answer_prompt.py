from pathlib import Path


def test_lme_filtered_lists_blocks_unasked_extras():
    text = Path(__file__).resolve().parents[1].joinpath(
        "benchmarks/longmemeval/prompts.py"
    ).read_text()
    assert "FILTERED LISTS:" in text
    assert "bought, purchased, or gave as a gift" in text
    assert "Do not add nearby accessories" in text
    assert "one noun phrase" in text
    assert "not \"X and Y\"" in text
    assert "what someone wore" in text
    assert "jewelry" in text
    knowledge = text.index("KNOWLEDGE UPDATE:")
    filtered = text.index("FILTERED LISTS:")
    assert knowledge < filtered
