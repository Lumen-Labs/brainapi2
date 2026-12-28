from pathlib import Path


def test_mem0_judge_prompt_exists_beside_strict():
    text = Path(__file__).resolve().parents[1].joinpath(
        "benchmarks/locomo/prompts.py"
    ).read_text()
    assert "incomplete on a required fact" in text
    assert "JUDGE_SYSTEM_MEM0" in text
    assert "PARTIAL CREDIT" in text
    assert "Dates within 14 days" in text
    assert "EXTRA DETAIL IS FINE" in text
