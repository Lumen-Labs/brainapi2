import pytest

from src.core.saving.history_intent import lexical_history_decision


@pytest.mark.parametrize("question", [
    "What was it before?",
    "what was the standard fee before",
    "How much was the fee before?",
    "When did applications close before?",
    "What was the previous fee?",
    "What were the old opening hours?",
    "What was its former name?",
    "What was it before, and what is it now?",
])
def test_plain_before_questions_ask_for_history(question):
    assert lexical_history_decision(question) is True


@pytest.mark.parametrize("question", [
    "What is the fee?",
    "What do I need before I apply?",
    "What documents were required before the interview?",
    "What should I do before?",
    "Is there an old town tour?",
    "What did Dana do before joining the office?",
    "What is the current fee?",
])
def test_ordinary_questions_do_not(question):
    assert lexical_history_decision(question) is not True
