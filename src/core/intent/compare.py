from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

from src.core.intent.models import IntentFact
from src.core.intent.parse import ParsedFact
from src.core.saving.validity_cardinality import relationship_type_is_single_valued

Relation = Literal["same", "replace", "related", "none"]

_STOPWORDS = frozenset(
    "a an and are as at be been being by for from has have in is it its of on or "
    "that the this to with s".split()
)
_NEGATIONS = frozenset("cannot neither never no none nor not without".split())
_CHANGE_WORDS = frozenset(
    "become change current just latest move new now recent switch today update".split()
)
_BLOCK_REPLACE = frozenset(
    "assume believe consider could ex expect former if intend likely maybe might may "
    "plan possible previous propose rumor should temporary until use used was were will would".split()
)
_VOCABULARY = {
    "became": "become",
    "employ": "work",
    "every": "per",
    "home": "live",
    "hq": "headquarter",
    "led": "lead",
    "moving": "move",
    "reside": "live",
    "were": "was",
}
_ONE_VALUE_LIKELY = frozenset(
    "ASSIGNED_TO BASED_IN COSTS DUE_ON EMPLOYED_BY HAS_DEADLINE HAS_PRICE HAS_ROLE "
    "HAS_TITLE IS LOCATED_IN ON_PLAN OWNED_BY PRICE REPORTS_TO SCHEDULED_FOR "
    "STARTS_ON WORKS_AT WORKS_FOR".split()
)
_SYMMETRIC = frozenset({"MARRIED_TO", "PARTNER_OF", "SIBLING_OF"})
_TOKEN = re.compile(r"\d{4}-\d{2}-\d{2}|[^\W_]+", re.UNICODE)
_SIMILAR_OVERLAP = 0.6
_SAME_ENDS_OVERLAP = 0.5


def similar_distance() -> float:
    try:
        return float(os.getenv("INTENT_SIMILAR_DISTANCE", "") or 0.12)
    except ValueError:
        return 0.12


def _stem(token: str) -> str:
    if token in _VOCABULARY:
        return _VOCABULARY[token]
    if token.isascii() and token.isalpha():
        for suffix, minimum in (("ing", 6), ("ed", 6), ("ly", 6), ("s", 4)):
            if token.endswith(suffix) and len(token) >= minimum and not token.endswith("ss"):
                token = token[: -len(suffix)]
                break
    return _VOCABULARY.get(token, token)


def normalized_text(text: str) -> str:
    return " ".join((text or "").casefold().split()).strip(" .;,:!")


def tokens(text: str) -> frozenset[str]:
    value = (text or "").casefold().replace("’", "'")
    value = re.sub(r"n't\b", " not", value)
    value = re.sub(r"'s\b", "", value)
    value = re.sub(r"(?<=\d),(?=\d{3}\b)", "", value)
    found = {_stem(token) for token in _TOKEN.findall(value)}
    return frozenset(token for token in found if token not in _STOPWORDS)


def _overlap(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _numbers(values: frozenset[str]) -> frozenset[str]:
    return frozenset(token for token in values if any(char.isdigit() for char in token))


@dataclass(frozen=True)
class Statement:
    text: str
    subject: str
    predicate: str
    object: str

    @classmethod
    def from_parsed(cls, parsed: ParsedFact) -> "Statement":
        return cls(parsed.text, parsed.subject, parsed.predicate, parsed.object)

    @classmethod
    def from_fact(cls, fact: IntentFact) -> "Statement":
        return cls(fact.text, fact.subject, fact.predicate, fact.object)

    @cached_property
    def words(self) -> frozenset[str]:
        return tokens(self.text)

    @cached_property
    def content(self) -> frozenset[str]:
        return self.words - _NEGATIONS

    @cached_property
    def subject_words(self) -> frozenset[str]:
        return tokens(self.subject)

    @cached_property
    def object_words(self) -> frozenset[str]:
        return tokens(self.object) - _NEGATIONS

    @cached_property
    def predicate_words(self) -> frozenset[str]:
        return tokens(self.predicate.replace("_", " ")) - _NEGATIONS

    @property
    def negated(self) -> bool:
        return bool(self.words & _NEGATIONS)

    @property
    def unstructured(self) -> bool:
        return self.predicate == "STATES"

    @property
    def single_valued(self) -> bool:
        return relationship_type_is_single_valued(self.predicate)

    def extra_words(self, other: "Statement") -> frozenset[str]:
        explained = (
            self.subject_words
            | self.object_words
            | self.predicate_words
            | other.predicate_words
            | _CHANGE_WORDS
        )
        return self.content - explained


def _same_predicate(new: Statement, old: Statement) -> bool:
    if new.predicate == old.predicate:
        return True
    return bool(new.predicate_words) and new.predicate_words == old.predicate_words


def _different_things(new: Statement, old: Statement) -> bool:
    if new.unstructured or old.unstructured:
        return bool(_numbers(new.words) - old.words) and bool(_numbers(old.words) - new.words)
    return bool(new.subject_words - old.words) and bool(old.subject_words - new.words)


def compare(new: Statement, old: Statement, distance: float | None = None) -> Relation:
    if normalized_text(new.text) == normalized_text(old.text):
        return "same"
    overlap = _overlap(new.content, old.content)
    close = distance is not None and distance <= similar_distance()
    same_subject = bool(new.subject_words) and new.subject_words == old.subject_words
    same_object = bool(new.object_words) and new.object_words == old.object_words
    structured = not new.unstructured and not old.unstructured

    if new.negated != old.negated:
        return "related" if same_subject and (overlap >= _SAME_ENDS_OVERLAP or close) else (
            "related" if overlap >= _SIMILAR_OVERLAP and not _different_things(new, old) else "none"
        )

    if structured and same_subject and _same_predicate(new, old):
        if same_object:
            if new.extra_words(old) <= old.extra_words(new):
                return "same"
            return "related"
        if new.single_valued or old.single_valued:
            refines = new.object_words <= old.object_words or old.object_words <= new.object_words
            uncertain = (new.content | old.content) & _BLOCK_REPLACE
            if refines or uncertain or new.extra_words(old) != old.extra_words(new):
                return "related"
            return "replace"
        if new.predicate in _ONE_VALUE_LIKELY or old.predicate in _ONE_VALUE_LIKELY:
            return "related"

    if structured and new.subject_words == old.object_words and new.object_words == old.subject_words:
        if new.predicate == old.predicate and new.predicate in _SYMMETRIC:
            return "same"
        return "related"

    if _different_things(new, old):
        return "none"
    if same_subject and same_object and overlap >= _SAME_ENDS_OVERLAP:
        return "related"
    new_numbers, old_numbers = _numbers(new.content), _numbers(old.content)
    if new_numbers != old_numbers and new_numbers and old_numbers:
        without = _overlap(new.content - new_numbers, old.content - old_numbers)
        if without >= _SIMILAR_OVERLAP:
            return "related"
    if overlap >= _SIMILAR_OVERLAP or close:
        return "related"
    return "none"
