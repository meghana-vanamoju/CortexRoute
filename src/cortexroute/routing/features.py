"""Deterministic pre-execution query feature extraction (Stage 5)."""

from __future__ import annotations

import re

from cortexroute.routing.types import FEATURE_VERSION, QueryFeatures

_WORD = re.compile(r"\b[\w']+\b")
_SENTENCE = re.compile(r"[.!?]+")
_MATH = re.compile(
    r"\b\d+(?:\.\d+)?\b|[=+\-*/^%<>]|\b(calculate|equation|solve|sum|average|probability|integral|derivative)\b",
    re.I,
)
_CODE = re.compile(
    r"\b(def |class |import |function |const |let |var |return |#include|```"
    r"|print\(|console\.log|SELECT\s|FROM\s|;\s*$)\b|[{}[\]();]",
    re.I | re.M,
)
_REASON = re.compile(
    r"\b(why|explain|compare|analy[sz]e|reason|trade[- ]?offs?|step by step|justify|evaluate)\b",
    re.I,
)
_INSTRUCTION = re.compile(
    r"\b(must|should|exactly|format|json|bullet|list|return only"
    r"|do not|include|at least|at most)\b",
    re.I,
)
_LANGUAGE = re.compile(
    r"\b(translate|translation|spanish|french|german|english|language|grammar|rewrite in)\b", re.I
)
_QUESTION = re.compile(
    r"\?|^\s*(who|what|when|where|why|how|is|are|can|could|do|does)\b", re.I | re.M
)


def extract_features(text: str) -> QueryFeatures:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    chars = len(text)
    words = _WORD.findall(text)
    word_count = len(words)
    sentences = [s for s in _SENTENCE.split(text) if s.strip()]
    sentence_count = max(1, len(sentences)) if text.strip() else 0
    avg_word_len = (sum(len(w) for w in words) / word_count) if word_count else 0.0

    question = bool(_QUESTION.search(text))
    math = bool(_MATH.search(text))
    code = bool(_CODE.search(text))
    reasoning = bool(_REASON.search(text))
    instruction = bool(_INSTRUCTION.search(text)) or text.count("\n") >= 3
    language = bool(_LANGUAGE.search(text))

    # simple complexity heuristic (deterministic, pre-execution)
    score = 0
    score += 1 if word_count > 25 else 0
    score += 1 if word_count > 80 else 0
    score += 1 if math else 0
    score += 1 if code else 0
    score += 1 if reasoning else 0
    score += 1 if instruction else 0
    score += 1 if sentence_count > 3 else 0
    if score <= 1:
        complexity = "simple"
    elif score <= 4:
        complexity = "moderate"
    else:
        complexity = "complex"

    return QueryFeatures(
        feature_version=FEATURE_VERSION,
        character_count=chars,
        word_count=word_count,
        sentence_count=sentence_count,
        average_word_length=round(avg_word_len, 4),
        question_indicator=question,
        mathematical_indicator=math,
        programming_indicator=code,
        reasoning_indicator=reasoning,
        instruction_complexity_indicator=instruction,
        language_related_indicator=language,
        context_length=chars,
        estimated_query_complexity=complexity,
    )
