"""
Shared, dependency-free matcher for detecting whether a spoken utterance
covers one of the mandatory HR questions.

Deliberately NOT an LLM call: this runs on every recruiter utterance and
needs to be effectively instant (sub-millisecond) so the overlay checklist
can tick in near real time instead of waiting for the periodic `reminder`
agent pass. The `reminder` agent still runs on its own cadence for broader,
LLM-judged gap analysis; this module only handles the fast tick/no-tick
signal.

Matching strategy (cheap, robust to phrasing differences):
1. Normalize both strings (lowercase, strip punctuation).
2. Reject very short utterances (unlikely to be a full question).
3. Score by (a) sequence similarity ratio and (b) keyword/token overlap
   of the mandatory question's significant words. A question counts as
   "asked" if either score clears its threshold.
"""

from __future__ import annotations

import difflib
import re

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "do", "does", "did",
    "can", "could", "would", "will", "you", "your", "me", "to", "of",
    "in", "on", "for", "and", "or", "about", "tell", "please", "what",
    "how", "why", "us", "i", "we", "it", "this", "that",
}

_MIN_UTTERANCE_WORDS = 3
_SIMILARITY_THRESHOLD = 0.55
_TOKEN_OVERLAP_THRESHOLD = 0.7


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _significant_tokens(text: str) -> set[str]:
    return {w for w in _normalize(text).split() if w and w not in _STOPWORDS and len(w) > 2}


def _similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def find_matching_mandatory_question(
    utterance: str,
    mandatory_questions: list[str],
    already_asked: list[str] | None = None,
) -> str | None:
    """Return the mandatory question (verbatim, from the original list) that
    `utterance` appears to cover, or None if no confident match is found.

    `already_asked` lets callers skip questions already marked, though it's
    safe to omit since re-marking the same question is a harmless no-op.
    """
    if not utterance or not mandatory_questions:
        return None

    norm_utterance = _normalize(utterance)
    if len(norm_utterance.split()) < _MIN_UTTERANCE_WORDS:
        return None

    already_asked_set = {q.strip().lower() for q in (already_asked or [])}
    utterance_tokens = _significant_tokens(utterance)

    best_question: str | None = None
    best_score = 0.0

    for question in mandatory_questions:
        if question.strip().lower() in already_asked_set:
            continue

        norm_question = _normalize(question)
        question_tokens = _significant_tokens(question)

        seq_score = _similarity(norm_utterance, norm_question)

        overlap_score = 0.0
        if question_tokens:
            overlap_score = len(question_tokens & utterance_tokens) / len(question_tokens)

        score = max(seq_score, overlap_score)

        if (seq_score >= _SIMILARITY_THRESHOLD or overlap_score >= _TOKEN_OVERLAP_THRESHOLD) and score > best_score:
            best_score = score
            best_question = question

    return best_question
