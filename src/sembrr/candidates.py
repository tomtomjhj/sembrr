"""Rank safe line-break boundaries from punctuation and syntax."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

from .models import BreakBoundary, Rank

STRONG_PUNCTUATION = {";", ":", "\u2013", "\u2014", "--", "---"}
FUNCTION_WORD_POS = {"ADP", "AUX", "CCONJ", "DET", "PART", "SCONJ"}
SERIES_ITEM_POS = {"ADJ", "NOUN", "NUM", "PRON", "PROPN"}
CLAUSE_HEAD_POS = {"AUX", "VERB"}
RELATIVE_TAGS = {"WDT", "WP", "WP$", "WRB"}
# A shorter subject, such as a pronoun or a two-word name, stays with its predicate.
LONG_SUBJECT_TOKENS = 4
SUBJECT_DEPENDENCIES = {"csubj", "nsubj", "nsubjpass"}


def spacy_optional_boundaries(text: str, doc: Any) -> list[BreakBoundary]:
    boundaries: list[BreakBoundary] = []

    for sentence in doc.sents:
        tokens = list(sentence)
        subjects = _subject_ranges(tokens)
        parentheses = _parenthesis_ranges(tokens)
        for left, right in pairwise(tokens):
            offset = _token_end(left)
            next_offset = int(right.idx)
            if offset >= next_offset or not text[offset:next_offset].isspace():
                continue

            rank = _rank(tokens, left, right)
            boundaries.append(
                BreakBoundary(
                    offset=offset,
                    rank=rank,
                    depth=_depth(right),
                    nested_in=_nested_in(subjects, parentheses, offset, rank),
                )
            )

    return boundaries


def _subject_ranges(tokens: list[Any]) -> list[tuple[int, int]]:
    """Source ranges of the subjects of several tokens."""
    return [
        (int(token.left_edge.idx), _token_end(token.right_edge))
        for token in tokens
        if str(token.dep_) in SUBJECT_DEPENDENCIES
        and int(token.left_edge.i) != int(token.right_edge.i)
    ]


def _parenthesis_ranges(tokens: list[Any]) -> list[tuple[int, int]]:
    """Source ranges of the matched parenthesis pairs of several tokens."""
    ranges: list[tuple[int, int]] = []
    open_offsets: list[int] = []
    for token in tokens:
        if str(token.text) == "(":
            open_offsets.append(int(token.idx))
        elif str(token.text) == ")" and open_offsets:
            ranges.append((open_offsets.pop(), _token_end(token)))
    return ranges


def _nested_in(
    subjects: list[tuple[int, int]],
    parentheses: list[tuple[int, int]],
    offset: int,
    rank: Rank,
) -> tuple[tuple[int, int], ...]:
    """Subjects and parentheses that contain a boundary.

    A boundary inside a subject is used only after the boundary
    between that subject and its predicate,
    and a boundary inside a parenthesis only after the boundaries around the parenthesis.
    Punctuation that separates clauses is not nested in a subject,
    because the parser's subject ranges are less reliable than the punctuation.
    A parenthesis is itself punctuation, so it nests every rank.
    """
    phrases = [*parentheses] if rank <= Rank.COMMA else [*subjects, *parentheses]
    return tuple(phrase for phrase in phrases if phrase[0] < offset < phrase[1])


def dedupe_boundaries(
    boundaries: list[BreakBoundary],
    text_length: int,
) -> list[BreakBoundary]:
    by_offset: dict[int, BreakBoundary] = {}
    for boundary in boundaries:
        if boundary.offset <= 0 or boundary.offset >= text_length:
            continue

        current = by_offset.get(boundary.offset)
        if current is None or boundary.rank < current.rank:
            by_offset[boundary.offset] = boundary

    return [by_offset[offset] for offset in sorted(by_offset)]


def _rank(tokens: list[Any], left: Any, right: Any) -> Rank:
    left_text = str(left.text)
    if left_text in STRONG_PUNCTUATION:
        return Rank.STRONG_PUNCTUATION
    if left_text == ",":
        return Rank.SERIES if _starts_series_item(tokens, right) else Rank.COMMA
    if str(left.pos_) in FUNCTION_WORD_POS or (str(left.pos_) == "PUNCT" and left_text != ")"):
        return Rank.WEAK
    if str(right.pos_) == "PUNCT":
        return Rank.CLAUSE if str(right.text) == "(" else Rank.WEAK

    if str(right.dep_) == "cc":
        if _joins_clauses(tokens, right):
            return Rank.COORDINATION
        return Rank.SERIES if str(right.head.dep_) == "conj" else Rank.CLAUSE
    if str(right.dep_) == "mark" or str(right.pos_) == "SCONJ":
        return Rank.CLAUSE
    if str(right.tag_) in RELATIVE_TAGS:
        return Rank.CLAUSE
    if str(right.pos_) == "ADP" and _starts_relative_phrase(tokens, right):
        return Rank.CLAUSE
    if _ends_long_subject(tokens, left, right):
        return Rank.CLAUSE
    if str(right.pos_) == "ADP" and _governs_verb(tokens, right):
        return Rank.CLAUSE
    if str(right.pos_) == "PART" and str(right.head.dep_) == "advcl":
        return Rank.CLAUSE
    if str(right.pos_) == "ADP" and str(right.dep_) in {"prep", "agent", "dative"}:
        return Rank.PHRASE
    return Rank.OTHER


def _governs_verb(tokens: list[Any], preposition: Any) -> bool:
    """Whether a preposition introduces a verb phrase, as in `by linking the parts`."""
    return any(
        str(token.dep_) == "pcomp"
        and int(token.head.i) == int(preposition.i)
        and str(token.pos_) in CLAUSE_HEAD_POS
        for token in tokens
    )


def _joins_clauses(tokens: list[Any], coordinator: Any) -> bool:
    first = coordinator.head
    return str(first.pos_) in CLAUSE_HEAD_POS and any(
        str(token.dep_) == "conj"
        and int(token.head.i) == int(first.i)
        and int(token.i) > int(coordinator.i)
        and str(token.pos_) in CLAUSE_HEAD_POS
        for token in tokens
    )


def _starts_relative_phrase(tokens: list[Any], preposition: Any) -> bool:
    index = int(preposition.i) - int(tokens[0].i) + 1
    return index < len(tokens) and str(tokens[index].tag_) in RELATIVE_TAGS


def _ends_long_subject(tokens: list[Any], left: Any, right: Any) -> bool:
    """Whether the gap separates a long subject from its predicate."""
    for token in tokens:
        if str(token.dep_) not in SUBJECT_DEPENDENCIES:
            continue
        head = token.head
        if int(head.i) < int(right.i):
            continue
        first = int(token.left_edge.i)
        last = int(token.right_edge.i)
        if last == int(left.i) and last - first + 1 >= LONG_SUBJECT_TOKENS:
            return _left_edge_between(tokens, head, int(right.i))
    return False


def _left_edge_between(tokens: list[Any], head: Any, start: int) -> bool:
    """Whether the predicate of `head` starts at token index `start`."""
    return all(
        str(token.dep_) in {"aux", "auxpass", "neg", "advmod"} or int(token.i) == int(head.i)
        for token in tokens
        if start <= int(token.i) <= int(head.i)
    )


def _starts_series_item(tokens: list[Any], right: Any) -> bool:
    """Whether the comma before `right` separates the items of a series.

    A conjunct that follows the comma directly is an item of a series.
    A coordinator after the comma introduces the last item when the items are nominal,
    and a new clause otherwise.
    """
    if str(right.dep_) == "cc":
        return any(
            str(token.dep_) == "conj"
            and str(token.pos_) in SERIES_ITEM_POS
            and int(token.left_edge.i) == int(right.i) + 1
            for token in tokens
        )
    if str(right.dep_) == "amod" and str(right.pos_) == "ADJ":
        return True
    if any(
        str(token.dep_) == "appos"
        and int(token.left_edge.i) == int(right.i)
        and _in_series(tokens, token.head)
        for token in tokens
    ):
        return True
    return any(
        str(token.dep_) == "conj" and int(token.left_edge.i) == int(right.i) for token in tokens
    )


def _in_series(tokens: list[Any], token: Any) -> bool:
    """Whether a token is an item of a series, possibly through mislabeled appositions."""
    while True:
        if str(token.dep_) == "conj" or any(
            str(other.dep_) == "conj" and int(other.head.i) == int(token.i) for other in tokens
        ):
            return True
        if str(token.dep_) != "appos" or int(token.head.i) == int(token.i):
            return False
        token = token.head


def _depth(token: Any) -> int:
    """Number of head hops to the root. A coordinator counts as its first conjunct."""
    if str(token.dep_) == "cc":
        token = token.head
    depth = 0
    while int(token.head.i) != int(token.i):
        token = token.head
        depth += 1
    return depth


def _token_end(token: Any) -> int:
    return int(token.idx) + len(str(token.text))
