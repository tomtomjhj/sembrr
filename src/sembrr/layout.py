"""Select line breaks by boundary rank."""

from __future__ import annotations

from collections.abc import Iterable
from enum import Enum, auto

from .models import BreakBoundary, BreakOptions, Rank


class _Use(Enum):
    """How the layout applies the boundaries of one rank to a segment."""

    EVERY = auto()  # break at each boundary
    FEWEST = auto()  # break at the fewest boundaries that make every line fit
    FILL = auto()  # keep adding to a line while it fits


RANK_USE = {
    Rank.STRONG_PUNCTUATION: _Use.EVERY,
    Rank.COMMA: _Use.EVERY,
    Rank.COORDINATION: _Use.FEWEST,
    Rank.SERIES: _Use.FILL,
    Rank.CLAUSE: _Use.FEWEST,
    Rank.PHRASE: _Use.FEWEST,
    Rank.OTHER: _Use.FILL,
    Rank.WEAK: _Use.FILL,
}

# Semantic mode accepts a line that exceeds the target by one twentieth
# before it breaks inside a clause: 4 characters at the default target of 88.
# A break that removes so small an overflow leaves a stranded short line.
PHRASE_SLACK_DIVISOR = 20


def select_breaks(
    text: str,
    boundaries: Iterable[BreakBoundary],
    options: BreakOptions,
) -> list[BreakBoundary]:
    analyzed = sorted(boundaries, key=lambda boundary: boundary.offset)
    mandatory = [boundary for boundary in analyzed if boundary.mandatory]
    if options.mode == "sentence":
        return mandatory

    optional = [boundary for boundary in analyzed if not boundary.mandatory]
    weakest = _weakest_rank(options)
    selected = list(mandatory)
    segment_boundaries = [0, *(boundary.offset for boundary in mandatory), len(text)]

    for start, end in zip(segment_boundaries, segment_boundaries[1:], strict=False):
        local = [boundary for boundary in optional if start < boundary.offset < end]
        selected.extend(_split(text, start, end, local, weakest, options))

    return sorted(selected, key=lambda boundary: boundary.offset)


def _weakest_rank(options: BreakOptions) -> Rank:
    """Weakest rank that a mode uses for optional breaks."""
    match options.mode:
        case "sentence":
            return Rank.SENTENCE
        case "semantic":
            return Rank.PHRASE
        case "strict":
            return Rank.WEAK
        case _:
            raise ValueError(f"unknown formatting mode: {options.mode}")


def _split(
    text: str,
    start: int,
    end: int,
    boundaries: list[BreakBoundary],
    weakest: Rank,
    options: BreakOptions,
) -> list[BreakBoundary]:
    """Break text[start:end] at its strongest boundaries until every line fits.

    A segment that fits stays on one line. Otherwise the boundaries are tried
    from the least nested and strongest. The segment breaks at the first rank
    that yields a break, and each piece is split again with the other boundaries.
    Boundaries inside clauses accumulate across ranks, so that a later rank can
    complete a layout that an earlier rank could not reach alone.
    """
    length = _segment_length(text, start, end)
    if length <= options.target_chars:
        return []

    by_order: dict[tuple[int, Rank], list[BreakBoundary]] = {}
    for boundary in boundaries:
        if boundary.rank <= weakest:
            order = (_nesting(text, start, end, boundary), boundary.rank)
            by_order.setdefault(order, []).append(boundary)

    kept: list[BreakBoundary] = []
    pool: list[BreakBoundary] = []
    tried: set[int] = set()
    for order in sorted(by_order):
        rank = order[1]
        ranked = by_order[order]
        tried.update(boundary.offset for boundary in ranked)
        match RANK_USE[rank]:
            case _Use.EVERY:
                kept = _drop_short_lines(text, start, end, ranked, options)
            case _Use.FILL:
                kept = _fill(text, start, end, ranked, options)
            case _Use.FEWEST:
                if rank >= Rank.CLAUSE and length <= _relaxed_target(options):
                    continue
                pool = sorted([*pool, *ranked], key=lambda boundary: boundary.offset)
                kept = _fewest(text, start, end, pool, options)
            case use:
                raise ValueError(f"unknown rank use: {use}")
        if kept:
            break
    if not kept:
        return []

    selected = list(kept)
    edges = [start, *(boundary.offset for boundary in kept), end]
    for piece_start, piece_end in zip(edges, edges[1:], strict=False):
        local = [
            boundary
            for boundary in boundaries
            if piece_start < boundary.offset < piece_end and boundary.offset not in tried
        ]
        selected.extend(_split(text, piece_start, piece_end, local, weakest, options))
    return selected


def _nesting(text: str, start: int, end: int, boundary: BreakBoundary) -> int:
    """Number of phrases inside the segment that contain the boundary.

    A phrase counts only when it is a proper part of the segment.
    """
    piece = text[start:end]
    content_start = start + len(piece) - len(piece.lstrip())
    content_end = end - (len(piece) - len(piece.rstrip()))
    return sum(
        1
        for phrase_start, phrase_end in boundary.nested_in
        if content_start <= phrase_start
        and phrase_end <= content_end
        and (phrase_start > content_start or phrase_end < content_end)
    )


def _relaxed_target(options: BreakOptions) -> int:
    """Line length that semantic mode accepts before it breaks inside a clause."""
    if options.mode == "strict":
        return options.target_chars
    return options.target_chars + options.target_chars // PHRASE_SLACK_DIVISOR


def _fewest(
    text: str,
    start: int,
    end: int,
    boundaries: list[BreakBoundary],
    options: BreakOptions,
) -> list[BreakBoundary]:
    """Choose the fewest boundaries that make every line fit.

    Paths compare by total overflow, then short lines, then breaks,
    then the ranks and then the depths of the chosen boundaries.
    """
    points = [BreakBoundary(start, Rank.SENTENCE), *boundaries, BreakBoundary(end, Rank.SENTENCE)]
    worst = (len(text) + 1, 0, 0, 0, 0)
    costs = [worst] * len(points)
    previous: list[int | None] = [None] * len(points)
    costs[0] = (0, 0, 0, 0, 0)

    for right in range(1, len(points)):
        for left in range(right):
            line = _segment_length(text, points[left].offset, points[right].offset)
            final = right == len(points) - 1
            total = (
                costs[left][0] + _overflow(line, options),
                costs[left][1] + (line < options.min_chars),
                costs[left][2] + (not final),
                costs[left][3] + (0 if final else int(points[right].rank)),
                costs[left][4] + (0 if final else points[right].depth),
            )
            if total < costs[right]:
                costs[right] = total
                previous[right] = left

    selected: list[BreakBoundary] = []
    parent = previous[len(points) - 1]
    while parent is not None and parent != 0:
        selected.append(points[parent])
        parent = previous[parent]
    return list(reversed(selected))


def _overflow(length: int, options: BreakOptions) -> int:
    """Overflow of one line: its extent in strict mode, its presence otherwise."""
    over = max(0, length - options.target_chars)
    return over if options.mode == "strict" else min(over, 1)


def _drop_short_lines(
    text: str,
    start: int,
    end: int,
    boundaries: list[BreakBoundary],
    options: BreakOptions,
) -> list[BreakBoundary]:
    """Remove boundaries that would leave a line shorter than the minimum."""
    kept: list[BreakBoundary] = []
    line_start = start
    for boundary in boundaries:
        if _segment_length(text, line_start, boundary.offset) < options.min_chars:
            continue
        kept.append(boundary)
        line_start = boundary.offset

    while kept and _segment_length(text, kept[-1].offset, end) < options.min_chars:
        kept.pop()
    return kept


def _fill(
    text: str,
    start: int,
    end: int,
    boundaries: list[BreakBoundary],
    options: BreakOptions,
) -> list[BreakBoundary]:
    """Greedily fill lines to the target at boundaries without syntactic support."""
    kept: list[BreakBoundary] = []
    line_start = start
    previous: BreakBoundary | None = None
    for boundary in [*boundaries, BreakBoundary(end, Rank.SENTENCE)]:
        if (
            previous is not None
            and _segment_length(text, line_start, boundary.offset) > options.target_chars
        ):
            kept.append(previous)
            line_start = previous.offset
        previous = boundary
    return kept


def apply_breaks(text: str, boundaries: Iterable[BreakBoundary]) -> str:
    offsets = [boundary.offset for boundary in boundaries]
    if not offsets:
        return text.strip()

    pieces: list[str] = []
    start = 0

    for offset in offsets:
        piece = text[start:offset].strip()
        if piece:
            pieces.append(piece)
        start = offset
        while start < len(text) and text[start].isspace():
            start += 1

    tail = text[start:].strip()
    if tail:
        pieces.append(tail)

    return "\n".join(pieces)


def _segment_length(text: str, start: int, end: int) -> int:
    return len(text[start:end].strip())
