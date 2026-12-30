"""Shared formatter types and validated options."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

Mode = Literal["sentence", "semantic", "strict"]
MODES: tuple[Mode, ...] = ("sentence", "semantic", "strict")


class Rank(IntEnum):
    """Strength of a boundary. A lower value is a stronger boundary."""

    SENTENCE = 0
    STRONG_PUNCTUATION = 1
    COMMA = 2
    COORDINATION = 3
    SERIES = 4
    CLAUSE = 5
    PHRASE = 6
    OTHER = 7
    WEAK = 8


@dataclass(frozen=True)
class BreakBoundary:
    """A source offset where a line may end, and how strong the boundary is.

    Among boundaries of one rank,
    a lower depth belongs to a phrase that attaches higher in the sentence.
    `nested_in` holds the source ranges of the phrases that contain the boundary
    and whose inner boundaries are used only after their outer ones.
    """

    offset: int
    rank: Rank
    depth: int = 0
    nested_in: tuple[tuple[int, int], ...] = ()

    @property
    def mandatory(self) -> bool:
        return self.rank is Rank.SENTENCE


@dataclass(frozen=True)
class BreakOptions:
    mode: Mode = "semantic"
    target_chars: int = 88
    min_chars: int = 24

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown formatting mode: {self.mode}")
        if self.target_chars <= 0:
            raise ValueError("target characters must be greater than zero")
        if self.min_chars <= 0:
            raise ValueError("minimum characters must be greater than zero")
        if self.min_chars > self.target_chars:
            raise ValueError("minimum characters cannot exceed target characters")
