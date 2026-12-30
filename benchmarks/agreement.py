#!/usr/bin/env python3
"""Measure how well Sembrr's optional breaks agree with human semantic line breaks."""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterator
from pathlib import Path

from sembrr.engine import SentenceEngine
from sembrr.markdown import format_markdown
from sembrr.models import BreakOptions

NOT_PROSE = re.compile(r"^\s*(#|>|[-*+] |\d+[.)] |\||`|<|\{|\[.*\]:|!\[|---|:)")
SENTENCE_END = re.compile(r"[.?!][\"')\]*_]*$")


def prose_paragraphs(path: Path) -> Iterator[list[str]]:
    """Yield the lines of each plain paragraph, skipping other Markdown blocks."""
    lines = path.read_text().split("\n")
    in_fence = False
    in_front_matter = bool(lines) and lines[0].strip() == "---"
    block: list[str] | None = []

    for line in [*lines[1:], ""] if in_front_matter else [*lines, ""]:
        if in_front_matter:
            in_front_matter = line.strip() != "---"
        elif line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            block = None
        elif in_fence:
            continue
        elif not line.strip():
            if block:
                yield block
            block = []
        elif block is not None:
            if NOT_PROSE.match(line) or line != line.strip() or "  " in line or "<" in line:
                block = None
            else:
                block.append(line)


def optional_breaks(lines: list[str]) -> tuple[set[int], set[int]]:
    """Return the offsets of line ends inside sentences and at sentence ends."""
    inside: set[int] = set()
    at_sentence_end: set[int] = set()
    offset = 0
    for line in lines[:-1]:
        offset += len(line)
        (at_sentence_end if SENTENCE_END.search(line) else inside).add(offset)
        offset += 1
    return inside, at_sentence_end


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="Markdown with human line breaks")
    parser.add_argument("-t", "--target-chars", type=int, default=BreakOptions().target_chars)
    args = parser.parse_args()

    engine = SentenceEngine()
    options = BreakOptions(target_chars=args.target_chars, min_chars=min(24, args.target_chars))
    paragraphs = agreed = extra = missed = clean = 0

    for path in args.files:
        for lines in prose_paragraphs(path):
            text = " ".join(lines)
            if len(text) <= options.target_chars:
                continue
            formatted = format_markdown(text + "\n", engine, options).rstrip("\n").split("\n")
            if " ".join(formatted) != text:
                continue

            human, human_sentence_ends = optional_breaks(lines)
            ours = optional_breaks(formatted)[0] - human_sentence_ends
            paragraphs += 1
            agreed += len(ours & human)
            extra += len(ours - human)
            missed += len(human - ours)
            clean += ours <= human

    print(f"paragraphs longer than the target: {paragraphs}")
    print(f"optional breaks: {agreed + extra}")
    print(f"precision: {agreed / max(1, agreed + extra):.3f}")
    print(f"recall: {agreed / max(1, agreed + missed):.3f}")
    print(
        f"paragraphs without a break that the human did not make: {clean / max(1, paragraphs):.3f}"
    )


if __name__ == "__main__":
    main()
