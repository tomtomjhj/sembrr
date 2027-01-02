"""Sentence-analysis engine interfaces and spaCy integration."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any, Protocol

from .candidates import dedupe_boundaries, spacy_optional_boundaries
from .models import BreakBoundary, Rank

BreakAnalysis = list[BreakBoundary]


class BreakEngine(Protocol):
    def break_boundaries(
        self,
        text: str,
        *,
        include_optional: bool,
    ) -> BreakAnalysis: ...

    def break_boundaries_batch(
        self,
        texts: Iterable[str],
        *,
        include_optional: bool,
    ) -> list[BreakAnalysis]: ...


class SentenceEngineError(RuntimeError):
    """Raised when the configured spaCy runtime cannot support formatting."""


class SentenceEngine:
    """Find and score line-break boundaries with the requested spaCy model."""

    def __init__(self, model: str = "en_core_web_sm") -> None:
        self._model = model

        try:
            import spacy

            self._nlp: Any = spacy.load(model, exclude=["ner", "lemmatizer"])
        except OSError as error:
            raise SentenceEngineError(f"spaCy model not found: {model}") from error

        _drop_unpunctuated_contractions(self._nlp.tokenizer)
        self._has_parser = bool(self._nlp.has_pipe("parser"))
        if not self._has_sentence_boundaries():
            raise SentenceEngineError(f"spaCy model does not provide sentence boundaries: {model}")

    def break_boundaries(
        self,
        text: str,
        *,
        include_optional: bool,
    ) -> BreakAnalysis:
        if not text:
            return []

        self._require_optional_parser(include_optional)
        return self._break_boundaries_from_doc(
            text,
            self._nlp(text),
            include_optional=include_optional,
        )

    def break_boundaries_batch(
        self,
        texts: Iterable[str],
        *,
        include_optional: bool,
    ) -> list[BreakAnalysis]:
        text_batch = tuple(texts)
        if not text_batch:
            return []

        self._require_optional_parser(include_optional)
        docs = self._nlp.pipe(text_batch)
        return [
            self._break_boundaries_from_doc(
                text,
                doc,
                include_optional=include_optional,
            )
            for text, doc in zip(text_batch, docs, strict=True)
        ]

    def _break_boundaries_from_doc(
        self,
        text: str,
        doc: Any,
        *,
        include_optional: bool,
    ) -> BreakAnalysis:
        boundaries = self._spacy_sentence_boundaries_from_doc(text, doc)
        if include_optional:
            boundaries.extend(spacy_optional_boundaries(text, doc))
        return dedupe_boundaries(boundaries, len(text))

    def _require_optional_parser(self, include_optional: bool) -> None:
        if include_optional and not self._has_parser:
            raise SentenceEngineError(
                f"semantic breaks require a spaCy parser model: {self._model}"
            )

    def _has_sentence_boundaries(self) -> bool:
        return any(self._nlp.has_pipe(name) for name in ("parser", "senter", "sentencizer"))

    def _spacy_sentence_boundaries_from_doc(self, text: str, doc: Any) -> list[BreakBoundary]:
        boundaries: list[BreakBoundary] = []

        for sent in doc.sents:
            offset = _before_enumerator_label(text, sent.end_char)
            offset = _after_closing_punctuation(text, offset)
            if offset < len(text) and text[offset].isspace():
                boundaries.append(BreakBoundary(offset=offset, rank=Rank.SENTENCE))

        return boundaries


APOSTROPHES = "'\u2019"


def _drop_unpunctuated_contractions(tokenizer: Any) -> None:
    """Remove the tokenizer special cases for contractions written without an apostrophe.

    spaCy splits `id` like `I'd` and `wont` like `won't`.
    Such a split gives a wrong parse when the word is an ordinary word,
    and the formatter does not target text that omits the apostrophes.
    """
    rules = tokenizer.rules
    unpunctuated = {
        key.translate(str.maketrans("", "", APOSTROPHES))
        for key in rules
        if any(apostrophe in key for apostrophe in APOSTROPHES)
    }
    tokenizer.rules = {
        key: pieces
        for key, pieces in rules.items()
        if not (key.isalpha() and len(pieces) > 1 and key in unpunctuated)
    }


CLOSING_SENTENCE_MARKUP = "\"')]}"

# A label such as `A.` or `3a.` that follows a sentence end or starts the text.
ENUMERATOR_LABEL = re.compile(r"(?:^|(?<=[.!?:]))\s*(?:\d{1,3}[a-z]?|[A-Za-z])[.)]$")


def _before_enumerator_label(text: str, offset: int) -> int:
    """Move a sentence end that follows an enumerator label to the label's start.

    spaCy ends a sentence after a label, so the label would be cut off
    from the sentence that it introduces.
    """
    label = ENUMERATOR_LABEL.search(text[:offset])
    return offset if label is None else label.start()


def _after_closing_punctuation(text: str, offset: int) -> int:
    while offset < len(text) and text[offset] in CLOSING_SENTENCE_MARKUP:
        offset += 1
    return offset
