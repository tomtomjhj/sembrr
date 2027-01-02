from __future__ import annotations

import subprocess
import sys
import unittest
from collections.abc import Iterable
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sembrr.breaks import (
    BreakBoundary,
    BreakOptions,
    SentenceEngine,
    SentenceEngineError,
    select_breaks,
)
from sembrr.candidates import spacy_optional_boundaries
from sembrr.cli import main
from sembrr.markdown import format_markdown, format_text
from sembrr.models import (
    Rank,
)


class FixtureEngine:
    def break_boundaries(
        self,
        text: str,
        *,
        include_optional: bool,
    ) -> list[BreakBoundary]:
        boundaries = _sentence_boundaries(text)
        if include_optional:
            boundaries.extend(_whitespace_boundaries(text))
        return boundaries

    def break_boundaries_batch(
        self,
        texts: Iterable[str],
        *,
        include_optional: bool,
    ) -> list[list[BreakBoundary]]:
        return [self.break_boundaries(text, include_optional=include_optional) for text in texts]


ENGINE = FixtureEngine()


class RecordingEngine(FixtureEngine):
    def __init__(self) -> None:
        self.seen_text: list[str] = []

    def break_boundaries(
        self,
        text: str,
        *,
        include_optional: bool,
    ) -> list[BreakBoundary]:
        self.seen_text.append(text)
        return super().break_boundaries(text, include_optional=include_optional)


class BatchRecordingEngine(FixtureEngine):
    def __init__(self) -> None:
        self.seen_batches: list[list[str]] = []

    def break_boundaries_batch(
        self,
        texts: Iterable[str],
        *,
        include_optional: bool,
    ) -> list[list[BreakBoundary]]:
        text_batch = list(texts)
        self.seen_batches.append(text_batch)
        return super().break_boundaries_batch(
            text_batch,
            include_optional=include_optional,
        )


class FakeToken:
    def __init__(
        self,
        text: str,
        idx: int,
        index: int,
        pos: str,
        dependency: str,
    ) -> None:
        self.text = text
        self.idx = idx
        self.i = index
        self.pos_ = pos
        self.tag_ = ""
        self.dep_ = dependency
        self.head = self
        self.left_edge = self
        self.right_edge = self


class FakeDoc:
    def __init__(self, tokens: list[FakeToken]) -> None:
        self.sents = [tokens]


class SembrrTests(unittest.TestCase):
    def test_sentence_engine_requires_requested_model(self) -> None:
        with self.assertRaisesRegex(SentenceEngineError, "spaCy model not found"):
            SentenceEngine(model="__missing_model__")

    def test_sentence_boundaries_require_source_whitespace(self) -> None:
        source = "First sentence.Second sentence."
        doc = SimpleNamespace(
            sents=[
                SimpleNamespace(end_char=source.index(".") + 1),
                SimpleNamespace(end_char=len(source)),
            ]
        )
        engine = SentenceEngine.__new__(SentenceEngine)

        self.assertEqual(engine._spacy_sentence_boundaries_from_doc(source, doc), [])

    def test_formats_stdin_style_markdown_paragraph(self) -> None:
        source = "One sentence. Another sentence.\n"
        expected = "One sentence.\nAnother sentence.\n"

        self.assertEqual(format_markdown(source, ENGINE, BreakOptions()), expected)

    def test_cli_reads_stdin_and_writes_stdout(self) -> None:
        output = StringIO()

        with (
            patch("sembrr.cli.SentenceEngine", return_value=ENGINE),
            patch("sys.stdin", StringIO("One sentence. Another sentence.\n")),
            redirect_stdout(output),
        ):
            exit_code = main([])

        self.assertEqual(exit_code, 0)
        self.assertEqual(output.getvalue(), "One sentence.\nAnother sentence.\n")

    def test_cli_text_mode_treats_markdown_as_plain_text(self) -> None:
        output = StringIO()

        with (
            patch("sembrr.cli.SentenceEngine", return_value=ENGINE),
            patch("sys.stdin", StringIO("One sentence.  \nAnother sentence.\n")),
            redirect_stdout(output),
        ):
            exit_code = main(["--text"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(output.getvalue(), "One sentence.\nAnother sentence.\n")

    def test_cli_applies_length_controls(self) -> None:
        output = StringIO()

        with (
            patch("sembrr.cli.SentenceEngine", return_value=ENGINE),
            patch("sys.stdin", StringIO("aaaaa bbbbb\n")),
            redirect_stdout(output),
        ):
            exit_code = main(["--mode", "strict", "-t", "6", "--min-chars", "1"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(output.getvalue(), "aaaaa\nbbbbb\n")

    def test_cli_adapts_default_minimum_to_smaller_target(self) -> None:
        output = StringIO()

        with (
            patch("sembrr.cli.SentenceEngine", return_value=ENGINE),
            patch("sys.stdin", StringIO("aaaaa bbbbb\n")),
            redirect_stdout(output),
        ):
            exit_code = main(["--mode", "strict", "-t", "6"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(output.getvalue(), "aaaaa\nbbbbb\n")

    def test_cli_handles_closed_downstream_pipe(self) -> None:
        with (
            patch("sembrr.cli.SentenceEngine", return_value=ENGINE),
            patch("sys.stdin", StringIO("One sentence. Another sentence.\n")),
            patch("sys.stdout") as stdout,
        ):
            stdout.write.side_effect = BrokenPipeError
            exit_code = main([])

        self.assertEqual(exit_code, 0)
        stdout.write.assert_called_once_with("One sentence.\nAnother sentence.\n")

    def test_cli_handles_buffered_closed_downstream_pipe(self) -> None:
        code = (
            "import sys\n"
            "from io import StringIO\n"
            "import sembrr.cli as cli\n"
            "class Engine:\n"
            "    def break_boundaries_batch(self, texts, **kwargs):\n"
            "        return [[] for _ in texts]\n"
            "cli.SentenceEngine = lambda model: Engine()\n"
            "sys.stdin = StringIO('One sentence.\\n')\n"
            "raise SystemExit(cli.main([]))\n"
        )
        with subprocess.Popen(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as process:
            assert process.stdout is not None
            assert process.stderr is not None
            process.stdout.close()
            stderr = process.stderr.read()
            exit_code = process.wait(timeout=10)

        self.assertEqual(exit_code, 0, stderr)
        self.assertEqual(stderr, "")

    def test_markdown_parser_survives_large_shallow_document(self) -> None:
        code = (
            "import sys\n"
            "sys.path.insert(0, 'src')\n"
            "from sembrr.breaks import BreakOptions\n"
            "from sembrr.markdown import format_markdown\n"
            "class Engine:\n"
            "    def break_boundaries(self, text, *, include_optional):\n"
            "        return []\n"
            "    def break_boundaries_batch(self, texts, **kwargs):\n"
            "        return [[] for _ in texts]\n"
            "def section(index):\n"
            "    return (\n"
            "        f'### x.{index} heading (`code`)\\n\\n'\n"
            "        'word word word word word word word word word word word word word.\\n'\n"
            "        'word `code` word **word** word [link](target.md) word word.\\n\\n'\n"
            "        '| a | b | c |\\n|---|---|---|\\n'\n"
            "        '| word | `code` | word word word word word word word |\\n'\n"
            "        '| word | `code` | word word word word word word word |\\n\\n'\n"
            "        '- `code[x]` -- word word word word word word word word word.\\n'\n"
            "        '  word word word word word word word word word word word word.\\n'\n"
            "        '- **word** (`code`) -- word word word word word word word word.\\n'\n"
            "        '  word word word word word word word word word word word word.\\n\\n'\n"
            "    )\n"
            "source = 'x `code` word word word word word word.\\n\\n'\n"
            "source += ''.join(section(index) for index in range(21))\n"
            "format_markdown(source, Engine(), BreakOptions())\n"
        )

        result = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=10,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_markdown_batches_paragraph_analysis(self) -> None:
        engine = BatchRecordingEngine()
        source = "One sentence. Another sentence.\n\nThird sentence. Fourth sentence.\n"

        result = format_markdown(source, engine, BreakOptions())

        self.assertEqual(
            result,
            "One sentence.\nAnother sentence.\n\nThird sentence.\nFourth sentence.\n",
        )
        self.assertEqual(
            engine.seen_batches,
            [["One sentence. Another sentence.", "Third sentence. Fourth sentence."]],
        )

    def test_preserves_atomic_markdown_source(self) -> None:
        cases = [
            (
                "Use [`foo.bar()`](./api.md#foo.bar). Then use `src/a.b.py`.\n",
                "Use [`foo.bar()`](./api.md#foo.bar).\nThen use `src/a.b.py`.\n",
            ),
            (
                "Use [v1.2][]. Then continue.\n",
                "Use [v1.2][].\nThen continue.\n",
            ),
            (
                "Before. After.\n\n```py\na.b()\n```\n\nNext. Last.\n",
                "Before.\nAfter.\n\n```py\na.b()\n```\n\nNext.\nLast.\n",
            ),
            (
                "| A | B |\n| - | - |\n| One. Two. | x |\n\nAfter. Next.\n",
                "| A | B |\n| - | - |\n| One. Two. | x |\n\nAfter.\nNext.\n",
            ),
            (
                "---\ntitle: One. Two.\n---\n\n"
                "# Heading. Still heading.\n\n"
                "[ref]: ./a.b\n\nAfter. Next.\n",
                "---\ntitle: One. Two.\n---\n\n"
                "# Heading. Still heading.\n\n"
                "[ref]: ./a.b\n\nAfter.\nNext.\n",
            ),
        ]

        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(format_markdown(source, ENGINE, BreakOptions()), expected)

    def test_maps_sentence_breaks_around_inline_markup(self) -> None:
        cases = [
            (
                "~~Removed sentence.~~ Remaining sentence.\n",
                "~~Removed sentence.~~\nRemaining sentence.\n",
            ),
            (
                "*One sentence. Two sentence.* Outside sentence.\n",
                "*One sentence.\nTwo sentence.*\nOutside sentence.\n",
            ),
            (
                "**First sentence.** Remaining sentence.\n",
                "**First sentence.**\nRemaining sentence.\n",
            ),
        ]

        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(format_markdown(source, ENGINE, BreakOptions()), expected)

    def test_formats_structural_continuation_prefixes(self) -> None:
        cases = [
            (
                "- One sentence. Another sentence.\n",
                "- One sentence.\n  Another sentence.\n",
            ),
            (
                "- [ ] One sentence. Another sentence.\n",
                "- [ ] One sentence.\n      Another sentence.\n",
            ),
            (
                "> One sentence. Another sentence.\n",
                "> One sentence.\n> Another sentence.\n",
            ),
            (
                "> - One. Two.\n>   More.\n\n  - Nested. Item.\n    More.\n\n> > Quote. More.\n",
                "> - One.\n>   Two.\n>   More.\n\n"
                "  - Nested.\n    Item.\n    More.\n\n"
                "> > Quote.\n> > More.\n",
            ),
        ]

        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(format_markdown(source, ENGINE, BreakOptions()), expected)

    def test_preserves_structure_across_long_markdown_blocks(self) -> None:
        cases = [
            (
                "* The parent item establishes context for the remaining steps. "
                "It records another result for later readers.\n"
                "  * The child item describes a separate operation. "
                "It keeps its own continuation text.\n",
                "* The parent item establishes context for the remaining steps.\n"
                "  It records another result for later readers.\n"
                "  * The child item describes a separate operation.\n"
                "    It keeps its own continuation text.\n",
            ),
            (
                "> * The quoted parent item introduces the procedure. "
                "It supplies supporting context.\n"
                ">   * The quoted child item records an independent check. "
                "It retains both structural prefixes.\n",
                "> * The quoted parent item introduces the procedure.\n"
                ">   It supplies supporting context.\n"
                ">   * The quoted child item records an independent check.\n"
                ">     It retains both structural prefixes.\n",
            ),
            (
                "* The list item contains two related observations. "
                "The second observation stays in the item.\n\n"
                "The following paragraph begins a separate discussion. "
                "Its continuation has no list prefix.\n",
                "* The list item contains two related observations.\n"
                "  The second observation stays in the item.\n\n"
                "The following paragraph begins a separate discussion.\n"
                "Its continuation has no list prefix.\n",
            ),
            (
                "The opening sentence establishes the paragraph. "
                "It prepares the marked statement.\n"
                "*The marked sentence starts on an authored line.* "
                "The final sentence remains in the paragraph.\n",
                "The opening sentence establishes the paragraph.\n"
                "It prepares the marked statement.\n"
                "*The marked sentence starts on an authored line.*\n"
                "The final sentence remains in the paragraph.\n",
            ),
        ]
        options = BreakOptions(mode="sentence")

        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(format_markdown(source, ENGINE, options), expected)

    def test_preserves_uncertain_multiline_inline_source(self) -> None:
        cases = [
            "One sentence.  \nAnother sentence.\n",
            "One sentence.\\\nAnother sentence.\n",
            "[linked\ntext](target). Next sentence.\n",
        ]

        for source in cases:
            with self.subTest(source=source):
                self.assertEqual(format_markdown(source, ENGINE, BreakOptions()), source)

    def test_merges_multiline_code_span_without_splitting_it(self) -> None:
        source = "Before `alphaalphaalpha \n betabetabeta` after words. Next sentence.\n"
        options = BreakOptions(
            mode="strict",
            target_chars=20,
            min_chars=5,
        )

        result = format_markdown(source, ENGINE, options)

        self.assertEqual(
            result,
            "Before\n`alphaalphaalpha   betabetabeta`\nafter words.\nNext sentence.\n",
        )

    def test_passes_projected_text_to_engine(self) -> None:
        engine = RecordingEngine()
        source = "~~Removed sentence.~~ Remaining sentence.\n"

        format_markdown(source, engine, BreakOptions())

        self.assertEqual(engine.seen_text, ["Removed sentence. Remaining sentence."])

    def test_text_mode_uses_unprojected_paragraphs(self) -> None:
        engine = RecordingEngine()
        source = "One sentence. `Two sentence. Three sentence.` Four sentence.\n"

        format_text(source, engine, BreakOptions())

        self.assertEqual(
            engine.seen_text,
            ["One sentence. `Two sentence. Three sentence.` Four sentence."],
        )

    def test_text_mode_normalizes_markdown_hard_break_syntax(self) -> None:
        source = "One sentence.  \nAnother sentence.\n"
        expected = "One sentence.\nAnother sentence.\n"

        self.assertEqual(format_text(source, ENGINE, BreakOptions()), expected)

    def test_series_boundaries_rank_below_clause_punctuation(self) -> None:
        source = "Alpha, beta and gamma run."
        doc = _fake_tree(
            source,
            ["Alpha", ",", "beta", "and", "gamma", "run", "."],
            [5, 0, 0, 2, 2, 5, 5],
            ["NOUN", "PUNCT", "NOUN", "CCONJ", "NOUN", "VERB", "PUNCT"],
            ["nsubj", "punct", "conj", "cc", "conj", "ROOT", "punct"],
        )

        boundaries = spacy_optional_boundaries(source, doc)

        self.assertEqual(
            [boundary.rank for boundary in boundaries],
            [Rank.SERIES, Rank.SERIES, Rank.WEAK, Rank.CLAUSE],
        )

    def test_apposition_inside_a_series_is_a_series_item(self) -> None:
        source = "Alpha, beta, gamma and delta run."
        doc = _fake_tree(
            source,
            ["Alpha", ",", "beta", ",", "gamma", "and", "delta", "run", "."],
            [7, 0, 0, 2, 2, 4, 4, 7, 7],
            ["NOUN", "PUNCT", "NOUN", "PUNCT", "NOUN", "CCONJ", "NOUN", "VERB", "PUNCT"],
            ["nsubj", "punct", "conj", "punct", "appos", "cc", "conj", "ROOT", "punct"],
        )

        ranks = [boundary.rank for boundary in spacy_optional_boundaries(source, doc)]

        self.assertEqual(ranks[:2], [Rank.SERIES, Rank.SERIES])

    def test_strong_punctuation_and_subordinators_rank_above_other_gaps(self) -> None:
        source = "Alpha runs; beta waits because gamma fails."
        doc = _fake_tree(
            source,
            ["Alpha", "runs", ";", "beta", "waits", "because", "gamma", "fails", "."],
            [1, 4, 4, 4, 4, 7, 7, 4, 4],
            ["NOUN", "VERB", "PUNCT", "NOUN", "VERB", "SCONJ", "NOUN", "VERB", "PUNCT"],
            ["nsubj", "ccomp", "punct", "nsubj", "ROOT", "mark", "nsubj", "advcl", "punct"],
        )

        boundaries = spacy_optional_boundaries(source, doc)

        self.assertEqual(
            [boundary.rank for boundary in boundaries],
            [
                Rank.OTHER,
                Rank.STRONG_PUNCTUATION,
                Rank.OTHER,
                Rank.CLAUSE,
                Rank.WEAK,
                Rank.OTHER,
            ],
        )

    def test_comma_before_a_clause_coordinator_is_a_comma_boundary(self) -> None:
        source = "Alpha runs, and beta stops."
        doc = _fake_tree(
            source,
            ["Alpha", "runs", ",", "and", "beta", "stops", "."],
            [1, 1, 1, 1, 5, 1, 1],
            ["NOUN", "VERB", "PUNCT", "CCONJ", "NOUN", "VERB", "PUNCT"],
            ["nsubj", "ROOT", "punct", "cc", "nsubj", "conj", "punct"],
        )

        boundaries = spacy_optional_boundaries(source, doc)

        self.assertEqual(
            [boundary.rank for boundary in boundaries],
            [Rank.OTHER, Rank.COMMA, Rank.WEAK, Rank.OTHER],
        )

    def test_segment_that_fits_is_not_broken(self) -> None:
        source = "alpha, beta gamma"
        comma = BreakBoundary(source.index(" beta"), Rank.COMMA)

        self.assertEqual(
            select_breaks(source, [comma], BreakOptions(target_chars=20, min_chars=1)), []
        )

    def test_stronger_rank_breaks_before_a_weaker_rank(self) -> None:
        source = f"{'a' * 20} {'b' * 20}, {'c' * 20} {'d' * 20}"
        phrase = BreakBoundary(20, Rank.PHRASE)
        comma = BreakBoundary(source.index(" c"), Rank.COMMA)
        options = BreakOptions(target_chars=60, min_chars=1)

        self.assertEqual(select_breaks(source, [phrase, comma], options), [comma])

    def test_comma_rank_breaks_at_every_boundary(self) -> None:
        source = f"{'a' * 30}, {'b' * 30}, {'c' * 30}"
        first = BreakBoundary(31, Rank.COMMA)
        second = BreakBoundary(63, Rank.COMMA)
        options = BreakOptions(target_chars=70, min_chars=1)

        self.assertEqual(select_breaks(source, [first, second], options), [first, second])

    def test_comma_rank_does_not_leave_a_short_line(self) -> None:
        source = f"aaa, {'b' * 40}, {'c' * 40}"
        short = BreakBoundary(4, Rank.COMMA)
        long = BreakBoundary(source.index(" c"), Rank.COMMA)
        options = BreakOptions(target_chars=60, min_chars=10)

        self.assertEqual(select_breaks(source, [short, long], options), [long])

    def test_clause_rank_uses_the_fewest_and_shallowest_boundaries(self) -> None:
        source = f"{'a' * 30} {'b' * 30} {'c' * 30}"
        deep = BreakBoundary(30, Rank.CLAUSE, depth=4)
        shallow = BreakBoundary(61, Rank.CLAUSE, depth=1)
        options = BreakOptions(target_chars=80, min_chars=1)

        self.assertEqual(select_breaks(source, [deep, shallow], options), [shallow])

    def test_boundary_inside_a_group_waits_for_the_boundary_after_it(self) -> None:
        subject = f"{'a' * 20}, {'b' * 20}, {'c' * 20}"
        source = f"{subject} {'d' * 40}"
        group = (0, len(subject))
        commas = [BreakBoundary(offset, Rank.SERIES, nested_in=(group,)) for offset in (21, 43)]
        predicate = BreakBoundary(len(subject), Rank.CLAUSE)
        options = BreakOptions(target_chars=70, min_chars=1)

        self.assertEqual(select_breaks(source, [*commas, predicate], options), [predicate])

    def test_clause_boundaries_of_different_nesting_combine(self) -> None:
        source = f"{'a' * 40} {'b' * 40} {'c' * 40}"
        outer = BreakBoundary(40, Rank.PHRASE)
        inner = BreakBoundary(81, Rank.PHRASE, nested_in=((30, len(source)),))
        options = BreakOptions(target_chars=60, min_chars=1)

        self.assertEqual(select_breaks(source, [outer, inner], options), [outer, inner])

    def test_series_rank_fills_lines(self) -> None:
        source = f"{'a' * 20}, {'b' * 20}, {'c' * 20}, {'d' * 20}"
        commas = [BreakBoundary(offset, Rank.SERIES) for offset in (21, 43, 65)]
        options = BreakOptions(target_chars=70, min_chars=1)

        self.assertEqual(select_breaks(source, commas, options), [commas[2]])

    def test_weaker_rank_splits_a_piece_that_still_overflows(self) -> None:
        source = f"{'a' * 20}, {'b' * 40} {'c' * 40}"
        comma = BreakBoundary(21, Rank.COMMA)
        clause = BreakBoundary(source.index(" c"), Rank.CLAUSE)
        options = BreakOptions(target_chars=60, min_chars=1)

        self.assertEqual(select_breaks(source, [comma, clause], options), [comma, clause])

    def test_semantic_mode_can_leave_a_small_overflow(self) -> None:
        source = f"{'a' * 45} {'b' * 45}"
        boundary = BreakBoundary(45, Rank.PHRASE)

        self.assertEqual(select_breaks(source, [boundary], BreakOptions(target_chars=88)), [])
        self.assertEqual(
            select_breaks(source, [boundary], BreakOptions(mode="strict", target_chars=88)),
            [boundary],
        )

    def test_semantic_mode_ignores_boundaries_without_syntactic_support(self) -> None:
        source = f"{'a' * 60} {'b' * 60}"
        boundary = BreakBoundary(60, Rank.OTHER)

        self.assertEqual(select_breaks(source, [boundary], BreakOptions(target_chars=88)), [])
        self.assertEqual(
            select_breaks(source, [boundary], BreakOptions(mode="strict", target_chars=88)),
            [boundary],
        )

    def test_sentence_mode_ignores_optional_boundaries(self) -> None:
        source = f"{'a' * 60}, {'b' * 60}. {'c' * 10}"
        comma = BreakBoundary(61, Rank.COMMA)
        sentence = BreakBoundary(source.index(" c"), Rank.SENTENCE)
        options = BreakOptions(mode="sentence", target_chars=40)

        self.assertEqual(select_breaks(source, [comma, sentence], options), [sentence])

    def test_punctuation_and_wrappers_do_not_change_boundary_eligibility(self) -> None:
        source = "(Alpha beta — gamma delta.)"
        doc = _fake_tree(
            source,
            ["(", "Alpha", "beta", "—", "gamma", "delta", ".", ")"],
            [2, 2, 2, 2, 5, 2, 5, 2],
        )

        boundaries = spacy_optional_boundaries(source, doc)

        self.assertEqual(
            [boundary.offset for boundary in boundaries],
            [index for index, char in enumerate(source) if char == " "],
        )

    def test_strict_mode_preserves_oversized_markdown_atom(self) -> None:
        source = (
            "Read [an unusually long linked reference](https://example.com/some/long/path) "
            "after words.\n"
        )
        expected = (
            "Read\n"
            "[an unusually long linked reference](https://example.com/some/long/path)\n"
            "after words.\n"
        )
        options = BreakOptions(mode="strict", target_chars=24)

        self.assertEqual(format_markdown(source, ENGINE, options), expected)

    def test_strict_mode_counts_structural_prefix_in_target(self) -> None:
        source = "1. The snapshot includes stable identifiers, timestamps, and source links.\n"
        options = BreakOptions(
            mode="strict",
            target_chars=72,
            min_chars=18,
        )

        result = format_markdown(source, ENGINE, options)

        self.assertTrue(all(len(line) <= 72 for line in result.splitlines()))

    def test_preserves_tree_sitter_inline_spans(self) -> None:
        source = "Use `경로/a.b.py`. Visit <https://x.y/z>. Then see http://x.y/z.\n"
        expected = "Use `경로/a.b.py`.\nVisit <https://x.y/z>.\nThen see http://x.y/z.\n"

        self.assertEqual(format_markdown(source, ENGINE, BreakOptions()), expected)

    def test_bare_url_does_not_swallow_sentence_punctuation(self) -> None:
        source = "See http://x.y/z. Next sentence.\n"
        expected = "See http://x.y/z.\nNext sentence.\n"

        self.assertEqual(format_markdown(source, ENGINE, BreakOptions()), expected)

    def test_placeholder_text_in_source_is_not_replaced(self) -> None:
        source = "Keep SEMBRRATOMAXAX literal. Then use `src/a.b.py`.\n"
        expected = "Keep SEMBRRATOMAXAX literal.\nThen use `src/a.b.py`.\n"

        self.assertEqual(format_markdown(source, ENGINE, BreakOptions()), expected)

    def test_idempotent(self) -> None:
        source = "- One sentence. Another sentence.\n\nUse `src/a.b.py`. Next sentence.\n"
        first = format_markdown(source, ENGINE, BreakOptions())
        second = format_markdown(first, ENGINE, BreakOptions())

        self.assertEqual(first, second)

    def test_task_list_continuation_is_idempotent(self) -> None:
        source = "- [ ] Confirm the selected destination. Keep the review record.\n"
        expected = "- [ ] Confirm the selected destination.\n      Keep the review record.\n"
        options = BreakOptions(mode="sentence")

        first = format_markdown(source, ENGINE, options)
        second = format_markdown(first, ENGINE, options)

        self.assertEqual(first, expected)
        self.assertEqual(second, first)


class RealEngineEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = SentenceEngine()

    def test_semantic_mode_uses_scored_boundaries(self) -> None:
        source = (
            "The formatter preserves the original source; the analyzer scores each boundary, "
            "and the layout chooses a coherent result.\n"
        )
        expected = (
            "The formatter preserves the original source;\n"
            "the analyzer scores each boundary,\n"
            "and the layout chooses a coherent result.\n"
        )
        options = BreakOptions(target_chars=62, min_chars=20)

        self.assertEqual(format_markdown(source, self.engine, options), expected)

    def test_semantic_mode_favors_a_semicolon_boundary(self) -> None:
        source = (
            "It is not merely evidence that the integration is feasible; it is the closest "
            "implementation reference for wiring the same value path into the xyz interpreter.\n"
        )
        expected = (
            "It is not merely evidence that the integration is feasible;\n"
            "it is the closest implementation reference\n"
            "for wiring the same value path into the xyz interpreter.\n"
        )

        self.assertEqual(format_markdown(source, self.engine, BreakOptions()), expected)

    def test_semantic_mode_favors_nominal_coordination(self) -> None:
        source = (
            "The main concern is the meaning of a COMMAND and the reliability of the "
            "document adapter feeding the process.\n"
        )
        expected = (
            "The main concern is the meaning of a COMMAND\n"
            "and the reliability of the document adapter feeding the process.\n"
        )

        self.assertEqual(format_markdown(source, self.engine, BreakOptions()), expected)

    def test_inline_atom_preserves_following_sentence_boundary(self) -> None:
        source = "The command writes to `M`. SP belongs to one worker.\n"
        expected = "The command writes to `M`.\nSP belongs to one worker.\n"

        self.assertEqual(
            format_markdown(source, self.engine, BreakOptions(mode="sentence")),
            expected,
        )

    def test_strict_markdown_formatting_preserves_an_atom(self) -> None:
        source = (
            "Review [`render_page()`](api.md) before the integration runner processes "
            "the remaining configuration values.\n"
        )
        expected = (
            "Review [`render_page()`](api.md)\n"
            "before the integration runner\n"
            "processes the remaining\n"
            "configuration values.\n"
        )
        options = BreakOptions(
            mode="strict",
            target_chars=36,
            min_chars=12,
        )

        self.assertEqual(format_markdown(source, self.engine, options), expected)

    def test_semantic_mode_preserves_local_attachments(self) -> None:
        cases = [
            (
                "The report command reads a project manifest, validates the selected profile, "
                "and writes a deterministic summary for reviewers.\n",
                "The report command reads a project manifest,\n"
                "validates the selected profile,\n"
                "and writes a deterministic summary for reviewers.\n",
            ),
            (
                "The preview records every selected input, and the final pass reuses that "
                "snapshot so reviewers can compare the two operations.\n",
                "The preview records every selected input,\n"
                "and the final pass reuses that snapshot\n"
                "so reviewers can compare the two operations.\n",
            ),
            (
                "The final status may be **ready** (all required checks passed), "
                "**blocked** (a required input is missing), or **degraded** "
                "(publication succeeded with a recoverable warning); each state has a "
                "distinct follow-up action for the operator.\n",
                "The final status may be **ready** (all required checks passed),\n"
                "**blocked** (a required input is missing),\n"
                "or **degraded** (publication succeeded with a recoverable warning);\n"
                "each state has a distinct follow-up action for the operator.\n",
            ),
        ]
        options = BreakOptions(target_chars=72, min_chars=18)

        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(format_markdown(source, self.engine, options), expected)

    def test_word_spelled_like_unpunctuated_contraction_stays_in_its_sentence(self) -> None:
        source = "The value is computed by the server from its complex id. The row stays.\n"
        expected = "The value is computed by the server from its complex id.\nThe row stays.\n"

        self.assertEqual(format_markdown(source, self.engine, BreakOptions()), expected)

    def test_parenthesis_breaks_inside_only_when_it_exceeds_the_target(self) -> None:
        cases = [
            (
                "The tool evaluates the encoder functions "
                "(the header function and its counterparts for loops, blocks and labels) "
                "with constants for the fixed fields and symbolic values for the other fields.\n",
                "The tool evaluates the encoder functions\n"
                "(the header function and its counterparts for loops, blocks and labels)\n"
                "with constants for the fixed fields and symbolic values for the other fields.\n",
            ),
            (
                "The report lists the failed jobs (the first group was stopped by the operator; "
                "the second group reached the time limit of the queue) in the summary.\n",
                "The report lists the failed jobs (the first group was stopped by the operator;\n"
                "the second group reached the time limit of the queue) in the summary.\n",
            ),
            (
                "(The first group was stopped by the operator after the warning, "
                "and the second group reached the time limit of the queue.)\n",
                "(The first group was stopped by the operator after the warning,\n"
                "and the second group reached the time limit of the queue.)\n",
            ),
        ]

        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(format_markdown(source, self.engine, BreakOptions()), expected)

    def test_stronger_rank_wins_between_layouts_with_equal_breaks(self) -> None:
        source = (
            "The tool evaluates the encoder functions of the format "
            "(the header function and its counterparts for loops, blocks and labels) "
            "with constants for the fixed fields and symbolic values for the other fields.\n"
        )
        expected = (
            "The tool evaluates the encoder functions of the format\n"
            "(the header function and its counterparts for loops, blocks and labels)\n"
            "with constants for the fixed fields and symbolic values for the other fields.\n"
        )

        self.assertEqual(format_markdown(source, self.engine, BreakOptions()), expected)

    def test_enumerator_label_stays_with_its_sentence(self) -> None:
        cases = [
            (
                "**Answer.** A. Keep the current interface.\n",
                "**Answer.**\nA. Keep the current interface.\n",
            ),
            (
                "**3a. Send the question.** The draft is ready.\n",
                "**3a. Send the question.**\nThe draft is ready.\n",
            ),
            (
                "The answer is B. It is shorter.\n",
                "The answer is B.\nIt is shorter.\n",
            ),
        ]

        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(format_markdown(source, self.engine, BreakOptions()), expected)

    def test_semantic_mode_avoids_an_optional_overflow(self) -> None:
        source = (
            "Use [`ReportRunner.execute()`](reference/runner.md#execute) with `--dry-run` "
            "before publishing; the preview records every selected input, and the final pass "
            "reuses that snapshot so reviewers can compare the two operations.\n"
        )
        options = BreakOptions(target_chars=72, min_chars=18)

        result = format_markdown(source, self.engine, options)

        self.assertTrue(all(len(line) <= 72 for line in result.splitlines()))


def _sentence_boundaries(text: str) -> list[BreakBoundary]:
    boundaries: list[BreakBoundary] = []
    index = 0

    while index < len(text):
        if text[index] not in ".!?":
            index += 1
            continue

        offset = _after_closing_punctuation(text, index + 1)
        if offset < len(text) and text[offset].isspace():
            boundaries.append(BreakBoundary(offset=offset, rank=Rank.SENTENCE))
        index = offset + 1

    return boundaries


def _whitespace_boundaries(text: str) -> list[BreakBoundary]:
    return [
        BreakBoundary(offset=index, rank=Rank.PHRASE)
        for index, char in enumerate(text)
        if char.isspace() and 0 < index < len(text) - 1
    ]


def _fake_tree(
    source: str,
    words: list[str],
    heads: list[int],
    parts_of_speech: list[str] | None = None,
    dependencies: list[str] | None = None,
) -> FakeDoc:
    tokens: list[FakeToken] = []
    cursor = 0
    if parts_of_speech is None:
        parts_of_speech = ["NOUN"] * len(words)
    if dependencies is None:
        dependencies = [""] * len(words)

    token_specs = zip(words, parts_of_speech, dependencies, strict=True)
    for index, (word, pos, dependency) in enumerate(token_specs):
        offset = source.index(word, cursor)
        tokens.append(FakeToken(word, offset, index, pos, dependency))
        cursor = offset + len(word)

    for token, head in zip(tokens, heads, strict=True):
        token.head = tokens[head]
    for token in tokens:
        node = token
        while True:
            node.left_edge = min(node.left_edge, token, key=lambda item: item.i)
            node.right_edge = max(node.right_edge, token, key=lambda item: item.i)
            if node.head is node:
                break
            node = node.head

    return FakeDoc(tokens)


def _after_closing_punctuation(text: str, offset: int) -> int:
    while offset < len(text) and text[offset] in "\"')]}":
        offset += 1
    return offset


if __name__ == "__main__":
    unittest.main()
