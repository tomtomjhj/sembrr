# Sembrr Design

Sembrr adds *semantic line breaks* to Markdown and plain text.
These breaks follow grammatical structure
while accounting for target line length.
In Markdown mode,
those breaks preserve rendered meaning.

## Key Ideas

Sembrr separates source safety,
linguistic analysis,
and line layout.
For each paragraph that can be changed safely,
it performs five steps:

1. Project source into prose.
   In Markdown mode,
   replace indivisible source ranges with single-token placeholders.
2. Ask spaCy for sentence boundaries,
   part-of-speech tags,
   and a dependency tree.
3. Treat sentence boundaries as mandatory
   and give every safe space between tokens a *rank*,
   from clause punctuation down to a gap with no grammatical support.
4. Break each sentence that exceeds the target at its strongest boundaries,
   and repeat with weaker boundaries for each piece that still exceeds it.
5. Map selected boundaries back to the original source.

A sentence remains on one line when it fits the target.
A longer sentence breaks where its largest parts meet:
at a semicolon before a comma,
at a comma before a subordinate clause,
and at a clause before a prepositional phrase.
Line length decides only whether a part must be broken further.
It does not move a break to make lines more even,
because a semantic line ends where a unit of thought ends.

## Source Preservation

*Source preservation* limits changes outside inline code spans
to prose whitespace.
Inside an inline code span,
each line ending may become one ASCII space.

The formatter does not round-trip Markdown through a renderer or serializer.
It rewrites the original source directly,
using parser output to find safe ranges and source character positions.

Sembrr calls an indivisible Markdown source range an *atomic span*.
Atomic spans remain byte-for-byte unchanged,
except that Sembrr may replace each line ending inside an inline code span
with one ASCII space.
Surrounding code-span whitespace remains unchanged.
The formatter never inserts a break inside an atomic span.
Atomic spans include:

- Fenced and indented code blocks.
- Inline code spans.
- Links and images.
- Autolinks and raw URLs.
- HTML blocks and inline HTML.
- Tables.
- Front matter.
- Link reference definitions.

## Markdown Parsing

Sembrr uses tree-sitter to select *format-safe paragraphs*.
These paragraphs have source positions
that Sembrr can map without ambiguity.
It formats paragraphs in normal flow,
blockquotes,
and list items.
It preserves list and blockquote prefixes on continuation lines.

Headings,
tables,
code blocks,
front matter,
and link reference definitions remain unchanged.

Some paragraph content also prevents formatting.
A *Markdown hard break* is a line ending explicitly marked to render as a break.
A paragraph containing one remains unchanged.
In an otherwise format-safe paragraph,
multiline inline code is normalized to one source line before analysis.
The paragraph remains unchanged
when any inline atomic span is still multiline after that normalization.

For inline formatting,
a *projected prose view* is a copy of the paragraph prepared
for *natural-language processing (NLP)*:

- Normal prose is copied.
- Emphasis and strikethrough delimiters are omitted.
- An inline atomic span becomes a collision-safe alphabetic *placeholder*.

Each placeholder is one NLP token.
Each projected character position maps back
to an original source character position.
Selected projected boundaries can therefore be applied to the source
without serializing Markdown syntax.

tree-sitter does not identify bare URLs as indivisible source ranges.
A small text matcher protects those URLs
and leaves their sentence punctuation outside the atomic span.

Plain text mode groups lines into paragraphs at blank lines.
Its prose projection is the input text itself,
so Markdown syntax has no special status.

## NLP Engine

Sembrr uses spaCy with `en_core_web_sm`.
The model provides sentence boundaries
and a dependency tree.

A *token* is a word,
punctuation mark,
or other text unit that spaCy analyzes.
A *dependency tree* connects tokens according to their grammatical relationships.
Each connection is a *dependency edge*.
For example,
in `the model runs`,
one edge connects `the` to `model`,
and another connects `model` to `runs`.

spaCy can end a sentence after an enumerator label such as `A.` or `3a.`.
When a sentence end follows a label that starts the text or follows another sentence end,
Sembrr moves the boundary to the start of the label,
so the label stays on the line of the sentence that it introduces.

Installing Sembrr also installs the default model.
A model selected with `--model` must already be installed.
Every mode requires sentence boundaries.
Semantic and strict modes also require a *dependency parser*,
the model component that builds the dependency tree.

The formatter collects projected paragraphs before analysis.
`SentenceEngine` processes the batch with `nlp.pipe()`.
Model components unrelated to sentence and dependency analysis are excluded.

The scoring model is English-specific.
Selecting another spaCy model does not make the formatter language-independent.

## Boundary Ranks

### Candidate Boundaries

A *mandatory boundary* must appear in the output.
Sentence boundaries are mandatory.
A *token gap* is the whitespace between adjacent projected tokens.
An *optional boundary* is a token gap that the layout may select.
Inline atomic spans appear as single tokens,
so no optional boundary can occur inside them.

### Ranks

Each optional boundary has a *rank*.
A lower rank is a stronger boundary.
The ranks rely first on punctuation and part-of-speech tags,
which the small model reports reliably,
and use dependency labels only to tell similar cases apart.

1. *Strong punctuation*:
   after a semicolon,
   colon,
   or dash.
2. *Comma*:
   after a comma that separates clauses or phrases.
3. *Coordination*:
   before a coordinating conjunction that joins two clauses.
4. *Series*:
   after a comma between the items of a series,
   and before the conjunction that introduces its last item.
5. *Clause*:
   before a subordinating conjunction or a relative pronoun,
   before an opening parenthesis,
   before a conjunction that joins two phrases,
   before a preposition or an infinitive marker that introduces a verb phrase,
   as in `by linking the parts` and `to keep the order`,
   and between a subject of several words and its predicate.
6. *Phrase*:
   before a preposition that introduces a noun phrase.
7. *Other*:
   any remaining gap after a content word.
8. *Weak*:
   a gap after a preposition,
   auxiliary,
   conjunction,
   determiner,
   particle,
   or punctuation mark of no higher rank.
   A break there leaves a word at the line end that belongs to the next line.

A comma is a series comma when a conjunct starts directly after it,
or when a coordinating conjunction after it introduces a nominal conjunct.
An adjective that modifies the same noun as the word before the comma
also continues a series.
So does an apposition to an item of a series,
because the parser often labels an item of a long series as an apposition.

Each boundary also records the *depth* of the token after it,
the number of dependency edges between that token and the root of the sentence.
A coordinating conjunction takes the depth of its first conjunct,
because it separates the conjuncts at that level.
Among boundaries of one rank,
a lower depth belongs to a phrase that attaches higher in the sentence.

### Nesting

A boundary inside the subject of a clause is *nested* in that subject.
Each boundary records the source ranges of the subjects that contain it.
A subject is one part of its clause,
so the boundary between the subject and its predicate separates larger parts
than any boundary inside the subject,
whatever their ranks.
Punctuation of the comma rank and above is not nested in a subject,
because it separates clauses
and is more reliable than the subject range from the parser.

A boundary inside a matched pair of parentheses is nested in that pair,
whatever its rank.
A parenthesis is one part of its sentence,
so the boundaries before and after it separate larger parts
than a comma or a semicolon inside it.

### Enumerator Labels

spaCy can end a sentence after an enumerator label such as `A.` or `3a.`.
When a sentence end follows a label that starts the text or follows another sentence end,
Sembrr moves the boundary to the start of the label,
so the label stays on the line of the sentence that it introduces.

## Layout

For selection,
the paragraph start and end act like sentence boundaries.
The text between consecutive boundaries is a *sentence segment*.
Selection operates independently within each segment.

A segment that fits `target_chars` remains on one line.
For a longer segment,
the layout tries the boundaries in order:
the least nested first,
and among those the strongest rank.
A subject or a parenthesis counts for nesting only while it is a proper part of the segment.
The segment breaks at the first rank that yields a break.
Each resulting piece that still exceeds the target
is split in the same way with the boundaries that were not tried.
A selected boundary therefore separates larger parts of the sentence
than the boundaries that are selected inside those parts.

How a rank is applied depends on what its boundaries separate:

- *Strong punctuation* and *comma* boundaries separate parallel parts.
  The segment breaks at every one of them,
  except where a break would leave a line shorter than `min_chars`.
- *Coordination*,
  *clause*,
  and *phrase* boundaries are applied sparingly.
  The layout selects the fewest boundaries that make every line fit,
  and among equal choices the boundaries of the strongest ranks,
  then of the lowest total depth.
  These boundaries accumulate while the order advances,
  so that a weaker or more nested boundary can complete a layout
  that the earlier boundaries could not reach alone.
- *Series* boundaries fill lines.
  Items stay together on a line while they fit,
  so a series of short items does not become one line per item.
- *Other* and *weak* boundaries have no grammatical support.
  Only strict mode uses them,
  filling each line to the target,
  with the other boundaries first.

Semantic mode accepts a line that exceeds the target by up to one twentieth
before it breaks inside a clause.
A sentence with no punctuation that is two characters too long stays on one line.
Semantic mode also leaves a line over the target
when the line contains no boundary above the *other* rank.

Strict mode uses every rank,
so it keeps each line within the target whenever a token gap permits.
An atomic span can still exceed the target.

The layout uses printed source lengths.
Markdown delimiters count toward the target
even though they are omitted or replaced in the NLP projection.

## Modes

- `sentence` emits only sentence boundaries.
- `semantic` breaks an overlong sentence at ranked boundaries with grammatical support.
- `strict` also uses the remaining token gaps to enforce the target.

## Defaults

```text
mode = semantic
input = Markdown
model = en_core_web_sm
target_chars = 88
min_chars = 24
```

## Guarantees

Tests cover these guarantees:

- Formatting is idempotent.
- The CLI reads stdin,
  writes stdout,
  and never edits input files.
- Atomic spans remain byte-for-byte unchanged,
  except for permitted multiline code-span normalization.
- Paragraphs remain unchanged when they contain a hard break
  or an inline atomic span that remains multiline after normalization.
- List and blockquote prefixes on continuation lines are preserved.
- Every selected optional boundary maps to source whitespace.

## References

These works provide background for the current design:

- Mattt,
  [Semantic Line Breaks](https://sembr.org/),
  for the convention and its order of preferred break positions.
- Jesús Calleja,
  Thierry Etchegoyhen,
  and David Ponce,
  [Automating Easy Read Text Segmentation](https://aclanthology.org/2024.findings-emnlp.694.pdf),
  for automatic semantic text segmentation.
