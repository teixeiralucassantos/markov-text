# markov-text

Markov-chain text generation over n-grams: sentence-aware tokenizing,
weighted sampling with temperature, and generation constraints that a bare
"sample until END" loop does not give you for free.

## Problem

A Markov text generator is often built as: split on whitespace, count
word-pairs, sample until some stopping point. That gets the wrong answer in
three specific ways that aren't obvious until a real corpus hits them:

- Splitting sentences on `". "` fragments "Dr. Smith arrived." into "Dr"
  and "Smith arrived.", polluting the model with one-word fake sentences
  that start with an abbreviation.
- Sampling without any repeat guard produces "the the the cat the" as soon
  as a low-order chain has a state whose most likely continuation is
  itself or a near-cycle.
- A model trained on a small or cyclic corpus can fail to ever reach an
  end marker, hanging a naive `while True: sample()` loop.

## Decisions worth knowing

- **Sentence splitting checks the word before each candidate boundary
  against an abbreviation list** (`Dr`, `Mr`, `etc`, `e.g`, ...) before
  treating a `.`/`!`/`?` as a sentence end. Not exhaustive - no fixed list
  can be - but it is what separates "Dr. Smith arrived. He left." into two
  real sentences instead of three fragments.
- **Trailing punctuation stays attached to the word it follows**
  (`"hello,"` is one token), so `detokenize()` can reverse the process by a
  simple rule (attach `.`/`,`/etc., space everything else) instead of
  guessing which punctuation needs a preceding space.
- **A re-sample, not a hard ban, avoids immediate repeats.** If the
  sampled token equals the one just emitted, the generator samples once
  more from the remaining alternatives - not forever, because a state
  whose *only* continuation is a repeat (`"la la la la"`) must still be
  able to terminate rather than raise or loop.
- **Temperature reshapes an already-normalized distribution**
  (`p ** (1/T)`, renormalized) rather than working from raw counts, so it
  composes cleanly with the repeat-avoidance re-sample, which also needs a
  normalized distribution to draw from.
- **Sentences are padded with `order` start markers and one end marker**
  before counting, so the model learns what can legally *begin* a sentence
  (not just what follows what) and has an actual signal for when to stop,
  instead of generation running to `max_tokens` every time.

## Usage

```python
from markov_text import train_from_text, Generator
import random

model = train_from_text(open("corpus.txt").read(), order=2)
gen = Generator(model, rng=random.Random(42))  # seeded = reproducible
gen.generate_text(max_tokens=30)
gen.generate_text(temperature=0.3)   # more conservative
gen.generate_text(temperature=3.0)   # more varied
```

## Tests

`pytest` (50 tests) plus an end-to-end demo training on a short multi-sentence
corpus with abbreviations, checking determinism, temperature variety, and a
tokenize/detokenize round trip.

Two of my own test assertions were wrong, not the code:

- A test asserted `tokenize("wait... really?")` would split the ellipsis
  into its own token; the actual (and intended) behavior glues a trailing
  punctuation run onto the preceding word, same as a single `.` would.
  Fixed the test to match the documented rule.
- A test checking `generate()`'s behavior with `avoid_immediate_repeat`
  disabled asserted a specific fixed output for one seed, but disabling
  the guard makes a repeat merely *possible* again, not guaranteed on any
  one draw (END is also always a live possibility). Rewrote it to check
  across many seeds that a repeat occurs at least once, which is what
  "the guard can be disabled" actually claims.
- Also caught two indexing mistakes in a temperature test: the corpus used
  (`"a b. a b. a b. a c."`) tokenizes punctuation onto the word (`"b."`,
  not `"b"`), and the *first* generated token is always `"a"` (the only
  continuation of the start marker) - the varying token is the second one,
  not the first. Fixed the assertions to check the right token and string.

## Known limitations

- Quote marks (`"`/`'` around a word, not inside a contraction) are not
  matched by the token regex at all and silently disappear during
  tokenization - there is no token or attachment rule for them.
- `detokenize()` only capitalizes the very first character of the whole
  output; it does not restore mid-sentence capitalization of proper nouns
  lost by the all-lowercase training tokens (training text with "Mr. Jones"
  generates "Mr. jones").
- The abbreviation list for sentence splitting is a fixed, non-exhaustive
  set of common English/Portuguese cases - an abbreviation not on the list
  will still incorrectly end a sentence.
- Nothing here ranks or filters generated sentences for quality; every
  state transition with nonzero training count is an equally legitimate
  thing to sample, however nonsensical the result reads.
