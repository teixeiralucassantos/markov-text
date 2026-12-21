"""Splitting text into words and sentences for training a Markov model.

Tokenizing is not just ``text.split()``: punctuation needs to stay attached
to the word it follows for natural-looking output (``"Hello,"`` is one
token, not ``"Hello"`` + ``","`` glued back on with a guess at spacing), and
sentence boundaries need to survive abbreviations like ``"Mr."`` and ``"e.g."``
that contain a period without ending anything.
"""

from __future__ import annotations

import re

__all__ = ["tokenize", "split_sentences", "detokenize"]

_TOKEN_RE = re.compile(r"\w+(?:['’]\w+)*[.,!?;:]*|[.,!?;:]+")

# Common abbreviations whose trailing period does not end a sentence. Not
# exhaustive - no fixed list can be - but covers the ordinary English/
# Portuguese cases that would otherwise fragment training text into
# nonsense one-word "sentences".
_ABBREVIATIONS = frozenset(
    word.lower()
    for word in [
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
        "e.g", "i.e", "a.m", "p.m", "no", "vol", "ca", "cf", "sra", "sr",
    ]
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý\"'“])")


def tokenize(text: str) -> list[str]:
    """Split ``text`` into word and punctuation tokens, lowercased.

    Contractions (``don't``) and hyphenated-with-apostrophe words stay as
    one token; standalone punctuation runs (``"..."``, ``"--"``) are their
    own tokens so they can be sampled and re-emitted like any other symbol.
    """
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences, without being fooled by a period
    after a known abbreviation.

    The naive approach - split on ``. `` - breaks "Dr. Smith arrived." into
    two fragments at "Dr.". This checks the word immediately before the
    punctuation against a small abbreviation list before treating a
    ``.``/``!``/``?`` as a sentence end.
    """
    candidates = _SENTENCE_END.split(text.strip())
    sentences: list[str] = []
    buffer = ""
    for candidate in candidates:
        buffer = f"{buffer} {candidate}".strip() if buffer else candidate
        last_word = re.search(r"(\w+)\.\s*$", buffer + " ")
        stripped_word = re.search(r"(\w+)[.!?]\s*$", buffer)
        word_before_end = (
            stripped_word.group(1).lower() if stripped_word else ""
        )
        if word_before_end in _ABBREVIATIONS:
            continue
        sentences.append(buffer)
        buffer = ""
    if buffer:
        sentences.append(buffer)
    return [s for s in sentences if s.strip()]


# Tokens that attach to the token before them with no preceding space when
# re-assembled into a sentence.
_NO_SPACE_BEFORE = frozenset([".", ",", "!", "?", ";", ":", "n't", "'s", "'re", "'ve", "'ll", "'d", "'m"])


def detokenize(tokens: list[str]) -> str:
    """Join tokens back into readable text with conventional spacing.

    A trailing ``.``/``,``/etc. attaches to the previous word; everything
    else gets a single space before it. The first token is capitalized,
    matching how generated sentences are normally displayed.
    """
    if not tokens:
        return ""
    parts: list[str] = [tokens[0]]
    for token in tokens[1:]:
        if token in _NO_SPACE_BEFORE or (
            len(token) > 0 and all(ch in ".,!?;:" for ch in token)
        ):
            parts.append(token)
        else:
            parts.append(" ")
            parts.append(token)
    text = "".join(parts)
    return text[:1].upper() + text[1:] if text else text
