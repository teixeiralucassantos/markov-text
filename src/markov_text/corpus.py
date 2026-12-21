"""Building a MarkovModel directly from raw text."""

from __future__ import annotations

from .model import MarkovModel
from .tokenize import split_sentences, tokenize

__all__ = ["train_from_text"]


def train_from_text(text: str, *, order: int = 2) -> MarkovModel:
    """Tokenize ``text`` into sentences and train a model of the given
    order in one step."""
    model = MarkovModel(order=order)
    sentences = [tokenize(sentence) for sentence in split_sentences(text)]
    model.train([s for s in sentences if s])
    return model
