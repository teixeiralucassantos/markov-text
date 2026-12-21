"""Markov-chain text generation over n-grams."""

from .corpus import train_from_text
from .generate import GenerationError, Generator
from .model import END, START, MarkovModel, ModelError
from .tokenize import detokenize, split_sentences, tokenize

__version__ = "0.1.0"

__all__ = [
    "END",
    "START",
    "GenerationError",
    "Generator",
    "MarkovModel",
    "ModelError",
    "detokenize",
    "split_sentences",
    "tokenize",
    "train_from_text",
]
