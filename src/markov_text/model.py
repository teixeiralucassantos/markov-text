"""An n-gram Markov chain over tokens: training and weighted sampling.

**Order is the number of preceding tokens used as the chain's state**, so
order 1 is a classic bigram model (next token depends only on the last
one) and order 2 a trigram model. Higher order produces more locally
coherent but less varied text, because the state space gets sparser and
each state tends to have fewer possible continuations observed.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

__all__ = ["MarkovModel", "ModelError"]

START = "\x00START\x00"
END = "\x00END\x00"


class ModelError(ValueError):
    pass


@dataclass
class MarkovModel:
    """A trained n-gram model.

    >>> model = MarkovModel(order=1)
    >>> model.train([["the", "cat", "sat"], ["the", "dog", "ran"]])
    >>> model.order
    1
    """

    order: int
    _counts: dict[tuple[str, ...], dict[str, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int)),
        repr=False,
    )
    _totals: dict[tuple[str, ...], int] = field(
        default_factory=lambda: defaultdict(int), repr=False
    )
    _vocabulary: set[str] = field(default_factory=set, repr=False)
    sentences_seen: int = 0

    def __post_init__(self) -> None:
        if self.order < 1:
            raise ModelError(f"order must be at least 1, got {self.order}")

    def train(self, sentences: list[list[str]]) -> None:
        """Add training sentences (each already tokenized).

        Each sentence is padded with ``order`` copies of a start marker and
        one end marker, so the model learns what can legally begin a
        sentence and when one is expected to stop - not just which word
        follows which.
        """
        for tokens in sentences:
            if not tokens:
                continue
            padded = [START] * self.order + list(tokens) + [END]
            for index in range(len(padded) - self.order):
                state = tuple(padded[index : index + self.order])
                nxt = padded[index + self.order]
                self._counts[state][nxt] += 1
                self._totals[state] += 1
                if nxt not in (START, END):
                    self._vocabulary.add(nxt)
            self.sentences_seen += 1

    def states(self) -> list[tuple[str, ...]]:
        return list(self._counts.keys())

    def continuations(self, state: tuple[str, ...]) -> dict[str, float]:
        """Observed next-token probabilities for ``state``, or ``{}`` if
        ``state`` was never seen during training."""
        total = self._totals.get(state, 0)
        if total == 0:
            return {}
        return {
            token: count / total
            for token, count in self._counts[state].items()
        }

    def vocabulary_size(self) -> int:
        return len(self._vocabulary)

    def known_state(self, state: tuple[str, ...]) -> bool:
        return state in self._counts and self._totals[state] > 0
