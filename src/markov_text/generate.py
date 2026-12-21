"""Generating text from a trained MarkovModel, with constraints a naive
"just sample until END" loop does not give you for free.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .model import END, START, MarkovModel, ModelError
from .tokenize import detokenize

__all__ = ["Generator", "GenerationError"]


class GenerationError(ValueError):
    pass


@dataclass
class Generator:
    """Generates sentences from ``model`` using ``rng`` for sampling.

    ``rng`` defaults to a fresh ``random.Random()``; pass an explicit seed
    for reproducible output, which is what every test in this package does
    - without it, "does this constraint work" cannot be asserted at all.
    """

    model: MarkovModel
    rng: random.Random | None = None

    def __post_init__(self) -> None:
        if self.rng is None:
            self.rng = random.Random()

    def generate(
        self,
        *,
        max_tokens: int = 50,
        temperature: float = 1.0,
        avoid_immediate_repeat: bool = True,
        start_state: tuple[str, ...] | None = None,
    ) -> list[str]:
        """Generate one sentence as a list of tokens (END marker excluded).

        - ``temperature`` reshapes the sampled distribution: below 1.0
          sharpens it toward the most common continuations (more coherent,
          less varied); above 1.0 flattens it toward uniform (more varied,
          less coherent). Must be > 0.
        - ``avoid_immediate_repeat`` re-samples once if the chosen token is
          identical to the token just emitted, which left unconstrained is
          the single most noticeable artifact of small-order chains
          ("the the the cat the") - re-sampling once, not forever, since a
          state whose *only* continuation is a repeat (e.g. "lalala") must
          still terminate rather than raising.
        - ``max_tokens`` stops generation if the model never reaches an
          END marker (a real risk with a sparse training set and a cyclic
          structure in the counts); callers can detect truncation by
          checking that the result does not look sentence-final.
        """
        if temperature <= 0:
            raise GenerationError(
                f"temperature must be positive, got {temperature}"
            )
        order = self.model.order
        state = start_state if start_state is not None else (START,) * order
        if start_state is not None and not self.model.known_state(state):
            raise GenerationError(f"unknown start state {start_state!r}")
        tokens: list[str] = []
        for _ in range(max_tokens):
            continuations = self.model.continuations(state)
            if not continuations:
                break
            chosen = self._sample(continuations, temperature)
            if (
                avoid_immediate_repeat
                and tokens
                and chosen == tokens[-1]
                and chosen != END
            ):
                alternatives = {
                    token: weight
                    for token, weight in continuations.items()
                    if token != chosen
                }
                if alternatives:
                    chosen = self._sample(alternatives, temperature)
            if chosen == END:
                break
            tokens.append(chosen)
            state = (*state[1:], chosen) if order > 0 else state
        return tokens

    def generate_text(self, **kwargs) -> str:
        """``generate()`` followed by ``detokenize()``, for convenience."""
        return detokenize(self.generate(**kwargs))

    def _sample(
        self, distribution: dict[str, float], temperature: float
    ) -> str:
        if temperature == 1.0:
            weights = distribution
        else:
            # Reshaping by temperature: raise each probability to the power
            # 1/temperature, then renormalize. This is the standard
            # softmax-temperature trick applied to an already-normalized
            # distribution rather than to raw logits, which is equivalent
            # for ranking purposes and avoids needing logs at all here.
            reshaped = {
                token: probability ** (1.0 / temperature)
                for token, probability in distribution.items()
            }
            total = sum(reshaped.values())
            weights = {token: value / total for token, value in reshaped.items()}
        tokens = list(weights.keys())
        cumulative_weights = list(weights.values())
        return self.rng.choices(tokens, weights=cumulative_weights, k=1)[0]
