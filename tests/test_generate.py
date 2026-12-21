import random

import pytest

from markov_text.corpus import train_from_text
from markov_text.generate import GenerationError, Generator
from markov_text.model import END, MarkovModel


class TestGenerate:
    def test_deterministic_with_a_seeded_rng(self):
        model = train_from_text("The cat sat. The cat ran. The dog sat.", order=1)
        a = Generator(model, rng=random.Random(42)).generate()
        b = Generator(model, rng=random.Random(42)).generate()
        assert a == b

    def test_different_seeds_can_differ(self):
        model = train_from_text(
            "A b. A c. A d. A e. A f. A g.", order=1
        )
        results = {
            tuple(Generator(model, rng=random.Random(seed)).generate())
            for seed in range(20)
        }
        assert len(results) > 1

    def test_a_single_path_model_always_produces_the_same_sentence(self):
        model = train_from_text("The cat sat.", order=1)
        gen = Generator(model, rng=random.Random(1))
        assert gen.generate_text() == "The cat sat."

    def test_temperature_must_be_positive(self):
        model = train_from_text("a b.", order=1)
        gen = Generator(model, rng=random.Random(1))
        with pytest.raises(GenerationError, match="positive"):
            gen.generate(temperature=0)
        with pytest.raises(GenerationError, match="positive"):
            gen.generate(temperature=-1)

    def test_unknown_start_state_is_refused(self):
        model = train_from_text("a b.", order=1)
        gen = Generator(model, rng=random.Random(1))
        with pytest.raises(GenerationError, match="unknown start state"):
            gen.generate(start_state=("nope",))

    def test_max_tokens_bounds_the_output(self):
        """A model with a cycle in its counts (not possible from real
        sentence training, so built directly) must still terminate."""
        model = MarkovModel(order=1)
        model._counts["a",] = {"b": 1}
        model._totals["a",] = 1
        model._counts["b",] = {"a": 1}
        model._totals["b",] = 1
        model._vocabulary = {"a", "b"}
        gen = Generator(model, rng=random.Random(1), )
        result = gen.generate(start_state=("a",), max_tokens=10)
        assert len(result) == 10

    def test_avoid_immediate_repeat_prefers_an_alternative(self):
        model = MarkovModel(order=1)
        model.train([["x", "x", "x", "y"]])
        gen = Generator(model, rng=random.Random(0))
        # Force the sampler to "want" to repeat by making repeats
        # overwhelmingly likely, then confirm the output does not contain
        # two identical tokens back to back anywhere.
        result = gen.generate(avoid_immediate_repeat=True, max_tokens=20)
        for first, second in zip(result, result[1:]):
            assert first != second

    def test_a_forced_repeat_still_terminates(self):
        """When a state's only continuation is itself, the re-sample finds
        nothing else and must fall through rather than looping forever."""
        model = MarkovModel(order=1)
        model.train([["la", "la", "la", "la"]])
        gen = Generator(model, rng=random.Random(5))
        result = gen.generate(max_tokens=10)
        assert len(result) <= 10

    def test_avoid_immediate_repeat_can_be_disabled(self):
        """With the guard off, a repeat is possible again - across enough
        seeds, at least one must actually produce one, since END is also a
        live possibility at every step and a single seed is not
        guaranteed to avoid picking it early."""
        model = MarkovModel(order=1)
        model.train([["x", "x", "x", "x", "x"]])
        saw_a_repeat = False
        for seed in range(50):
            gen = Generator(model, rng=random.Random(seed))
            result = gen.generate(avoid_immediate_repeat=False, max_tokens=4)
            if any(a == b for a, b in zip(result, result[1:])):
                saw_a_repeat = True
                break
        assert saw_a_repeat

    def test_low_temperature_favors_the_most_common_continuation(self):
        model = train_from_text("a b. a b. a b. a c.", order=1)
        gen = Generator(model, rng=random.Random(3))
        results = [
            gen.generate(temperature=0.01, max_tokens=3)
            for _ in range(30)
        ]
        # Every sentence starts with "a" (the only continuation of START),
        # so the token that actually varies is the second one; the
        # tokenizer also keeps the sentence-ending period attached, so the
        # observed continuations of "a" are "b." and "c.", not "b"/"c".
        b_count = sum(1 for r in results if len(r) > 1 and r[1] == "b.")
        assert b_count >= 28

    def test_high_temperature_is_more_varied_than_low(self):
        model = train_from_text(
            "a b. a b. a b. a b. a b. a b. a b. a b. a b. a c.", order=1
        )
        gen_low = Generator(model, rng=random.Random(9))
        gen_high = Generator(model, rng=random.Random(9))
        low_results = {
            tuple(gen_low.generate(temperature=0.01, max_tokens=3))
            for _ in range(40)
        }
        high_results = {
            tuple(gen_high.generate(temperature=10.0, max_tokens=3))
            for _ in range(40)
        }
        assert len(high_results) >= len(low_results)

    def test_generate_text_detokenizes(self):
        model = train_from_text("The cat sat.", order=1)
        gen = Generator(model, rng=random.Random(1))
        assert gen.generate_text() == "The cat sat."

    def test_no_rng_defaults_to_a_fresh_one(self):
        model = train_from_text("The cat sat.", order=1)
        gen = Generator(model)
        assert gen.generate_text() == "The cat sat."
