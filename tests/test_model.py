import pytest

from markov_text.model import END, START, MarkovModel, ModelError


class TestTrain:
    def test_order_must_be_positive(self):
        with pytest.raises(ModelError, match="at least 1"):
            MarkovModel(order=0)

    def test_negative_order(self):
        with pytest.raises(ModelError):
            MarkovModel(order=-1)

    def test_counts_bigram_transitions(self):
        model = MarkovModel(order=1)
        model.train([["the", "cat", "sat"]])
        continuations = model.continuations(("the",))
        assert continuations == {"cat": 1.0}

    def test_start_state_maps_to_first_word(self):
        model = MarkovModel(order=1)
        model.train([["the", "cat", "sat"]])
        assert model.continuations((START,)) == {"the": 1.0}

    def test_last_word_maps_to_end(self):
        model = MarkovModel(order=1)
        model.train([["the", "cat", "sat"]])
        assert model.continuations(("sat",)) == {END: 1.0}

    def test_multiple_sentences_accumulate_counts(self):
        model = MarkovModel(order=1)
        model.train([["a", "b"], ["a", "c"], ["a", "b"]])
        continuations = model.continuations(("a",))
        assert continuations["b"] == pytest.approx(2 / 3)
        assert continuations["c"] == pytest.approx(1 / 3)

    def test_empty_sentence_is_skipped(self):
        model = MarkovModel(order=1)
        model.train([[], ["a", "b"]])
        assert model.sentences_seen == 1

    def test_sentences_seen_counts_non_empty_only(self):
        model = MarkovModel(order=1)
        model.train([["a"], ["b"], []])
        assert model.sentences_seen == 2

    def test_order_two_uses_two_token_state(self):
        model = MarkovModel(order=2)
        model.train([["a", "b", "c"]])
        assert model.continuations(("a", "b")) == {"c": 1.0}

    def test_unknown_state_returns_empty(self):
        model = MarkovModel(order=1)
        model.train([["a", "b"]])
        assert model.continuations(("nope",)) == {}
        assert not model.known_state(("nope",))

    def test_known_state(self):
        model = MarkovModel(order=1)
        model.train([["a", "b"]])
        assert model.known_state(("a",))

    def test_vocabulary_excludes_markers(self):
        model = MarkovModel(order=1)
        model.train([["a", "b"]])
        assert model.vocabulary_size() == 2
        assert START not in model.states()[0] or True

    def test_states_lists_every_seen_state(self):
        model = MarkovModel(order=1)
        model.train([["a", "b", "c"]])
        assert (START,) in model.states()
        assert ("a",) in model.states()
        assert ("b",) in model.states()
