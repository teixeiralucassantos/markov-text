from markov_text.corpus import train_from_text
from markov_text.model import START


class TestTrainFromText:
    def test_trains_a_model_of_the_requested_order(self):
        model = train_from_text("The cat sat. The dog ran.", order=2)
        assert model.order == 2

    def test_default_order_is_two(self):
        model = train_from_text("The cat sat.")
        assert model.order == 2

    def test_splits_into_sentences_before_training(self):
        model = train_from_text("The cat sat. The dog ran.", order=1)
        assert model.sentences_seen == 2

    def test_respects_abbreviations_during_training(self):
        model = train_from_text("Dr. Smith arrived. He left.", order=1)
        assert model.sentences_seen == 2

    def test_empty_text_trains_nothing(self):
        model = train_from_text("", order=1)
        assert model.sentences_seen == 0
        assert model.continuations((START,)) == {}
