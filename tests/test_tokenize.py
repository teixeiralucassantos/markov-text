from markov_text.tokenize import detokenize, split_sentences, tokenize


class TestTokenize:
    def test_simple_words(self):
        assert tokenize("the cat sat") == ["the", "cat", "sat"]

    def test_lowercases(self):
        assert tokenize("The Cat") == ["the", "cat"]

    def test_punctuation_attaches_to_the_word(self):
        assert tokenize("Hello, world!") == ["hello,", "world!"]

    def test_contraction_stays_one_token(self):
        assert tokenize("don't stop") == ["don't", "stop"]

    def test_a_punctuation_run_after_a_word_attaches_to_it(self):
        """A trailing run like '...' stays glued to the word it follows,
        the same as a single '.' would - this is what lets detokenize()
        reverse the process without guessing which punctuation needs a
        preceding space."""
        assert tokenize("wait... really?") == ["wait...", "really?"]

    def test_quote_marks_are_dropped_not_tokenized(self):
        """A known limitation: the token regex only recognizes word
        characters and the sentence-ending punctuation classes - quote
        marks around a word are simply not matched by anything and
        disappear, rather than becoming a token or staying attached."""
        assert tokenize('"hello"') == ["hello"]

    def test_empty_string(self):
        assert tokenize("") == []


class TestSplitSentences:
    def test_basic_split(self):
        assert split_sentences("One. Two. Three.") == [
            "One.", "Two.", "Three.",
        ]

    def test_abbreviation_does_not_split(self):
        """The naive 'split on period + space' approach would fragment
        this into 'Dr' / 'Smith arrived'."""
        result = split_sentences("Dr. Smith arrived. He was late.")
        assert result == ["Dr. Smith arrived.", "He was late."]

    def test_multiple_abbreviations(self):
        result = split_sentences(
            "Mr. and Mrs. Smith came. They left early."
        )
        assert result == ["Mr. and Mrs. Smith came.", "They left early."]

    def test_question_and_exclamation(self):
        result = split_sentences("Really? Yes! Of course.")
        assert result == ["Really?", "Yes!", "Of course."]

    def test_single_sentence_no_trailing_period(self):
        assert split_sentences("just one fragment") == ["just one fragment"]

    def test_empty_text(self):
        assert split_sentences("") == []

    def test_whitespace_only(self):
        assert split_sentences("   ") == []


class TestDetokenize:
    def test_basic_join(self):
        assert detokenize(["the", "cat", "sat"]) == "The cat sat"

    def test_punctuation_attaches_without_a_space(self):
        assert detokenize(["hello", ",", "world", "."]) == "Hello, world."

    def test_empty_list(self):
        assert detokenize([]) == ""

    def test_single_token(self):
        assert detokenize(["hi"]) == "Hi"

    def test_round_trips_through_tokenize(self):
        original = tokenize("The cat sat on the mat.")
        assert detokenize(original) == "The cat sat on the mat."
