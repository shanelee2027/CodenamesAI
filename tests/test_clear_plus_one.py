"""The LLM guesser's +1 (codenames/guessers/clear_plus_one.py), with the LLM
calls replaced: the +1 is the highest-ranked clear word still unrevealed."""

from __future__ import annotations

from codenames.guessers.clear_plus_one import ClearPlusOneGuesser


class FakeInner:
    allow_stop = False
    cache_model_id = "fake"

    def __init__(self, ranking):
        self.ranking = ranking
        self.calls = []

    def rank_candidates(self, clue, candidate_words, sims, number=None):
        self.calls.append((clue, tuple(candidate_words), number))
        return [w for w in self.ranking if w in candidate_words]

    def score_candidates(self, clue, candidate_words, sims):
        return {}


class FakeAsker:
    def __init__(self, guess):
        self.guess = guess

    def ask(self, clue, candidates):
        return [w for w in candidates if w in self.guess], []


def make(ranking, guess):
    g = object.__new__(ClearPlusOneGuesser)
    g.inner, g.version, g.asker = FakeInner(ranking), "v", FakeAsker(guess)
    return g


BOARD = ["Wave", "Ship", "Fish", "Beach", "Sand", "Tree"]


def test_goes_back_for_the_top_ranked_clear_word():
    g = make(["Wave", "Ship", "Fish", "Sand", "Beach", "Tree"], {"Wave", "Ship", "Beach", "Sand"})
    left = ["Beach", "Sand", "Tree"]           # Wave, Ship right, Fish wrong
    assert g.remember_after_miss("ocean", BOARD, left, None, 3) == "Sand"
    assert g.inner.calls == [("ocean", tuple(BOARD), 3)]   # the turn's own ranking call


def test_no_plus_one_when_no_clear_word_is_left():
    g = make(["Wave", "Ship", "Fish", "Beach", "Sand", "Tree"], {"Wave", "Ship"})
    assert g.remember_after_miss("ocean", BOARD, ["Beach", "Sand", "Tree"], None, 3) is None


def test_the_spec():
    from codenames.guessers.registry import build_guesser

    g = build_guesser("clearplusone:deepinfra:openai/gpt-oss-120b:low")
    assert isinstance(g, ClearPlusOneGuesser) and g.cache_model_id == g.inner.cache_model_id
