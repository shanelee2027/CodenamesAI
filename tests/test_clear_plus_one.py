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


class FakeAnthropic:
    """A stand-in for the Anthropic client: ranks in a fixed order, and
    answers the relatedness question with a fixed "guess" set."""

    def __init__(self, ranking, guess):
        self.ranking, self.guess, self.requests = ranking, guess, []
        self.messages = self

    def create(self, **request):
        from types import SimpleNamespace
        self.requests.append(request)
        prompt = request["messages"][0]["content"]
        if "Sort the words into three groups" in prompt:
            import json
            text = json.dumps({"guess": self.guess, "stretch": []})
        else:
            import json
            text = json.dumps(self.ranking)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def test_an_anthropic_guesser_gets_the_plus_one(tmp_path):
    from codenames.guessers.llm import LLMGuesser
    from codenames.relatedness import RelatednessAsker, RelatednessStore

    fake = FakeAnthropic(["Wave", "Ship", "Fish", "Sand", "Beach", "Tree"], ["Wave", "Ship", "Beach", "Sand"])
    inner = LLMGuesser(model="claude-sonnet-5-5", effort="medium", client=fake)
    g = object.__new__(ClearPlusOneGuesser)
    g.inner, g.version, g.plus_one_after, g.order, g.banks = inner, "graded-v2", None, "rank", False
    g.asker = RelatednessAsker(inner, RelatednessStore(tmp_path / "store.db"), "graded-v2")
    assert g.remember_after_miss("ocean", BOARD, ["Beach", "Sand", "Tree"], None, 3) == "Sand"
    asked = [r for r in fake.requests if "Sort the words" in r["messages"][0]["content"]]
    assert len(asked) == 1 and asked[0]["output_config"] == {"effort": "medium"}
    # Asked again: from the store, no new call.
    g.remember_after_miss("ocean", BOARD, ["Beach", "Sand", "Tree"], None, 3)
    assert len([r for r in fake.requests if "Sort the words" in r["messages"][0]["content"]]) == 1


def test_the_spec_takes_an_anthropic_guesser():
    from codenames.guessers.llm import LLMGuesser
    from codenames.guessers.registry import build_guesser

    g = build_guesser("clearplusone:order=rank:anthropic:claude-sonnet-5-5:medium")
    assert isinstance(g.inner, LLMGuesser) and g.cache_model_id == "claude-sonnet-5-5+effort=medium"
