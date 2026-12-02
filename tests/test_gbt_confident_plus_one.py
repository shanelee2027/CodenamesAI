"""The confident +1: the rule (codenames/spymasters/gbt_confident_plus_one.py),
the guesser that applies it (codenames/guessers/confident_plus_one.py) and
the game loop's memory (codenames/game.py)."""

from __future__ import annotations

import numpy as np

import codenames.spymasters.gbt_confident_plus_one as mod
from codenames.board import Board, Role
from codenames.game import play_turn
from codenames.guessers.confident_plus_one import ConfidentPlusOneGuesser
from codenames.spymasters.base import PastTurn
from codenames.spymasters.gbt_confident_plus_one import GbtConfidentPlusOneSpymaster, plus_one_draw


def test_a_word_is_remembered_only_when_it_stands_out():
    """The user's two cases: after a miss on the 2 of 8 7 6 2 | 1.5 1 and the
    rest negative, the 1.5 does not stand out; GLOW's Bug (2.4) against Wood
    (0.6) and the rest does."""
    rest = [-1.0] * 15
    assert plus_one_draw(np.array([1.5, 1.0] + rest), ["x", "y"] + list("abcdefghijklmno"), 0.5) is None
    glow = np.array([2.4, 0.6, 0.2, -0.1, -0.5] + [-1.5] * 12)
    draw = plus_one_draw(glow, ["Bug"] + list("bcdefghijklmnopq"), 0.5)
    assert max(draw, key=draw.get) == "Bug" and draw["Bug"] < 1.0 and np.isclose(sum(draw.values()), 1.0)


def test_the_word_is_drawn_from_the_softmax():
    """Top word about 0.70, the next 0.26, the other 23 words 0.04 together:
    over many clues the guesser takes each about that often."""
    board = Board.generate(0)
    own, _ = roles(board)
    g = ConfidentPlusOneGuesser(Scored({own[0]: 1.0, own[1]: 0.0}), confidence=0.5)
    words = list(board.words)
    got = [g.remember_after_miss(f"clue{i}", words, words, None, 2) for i in range(400)]
    assert 0.62 < got.count(own[0]) / 400 < 0.78 and 0.18 < got.count(own[1]) / 400 < 0.34


class Scored:
    """A base guesser with fixed scores (higher first) and that ranking."""

    def __init__(self, scores: dict[str, float]):
        self.s = scores

    def scores(self, clue, candidates, sims, number):
        return np.array([self.s.get(w, -5.0) for w in candidates])

    def rank_candidates(self, clue, candidates, sims, number=None):
        return sorted(candidates, key=lambda w: -self.s.get(w, -5.0))


class Clue:
    def __init__(self, number):
        self.number = number

    def give_clue(self, ctx, sims):
        return "x", self.number


def roles(board):
    own = board.words_by_role(Role.OWN)
    neutral = board.words_by_role(Role.NEUTRAL)
    return own, neutral


def test_a_miss_leaves_the_sure_word_and_the_next_clean_turn_takes_it():
    board = Board.generate(0)
    own, neutral = roles(board)
    g = ConfidentPlusOneGuesser(Scored({own[0]: 9.0, neutral[0]: 8.0, own[1]: 7.0}), confidence=0.5)
    t1 = play_turn(board, Clue(3), g, None)
    assert t1.guesses == [(own[0], Role.OWN), (neutral[0], Role.NEUTRAL)] and t1.remembered == own[1]
    t2 = play_turn(board, Clue(1), ConfidentPlusOneGuesser(Scored({own[2]: 9.0})), None, pending=t1.remembered)
    assert t2.guesses == [(own[2], Role.OWN), (own[1], Role.OWN)] and t2.plus_one == own[1]


def test_no_word_stands_out_so_nothing_is_remembered():
    board = Board.generate(0)
    own, neutral = roles(board)
    g = ConfidentPlusOneGuesser(Scored({neutral[0]: 9.0, own[1]: 0.5, own[2]: 0.4, own[3]: 0.3}), confidence=0.5)
    t1 = play_turn(board, Clue(2), g, None)
    assert t1.guesses == [(neutral[0], Role.NEUTRAL)] and t1.remembered is None


def spymaster(confidence=0.5):
    sm = object.__new__(GbtConfidentPlusOneSpymaster)
    sm.confidence = confidence
    return sm


def test_the_spymaster_finds_the_guessers_word(monkeypatch):
    """Same rule, same scores: the spymaster's leftover is the guesser's
    memory, scored over the board at the start of that turn."""
    board = Board.generate(0)
    own, neutral = roles(board)
    s = {own[0]: 9.0, neutral[0]: 8.0, own[1]: 7.0}
    seen = {}

    def fake_scores(sm, clues, words, number, sims):
        seen["words"] = list(words)
        return [0], Scored(s).scores(None, words, None, number)[None, :]

    monkeypatch.setattr(mod, "gbt_scores", fake_scores)
    start = [w for w in board.words if not board.is_revealed(w)]
    t1 = play_turn(board, Clue(3), ConfidentPlusOneGuesser(Scored(s)), None)
    history = (PastTurn(True, "x", 3, tuple(w for w, _ in t1.guesses)),)
    lo = spymaster().leftover(board, history, None)
    assert max(lo, key=lo.get) == t1.remembered and np.isclose(sum(lo.values()), 1.0)
    assert seen["words"] == start
    assert spymaster(confidence=1.0).leftover(board, history, None) is None


def test_no_leftover_after_a_clean_turn_and_none_on_a_word_revealed_since(monkeypatch):
    board = Board.generate(0)
    own, neutral = roles(board)
    s = {own[0]: 9.0, neutral[0]: 8.0, own[1]: 7.0}
    monkeypatch.setattr(mod, "gbt_scores", lambda sm, c, words, n, sims: ([0], Scored(s).scores(None, words, None, n)[None, :]))
    board.reveal(own[0])
    assert spymaster().leftover(board, (PastTurn(True, "x", 1, (own[0],)),), None) is None
    board.reveal(neutral[0])
    board.reveal(own[1])                                    # the opponent's guesser took it
    history = (PastTurn(True, "x", 3, (own[0], neutral[0])), PastTurn(False, "y", 1, (own[1],)))
    lo = spymaster().leftover(board, history, None)             # only the draws that missed it are left
    assert own[1] not in lo and sum(lo.values()) < 1e-3


def test_the_plusone_spec():
    from codenames.guessers.registry import build_guesser

    g = build_guesser("plusone:0.6:sim:fresh_split:seed=3")
    assert isinstance(g, ConfidentPlusOneGuesser) and g.confidence == 0.6 and g.base.seed == 3
