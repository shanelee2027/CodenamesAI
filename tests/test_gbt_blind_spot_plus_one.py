"""The blind-spot +1: the posterior (codenames/spymasters/gbt_blind_spot_plus_one.py)
and the guesser that has the blind spots (codenames/guessers/blind_spot.py)."""

from __future__ import annotations

import numpy as np

import codenames.spymasters.gbt_blind_spot_plus_one as mod
from codenames.board import Board, Role
from codenames.guessers.blind_spot import BlindSpotGuesser
from codenames.spymasters.base import PastTurn
from codenames.spymasters.gbt_blind_spot_plus_one import GbtBlindSpotPlusOneSpymaster, blind_spot_leftover
from codenames.spymasters.gbt_confident_plus_one import plus_one_draw

TEMPS = (1.026, 1.137, 1.372, 1.626, 1.863, 2.238, 2.904)
REST = [-1.0] * 12


def test_a_surprising_miss_makes_the_word_a_likely_blind_spot():
    """TASTY 2: Pie 5.24, Goat 2.58, then China (-0.57) taken over Goat."""
    words = ["Pie", "Goat", "China", "Mexico", "Sink"] + [f"w{i}" for i in range(12)]
    s = np.array([5.24, 2.58, -0.57, 0.08, -0.14] + REST)
    left = [i for i in range(len(words)) if i not in (0, 2)]
    pi, pb = blind_spot_leftover(s, words, [0, 2], TEMPS, 0.2, 0.5, left)
    assert pb["Goat"] > 0.35 and all(pb[w] < 0.25 for w in pb if w != "Goat")
    plain = plus_one_draw(s[left], [words[i] for i in left], 0.5)
    assert pi["Goat"] < 0.7 * plain["Goat"]


def test_a_near_tie_leaves_the_word_in_contention():
    """INSECTS 3: Ant 7.95, Worm 4.28, Bat 2.60, then Virus (2.46): Bat stays."""
    words = ["Ant", "Worm", "Bat", "Virus", "Mexico"] + [f"w{i}" for i in range(12)]
    s = np.array([7.95, 4.28, 2.60, 2.46, -0.70] + REST)
    left = [i for i in range(len(words)) if i not in (0, 1, 3)]
    pi, pb = blind_spot_leftover(s, words, [0, 1, 3], TEMPS, 0.2, 0.5, left)
    assert pb["Bat"] < 0.35 and max(pi, key=pi.get) == "Bat"


def test_no_blind_spots_is_the_confident_plus_one():
    words = ["Pie", "Goat", "China", "Mexico"] + [f"w{i}" for i in range(12)]
    s = np.array([5.24, 2.58, -0.57, 0.08] + REST)
    left = [1, 3] + list(range(4, 16))
    pi, _ = blind_spot_leftover(s, words, [0, 2], TEMPS, 1e-9, 0.5, left)
    plain = plus_one_draw(s[left], [words[i] for i in left], 0.5)
    assert all(np.isclose(pi[w], plain[w]) for w in plain)


class Scored:
    """A sim-like base: fixed scores, the fitted temperatures, a seed."""

    pick_temperatures = TEMPS
    seed = 0

    def __init__(self, scores):
        self.s = scores

    def scores(self, clue, candidates, sims, number):
        return np.array([self.s.get(w, -5.0) for w in candidates])

    def score_candidates(self, clue, candidates, sims):
        return {w: self.s.get(w, -5.0) for w in candidates}


def test_the_guesser_never_picks_a_blind_word_before_a_word_it_sees():
    board = Board.generate(0)
    words = list(board.words)
    g = BlindSpotGuesser(Scored({w: float(i) for i, w in enumerate(words)}), blind_rate=0.3)
    rates = []
    for i in range(200):
        clue = f"clue{i}"
        blind = g.blind_spots(clue, words)
        rank = g.rank_candidates(clue, words, None, number=3)
        rates.append(len(blind) / len(words))
        seen = [w for w in rank if w not in blind]
        assert rank[:len(seen)] == seen
    assert 0.25 < np.mean(rates) < 0.35


def test_the_guesser_does_not_go_back_for_a_blind_word():
    board = Board.generate(0)
    own = board.words_by_role(Role.OWN)
    neutral = board.words_by_role(Role.NEUTRAL)
    base = Scored({own[0]: 9.0, neutral[0]: 8.0, own[1]: 7.0})
    words = [w for w in board.words if not board.is_revealed(w)]
    for i in range(60):
        g = BlindSpotGuesser(base, blind_rate=0.5)
        got = g.remember_after_miss(f"c{i}", words, words, None, 2)
        assert got is None or got not in g.blind_spots(f"c{i}", words)


def test_the_spymaster_reads_the_last_turn(monkeypatch):
    board = Board.generate(0)
    own = board.words_by_role(Role.OWN)
    neutral = board.words_by_role(Role.NEUTRAL)
    s = {own[0]: 5.24, own[1]: 2.58, neutral[0]: -0.57}
    monkeypatch.setattr(mod, "gbt_scores",
                        lambda sm, c, words, n, sims: ([0], Scored(s).scores(None, words, None, n)[None, :]))
    sm = object.__new__(GbtBlindSpotPlusOneSpymaster)
    sm.confidence, sm.blind_rate, sm.enumerate_top, sm.pick_temperatures = 0.5, 0.2, 8, TEMPS
    board.reveal(own[0])
    board.reveal(neutral[0])
    history = (PastTurn(True, "tasty", 2, (own[0], neutral[0])),)
    lo, pb = sm.leftover_detail(board, history, None)
    assert max(lo, key=lo.get) == own[1] and pb[own[1]] > 0.4


def test_the_blindspot_spec():
    from codenames.guessers.registry import build_guesser

    g = build_guesser("blindspot:0.2:0.5:sim:fresh_split:seed=3")
    assert isinstance(g, BlindSpotGuesser) and g.blind_rate == 0.2 and g.confidence == 0.5 and g.base.seed == 3
