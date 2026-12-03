"""The +1 placed by its rank for its own clue: the guesser's slot
(codenames/guessers/clear_plus_one.py, order "rank"), what the game passes it,
and W's term (codenames/spymasters/gbt_blind_spot_ranked_plus_one.py)."""

from __future__ import annotations

import numpy as np

from codenames.board import Board, Role
from codenames.game import play_turn
from codenames.guessers.clear_plus_one import ClearPlusOneGuesser, rank_slot
from codenames.spymasters.gbt_blind_spot_early_plus_one import slot_correction
from codenames.spymasters.gbt_blind_spot_ranked_plus_one import ranked_correction
from codenames.spymasters.gbt_slip_recovery import plus_one_correction

TEMPS = (1.0, 1.3, 1.7, 2.2)
S = np.array([2.6, 1.6, 0.9, 0.2, 1.2, -0.3, 0.4, -0.8, -1.5])
ROLES = [Role.NEUTRAL, Role.NEUTRAL, Role.OPPONENT, Role.OPPONENT, Role.ASSASSIN]
V = np.random.default_rng(0).uniform(0.2, 0.8, (10, 10))
A = np.array([0.0, 0.0, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
B = np.array([0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.1, 0.0, 0.05])


def test_the_slots():
    assert [rank_slot(r) for r in (2, 3, 4, 5, 6, 9)] == [1, 2, 2, 2, 3, 3]


def test_one_slot_is_the_fixed_slot_or_the_end():
    for k in (1, 2, 3, 4):
        got = ranked_correction(S, 4, k, ROLES, {2: A + B}, V, TEMPS)
        want = (slot_correction(S, 4, k, ROLES, A + B, V, TEMPS, 2) if k > 2
                else plus_one_correction(S, 4, k, ROLES, A + B, V, TEMPS))
        assert np.isclose(got, want, atol=1e-6)


def test_splitting_pi_at_one_slot_changes_nothing():
    assert np.isclose(ranked_correction(S, 4, 3, ROLES, {1: A, 2: B}, V, TEMPS)
                      - ranked_correction(S, 4, 3, ROLES, {1: A}, V, TEMPS),
                      ranked_correction(S, 4, 3, ROLES, {2: B}, V, TEMPS), atol=1e-6)


class Ranker:
    allow_stop = False
    cache_model_id = "fake"

    def __init__(self, order):
        self.order = order

    def rank_candidates(self, clue, candidates, sims, number=None):
        return [w for w in self.order if w in candidates] + [w for w in candidates if w not in self.order]


def test_the_guesser_places_the_plus_one_by_its_old_rank():
    board = Board.generate(0)
    own = board.words_by_role(Role.OWN)
    g = object.__new__(ClearPlusOneGuesser)
    g.inner, g.version, g.plus_one_after, g.order = Ranker(own), "v", None, "rank"
    old = ("old", tuple(board.words), 2)
    assert g.plus_one_slot("x", board.words, own[:3], None, 3, pending=own[1], pending_from=old) == 1
    assert g.plus_one_slot("x", board.words, own[:3], None, 3, pending=own[3], pending_from=old) == 2
    assert g.plus_one_slot("x", board.words, own[:3], None, 3, pending=own[7], pending_from=old) == 3
    assert g.plus_one_slot("x", board.words, own[:3], None, 3, pending=own[1], pending_from=None) is None


class Remembers:
    """Ranks one own word, then a neutral: the turn misses on the 2nd pick."""

    def __init__(self, first):
        self.first = first

    def rank_candidates(self, clue, candidates, sims, number=None):
        return self.first + [w for w in candidates if w not in self.first]

    def remember_after_miss(self, clue, candidates, left, sims, number):
        return left[0]


class Clue:
    def give_clue(self, ctx, sims):
        return "x", 2


def test_the_game_records_which_clue_the_memory_is_for():
    board = Board.generate(0)
    own, neutral = board.words_by_role(Role.OWN), board.words_by_role(Role.NEUTRAL)
    t = play_turn(board, Clue(), Remembers([own[0], neutral[0]]), None)
    assert t.remembered is not None
    assert t.memory_of[0] == "x" and t.memory_of[2] == 2 and set(t.memory_of[1]) == set(board.words)


def test_the_spec():
    from codenames.guessers.registry import build_guesser

    assert build_guesser("clearplusone:order=rank:deepinfra:openai/gpt-oss-120b:low").order == "rank"
