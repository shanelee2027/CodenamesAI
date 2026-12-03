"""The bank: the guesser keeps every word it would go back for
(codenames/guessers/clear_plus_one.py, codenames/game.py "The bank"), and
W values the bank left after the turn
(codenames/spymasters/gbt_banked_plus_one.py)."""

from __future__ import annotations

import numpy as np

from codenames.board import Board, Role
from codenames.game import play_two_team_game
from codenames.spymasters.gbt_banked_plus_one import bank_turn_value, interp_bank
from codenames.spymasters.gbt_blind_spot_early_plus_one import slot_turn_value
from tests.test_clear_plus_one import BOARD, make

TEMPS = (1.0, 1.3, 1.7, 2.2)
S = np.array([2.6, 1.6, 0.9, 0.2, 1.2, -0.3, 0.4, -0.8, -1.5])
ROLES = [Role.NEUTRAL, Role.NEUTRAL, Role.OPPONENT, Role.OPPONENT, Role.ASSASSIN]
V = np.random.default_rng(0).uniform(0.2, 0.8, (10, 10))
ZERO = np.zeros(len(S))
# A made-up bank value: 0.1 per own banked word, -0.05 per wrong one.
D = np.zeros((10, 10, 5, 4))
D += 0.1 * np.arange(5)[None, None, :, None] - 0.05 * np.arange(4)[None, None, None, :]


def test_without_a_bank_term_it_is_the_slot_enumeration():
    for k in (2, 3, 4):
        for j, slot in ((2, 1), (4, 1), (6, 2), (1, 1)):
            if slot >= k:
                continue
            pi = ZERO.copy()
            pi[j] = 1.0
            got = bank_turn_value(S, 4, k, ROLES, V, TEMPS, j, slot, ZERO, ZERO, None)
            assert np.isclose(got, slot_turn_value(S, 4, k, ROLES, pi, V, TEMPS, slot), atol=1e-9)
        plain = bank_turn_value(S, 4, k, ROLES, V, TEMPS, None, None, ZERO, ZERO, None)
        assert np.isclose(plain, slot_turn_value(S, 4, k, ROLES, ZERO, V, TEMPS, k), atol=1e-9)


def test_interpolation():
    assert np.isclose(interp_bank(D, 5, 5, 2.0, 1.0), 0.15)
    assert np.isclose(interp_bank(D, 5, 5, 1.5, 0.5), 0.125)
    assert np.isclose(interp_bank(D, 2, 5, 4.0, 0.0), 0.2)       # no more own banked than own left


def test_a_clue_missing_on_a_neutral_banks_its_clear_own_words():
    # The 10 / 5s / 0s clue: a neutral far on top, three own words clearly next.
    s = np.array([5.0, 5.0, 5.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0])
    c_new = 1.0 / (1.0 + np.exp(-(1.0745 * s - 2.3061)))
    without = bank_turn_value(s, 4, 1, ROLES, V, TEMPS, None, None, ZERO, c_new, None)
    with_bank = bank_turn_value(s, 4, 1, ROLES, V, TEMPS, None, None, ZERO, c_new, D)
    assert with_bank - without > 0.25        # ~ three own words banked, at 0.1 each
    # The same clue with weak own words banks little.
    s2 = s.copy()
    s2[:3] = 0.5
    c2 = 1.0 / (1.0 + np.exp(-(1.0745 * s2 - 2.3061)))
    gain2 = (bank_turn_value(s2, 4, 1, ROLES, V, TEMPS, None, None, ZERO, c2, D)
             - bank_turn_value(s2, 4, 1, ROLES, V, TEMPS, None, None, ZERO, c2, None))
    assert gain2 < 0.1


def test_a_banked_wrong_word_costs_and_an_own_one_pays():
    own2 = np.where(np.arange(9) == 2, 1.0, 0.0)       # own (index < 4)
    neutral4 = np.where(np.arange(9) == 4, 1.0, 0.0)   # a neutral
    plain = bank_turn_value(S, 4, 2, ROLES, V, TEMPS, None, None, ZERO, ZERO, None)
    assert bank_turn_value(S, 4, 2, ROLES, V, TEMPS, None, None, own2, ZERO, D) > plain
    assert bank_turn_value(S, 4, 2, ROLES, V, TEMPS, None, None, neutral4, ZERO, D) < plain


def test_the_guesser_banks_every_clear_word_and_takes_the_best_ranked():
    g = make(["Wave", "Ship", "Fish", "Sand", "Beach", "Tree"], {"Wave", "Ship", "Beach", "Sand"})
    assert g.bank_after_miss("ocean", BOARD, ["Beach", "Sand", "Tree"], None, 3) == ["Sand", "Beach"]
    old = ("ocean", tuple(BOARD), 3)
    assert g.choose_from_bank([("Beach", old), ("Sand", old)], None) == ("Sand", old)
    assert g.choose_from_bank([("Sand", old), ("Sand", ("other", tuple(BOARD), 1))], None)[1][0] == "other"


class Clues:
    def __init__(self, clues):
        self.clues, self.n = clues, 0

    def give_clue(self, ctx, sims):
        c = self.clues[min(self.n, len(self.clues) - 1)]
        self.n += 1
        return c


class Banker:
    """Misses on a neutral first, banks two own words, then gives clean 1-word turns."""
    banks = True

    def __init__(self, board):
        self.own = board.words_by_role(Role.OWN)
        self.neutral = board.words_by_role(Role.NEUTRAL)

    def rank_candidates(self, clue, candidates, sims, number=None):
        first = [self.neutral[0]] if clue == "miss" else [w for w in self.own[5:] if w in candidates]
        return first + [w for w in candidates if w not in first]

    def remember_after_miss(self, *a):
        raise AssertionError("a banking guesser is asked bank_after_miss")

    def bank_after_miss(self, clue, candidates, left, sims, number):
        return [self.own[0], self.own[1]]

    def choose_from_bank(self, bank, sims):
        return bank[0]


class Neutrals:
    """The other team: a neutral word each turn."""

    def rank_candidates(self, clue, candidates, sims, number=None):
        return sorted(candidates, key=lambda w: w not in self.neutral)

    def __init__(self, board):
        self.neutral = set(board.words_by_role(Role.NEUTRAL)[1:])


def test_the_bank_pays_one_word_a_turn():
    board = Board.generate(0)
    a = (Clues([("miss", 2), ("clean", 1)]), Banker(board))
    b = (Clues([("n", 1)]), Neutrals(board))
    game = play_two_team_game(board, a, b, None, max_turns=3)
    ours = [t.turn for t in game.turns if t.team == "A"]
    assert ours[0].banked == tuple(board.words_by_role(Role.OWN)[:2])
    assert [t.plus_one for t in ours] == [None] + board.words_by_role(Role.OWN)[:2]
