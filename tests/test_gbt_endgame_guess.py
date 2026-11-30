"""The endgame random guess: the rule in codenames/game.py and the spymaster
that counts it (codenames/spymasters/gbt_endgame_guess.py)."""

from __future__ import annotations

import numpy as np

from codenames.board import Board, Role
from codenames.game import play_turn
from codenames.spymasters.gbt_endgame_guess import GbtEndgameGuessSpymaster
from codenames.spymasters.gbt_win_value import GbtWinValueSpymaster
from codenames.win_value import WinValue

TEMPS = (1.0, 2.0, 3.0)


class OneWordClue:
    def __init__(self, flag: bool):
        self.endgame_random_guess = flag

    def give_clue(self, ctx, sims):
        return "x", 1


class OwnFirst:
    def rank_candidates(self, clue, candidates, sims, number=None):
        own = [w for w in candidates if self.board.role_of(w) == Role.OWN]
        return own + [w for w in candidates if w not in own]


def board_with_opponent_left(n_left: int) -> Board:
    board = Board.generate(0)
    for w in board.words_by_role(Role.OPPONENT)[n_left:]:
        board.reveal(w)
    return board


def turn(flag: bool, opp_left: int):
    board = board_with_opponent_left(opp_left)
    g = OwnFirst()
    g.board = board
    return play_turn(board, OneWordClue(flag), g, None)


def test_the_random_guess_fires_only_with_the_flag_and_one_opponent_word():
    assert len(turn(True, 1).guesses) == 2
    assert len(turn(False, 1).guesses) == 1
    assert len(turn(True, 2).guesses) == 1


def test_the_random_guess_repeats_on_a_rerun():
    assert turn(True, 1).guesses == turn(True, 1).guesses


def make(cls, tmp_path):
    a = np.arange(10)[:, None]
    b = np.arange(10)[None, :]
    V = 1.0 / (1.0 + np.exp(0.6 * (a - b) - 0.3))
    V[0, :], V[:, 0] = 1.0, 0.0
    np.savez(tmp_path / "V.npz", V=V)
    sm = object.__new__(cls)
    sm.pick_temperatures = TEMPS
    sm.value = WinValue(tmp_path / "V.npz")
    return sm


def test_w_gains_the_random_guess_by_hand(tmp_path):
    """3 own left against 1, two neutrals, the opponent's word, the assassin.
    At k = 2, 5 words left: P(both found) x [1/5 x 1 + 2/5 x s - s], s = 1 - V(1, 1).
    At k = 1, 6 left: P(one found) x [2/6 x (1 - V(1, 1)) + 2/6 x s1 - s1], s1 = 1 - V(1, 2)."""
    s_own = np.array([[2.0, 1.5, -1.0]])
    s_bad = np.array([[0.0, 0.2, 0.1, -0.5]])
    roles = [Role.NEUTRAL, Role.NEUTRAL, Role.OPPONENT, Role.ASSASSIN]
    base, _ = make(GbtWinValueSpymaster, tmp_path)._clue_values(s_own, s_bad, roles, None, 3, None)
    sm = make(GbtEndgameGuessSpymaster, tmp_path)
    W, _ = sm._clue_values(s_own, s_bad, roles, None, 3, None)
    gain, _ = sm._gain_and_penalty(s_own, s_bad, np.zeros(4), 3, None)
    p2 = gain[0, 1] - gain[0, 0]
    s = 1.0 - sm.value.V[1, 1]
    assert np.isclose(W[0, 1], base[0, 1] + p2 * (1 / 5 + 2 / 5 * s - s), atol=1e-6)
    s1 = 1.0 - sm.value.V[1, 2]
    p1 = gain[0, 0]
    assert np.isclose(W[0, 0], base[0, 0] + p1 * (2 / 6 * (1 - sm.value.V[1, 1]) + 2 / 6 * s1 - s1), atol=1e-6)
    assert np.isclose(W[0, 2], base[0, 2])          # all 3 announced: nothing left to guess


def test_no_change_unless_the_opponent_has_one_word(tmp_path):
    s_own = np.array([[2.0, 1.5, -1.0]])
    s_bad = np.array([[0.0, 0.2, 0.1, 0.3, -0.5]])
    roles = [Role.NEUTRAL, Role.NEUTRAL, Role.OPPONENT, Role.OPPONENT, Role.ASSASSIN]
    base, _ = make(GbtWinValueSpymaster, tmp_path)._clue_values(s_own, s_bad, roles, None, 3, None)
    W, _ = make(GbtEndgameGuessSpymaster, tmp_path)._clue_values(s_own, s_bad, roles, None, 3, None)
    assert np.allclose(W, base)
