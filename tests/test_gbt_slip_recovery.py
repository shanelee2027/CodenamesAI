"""Slips and the +1: the guesser wrapper (codenames/guessers/slip.py), the
game loop's memory (codenames/game.py) and the spymaster that plans for it
(codenames/spymasters/gbt_slip_recovery.py)."""

from __future__ import annotations

import numpy as np

from codenames.board import Board, Role
from codenames.game import play_turn, play_two_team_game
from codenames.guessers.slip import SlipGuesser
from codenames.spymasters.base import PastTurn
from codenames.spymasters.gbt_slip_recovery import GbtSlipRecoverySpymaster, plus_one_correction
from codenames.win_value import WinValue

TEMPS = (1.0, 2.0, 3.0)


class Fixed:
    """A base guesser with a fixed preference order."""

    def __init__(self, order: list[str]):
        self.order = order

    def rank_candidates(self, clue, candidates, sims, number=None):
        return [w for w in self.order if w in candidates] + [w for w in candidates if w not in self.order]


class Clue:
    def __init__(self, number: int = 1):
        self.number = number
        self.histories = []

    def give_clue(self, ctx, sims):
        self.histories.append(ctx.history)
        return "x", self.number


def slip_setup():
    """A board, and a careful ranking whose top word is ours but whose
    plausible words (top 3 at number 1) include a neutral that comes first
    in board order."""
    board = Board.generate(0)
    words = board.words
    neutral = next(w for w in words if board.role_of(w) == Role.NEUTRAL)
    later = [w for w in words[words.index(neutral) + 1:]]
    own = next(w for w in later if board.role_of(w) == Role.OWN)
    third = next(w for w in later if w != own and board.role_of(w) == Role.OWN)
    return board, [own, neutral, third], own, neutral


def test_no_slips_is_the_careful_ranking():
    board, order, own, _ = slip_setup()
    g = SlipGuesser(Fixed(order), slip_rate=0.0)
    tried, careful, slipped = g.plan("x", list(board.words), None, number=2)
    assert tried == careful[:2] and slipped == [False, False]


def test_a_slip_is_the_first_plausible_word_in_board_order():
    board, order, own, neutral = slip_setup()
    g = SlipGuesser(Fixed(order), slip_rate=1.0)
    tried, careful, slipped = g.plan("x", list(board.words), None, number=1)
    assert careful[0] == own and tried == [neutral] and slipped == [True]
    assert g.plan("x", list(board.words), None, number=1) == (tried, careful, slipped)


def test_a_slip_that_ends_the_turn_is_remembered_and_taken_with_the_plus_one():
    board, order, own, neutral = slip_setup()
    t1 = play_turn(board, Clue(1), SlipGuesser(Fixed(order), slip_rate=1.0), None)
    assert t1.guesses == [(neutral, Role.NEUTRAL)] and t1.slips == [0] and t1.remembered == own
    other = next(w for w in board.words_by_role(Role.OWN, unrevealed_only=True) if w != own)
    t2 = play_turn(board, Clue(1), Fixed([other]), None, pending=t1.remembered)
    assert t2.guesses == [(other, Role.OWN), (own, Role.OWN)] and t2.plus_one == own


def test_a_mistake_is_not_remembered_and_a_wrong_turn_takes_no_plus_one():
    board, order, own, neutral = slip_setup()
    t1 = play_turn(board, Clue(1), SlipGuesser(Fixed([neutral, own]), slip_rate=0.0), None)
    assert t1.guesses == [(neutral, Role.NEUTRAL)] and t1.remembered is None
    bad = next(w for w in board.words_by_role(Role.NEUTRAL, unrevealed_only=True))
    t2 = play_turn(board, Clue(1), Fixed([bad]), None, pending=own)
    assert t2.plus_one is None and not board.is_revealed(own)


def test_the_game_gives_history_only_to_spymasters_that_use_it():
    board = Board.generate(1)
    plain, reader = Clue(1), Clue(1)
    reader.uses_history = True
    play_two_team_game(board, (reader, Fixed([])), (plain, Fixed([])), None, max_turns=3)
    assert all(h == () for h in plain.histories)
    assert [len(h) for h in reader.histories] == list(range(0, 2 * len(reader.histories), 2))
    assert reader.histories[1][0].ours and not reader.histories[1][1].ours


def make(tmp_path, slip_rate=0.2):
    a = np.arange(10)[:, None]
    b = np.arange(10)[None, :]
    V = 1.0 / (1.0 + np.exp(0.6 * (a - b) - 0.3))
    V[0, :], V[:, 0] = 1.0, 0.0
    np.savez(tmp_path / "V.npz", V=V)
    sm = object.__new__(GbtSlipRecoverySpymaster)
    sm.pick_temperatures = TEMPS
    sm.value = WinValue(tmp_path / "V.npz")
    sm.slip_rate, sm.slip_extra, sm.samples = slip_rate, 2, 4000
    return sm


def test_the_plus_one_correction_by_hand(tmp_path):
    """2 own left, a neutral, the opponent's last word, the assassin; k = 1.
    The +1 goes to own word 1 (0.5) or the opponent's word (0.2). A turn that
    finds own 0 gains 0.5 x (1 - v0) - 0.2 x v0; one that finds own 1 only
    the opponent's part, since own 1 is gone. v0 = 1 - V(1, 1)."""
    V = make(tmp_path).value.V
    s = np.array([1.0, 0.5, 0.0, -0.3, -1.0])
    roles = [Role.NEUTRAL, Role.OPPONENT, Role.ASSASSIN]
    pi = np.array([0.0, 0.5, 0.0, 0.2, 0.0])
    p = np.exp(s / TEMPS[0])
    p /= p.sum()
    v0 = 1.0 - V[1, 1]
    expect = p[0] * (0.5 * (1 - v0) - 0.2 * v0) + p[1] * (-0.2 * v0)
    assert np.isclose(plus_one_correction(s, 2, 1, roles, pi, V, TEMPS), expect, atol=1e-6)
    assert plus_one_correction(s, 2, 2, roles, pi, V, TEMPS) == 0.0      # finding both wins


def test_no_leftover_without_a_wrong_last_guess(tmp_path):
    board = Board.generate(0)
    own = board.words_by_role(Role.OWN)
    neutral = board.words_by_role(Role.NEUTRAL)
    sm = make(tmp_path)
    assert sm.leftover(board, (), None) is None
    board.reveal(own[0])
    assert sm.leftover(board, (PastTurn(True, "x", 2, (own[0],)),), None) is None   # clean
    board.reveal(neutral[0])
    plus_one = (PastTurn(True, "x", 1, (own[0], neutral[0])),)                       # its last guess was the +1
    assert sm.leftover(board, plus_one, None) is None
    assert make(tmp_path, slip_rate=0.0).leftover(board, (PastTurn(True, "x", 2, (own[0], neutral[0])),),
                                                  None) is None


def test_a_guesser_that_does_not_recover_slips_the_same_and_remembers_nothing():
    board, order, own, neutral = slip_setup()
    t1 = play_turn(board, Clue(1), SlipGuesser(Fixed(order), slip_rate=1.0, recover=False), None)
    assert t1.guesses == [(neutral, Role.NEUTRAL)] and t1.slips == [0] and t1.remembered is None


def test_the_slip_spec():
    from codenames.guessers.registry import build_guesser

    g = build_guesser("slip:0.3:norecover:sim:fresh_split:seed=2")
    assert isinstance(g, SlipGuesser) and g.slip_rate == 0.3 and not g.recover and g.base.seed == 2
    assert build_guesser("slip:0.1:sim:fresh_split").recover


def test_a_per_side_guesser_follows_its_spymaster(monkeypatch):
    """run_two_team_matchup's guesser pair: x's guesser plays with x in both seatings."""
    import codenames.two_team_arena as arena

    seen = []
    monkeypatch.setattr(arena, "play_two_team_game",
                        lambda board, a, b, sims, max_turns: seen.append((a, b)) or None)
    monkeypatch.setattr(arena, "_WORKER_STATE", {"x": "X", "y": "Y", "guesser": "gx", "guesser_y": "gy",
                                                 "names": ("x", "y"), "record_store": None, "sims": None,
                                                 "max_turns": 1})
    for swapped in (False, True):
        try:
            arena._matchup_task((0, swapped))
        except Exception:                      # the stub returns no result; only the pairing matters
            pass
    assert seen == [(("X", "gx"), ("Y", "gy")), (("Y", "gy"), ("X", "gx"))]
