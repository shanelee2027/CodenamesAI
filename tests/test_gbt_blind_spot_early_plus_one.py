"""The +1 in a slot: the game (codenames/game.py), W's term for it and the
reading of the last turn (codenames/spymasters/gbt_blind_spot_early_plus_one.py)."""

from __future__ import annotations

import numpy as np

import codenames.spymasters.gbt_blind_spot_early_plus_one as mod
from codenames.board import Board, Role
from codenames.game import play_turn
from codenames.spymasters.base import PastTurn
from codenames.spymasters.gbt_blind_spot_early_plus_one import (GbtBlindSpotEarlyPlusOneSpymaster,
                                                                slot_turn_value)
from codenames.spymasters.gbt_reply_lookahead import tempered_turn_outcomes

TEMPS = (1.0, 1.3, 1.7, 2.2)
S = np.array([2.0, 1.6, 0.9, 0.2, 1.2, -0.3, 0.4, -0.8, -1.5])     # 4 own, then:
ROLES = [Role.NEUTRAL, Role.NEUTRAL, Role.OPPONENT, Role.OPPONENT, Role.ASSASSIN]
PI = np.array([0.0, 0.0, 0.55, 0.0, 0.2, 0.0, 0.1, 0.0, 0.05])
V = np.random.default_rng(0).uniform(0.2, 0.8, (10, 10))


def value(a, b):
    return 1.0 if a == 0 else 0.0 if b == 0 else 1.0 - V[b, a]


def test_no_plus_one_is_the_plain_turn():
    """With pi = 0 the enumeration is tempered_turn_outcomes valued with V."""
    want = 0.0
    for (found, end), p in tempered_turn_outcomes(S, 4, 3, TEMPS, prune=0.0).items():
        a = 4 - len(found)
        if end is None:
            want += p * value(a, 2)
        elif ROLES[end - 4] == Role.NEUTRAL:
            want += p * value(a, 2)
        elif ROLES[end - 4] == Role.OPPONENT:
            want += p * value(a, 1)
    got = slot_turn_value(S, 4, 3, ROLES, np.zeros(9), V, TEMPS, slot=2, prune=0.0)
    assert np.isclose(got, want)


def test_the_slot_against_a_simulation():
    """The turn played out: two picks, the +1 from pi, then the clue's 3rd pick."""
    rng = np.random.default_rng(1)
    role = [Role.OWN] * 4 + ROLES
    total, n = 0.0, 60000
    for _ in range(n):
        left = np.ones(9, bool)
        a, b, found, out = 4, 2, 0, None
        while out is None:
            if found == 2 and left.any():
                avail = np.where(left, PI, 0.0)
                u = rng.random()
                if u < avail.sum():
                    w = int(np.searchsorted(np.cumsum(avail), u))
                    left[w] = False
                    if role[w] == Role.OWN:
                        a -= 1
                    elif role[w] == Role.ASSASSIN:
                        out = 0.0
                    else:
                        out = value(a, b - (role[w] == Role.OPPONENT))
                    if out is None and a == 0:
                        out = 1.0
                    found += 0.5          # the +1 is done; picks go on from the 3rd
                    if out is not None:
                        break
                else:
                    found += 0.5
            tau = TEMPS[int(found)]
            z = np.where(left, S / tau, -np.inf)
            p = np.exp(z - z.max())
            i = int(rng.choice(9, p=p / p.sum()))
            left[i] = False
            if role[i] == Role.ASSASSIN:
                out = 0.0
            elif role[i] != Role.OWN:
                out = value(a, b - (role[i] == Role.OPPONENT))
            else:
                a -= 1
                found += 1
                if a == 0:
                    out = 1.0
                elif int(found) == 3:
                    out = value(a, b)
        total += out
    got = slot_turn_value(S, 4, 3, ROLES, PI, V, TEMPS, slot=2, prune=0.0)
    assert abs(got - total / n) < 0.01


class Fixed:
    plus_one_after = 2

    def __init__(self, order):
        self.order = order
        self.asked = []

    def rank_candidates(self, clue, candidates, sims, number=None):
        return [w for w in self.order if w in candidates] + [w for w in candidates if w not in self.order]

    def remember_after_miss(self, clue, candidates, left, sims, number):
        self.asked.append(clue)
        return "remembered"


class Clue:
    def give_clue(self, ctx, sims):
        return "x", 3


def test_the_game_takes_the_plus_one_after_two_picks():
    board = Board.generate(0)
    own = board.words_by_role(Role.OWN)
    t = play_turn(board, Clue(), Fixed(own[:3]), None, pending=own[5])
    assert [w for w, _ in t.guesses] == [own[0], own[1], own[5], own[2]] and t.plus_one == own[5]


def test_a_wrong_plus_one_in_the_slot_leaves_the_clue_to_remember():
    board = Board.generate(0)
    own = board.words_by_role(Role.OWN)
    neutral = board.words_by_role(Role.NEUTRAL)
    g = Fixed(own[:3])
    t = play_turn(board, Clue(), g, None, pending=neutral[0])
    assert [w for w, _ in t.guesses] == [own[0], own[1], neutral[0]]
    assert g.asked == ["x"] and t.remembered == "remembered"


def test_the_plus_one_is_not_read_as_a_pick(monkeypatch):
    """A wrong +1 after two right picks of a 3: the clue is unfinished, and
    its picks are the two right ones, so no blind spot is inferred from the
    +1 word's low score. A wrong +1 after the clue was done leaves nothing."""
    board = Board.generate(0)
    own = board.words_by_role(Role.OWN)
    neutral = board.words_by_role(Role.NEUTRAL)
    s = {own[0]: 5.0, own[1]: 4.5, own[2]: 4.0, neutral[0]: -3.0}
    monkeypatch.setattr(mod, "gbt_scores",
                        lambda sm, c, words, n, sims: ([0], np.array([[s.get(w, -5.0) for w in words]])))
    sm = object.__new__(GbtBlindSpotEarlyPlusOneSpymaster)
    sm.confidence, sm.blind_rate, sm.enumerate_top = 0.5, 0.1, 8
    sm.pick_temperatures, sm.plus_one_after = TEMPS, 2
    for w in (own[0], own[1], neutral[0]):
        board.reveal(w)
    turn = PastTurn(True, "x", 3, (own[0], own[1], neutral[0]), plus_one=neutral[0])
    lo, pb = sm.leftover_detail(board, (turn,), None)
    assert max(lo, key=lo.get) == own[2] and pb[own[2]] < 0.3
    # Read as gbt_blind_spot_plus_one reads it, the +1 is a third pick taken over own[2].
    import codenames.spymasters.gbt_blind_spot_plus_one as old
    monkeypatch.setattr(old, "gbt_scores", mod.gbt_scores)
    _, pb_old = old.GbtBlindSpotPlusOneSpymaster.leftover_detail(sm, board, (turn,), None)
    assert pb_old[own[2]] > 0.5          # 0.68 against 0.19
    done = PastTurn(True, "x", 2, (own[0], own[1], neutral[0]), plus_one=neutral[0])
    assert sm.leftover_detail(board, (done,), None) is None


def test_the_spec():
    from codenames.guessers.registry import build_guesser

    g = build_guesser("clearplusone:after=2:deepinfra:openai/gpt-oss-120b:low")
    assert g.plus_one_after == 2
