"""The +1 before the new clue's first unclear pick: W's enumeration
(codenames/spymasters/gbt_blind_spot_ordered_plus_one.py) and the game with a
guesser that chooses the slot (codenames/game.py, clear_plus_one.py)."""

from __future__ import annotations

import numpy as np

from codenames.board import Board, Role
from codenames.game import play_turn
from codenames.guessers.clear_plus_one import ClearPlusOneGuesser
from codenames.spymasters.gbt_blind_spot_ordered_plus_one import ordered_turn_value
from codenames.spymasters.gbt_reply_lookahead import tempered_turn_outcomes
from codenames.spymasters.gbt_slip_recovery import plus_one_correction

TEMPS = (1.0, 1.3, 1.7, 2.2)
S = np.array([2.6, 1.6, 0.9, 0.2, 1.2, -0.3, 0.4, -0.8, -1.5])     # 4 own, then:
ROLES = [Role.NEUTRAL, Role.NEUTRAL, Role.OPPONENT, Role.OPPONENT, Role.ASSASSIN]
PI = np.array([0.0, 0.0, 0.55, 0.0, 0.2, 0.0, 0.1, 0.0, 0.05])
V = np.random.default_rng(0).uniform(0.2, 0.8, (10, 10))
CLEAR = S >= 1.5           # the top two own words


def value(a, b):
    return 1.0 if a == 0 else 0.0 if b == 0 else 1.0 - V[b, a]


def test_no_plus_one_is_the_plain_turn():
    want = 0.0
    for (found, end), p in tempered_turn_outcomes(S, 4, 3, TEMPS, prune=0.0).items():
        a = 4 - len(found)
        r = None if end is None else ROLES[end - 4]
        want += p * (value(a, 2) if r in (None, Role.NEUTRAL) else value(a, 1) if r == Role.OPPONENT else 0.0)
    assert np.isclose(ordered_turn_value(S, 4, 3, ROLES, np.zeros(9), V, TEMPS, CLEAR, prune=0.0), want)


def test_all_clear_is_the_plus_one_at_the_end():
    every = np.ones(9, bool)
    for k in (1, 2, 3):
        got = (ordered_turn_value(S, 4, k, ROLES, PI, V, TEMPS, every, prune=0.0)
               - ordered_turn_value(S, 4, k, ROLES, np.zeros(9), V, TEMPS, every, prune=0.0))
        assert np.isclose(got, plus_one_correction(S, 4, k, ROLES, PI, V, TEMPS), atol=1e-4)


def simulate(k, n, seed):
    rng = np.random.default_rng(seed)
    role = [Role.OWN] * 4 + ROLES
    total = 0.0

    def plus(left, a, b):
        """(ended value or None, a)"""
        avail = np.where(left, PI, 0.0)
        u = rng.random()
        if u >= avail.sum():
            return None, a
        w = int(np.searchsorted(np.cumsum(avail), u))
        left[w] = False
        if role[w] == Role.OWN:
            return (1.0 if a == 1 else None), a - 1
        if role[w] == Role.ASSASSIN:
            return 0.0, a
        return value(a, b - (role[w] == Role.OPPONENT)), a

    for _ in range(n):
        left = np.ones(9, bool)
        a, b, found, done, out = 4, 2, 0, False, None
        while out is None:
            if found == k:
                if not done:
                    out, a = plus(left, a, b)
                out = value(a, b) if out is None else out
                break
            z = np.where(left, S / TEMPS[found], -np.inf)
            p = np.exp(z - z.max())
            i = int(rng.choice(9, p=p / p.sum()))
            if not done and not CLEAR[i]:
                done = True
                out, a = plus(left, a, b)
                if out is not None:
                    break
                if not left[i]:                      # the +1 took this very word
                    found += 1
                    continue
            left[i] = False
            if role[i] == Role.ASSASSIN:
                out = 0.0
            elif role[i] != Role.OWN:
                out = value(a, b - (role[i] == Role.OPPONENT))
            else:
                a -= 1
                found += 1
                out = 1.0 if a == 0 else None
        total += out
    return total / n


def test_the_order_against_a_simulation():
    for k in (1, 3):
        got = ordered_turn_value(S, 4, k, ROLES, PI, V, TEMPS, CLEAR, prune=0.0)
        assert abs(got - simulate(k, 40000, k)) < 0.01


class Ranker:
    allow_stop = False
    cache_model_id = "fake"

    def __init__(self, order):
        self.order = order

    def rank_candidates(self, clue, candidates, sims, number=None):
        return [w for w in self.order if w in candidates] + [w for w in candidates if w not in self.order]


class Asker:
    def __init__(self, clear):
        self.clear = clear

    def ask(self, clue, candidates):
        return [w for w in candidates if w in self.clear], []


class Clue:
    def give_clue(self, ctx, sims):
        return "x", 3


def test_the_game_takes_the_plus_one_before_the_first_unclear_pick():
    board = Board.generate(0)
    own = board.words_by_role(Role.OWN)
    g = object.__new__(ClearPlusOneGuesser)
    g.inner, g.version, g.plus_one_after, g.order = Ranker(own[:3]), "v", None, "clear"
    g.asker = Asker({own[0]})                       # only the first pick is clear
    t = play_turn(board, Clue(), g, None, pending=own[5])
    assert [w for w, _ in t.guesses] == [own[0], own[5], own[1], own[2]]
    board = Board.generate(0)
    g.asker = Asker(set(own[:3]))                   # all clear: the +1 at the end
    t = play_turn(board, Clue(), g, None, pending=own[5])
    assert [w for w, _ in t.guesses] == [own[0], own[1], own[2], own[5]]


def test_the_spec():
    from codenames.guessers.registry import build_guesser

    g = build_guesser("clearplusone:order=clear:deepinfra:openai/gpt-oss-120b:low")
    assert g.order == "clear" and g.plus_one_after is None
