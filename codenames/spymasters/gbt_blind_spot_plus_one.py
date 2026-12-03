"""gbt_confident_plus_one, but a surprising wrong pick says the guesser may
not see a word at all (docs/versions/gbt_blind_spot_plus_one.md).

**Why.** The user's playtesting, seed 881991103: after TASTY 2 (Pie 5.24,
Goat 2.58) the guesser took Pie, then China (-0.57). gbt_confident_plus_one
then expected the +1 on Goat, since Goat still has about 0.7 of the next
pick, and spent the next clue on Coast alone. A human reads it differently:
a guesser who takes a -0.57 word over a 2.58 one probably does not connect
Goat to TASTY at all, so it will not come back for it, and the next clue
should treat Goat as open (CLIFF for Coast and Goat). Plackett-Luce cannot
draw this inference: each pick is a fresh softmax over the words left, so
which wrong word was taken says nothing about how the rest compare
(independence of irrelevant alternatives). After INSECTS 3 (Ant 7.95, Worm
4.28, Bat 2.60) and the miss on Virus (2.46), on the other hand, Virus and
Bat are nearly tied, and Bat should stay the +1.

**Blind spots.** For each clue, each word the guesser did not pick is,
independently, a blind spot with prior probability `blind_rate` (b): the
guesser does not connect it to that clue. Picks are Plackett-Luce over the
words it does see, pick j at the GBT's fitted temperature tau_j. Blindness
is per clue: a blind spot for TASTY is an ordinary word for the next clue.

**The posterior.** Given the picks of our last turn (which ended on a wrong
word), Bayes over which words were blind: for a blind set B, prior
b^|B| (1-b)^(n-|B|) times the likelihood of the picks with B removed. Only
the `enumerate_top` highest-scoring unpicked words are enumerated (2^8 = 256
sets); lower words barely change any pick probability, so they are taken to
be visible.

**The +1.** For each blind set, the guesser's next pick for the clue is
gbt_confident_plus_one's: the softmax at temperature 1 over the words it
sees that are still unrevealed, taken with the +1 only if its top word
reaches `confidence`. The leftover is the posterior mixture of those
draws, so its total is the probability the guesser goes back at all.
Everything else (the search, W with the +1 term) is gbt_confident_plus_one's.
The model of the guesser within a turn is unchanged: blind spots only enter
through the inference after a miss.
"""

from __future__ import annotations

import itertools

import numpy as np

from codenames.board import Role
from codenames.spymasters.base import PastTurn
from codenames.spymasters.gbt_confident_plus_one import GbtConfidentPlusOneSpymaster, plus_one_draw
from codenames.spymasters.gbt_slip_recovery import gbt_scores


def blind_spot_leftover(s: np.ndarray, words: list[str], picked: list[int], temperatures: tuple[float, ...],
                        blind_rate: float, confidence: float, left: list[int],
                        enumerate_top: int = 8) -> tuple[dict[str, float], dict[str, float]]:
    """({word: P(the +1 takes it)}, {word: P(blind | the picks)}).

    `s`: the clue's scores over `words` (the board at the start of the turn);
    `picked`: indices of the guesses, in order; `left`: indices the +1 may
    take (not picked). The first dict sums to P(the guesser goes back)."""
    picked_set = set(picked)
    unpicked = [i for i in range(len(words)) if i not in picked_set]
    cand = sorted(unpicked, key=lambda i: -s[i])[:enumerate_top]
    logw, draws, masks = [], [], []
    for bits in itertools.product((False, True), repeat=len(cand)):
        blind = {i for i, on in zip(cand, bits) if on}
        lw = sum(bits) * np.log(blind_rate) + (len(cand) - sum(bits)) * np.log1p(-blind_rate)
        avail = np.array([i not in blind for i in range(len(words))])
        for j, g in enumerate(picked):
            tau = temperatures[min(j + 1, len(temperatures)) - 1]
            z = np.where(avail, s / tau, -np.inf)
            lw += z[g] - (z.max() + np.log(np.exp(z - z.max()).sum()))
            avail[g] = False
        see = [i for i in left if i not in blind]
        draws.append(plus_one_draw(s[see], [words[i] for i in see], confidence) if see else None)
        logw.append(lw)
        masks.append(blind)
    w = np.exp(np.array(logw) - max(logw))
    w /= w.sum()
    pi: dict[str, float] = {}
    for wt, d in zip(w, draws):
        for word, q in (d or {}).items():
            pi[word] = pi.get(word, 0.0) + float(wt) * q
    p_blind = {words[i]: float(sum(wt for wt, m in zip(w, masks) if i in m)) for i in cand}
    return pi, p_blind


class GbtBlindSpotPlusOneSpymaster(GbtConfidentPlusOneSpymaster):
    """gbt_confident_plus_one with the blind-spot posterior in `leftover`."""

    def __init__(self, *args, blind_rate: float = 0.2, enumerate_top: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0.0 < blind_rate < 1.0:
            raise ValueError("blind_rate must be strictly between 0 and 1")
        self.blind_rate = float(blind_rate)
        self.enumerate_top = int(enumerate_top)

    def leftover(self, board, history: tuple[PastTurn, ...], sims) -> dict[str, float] | None:
        got = self.leftover_detail(board, history, sims)
        return None if got is None else (got[0] or None)

    def leftover_detail(self, board, history: tuple[PastTurn, ...], sims):
        """(leftover, P(blind) per enumerated word), or None when there is no
        unfinished clue. For the play page and the tests."""
        prev_i = next((i for i in range(len(history) - 1, -1, -1) if history[i].ours), None)
        if prev_i is None:
            return None
        prev = history[prev_i]
        guesses = [g for g in prev.guesses if g in board.words]
        if not guesses or len(guesses) > prev.number:      # nothing guessed, or the last was itself a +1
            return None
        if board.role_of(guesses[-1]) not in (Role.NEUTRAL, Role.OPPONENT):
            return None
        since = {g for t in history[prev_i + 1:] for g in t.guesses}
        start = [w for w in board.words if not board.is_revealed(w) or w in since or w in guesses]
        keep, S = gbt_scores(self, [prev.clue], start, int(prev.number), sims)
        if not keep:
            return None
        index = {w: j for j, w in enumerate(start)}
        picked = [index[g] for g in guesses]
        left = [j for j, w in enumerate(start) if w not in guesses]
        pi, p_blind = blind_spot_leftover(S[0], start, picked, self.pick_temperatures, self.blind_rate,
                                          self.confidence, left, self.enumerate_top)
        return {w: q for w, q in pi.items() if not board.is_revealed(w)}, p_blind
