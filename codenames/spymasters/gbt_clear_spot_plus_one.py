"""gbt_blind_spot_ranked_plus_one with the +1 predicted from gpt-oss's clear
sets instead of a flat blind-spot prior and the 0.5 gate
(docs/versions/gbt_clear_spot_plus_one.md).

**Why.** The guesser it is tested with (`clearplusone:...`) goes back for
the highest-ranked leftover word that gpt-oss calls clear, whenever there
is one; the blind-spot model predicts a +1 only when one word has half the
next pick, and treats every word's chance of being unseen alike (b). On the
1,605 history-side misses of the first two +1 matches its predicted chance
of going back hardly tracked what gpt-oss did (49% went back where it said
0.6-0.9), and its mean log-likelihood of gpt-oss's actual choice (no +1, or
which word) was -1.67.

**The prediction.** Each leftover word w is clear for the old clue with
prior probability c(s_w) = sigmoid(a s_w + b), a = 1.0745, b = -2.3061,
fitted by logistic regression on the 126,593 stored gpt-oss clear-set labels
of scripts/tools/fit_clear_cutoff.py (test words' labels left out). The
guesser's picks are Plackett-Luce over the words it picked or calls clear,
pick j at tau_j, so a surprising pick makes the skipped words likely
unclear, as in the blind-spot model; the posterior is enumerated over the
top `enumerate_top` unpicked words, the rest taken as not clear (c < 0.1
below a score of 0). Given the clear set, the guesser goes back if any clear
word is left, to one drawn from the softmax (temperature 1) of the clear
leftover words: no gate. Mean log-likelihood of gpt-oss's choices on the
same misses: -1.46 (the predictor was chosen among four on these games, so
the comparison is mildly optimistic; nothing in it was fitted on them).

**Everything else** is gbt_blind_spot_ranked_plus_one's: the +1's slot by
the word's rank for its own clue, W's term per slot, the last turn read with
the +1 known.
"""

from __future__ import annotations

import itertools

import numpy as np

from codenames.spymasters.gbt_blind_spot_ranked_plus_one import GbtBlindSpotRankedPlusOneSpymaster

CLEAR_A, CLEAR_B = 1.0745, -2.3061


def clear_posterior(s: np.ndarray, picked: list[int], temperatures: tuple[float, ...], a: float = CLEAR_A,
                    b: float = CLEAR_B, enumerate_top: int = 8,
                    prior: np.ndarray | None = None) -> tuple[np.ndarray, list[set[int]]]:
    """The posterior over which unpicked words the guesser calls clear,
    given its picks: (weights summing to 1, the clear set of each). Only
    the top `enumerate_top` unpicked words by `s` can be clear. `prior`:
    each word's prior chance of being clear, in place of sigmoid(a s + b)."""
    picked_set = set(picked)
    unpicked = [i for i in range(len(s)) if i not in picked_set]
    cand = sorted(unpicked, key=lambda i: -s[i])[:enumerate_top]
    c = 1.0 / (1.0 + np.exp(-(a * s + b))) if prior is None else np.clip(prior, 1e-6, 1 - 1e-6)
    logw, sets = [], []
    for bits in itertools.product((False, True), repeat=len(cand)):
        clear = {i for i, on in zip(cand, bits) if on}
        lw = float(sum(np.log(c[i]) if on else np.log1p(-c[i]) for i, on in zip(cand, bits)))
        avail = np.array([i in clear or i in picked_set for i in range(len(s))])
        for j, g in enumerate(picked):
            tau = temperatures[min(j + 1, len(temperatures)) - 1]
            z = np.where(avail, s / tau, -np.inf)
            lw += z[g] - (z.max() + np.log(np.exp(z - z.max()).sum()))
            avail[g] = False
        logw.append(lw)
        sets.append(clear)
    w = np.exp(np.array(logw) - max(logw))
    return w / w.sum(), sets


def clear_set_leftover(s: np.ndarray, words: list[str], picked: list[int], temperatures: tuple[float, ...],
                       left: list[int], a: float = CLEAR_A, b: float = CLEAR_B,
                       enumerate_top: int = 8, prior: np.ndarray | None = None) -> dict[str, float]:
    """{word: P(the +1 takes it)}; the values sum to P(the guesser goes back).
    `s`: the old clue's scores over `words` (start of that turn); `picked`:
    the clue's picks in order; `left`: indices the +1 may take."""
    w, sets = clear_posterior(s, picked, temperatures, a, b, enumerate_top, prior)
    pi: dict[str, float] = {}
    for wt, clear in zip(w, sets):
        see = [i for i in left if i in clear]
        if not see:
            continue
        z = s[see] - s[see].max()
        p = np.exp(z) / np.exp(z).sum()
        for i, q in zip(see, p):
            pi[words[i]] = pi.get(words[i], 0.0) + float(wt) * float(q)
    return pi


class GbtClearSpotPlusOneSpymaster(GbtBlindSpotRankedPlusOneSpymaster):
    """gbt_blind_spot_ranked_plus_one with the clear-set +1 prediction."""

    def __init__(self, *args, clear_a: float = CLEAR_A, clear_b: float = CLEAR_B, **kwargs):
        super().__init__(*args, **kwargs)
        self.clear_a, self.clear_b = float(clear_a), float(clear_b)

    def leftover_ranked(self, board, history, sims):
        got = self._last_turn(board, history, sims)
        if got is None:
            return None
        start, s, picked, left, _ = got
        pi = clear_set_leftover(s, start, picked, self.pick_temperatures, left, self.clear_a, self.clear_b,
                                self.enumerate_top)
        rank = {start[j]: r + 1 for r, j in enumerate(np.argsort(-s))}
        lo = {w: q for w, q in pi.items() if not board.is_revealed(w)}
        return (lo, rank) if lo else None

    def leftover_detail(self, board, history, sims):
        got = self.leftover_ranked(board, history, sims)
        return None if got is None else (got[0], {})
