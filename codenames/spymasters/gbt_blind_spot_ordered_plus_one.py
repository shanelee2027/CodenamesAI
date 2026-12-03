"""gbt_blind_spot_plus_one for a guesser that puts the +1 where it stops
being sure of the new clue (docs/versions/gbt_blind_spot_ordered_plus_one.md).

**Why.** gbt_blind_spot_early_plus_one fixed the +1's place after the new
clue's second pick, for every clue. The better rule compares the +1 word
with the clue's next word: a guesser sure of its next word takes that word
first, and one that is not takes the word it remembered. Against gpt-oss
the remembered word was its own 70% of the time, a clue's 2nd and 3rd picks
79% and 57%.

**The guesser** (`clearplusone:order=clear:...`,
codenames/guessers/clear_plus_one.py): on a turn with a remembered word,
gpt-oss is also asked which words the new clue clearly points at. It
guesses the new clue's words in its ranking while they are clear, then the
+1, then the rest; if every one of the clue's picks is clear, the +1 stays
at the end of the clean turn.

**The guesser's clear set, as the spymaster sees it.** A word is taken to
be clear for a clue when its GBT score is at least `clear_cutoff` (2.2).
Fitted on 12,000 stored gpt-oss clear-set answers, test words' labels left
out (126,593 words): 92.8% of held-out words classified right, against
87.8% for "never clear"; the share called clear rises from 14% at scores
0-1 to 59% at 2-3 and 99% above 5. The score relative to the board's top
word added nothing.

**W.** The turn is enumerated exactly under the GBT's model: before each
pick, if the +1 is not yet taken and the word about to be picked is not
clear, the +1 word w is drawn from the leftover pi first (no +1 with the
rest of pi's mass): own -> one word further and the pick goes ahead;
neutral or the opponent's -> the turn ends; the assassin -> a loss. A turn
whose k picks are all clear and right takes the +1 at the end. The
correction to gbt_win_value's exact W is that value minus the same
enumeration without a +1, so the pruning cancels. This covers every number,
so it replaces the end-of-turn term too.

**Reading the last turn** is gbt_blind_spot_early_plus_one's: the +1 is
known (PastTurn.plus_one) and not read as one of the clue's picks.
"""

from __future__ import annotations

import numpy as np

from codenames.board import Role, clue_number_cap
from codenames.spymasters.gbt_blind_spot_early_plus_one import GbtBlindSpotEarlyPlusOneSpymaster
from codenames.spymasters.gbt_reply_lookahead import PRUNE, board_words
from codenames.spymasters.gbt_slip_recovery import gbt_scores


def ordered_turn_value(s: np.ndarray, n_own: int, k: int, roles: list[Role], pi: np.ndarray, V: np.ndarray,
                       temperatures: tuple[float, ...], clear: np.ndarray, prune: float = PRUNE) -> float:
    """The win probability after a turn with clue scores `s` (own words
    first, then `roles`) and number k, the +1 drawn from `pi` before the
    first pick that is not `clear`, or at the end of a clean turn."""
    role = [Role.OWN] * n_own + list(roles)
    b0 = sum(r == Role.OPPONENT for r in roles)

    def val(a: int, b: int) -> float:
        if a == 0:
            return 1.0
        if b == 0:
            return 0.0
        return 1.0 - float(V[b, a])

    def wrong(i: int, a: int, b: int, p: float) -> float:
        r = role[i]
        if r == Role.NEUTRAL:
            return p * val(a, b)
        if r == Role.OPPONENT:
            return p * val(a, b - 1)
        return 0.0      # the assassin

    def take(i: int, left: np.ndarray, found: int, a: int, b: int, p: float, done: bool) -> float:
        """The clue's pick i (probability p) goes ahead."""
        if role[i] != Role.OWN:
            return wrong(i, a, b, p)
        if a - 1 == 0:
            return p
        nxt = left.copy()
        nxt[i] = False
        return picks(nxt, found + 1, a - 1, b, p, done)

    def plus_then(left: np.ndarray, a: int, b: int, p: float, then) -> float:
        """The +1 (probability p of getting here), then `then(left, a, p)` if the turn goes on."""
        avail = np.where(left, pi, 0.0)
        out = then(left, a, p * max(0.0, 1.0 - float(avail.sum())))
        for w in np.flatnonzero(avail).tolist():
            qw = p * float(avail[w])
            if qw < prune:
                continue
            if role[w] != Role.OWN:
                out += wrong(w, a, b, qw)
            elif a - 1 == 0:
                out += qw
            else:
                nxt = left.copy()
                nxt[w] = False
                out += then(nxt, a - 1, qw)
        return out

    def picks(left: np.ndarray, found: int, a: int, b: int, p: float, done: bool) -> float:
        if found == k:
            if done:
                return p * val(a, b)
            return plus_then(left, a, b, p, lambda l2, a2, q: q * val(a2, b))
        tau = temperatures[min(found + 1, len(temperatures)) - 1]
        idx = np.flatnonzero(left)
        z = s[idx] / tau
        e = np.exp(z - z.max())
        q = p * e / e.sum()
        out = 0.0
        for i, qi in zip(idx.tolist(), q.tolist()):
            if qi < prune:
                continue
            if done or clear[i]:
                out += take(i, left, found, a, b, qi, done)
            else:
                def then(l2, a2, q2, i=i):
                    if q2 <= 0.0:
                        return 0.0
                    if not l2[i]:          # the +1 was this very word: the pick is used up
                        return picks(l2, found + 1, a2, b, q2, True) if found + 1 < k else q2 * val(a2, b)
                    return take(i, l2, found, a2, b, q2, True)
                out += plus_then(left, a, b, qi, then)
        return out

    return picks(np.ones(len(s), dtype=bool), 0, n_own, b0, 1.0, False)


def ordered_correction(s, n_own, k, roles, pi, V, temperatures, clear) -> float:
    """What the ordered +1 adds to W(c, k)."""
    if not pi.any():
        return 0.0
    return (ordered_turn_value(s, n_own, k, roles, pi, V, temperatures, clear)
            - ordered_turn_value(s, n_own, k, roles, np.zeros_like(pi), V, temperatures, clear))


class GbtBlindSpotOrderedPlusOneSpymaster(GbtBlindSpotEarlyPlusOneSpymaster):
    """gbt_blind_spot_early_plus_one with the +1 before the new clue's first unclear pick."""

    def __init__(self, *args, clear_cutoff: float = 2.2, **kwargs):
        kwargs.pop("plus_one_after", None)
        super().__init__(*args, **kwargs)
        self.clear_cutoff = float(clear_cutoff)

    def _score_with_plus_one(self, board, sims, lo: dict[str, float]):
        best_n, scores, margin = self._score_all_clues(board, sims)
        words, n_own, roles = board_words(board)
        finite = np.flatnonzero(np.isfinite(scores))
        if n_own == 0 or finite.size == 0:
            return best_n, scores, margin
        K = clue_number_cap(n_own, self.max_number)
        top = finite[np.argsort(-scores[finite])[: self.n_top_clues]]
        keep, S = gbt_scores(self, [sims.clue_words[i] for i in top], words, K, sims)
        if not keep:
            return best_n, scores, margin
        top = top[keep]
        base, _ = self._clue_values(S[:, :n_own], S[:, n_own:], roles, None, K, None, words=words)
        pi = np.array([lo.get(w, 0.0) for w in words])
        scores = np.where(np.isfinite(scores), scores - 10.0, scores).astype(scores.dtype)
        best_n = best_n.copy()
        V, T = self.value.V, self.pick_temperatures
        for t, ci in enumerate(top.tolist()):
            clear = S[t] >= self.clear_cutoff
            v = [base[t, m] + ordered_correction(S[t], n_own, m + 1, roles, pi, V, T, clear) for m in range(K)]
            m = int(np.argmax(v))
            scores[ci], best_n[ci] = v[m], m + 1
        return best_n, scores, margin
