"""gbt_blind_spot_plus_one for a guesser that takes the +1 after the new
clue's second pick, not at the end (docs/versions/gbt_blind_spot_early_plus_one.md).

**Why.** Against gpt-oss (blindspot01-vs-gbtw-gptoss-test-p1) the word the
guesser remembered after a miss was its own 70% of the time, against 96%,
79%, 57% and 44% for a clue's 1st, 2nd, 3rd and later picks. So the +1 is a
better bet than a clue's third pick, and waiting for a clean turn wastes it:
gpt-oss had a word to go back for after 353 misses and took it 110 times.
A crude fix, meant as a step and not the final model: the guesser takes the
+1 in a fixed slot, after the new clue's `plus_one_after` picks (2), when
the clue's number is above that (codenames/game.py, "The +1 in a slot").
The better version compares the +1 word with the clue's next word turn by
turn.

**W with the +1 in the slot.** For a number k above the slot, the turn
under the GBT's model is: picks 1..s of the clue as before; if all are own
and own words are left, the +1 word w is drawn from the leftover pi (no +1
with the rest of the mass, or when w was found by the clue's picks): own
-> one word further and the clue's picks go on (pick s+1 at tau_{s+1}, w no
longer on the board); neutral -> the turn ends; the opponent's -> one word
for them; the assassin -> a loss. The turn is enumerated exactly, with the
same pruning as tempered_turn_outcomes, and valued with V. What the +1 adds
is that value minus the same enumeration without a +1, so the pruning
cancels; it is added to gbt_win_value's exact W. For k at or below the slot
the +1 comes at the end of a clean turn, as in gbt_confident_plus_one.

**Reading the last turn.** The game now says which guess was the +1
(PastTurn.plus_one). The clue's own picks are the guesses without it. The
last turn left the clue unfinished when it ended on a wrong word that was
one of the clue's picks, or on a wrong +1 taken before the clue's picks ran
out; then the blind-spot posterior is computed from the clue's picks only.
"""

from __future__ import annotations

import numpy as np

from codenames.board import Role, clue_number_cap
from codenames.spymasters.base import PastTurn
from codenames.spymasters.gbt_blind_spot_plus_one import GbtBlindSpotPlusOneSpymaster, blind_spot_leftover
from codenames.spymasters.gbt_reply_lookahead import PRUNE, board_words
from codenames.spymasters.gbt_slip_recovery import gbt_scores, plus_one_correction


def slot_turn_value(s: np.ndarray, n_own: int, k: int, roles: list[Role], pi: np.ndarray, V: np.ndarray,
                    temperatures: tuple[float, ...], slot: int, prune: float = PRUNE) -> float:
    """The win probability after a turn with clue scores `s` (own words
    first, then `roles`) and number k > slot, the +1 drawn from `pi` after
    the clue's `slot`-th pick. Branches below `prune` are dropped."""
    a0 = n_own
    b0 = sum(r == Role.OPPONENT for r in roles)
    role = [Role.OWN] * n_own + list(roles)

    def val(a: int, b: int) -> float:
        if a == 0:
            return 1.0
        if b == 0:
            return 0.0
        return 1.0 - float(V[b, a])

    def wrong(i: int, a: int, b: int, p: float) -> float:
        """The turn ends on word i, not ours."""
        r = role[i]
        if r == Role.ASSASSIN:
            return 0.0
        if r == Role.NEUTRAL:
            return p * val(a, b)
        if r == Role.OPPONENT:
            return p * val(a, b - 1)
        return 0.0

    def picks(left: np.ndarray, found: int, a: int, b: int, p: float, plus_done: bool) -> float:
        if not plus_done and found == slot:
            return plus(left, found, a, b, p)
        tau = temperatures[min(found + 1, len(temperatures)) - 1]
        idx = np.flatnonzero(left)
        z = s[idx] / tau
        e = np.exp(z - z.max())
        q = p * e / e.sum()
        out = 0.0
        for i, qi in zip(idx.tolist(), q.tolist()):
            if qi < prune:
                continue
            if role[i] != Role.OWN:
                out += wrong(i, a, b, qi)
            elif a - 1 == 0:
                out += qi
            elif found + 1 == k:
                out += qi * val(a - 1, b)
            else:
                nxt = left.copy()
                nxt[i] = False
                out += picks(nxt, found + 1, a - 1, b, qi, plus_done)
        return out

    def plus(left: np.ndarray, found: int, a: int, b: int, p: float) -> float:
        avail = np.where(left, pi, 0.0)
        out = picks(left, found, a, b, p * max(0.0, 1.0 - float(avail.sum())), True)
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
                out += picks(nxt, found, a - 1, b, qw, True)
        return out

    return picks(np.ones(len(s), dtype=bool), 0, a0, b0, 1.0, False)


def slot_correction(s: np.ndarray, n_own: int, k: int, roles: list[Role], pi: np.ndarray, V: np.ndarray,
                    temperatures: tuple[float, ...], slot: int) -> float:
    """What the +1 in the slot adds to W(c, k), k > slot."""
    if not pi.any():
        return 0.0
    return (slot_turn_value(s, n_own, k, roles, pi, V, temperatures, slot)
            - slot_turn_value(s, n_own, k, roles, np.zeros_like(pi), V, temperatures, slot))


class GbtBlindSpotEarlyPlusOneSpymaster(GbtBlindSpotPlusOneSpymaster):
    """gbt_blind_spot_plus_one with the +1 after the new clue's `plus_one_after` picks."""

    def __init__(self, *args, plus_one_after: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        self.plus_one_after = int(plus_one_after)

    def _last_turn(self, board, history: tuple[PastTurn, ...], sims):
        """(start-of-turn words, the old clue's GBT scores over them, the
        clue's picks as indices, the indices the +1 may take, the turn's
        guesses), or None when our last turn left no clue unfinished."""
        prev_i = next((i for i in range(len(history) - 1, -1, -1) if history[i].ours), None)
        if prev_i is None:
            return None
        return self._turn_detail(board, history, prev_i, sims)

    def _turn_detail(self, board, history: tuple[PastTurn, ...], prev_i: int, sims):
        """_last_turn for the turn history[prev_i] (one of ours)."""
        prev = history[prev_i]
        guesses = [g for g in prev.guesses if g in board.words]
        if not guesses or board.role_of(guesses[-1]) not in (Role.NEUTRAL, Role.OPPONENT):
            return None
        plus = prev.plus_one
        clue_picks = [g for g in guesses if g != plus]
        if guesses[-1] == plus and len(clue_picks) >= prev.number:
            return None                  # a wrong +1 after the clue was done
        if not clue_picks and guesses[-1] != plus:
            return None
        since = {g for t in history[prev_i + 1:] for g in t.guesses}
        start = [w for w in board.words if not board.is_revealed(w) or w in since or w in guesses]
        keep, S = gbt_scores(self, [prev.clue], start, int(prev.number), sims)
        if not keep:
            return None
        index = {w: j for j, w in enumerate(start)}
        picked = [index[g] for g in clue_picks]
        left = [j for j, w in enumerate(start) if w not in guesses]
        return start, S[0], picked, left, guesses

    def leftover_detail(self, board, history: tuple[PastTurn, ...], sims):
        got = self._last_turn(board, history, sims)
        if got is None:
            return None
        start, s, picked, left, _ = got
        pi, p_blind = blind_spot_leftover(s, start, picked, self.pick_temperatures, self.blind_rate,
                                          self.confidence, left, self.enumerate_top)
        return {w: q for w, q in pi.items() if not board.is_revealed(w)}, p_blind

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
        V, T, slot = self.value.V, self.pick_temperatures, self.plus_one_after
        for t, ci in enumerate(top.tolist()):
            v = []
            for m in range(K):
                k = m + 1
                if k <= slot:
                    add = plus_one_correction(S[t], n_own, k, roles, pi, V, T)
                else:
                    add = slot_correction(S[t], n_own, k, roles, pi, V, T, slot)
                v.append(base[t, m] + add)
            m = int(np.argmax(v))
            scores[ci], best_n[ci] = v[m], m + 1
        return best_n, scores, margin
