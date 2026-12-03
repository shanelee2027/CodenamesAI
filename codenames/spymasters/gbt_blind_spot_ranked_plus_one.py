"""gbt_blind_spot_plus_one for a guesser that places the +1 by how good a
bet it is: by the +1 word's rank for its own clue
(docs/versions/gbt_blind_spot_ranked_plus_one.md).

**Why.** Against gpt-oss a remembered word ranked 2nd for its clue was own
82% of the time, one ranked 6th or lower 54% (scripts/tools/plus_one_by_rank.py);
a clue's 1st / 2nd / 3rd / 4th+ picks 96 / 79 / 57 / 44%. The clear rule of
gbt_blind_spot_ordered_plus_one treats every remembered word alike, though a
2nd-ranked one is a better bet than the new clue's 2nd pick and a 6th-ranked
one only level with its 3rd. Here the +1 goes after the new picks that are
right more often than a +1 of its rank (codenames/guessers/clear_plus_one.py,
RANK_SLOTS: 2nd -> after pick 1; 3rd to 5th -> after pick 2; 6th or lower ->
after pick 3). With a number at or below the slot, at the end of a clean
turn.

**The model.** The guesser's rank comes from gpt-oss's ranking, which the
spymaster does not have; it uses the word's rank under the old clue's GBT
scores over the start-of-turn board instead. The leftover pi (the blind-spot
posterior, as in gbt_blind_spot_plus_one) is split by slot; the +1 adds the
sum over slots of the turn enumerated with that part of pi at that slot
(`slot_turn_value`) minus the turn without a +1, or the end-of-turn term
when the slot is not before the number. Each +1 word is drawn once, so the
value is linear in pi and the split is exact.
"""

from __future__ import annotations

import numpy as np

from codenames.board import clue_number_cap
from codenames.guessers.clear_plus_one import rank_slot
from codenames.spymasters.gbt_blind_spot_early_plus_one import GbtBlindSpotEarlyPlusOneSpymaster, slot_turn_value
from codenames.spymasters.gbt_blind_spot_plus_one import blind_spot_leftover
from codenames.spymasters.gbt_reply_lookahead import board_words
from codenames.spymasters.gbt_slip_recovery import GbtSlipRecoverySpymaster, gbt_scores, plus_one_correction


def ranked_correction(s: np.ndarray, n_own: int, k: int, roles, pi_by_slot: dict[int, np.ndarray], V,
                      temperatures) -> float:
    """What the +1 adds to W(c, k), pi split by the slot each word goes to."""
    out, base = 0.0, None
    for slot, pi in pi_by_slot.items():
        if not pi.any():
            continue
        if slot >= k:
            out += plus_one_correction(s, n_own, k, roles, pi, V, temperatures)
            continue
        if base is None:
            base = slot_turn_value(s, n_own, k, roles, np.zeros_like(pi), V, temperatures, 1)
        out += slot_turn_value(s, n_own, k, roles, pi, V, temperatures, slot) - base
    return out


class GbtBlindSpotRankedPlusOneSpymaster(GbtBlindSpotEarlyPlusOneSpymaster):
    """The +1 at a slot set by the word's rank for its own clue."""

    def __init__(self, *args, **kwargs):
        kwargs.pop("plus_one_after", None)
        super().__init__(*args, **kwargs)

    def leftover_ranked(self, board, history, sims):
        """({word: P(the +1 takes it)}, {word: its rank for its clue}) or None."""
        got = self._last_turn(board, history, sims)
        if got is None:
            return None
        start, s, picked, left, _ = got
        pi, _ = blind_spot_leftover(s, start, picked, self.pick_temperatures, self.blind_rate,
                                    self.confidence, left, self.enumerate_top)
        rank = {start[j]: r + 1 for r, j in enumerate(np.argsort(-s))}
        lo = {w: q for w, q in pi.items() if not board.is_revealed(w)}
        return (lo, rank) if lo else None

    def top_clues(self, ctx, sims, k: int):
        got = self.leftover_ranked(ctx.board, ctx.history, sims) if ctx.history else None
        if got is None:          # no unfinished clue: gbt_win_value's search
            return super(GbtSlipRecoverySpymaster, self).top_clues(ctx, sims, k)
        best_n, scores, margin = self._score_ranked(ctx.board, sims, *got)
        return self._first_stage._pick_top_clues(sims, ctx.board, best_n, scores, margin, k)

    def _score_ranked(self, board, sims, lo: dict[str, float], rank: dict[str, int]):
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
        pi_by_slot: dict[int, np.ndarray] = {}
        for j, w in enumerate(words):
            if lo.get(w, 0.0) > 0.0:
                pi_by_slot.setdefault(rank_slot(rank.get(w, 6)), np.zeros(len(words)))[j] = lo[w]
        scores = np.where(np.isfinite(scores), scores - 10.0, scores).astype(scores.dtype)
        best_n = best_n.copy()
        V, T = self.value.V, self.pick_temperatures
        for t, ci in enumerate(top.tolist()):
            v = [base[t, m] + ranked_correction(S[t], n_own, m + 1, roles, pi_by_slot, V, T) for m in range(K)]
            m = int(np.argmax(v))
            scores[ci], best_n[ci] = v[m], m + 1
        return best_n, scores, margin
