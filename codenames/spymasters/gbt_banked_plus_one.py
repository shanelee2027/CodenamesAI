"""gbt_clear_spot_plus_one for a guesser that banks every word it would go
back for, and a W that values the bank left after the turn
(docs/versions/gbt_banked_plus_one.md).

**Why.** The +1 models so far value a clue only by what this turn and the
+1 do. A clue whose top word is neutral but whose next words are clearly
ours is worth little to them: the guesser takes the neutral word and the
turn ends. With a banking guesser (`clearplusone:bank:...`,
codenames/game.py "The bank") those clear words are kept and taken one per
turn later, so the clue still pays.

**The bank as the spymaster sees it.** For each of our past turns that left
its clue unfinished, the clear-set posterior of that turn's picks
(`clear_posterior`) gives each word left unrevealed a probability of being
banked; across clues beta_w = 1 - prod(1 - P). The guesser takes the banked
word ranked best for its own clue (GBT rank, ties to the most recent clue),
so P(w is this turn's +1) = beta_w times the probability that no better
word is banked, and in that case the words above w are not in the bank.

**W.** For each number k, the turn is enumerated with this turn's +1 word
fixed (each possible word, and none) at its rank's slot, as in
gbt_blind_spot_ranked_plus_one. Each way the turn can end is valued with
1 - V(b, a) plus D(a, b, mo, mw) from cache/bank_value.npz
(scripts/data/build_bank_value.py): the win probability a bank of mo own
and mw wrong words adds, with mo, mw the expected counts left after the
turn. These include, when the turn ends on a wrong word with the clue
unfinished, each unrevealed word j of this clue, banked with probability
sigmoid(a s_j + b) (the clear-set prior). D is linearly interpolated at the
fractional counts. What all this adds is that value minus the same
enumeration with no +1 and no bank, added to gbt_win_value's exact W, so
pruning cancels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from codenames.board import Role, clue_number_cap
from codenames.guessers.clear_plus_one import rank_slot
from codenames.spymasters.gbt_clear_spot_plus_one import CLEAR_A, CLEAR_B, GbtClearSpotPlusOneSpymaster, clear_posterior
from codenames.spymasters.gbt_reply_lookahead import PRUNE, board_words
from codenames.spymasters.gbt_slip_recovery import gbt_scores

ROOT = Path(__file__).resolve().parents[2]


def interp_bank(D: np.ndarray, a: int, b: int, mo: float, mw: float) -> float:
    """D(a, b, mo, mw), linear in mo and mw between the table's integers."""
    mo = min(max(mo, 0.0), float(min(a, D.shape[2] - 1)))
    mw = min(max(mw, 0.0), float(D.shape[3] - 1))
    o0, w0 = int(mo), int(mw)
    o1, w1 = min(o0 + 1, D.shape[2] - 1), min(w0 + 1, D.shape[3] - 1)
    fo, fw = mo - o0, mw - w0
    return float((1 - fo) * (1 - fw) * D[a, b, o0, w0] + fo * (1 - fw) * D[a, b, o1, w0]
                 + (1 - fo) * fw * D[a, b, o0, w1] + fo * fw * D[a, b, o1, w1])


def bank_turn_value(s: np.ndarray, n_own: int, k: int, roles: list[Role], V: np.ndarray, temperatures,
                    plus: int | None, slot: int | None, beta: np.ndarray, c_new: np.ndarray,
                    D: np.ndarray | None, prune: float = PRUNE) -> float:
    """Our win probability after the turn: clue scores `s` (own words first),
    number k, this turn's +1 the word `plus` (or none) after `slot` picks
    (at the end of a clean turn when slot is None or >= k). `beta`: each
    word's chance of being in the bank besides `plus`; `c_new`: each word's
    chance of being banked for this clue if the turn ends with it unfinished.
    D None: no bank term."""
    role = [Role.OWN] * n_own + list(roles)
    own = np.array([r == Role.OWN for r in role])
    b0 = sum(r == Role.OPPONENT for r in roles)
    in_slot = plus is not None and slot is not None and slot < k

    def val(a: int, b: int, left: np.ndarray, unfinished: bool) -> float:
        if a == 0:
            return 1.0
        if b == 0:
            return 0.0
        v = 1.0 - float(V[b, a])
        if D is None:
            return v
        bank = np.where(left, beta, 0.0)
        if plus is not None and left[plus]:
            bank[plus] = 1.0
        if unfinished:
            bank = 1.0 - (1.0 - bank) * (1.0 - np.where(left, c_new, 0.0))
        return v + interp_bank(D, a, b, float(bank[own].sum()), float(bank[~own].sum()))

    def end_wrong(i: int, a: int, b: int, left: np.ndarray, p: float, unfinished: bool) -> float:
        r = role[i]
        if r == Role.ASSASSIN:
            return 0.0
        nxt = left.copy()
        nxt[i] = False
        return p * val(a, b - (r == Role.OPPONENT), nxt, unfinished)

    def take_plus(left, found, a, b, p, then_found_k: bool) -> float:
        """The +1 is taken (word `plus`, still on the board)."""
        nxt = left.copy()
        nxt[plus] = False
        if role[plus] != Role.OWN:
            return end_wrong(plus, a, b, left, p, not then_found_k)
        if a - 1 == 0:
            return p
        if then_found_k:
            return p * val(a - 1, b, nxt, False)
        return picks(nxt, found, a - 1, b, p, True)

    def picks(left: np.ndarray, found: int, a: int, b: int, p: float, plus_done: bool) -> float:
        if in_slot and not plus_done and found == slot:
            if not left[plus]:
                return picks(left, found, a, b, p, True)
            return take_plus(left, found, a, b, p, False)
        if found == k:
            if plus is not None and not plus_done and left[plus]:
                return take_plus(left, found, a, b, p, True)
            return p * val(a, b, left, False)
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
                out += end_wrong(i, a, b, left, qi, True)
            elif a - 1 == 0:
                out += qi
            else:
                nxt = left.copy()
                nxt[i] = False
                out += picks(nxt, found + 1, a - 1, b, qi, plus_done)
        return out

    return picks(np.ones(len(s), dtype=bool), 0, n_own, b0, 1.0, False)


class GbtBankedPlusOneSpymaster(GbtClearSpotPlusOneSpymaster):
    """gbt_clear_spot_plus_one for a banking guesser, with the bank valued in W."""

    def __init__(self, *args, bank_value_path: str = "cache/bank_value.npz", **kwargs):
        super().__init__(*args, **kwargs)
        self.bank_D = np.load(ROOT / bank_value_path)["D"]

    def bank_estimate(self, board, history, sims) -> list[tuple[str, float, int]]:
        """[(word, P(banked), its best GBT rank for a clue it is banked for)],
        in the guesser's order of preference (rank, then the most recent)."""
        entries: dict[str, list] = {}
        for i, t in enumerate(history):
            if not t.ours:
                continue
            got = self._turn_detail(board, history, i, sims)
            if got is None:
                continue
            start, s, picked, left, _ = got
            w, sets = clear_posterior(s, picked, self.pick_temperatures, self.clear_a, self.clear_b,
                                      self.enumerate_top)
            rank = {start[j]: r + 1 for r, j in enumerate(np.argsort(-s))}
            for j in left:
                word = start[j]
                if board.is_revealed(word):
                    continue
                p = float(sum(wt for wt, cl in zip(w, sets) if j in cl))
                if p <= 0.0:
                    continue
                e = entries.setdefault(word, [0.0, 99, -1])
                e[0] = 1.0 - (1.0 - e[0]) * (1.0 - p)
                if rank[word] <= e[1]:
                    e[1], e[2] = rank[word], i
        order = sorted(entries, key=lambda wd: (entries[wd][1], -entries[wd][2]))
        return [(wd, entries[wd][0], entries[wd][1]) for wd in order]

    def top_clues(self, ctx, sims, k: int):
        bank = self.bank_estimate(ctx.board, ctx.history, sims) if ctx.history else []
        best_n, scores, margin = self._score_banked(ctx.board, sims, bank)
        return self._first_stage._pick_top_clues(sims, ctx.board, best_n, scores, margin, k)

    def _score_banked(self, board, sims, bank: list[tuple[str, float, int]]):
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
        index = {w: j for j, w in enumerate(words)}
        # This turn's +1: (board index or None, slot, P, beta of the rest given it).
        branches, none_p = [], 1.0
        beta_all = np.zeros(len(words))
        for wd, p, _ in bank:
            beta_all[index[wd]] = p
        for n, (wd, p, r) in enumerate(bank):
            given = beta_all.copy()
            for wd2, _, _ in bank[: n + 1]:
                given[index[wd2]] = 0.0          # better-ranked words are not banked; w itself is fixed
            branches.append((index[wd], rank_slot(r), none_p * p, given))
            none_p *= 1.0 - p
        branches.append((None, None, none_p, np.zeros(len(words))))
        scores = np.where(np.isfinite(scores), scores - 10.0, scores).astype(scores.dtype)
        best_n = best_n.copy()
        V, T, D = self.value.V, self.pick_temperatures, self.bank_D
        for t, ci in enumerate(top.tolist()):
            c_new = 1.0 / (1.0 + np.exp(-(self.clear_a * S[t] + self.clear_b)))
            v = []
            for m in range(K):
                kk = m + 1
                plain = bank_turn_value(S[t], n_own, kk, roles, V, T, None, None, beta_all, c_new, None)
                full = sum(q * bank_turn_value(S[t], n_own, kk, roles, V, T, j, sl, given, c_new, D)
                           for j, sl, q, given in branches if q > 1e-6)
                v.append(base[t, m] + full - plain)
            m = int(np.argmax(v))
            scores[ci], best_n[ci] = v[m], m + 1
        return best_n, scores, margin
