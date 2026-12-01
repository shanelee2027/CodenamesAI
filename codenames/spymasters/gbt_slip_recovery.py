"""gbt_win_value that plans for its guesser's +1 after a slip
(docs/versions/gbt_slip_recovery.md).

**Why.** A guesser who clicks carelessly (a slip, codenames/guessers/slip.py)
sees right after which word was meant, and can take it with the extra guess
(+1) at the end of the next turn. gbt_win_value does not know this: to it a
leftover word is like any unfound word, and often still the easiest to clue,
so it clues it again and spends a turn's capacity on a word the guesser
already knows. This model counts the +1 in W, so it can leave the leftover to
the +1 and clue other words.

**Was the last wrong guess a slip?** The spymaster sees the game, not the
guesser's mind. When our previous turn ended on a wrong word w at pick J
(and w was not itself a +1), Bayes gives the chance it was a slip:

    P(slip | w) = e * S(w) / ((1 - e) * C(w) + e * T(w))

with e the guesser's slip rate (`slip_rate`, known to the spymaster) and,
under the GBT's model of the guesser at pick J (Plackett-Luce on the old
clue's scores over the board then, temperature tau_J):
- C(w): P(w is the careful pick), the softmax;
- T(w): P(a scan click lands on w) = P(w among the m plausible words) / m,
  m = number + 2 - (J - 1), since board order is unrelated to the scores
  and each plausible word is equally likely to come first;
- S(w): the same with w not the careful pick (else it is no slip).
Given a slip, the word remembered is the careful ranking's top word, which is
then not w. Both come from one set of sampled rankings (Gumbel-top-m),
seeded by the position. Words the opponent has revealed since cannot be
taken.

**W with the +1.** For a clue and number k, every turn that finds all k with
own words left (not a win) now ends with the +1 on the remembered word w',
with probability q x P(w') and only if w' was not found in the turn:
- ours: one word further ahead, 1 - V(b, a - k - 1), or a win if it was
  the last;
- neutral: as before, 1 - V(b, a - k);
- the opponent's: 1 - V(b - 1, a - k), or a loss if it was their last;
- the assassin: a loss.
"Not found in the turn" needs the found set, so the turn is enumerated
exactly under the temperatures (tempered_turn_outcomes), for the search's
best `top_clues` clues at every number; the others drop below them, as in
gbt_reply_lookahead. With no leftover (most turns) the model is exactly
gbt_win_value.
"""

from __future__ import annotations

import zlib

import numpy as np

from codenames.board import Role, clue_number_cap
from codenames.spymasters.base import PastTurn, TurnContext
from codenames.spymasters.gbt_reply_lookahead import board_words, tempered_turn_outcomes
from codenames.spymasters.gbt_win_value import GbtWinValueSpymaster


def gbt_scores(sm, clues: list[str], words: list[str], number: int, sims) -> tuple[list[int], np.ndarray]:
    """(rows of `clues` that have features, their GBT scores (n, len(words)))."""
    rows, keep = [], []
    for j, c in enumerate(clues):
        f = sm._listener_features(c, words, number, sims)
        if f is not None:
            rows.append(f)
            keep.append(j)
    if not rows:
        return [], np.zeros((0, len(words)))
    flat = sm.bundle.booster.predict(np.vstack(rows), raw_score=True)
    return keep, np.asarray(flat, dtype=np.float64).reshape(len(keep), len(words))


def plus_one_correction(s: np.ndarray, n_own: int, k: int, roles: list[Role], pi: np.ndarray,
                        V: np.ndarray, temperatures: tuple[float, ...]) -> float:
    """What the +1 adds to W(c, k): over the turns that find all k own words
    with own words left, P(turn) x sum over w not found of pi[w] x (value
    after the +1 on w - value without it). `s` and `pi` are over the board's
    words, own first; `roles` are the rest's."""
    a = n_own
    b = sum(r == Role.OPPONENT for r in roles)
    if k >= a or not pi.any():
        return 0.0
    left = a - k
    v0 = 1.0 - V[b, left]
    delta = np.zeros(len(s))
    delta[:n_own] = (1.0 if left == 1 else 1.0 - V[b, left - 1]) - v0
    for j, r in enumerate(roles):
        if r == Role.OPPONENT:
            delta[n_own + j] = (0.0 if b == 1 else 1.0 - V[b - 1, left]) - v0
        elif r == Role.ASSASSIN:
            delta[n_own + j] = -v0
    gain = pi * delta
    total = float(gain.sum())
    out = 0.0
    for (found, end), p in tempered_turn_outcomes(s, n_own, k, temperatures).items():
        if end is None and len(found) == k:
            out += p * (total - sum(gain[i] for i in found))
    return out


class GbtSlipRecoverySpymaster(GbtWinValueSpymaster):
    uses_history = True

    def __init__(self, *args, slip_rate: float = 0.2, slip_extra: int = 2, top_clues: int = 30,
                 samples: int = 4000, **kwargs):
        super().__init__(*args, **kwargs)
        self.slip_rate = float(slip_rate)
        self.slip_extra = int(slip_extra)
        self.n_top_clues = int(top_clues)
        self.samples = int(samples)

    # -- the leftover --------------------------------------------------------

    def leftover(self, board, history: tuple[PastTurn, ...], sims) -> dict[str, float] | None:
        """{word: P(our guesser takes it as the +1 this turn, if the turn
        ends clean)} over the unrevealed words, or None."""
        if self.slip_rate <= 0.0:
            return None
        prev_i = next((i for i in range(len(history) - 1, -1, -1) if history[i].ours), None)
        if prev_i is None:
            return None
        prev = history[prev_i]
        guesses = [g for g in prev.guesses if g in board.words]
        if not guesses or len(guesses) > prev.number:      # nothing guessed, or the last was itself a +1
            return None
        wrong = guesses[-1]
        if board.role_of(wrong) not in (Role.NEUTRAL, Role.OPPONENT):
            return None
        J = len(guesses)
        since = [g for t in history[prev_i + 1:] for g in t.guesses if g in board.words]
        now = [w for w in board.words if not board.is_revealed(w)]
        then = now + [g for g in since if g not in now] + [wrong]
        keep, S = gbt_scores(self, [prev.clue], then, int(prev.number), sims)
        if not keep:
            return None
        tau = self.pick_temperatures[min(J, len(self.pick_temperatures)) - 1]
        z = S[0] / tau
        c = np.exp(z - z.max())
        c /= c.sum()
        iw = len(then) - 1
        m = max(1, min(len(then), int(prev.number) + self.slip_extra - (J - 1)))
        rng = np.random.default_rng(zlib.crc32(("|".join(sorted(then)) + "#" + prev.clue.lower()).encode()))
        noisy = z[None, :] + rng.gumbel(size=(self.samples, len(then)))
        order = np.argsort(-noisy, axis=1)
        rank_w = np.argmax(order == iw, axis=1)                  # 0-based rank of the wrong word
        in_m, top1 = rank_w < m, rank_w == 0
        e = self.slip_rate
        S_slip = float((in_m & ~top1).mean()) / m
        T_all = float(in_m.mean()) / m
        denom = (1.0 - e) * float(c[iw]) + e * T_all
        if denom <= 0.0 or S_slip <= 0.0:
            return None
        q = e * S_slip / denom
        slip_rows = in_m & ~top1
        heads = order[slip_rows, 0]
        counts = np.bincount(heads, minlength=len(then)) / heads.size
        pi = {then[i]: q * float(counts[i]) for i in range(len(now)) if counts[i] > 0}
        return pi if sum(pi.values()) > 1e-3 else None

    # -- the search ----------------------------------------------------------

    def top_clues(self, ctx: TurnContext, sims, k: int):
        lo = self.leftover(ctx.board, ctx.history, sims) if ctx.history else None
        if lo is None:
            return super().top_clues(ctx, sims, k)
        best_n, scores, margin = self._score_with_plus_one(ctx.board, sims, lo)
        return self._first_stage._pick_top_clues(sims, ctx.board, best_n, scores, margin, k)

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
        for t, ci in enumerate(top.tolist()):
            v = [base[t, m] + plus_one_correction(S[t], n_own, m + 1, roles, pi, self.value.V,
                                                  self.pick_temperatures) for m in range(K)]
            m = int(np.argmax(v))
            scores[ci], best_n[ci] = v[m], m + 1
        return best_n, scores, margin
