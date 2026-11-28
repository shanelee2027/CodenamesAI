"""gbt_win_value that looks one move ahead: what does the opponent do on the
board our clue leaves? (docs/versions/gbt_reply_lookahead.md)

**Why.** gbt_win_value values the position after our turn by V(a, b), the
same for every board with that score. But which words our clue removes
changes what the opponent can do next. Our unrevealed words are its danger
words: if our "Nile" is still up, its "river" clue is risky; if our clue gets
Nile found, we have unlocked its river cluster. Leaving a word up can be
worth something, and V cannot see it. This is reply_lookahead_listener's
idea (docs/versions/reply_lookahead_listener.md) on the GBT spymaster.

**The lookahead,** on top of gbt_win_value's search:
1. The search ranks clues by W(c, k) as before. The best `top_clues` clues
   are scored at every number, and the best `candidates` (clue, number)
   pairs go on.
2. Each pair's turn is enumerated under the GBT with its per-pick
   temperatures (pick j from softmax(s / tau_j) over the words left,
   stopping at the first word that is not ours or after the number): which
   own words are found and which word ends the turn. Each outcome is an
   after-board.
3. On each probable after-board (P >= `min_outcome`, at most `max_outcomes`
   per pair) the opponent's best reply is worked out: the opponent is taken
   to be gbt_win_value itself, so it plays the clue and number with the
   highest W from its side. Our value there is 1 - that W, minus the
   lookahead's mean offset from V at that score
   (scripts/data/build_gbt_reply_offset.py), so that V sets the level at each
   score and the lookahead only how this board differs from it. Outcomes
   that end the game, and the improbable ones, keep V's value. A pair's
   value is its W plus P(outcome) x (lookahead value - V's value) summed
   over the probable outcomes.
4. The pair with the highest value is played.

**The opponent's reply, approximated cheaply.** Its search (gbt_win_value's,
same shortlist) runs once per move, on the current board from its side. Its
best `opponent_clues` clues are kept, with the GBT's score for every word.
On an after-board the revealed words are dropped from those scores, and its
W is recomputed for those clues at every number; the reply is the best of
them. What this ignores:
- features that depend on the whole board (a word's rank among those left,
  the candidate count) shift a little when words are revealed;
- a clue outside its current top `opponent_clues` cannot become its reply.
On the old pipeline the same approximation chose as exact replies did at 95%
of positions (docs/versions/reply_lookahead_listener.md).

**Parameters:** gbt_win_value's, plus `top_clues`, `candidates`,
`opponent_clues`, `min_outcome`, `max_outcomes`, `reply_offset_path` ("" for
no offset, which is how the offset table is built).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from codenames.board import Board, OpponentBoardView, clue_number_cap
from codenames.game import Role
from codenames.similarity import DEFAULT_CACHE_DIR
from codenames.spymasters.gbt_win_value import GbtWinValueSpymaster
from codenames.spymasters.reply_lookahead_listener import other_side

OFFSET = "reply_offset_gbt.npz"
PRUNE = 1e-4            # enumeration branches below this probability are left to V


def tempered_turn_outcomes(s: np.ndarray, n_own: int, k: int, temperatures: tuple[float, ...],
                           prune: float = PRUNE) -> dict[tuple, float]:
    """A turn under Plackett-Luce with a temperature per pick, on scores `s`
    (own words first): pick j is drawn from softmax(s / tau_j) over the words
    left, and the turn ends after k own words, or at the first word that is
    not ours. Returns {(own words found, ending word index or None): P}.
    Branches below `prune` are dropped, so the values sum to a little under 1."""
    s = np.asarray(s, dtype=np.float64)
    out: dict[tuple, float] = {}

    def rec(left: np.ndarray, found: tuple, p: float) -> None:
        tau = temperatures[min(len(found) + 1, len(temperatures)) - 1]
        idx = np.flatnonzero(left)
        z = s[idx] / tau
        e = np.exp(z - z.max())
        q = p * e / e.sum()
        for i, qi in zip(idx.tolist(), q.tolist()):
            if qi < prune:
                continue
            if i < n_own:
                f = found + (i,)
                if len(f) == k or len(f) == n_own:
                    key = (frozenset(f), None)
                    out[key] = out.get(key, 0.0) + qi
                else:
                    nxt = left.copy()
                    nxt[i] = False
                    rec(nxt, f, qi)
            else:
                key = (frozenset(found), i)
                out[key] = out.get(key, 0.0) + qi

    rec(np.ones(len(s), dtype=bool), (), 1.0)
    return out


def board_words(view) -> tuple[list[str], int, list[Role]]:
    """(unrevealed words own first, then neutral, opponent, assassin; how many
    are own; the roles of the rest), the search's column order."""
    own = view.words_by_role(Role.OWN, unrevealed_only=True)
    bad = {r: view.words_by_role(r, unrevealed_only=True) for r in (Role.NEUTRAL, Role.OPPONENT, Role.ASSASSIN)}
    words = own + bad[Role.NEUTRAL] + bad[Role.OPPONENT] + bad[Role.ASSASSIN]
    roles = [r for r in (Role.NEUTRAL, Role.OPPONENT, Role.ASSASSIN) for _ in bad[r]]
    return words, len(own), roles


class GbtReplyLookaheadSpymaster(GbtWinValueSpymaster):
    def __init__(self, *args, cache_dir: Path = DEFAULT_CACHE_DIR, top_clues: int = 8, candidates: int = 6,
                 opponent_clues: int = 30, min_outcome: float = 0.01, max_outcomes: int = 12,
                 reply_offset_path: Path | str | None = None, **kwargs):
        super().__init__(*args, cache_dir=cache_dir, **kwargs)
        self.n_top_clues, self.n_candidates, self.opponent_clues = top_clues, candidates, opponent_clues
        self.min_outcome, self.max_outcomes = min_outcome, max_outcomes
        if reply_offset_path == "":
            self.offset = np.zeros_like(self.value.V)
        else:
            self.offset = np.load(Path(reply_offset_path) if reply_offset_path else Path(cache_dir) / OFFSET)["offset"]

    @classmethod
    def model_files(cls, params: dict) -> list[Path]:
        cache_dir = Path(params.get("cache_dir", DEFAULT_CACHE_DIR))
        files = super().model_files(params)
        if params.get("reply_offset_path") != "":
            files.append(Path(params.get("reply_offset_path") or cache_dir / OFFSET))
        return files

    def _scores(self, clues: list[str], words: list[str], number: int, sims) -> tuple[list[int], np.ndarray]:
        """GBT scores, (rows that have features, (n, len(words)))."""
        rows, keep = [], []
        for j, c in enumerate(clues):
            f = self._listener_features(c, words, number, sims)
            if f is not None:
                rows.append(f)
                keep.append(j)
        if not rows:
            return [], np.zeros((0, len(words)))
        flat = self.bundle.booster.predict(np.vstack(rows), raw_score=True)
        return keep, np.asarray(flat, dtype=np.float64).reshape(len(keep), len(words))

    # -- the opponent's side -------------------------------------------------

    def _opponent(self, board, sims) -> dict | None:
        """The opponent's view of the current board, searched once with
        gbt_win_value's search (not this lookahead)."""
        view = other_side(board)
        words, n_own, roles = board_words(view)
        _, scores, _ = GbtWinValueSpymaster._score_all_clues(self, view, sims)
        finite = np.flatnonzero(np.isfinite(scores))
        if n_own == 0 or finite.size == 0:
            return None
        top = finite[np.argsort(-scores[finite])[: self.opponent_clues]]
        clues = [sims.clue_words[i] for i in top]
        keep, S = self._scores(clues, words, clue_number_cap(n_own, self.max_number), sims)
        if not keep:
            return None
        return {"words": words, "n_own": n_own, "roles": roles, "S": S, "clues": [clues[j] for j in keep]}

    def _reply(self, opp: dict, removed: frozenset) -> tuple[str | None, int, float]:
        """(the opponent's clue, its number, its W) once `removed` are revealed."""
        words, n_own = opp["words"], opp["n_own"]
        own_cols = [i for i in range(n_own) if words[i] not in removed]
        bad_cols = [i for i in range(n_own, len(words)) if words[i] not in removed]
        if not own_cols:
            return None, 0, 1.0
        roles = [opp["roles"][i - n_own] for i in bad_cols]
        K = clue_number_cap(len(own_cols), self.max_number)
        S = opp["S"]
        W, _ = self._clue_values(S[:, own_cols], S[:, bad_cols], roles, None, K, None)
        m, kk = np.unravel_index(int(np.argmax(W)), W.shape)
        return opp["clues"][m], int(kk) + 1, float(W[m, kk])

    # -- our side ------------------------------------------------------------

    def _outcome_gaps(self, s: np.ndarray, k: int, words: list[str], n_own: int, roles: list[Role],
                      opp: dict, cache: dict) -> list[tuple[float, int, int, float]]:
        """For each probable outcome of our turn that does not end the game:
        (P, opponent's words left, ours left, raw lookahead value - V's value)."""
        b = sum(r == Role.OPPONENT for r in roles)
        V = self.value.V
        outcomes = sorted(tempered_turn_outcomes(s, n_own, k, self.pick_temperatures).items(), key=lambda t: -t[1])
        out = []
        for (found, end), p in outcomes[: self.max_outcomes]:
            if p < self.min_outcome:
                break
            left = n_own - len(found)
            role = None if end is None else roles[end - n_own]
            if left == 0 or role == Role.ASSASSIN or (role == Role.OPPONENT and b == 1):
                continue                                     # the game is over: V's value is exact
            b_after = b - 1 if role == Role.OPPONENT else b
            removed = frozenset([words[i] for i in found] + ([] if end is None else [words[end]]))
            if removed not in cache:
                cache[removed] = self._reply(opp, removed)[2]
            out.append((p, b_after, left, (1.0 - cache[removed]) - (1.0 - V[b_after, left])))
        return out

    def _correction(self, s, k, words, n_own, roles, opp, cache) -> float:
        """Sum over the probable outcomes of P x (lookahead value - offset - V's value)."""
        return sum(p * (gap - self.offset[b_after, left])
                   for p, b_after, left, gap in self._outcome_gaps(s, k, words, n_own, roles, opp, cache))

    def _score_all_clues(self, board: Board | OpponentBoardView, sims):
        best_n, scores, margin = super()._score_all_clues(board, sims)
        words, n_own, roles = board_words(board)
        finite = np.flatnonzero(np.isfinite(scores))
        if n_own == 0 or finite.size == 0:
            return best_n, scores, margin
        K = clue_number_cap(n_own, self.max_number)
        top = finite[np.argsort(-scores[finite])[: self.n_top_clues]]
        keep, S = self._scores([sims.clue_words[i] for i in top], words, K, sims)
        opp = self._opponent(board, sims)
        if not keep or opp is None:
            return best_n, scores, margin
        top = top[keep]
        base, _ = self._clue_values(S[:, :n_own], S[:, n_own:], roles, None, K, None, words=words)   # (T, K)
        order = np.argsort(-base, axis=None)[: self.n_candidates]
        cache: dict = {}
        best: dict[int, tuple[float, int]] = {}
        for flat in order.tolist():
            t, m = divmod(flat, base.shape[1])
            v = base[t, m] + self._correction(S[t], m + 1, words, n_own, roles, opp, cache)
            ci = int(top[t])
            if ci not in best or v > best[ci][0]:
                best[ci] = (v, m + 1)
        # Only the evaluated pairs compete: everything else drops below them,
        # keeping its order (win probabilities are within [0, 1]).
        scores = np.where(np.isfinite(scores), scores - 10.0, scores).astype(scores.dtype)
        best_n = best_n.copy()
        for ci, (v, k) in best.items():
            scores[ci], best_n[ci] = v, k
        return best_n, scores, margin
