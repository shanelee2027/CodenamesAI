"""gbt_win_value with an endgame convention: clue fewer words and guess the
last one at random (docs/versions/gbt_endgame_guess.md).

**Why.** With 3 own words left against the opponent's 1, a clue that links
all 3 may be hopeless while one that links 2 is easy. If the turn stops after
the 2, the opponent will very likely find its last word and win. So a team
can agree that in this position the guesser, having found the clued words,
takes one more guess at random among the words left: about a 1 in 8 chance
to win now, which can beat the chance of finding all 3 from one clue.

**The convention** (codenames/game.py, `endgame_random_guess`): when the
opponent has exactly one word left and the guesser has found every word the
clue announced with own words still to find, one more word is revealed,
drawn uniformly from the unrevealed words. The LLM guesser is not asked and
its prompt is unchanged.

**The spymaster** knows the convention, so its W(c, k) changes in that
position only (opponent at 1 word), for k below our words left. In
gbt_win_value, finding all k and stopping is worth s = 1 - V(1, a - k). Here
the random guess follows, over the n = (a - k) + (non-own words left)
unrevealed words:
- one of ours, P = (a - k) / n: we win if it was the last (a - k = 1), else
  the turn ends with one fewer left, 1 - V(1, a - k - 1);
- a neutral, P = neutrals / n: the turn ends as before, s;
- the opponent's last word or the assassin: we lose, 0.
So W(c, k) gains P(all k found) x (that expectation - s). Everything else is
gbt_win_value's: the same search, guesser model and V.
"""

from __future__ import annotations

import numpy as np

from codenames.board import Role
from codenames.spymasters.gbt_win_value import GbtWinValueSpymaster


class GbtEndgameGuessSpymaster(GbtWinValueSpymaster):
    endgame_random_guess = True

    def _clue_values(self, s_own, s_bad, roles, costs, max_k, s_out, words=None):
        values, unit = super()._clue_values(s_own, s_bad, roles, costs, max_k, s_out, words=words)
        n_opp = sum(r == Role.OPPONENT for r in roles)
        a = np.asarray(s_own).shape[1]
        if n_opp != 1 or a < 2:
            return values, unit
        gain, _ = self._gain_and_penalty(np.asarray(s_own, dtype=np.float64), np.asarray(s_bad, dtype=np.float64),
                                         np.zeros(len(roles)), max_k, s_out, words=words)
        gain = np.asarray(gain, dtype=np.float64)
        # P(all k own words found) = gain[k] - gain[k-1], column k - 1.
        reach = np.diff(np.concatenate([np.zeros((gain.shape[0], 1)), gain], 1), axis=1)
        return values + reach * self.random_guess_gain(roles, a, max_k)[None, :], unit

    def random_guess_gain(self, roles, a: int, max_k: int) -> np.ndarray:
        """(max_k,): what the random guess adds to finding all k and stopping,
        k = 1..max_k (0 at k = a, where nothing is left to guess)."""
        V = self.value.V
        n_bad = len(roles)
        n_neu = sum(r == Role.NEUTRAL for r in roles)
        out = np.zeros(max_k)
        for k in range(1, min(max_k, a - 1) + 1):
            left = a - k
            n = left + n_bad
            s = 1.0 - V[1, left]
            own = 1.0 if left == 1 else 1.0 - V[1, left - 1]
            out[k - 1] = (left / n) * own + (n_neu / n) * s - s
        return out
