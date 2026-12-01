"""A guesser that sometimes clicks carelessly, and knows when it did
(docs/versions/gbt_slip_recovery.md).

**Why.** Every wrong guess an LLM guesser makes is a word it believed: in
the terms of the human-error literature, a mistake, never a slip (Norman
1981; Reason 1990). Human guessers also slip. They scan the board from the
top left, click the first word that seems to fit without weighing the rest
(satisficing, Simon 1956), and see right after which word was meant. The
rules' extra guess (+1) is how a team recovers that word. An LLM guesser
never needs it, so a spymaster that plans for it cannot be tested with one.
This wrapper adds the slip, and the realisation, around any guesser.

**A turn.** The base guesser ranks the board for the clue as usual: its
careful ranking. Pick i (0-based) is then:
- with probability `slip_rate`, a scan click: of the first
  `number + extra - i` words of the careful ranking not yet picked (the
  plausible ones), the one that comes first in board order;
- otherwise the careful pick, the first word of the careful ranking not yet
  picked.
A scan click that lands on the careful pick is not a slip. The draws are
seeded by the board, clue and number, so a rerun repeats them.

**The realisation and the +1** are the game loop's (codenames/game.py): when
a slip ends the turn on a word that is not the team's, the guesser remembers
the top unrevealed word of its careful ranking, and takes it as the extra
guess at the end of its team's next turn if that turn ends clean. A wrong
guess that was the careful pick is a mistake: nothing is remembered.

The base guesser's prompt and calls are unchanged: the careful ranking is
the one it returns anyway, so no call is added.
"""

from __future__ import annotations

import random

from codenames.guessers.base import STOP, Guesser
from codenames.similarity import SimilarityTensor


class SlipGuesser(Guesser):
    recovers_slips = True

    def __init__(self, base: Guesser, slip_rate: float, extra: int = 2, recover: bool = True):
        if not 0.0 <= slip_rate <= 1.0:
            raise ValueError(f"slip_rate must be in [0, 1], got {slip_rate}")
        self.base = base
        self.slip_rate = float(slip_rate)
        self.extra = int(extra)
        self.recover = bool(recover)        # False: slips the same way, never goes back with the +1

    def score_candidates(self, clue: str, candidate_words: list[str], sims: SimilarityTensor) -> dict[str, float]:
        return self.base.score_candidates(clue, candidate_words, sims)

    def plan(self, clue: str, candidate_words: list[str], sims: SimilarityTensor,
             number: int | None = None) -> tuple[list[str], list[str], list[bool]]:
        """(the words tried, in order, at most `number`; the careful ranking;
        whether each tried word was a slip). `candidate_words` are in board
        order, which is the scan order."""
        careful = self.base.rank_candidates(clue, candidate_words, sims, number=number)
        n = max(1, int(number or 1))
        rng = random.Random("|".join(sorted(candidate_words)) + f"#{clue.lower()}#{n}")
        order = {w: j for j, w in enumerate(candidate_words)}
        tried: list[str] = []
        slipped: list[bool] = []
        for i in range(n):
            left = [w for w in careful if w not in tried]
            if not left:
                break
            if left[0] == STOP:
                tried.append(STOP)
                break
            pick = left[0]
            draw = rng.random()
            if draw < self.slip_rate:
                plausible = [w for w in left[: max(1, n + self.extra - i)] if w != STOP]
                scan = min(plausible, key=lambda w: order.get(w, len(order)))
                if scan != pick:
                    tried.append(scan)
                    slipped.append(True)
                    continue
            tried.append(pick)
            slipped.append(False)
        return tried, careful, slipped

    def rank_candidates(self, clue: str, candidate_words: list[str], sims: SimilarityTensor,
                        number: int | None = None) -> list[str]:
        tried, careful, _ = self.plan(clue, candidate_words, sims, number=number)
        return tried + [w for w in careful if w not in tried]

    def __repr__(self) -> str:
        return (f"SlipGuesser(base={self.base!r}, slip_rate={self.slip_rate}, extra={self.extra}, "
                f"recover={self.recover})")
