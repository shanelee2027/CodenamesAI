"""A guesser that goes back to an unfinished clue with the +1, when it is sure
of the word (docs/versions/gbt_confident_plus_one.md).

**Why.** When a turn ends on a wrong guess, the clue is unfinished: the
guesser still has a next word for it. A human takes that word with the extra
guess (+1) on the next turn, but only when one word clearly stands out. The
simulated guesser (codenames/guessers/listener_sample.py) never looks back,
and neither do the LLM guessers in practice (docs/log.md, the clue-history
probes), so a spymaster that plans for the +1 cannot be tested with them.

**The rule.** When a turn ends on a word that is not the team's, take the
clue's scores over the board at the start of the turn (the base guesser's
`scores`, the GBT's for `sim:fresh_split`), and the softmax at temperature 1
over the words still unrevealed. If the top word's probability is at least
`confidence`, draw a word from that softmax and remember it (seeded by the
clue, the board and the guesser's seed, so a rerun repeats it). The game
loop (codenames/game.py) guesses it as the +1 at the end of the team's next
turn, if that turn ends clean and the word is still unrevealed. The memory
lasts one turn.

gbt_confident_plus_one uses the same rule and the same scores, so against
this guesser its model of the memory is exact. Ranking and guessing are the
base guesser's, unchanged.
"""

from __future__ import annotations

import zlib

import numpy as np

from codenames.guessers.base import Guesser
from codenames.similarity import SimilarityTensor


class ConfidentPlusOneGuesser(Guesser):
    def __init__(self, base: Guesser, confidence: float = 0.5):
        if not hasattr(base, "scores"):
            raise ValueError("the base guesser must expose scores() (a sim: guesser)")
        self.base = base
        self.confidence = float(confidence)

    def score_candidates(self, clue: str, candidate_words: list[str], sims: SimilarityTensor) -> dict[str, float]:
        return self.base.score_candidates(clue, candidate_words, sims)

    def rank_candidates(self, clue: str, candidate_words: list[str], sims: SimilarityTensor,
                        number: int | None = None) -> list[str]:
        return self.base.rank_candidates(clue, candidate_words, sims, number=number)

    def remember_after_miss(self, clue: str, candidate_words: list[str], left: list[str],
                            sims: SimilarityTensor, number: int) -> str | None:
        """The word to take with the +1 next turn, or None. `candidate_words`:
        the board at the start of the turn, in board order; `left`: those
        still unrevealed."""
        from codenames.spymasters.gbt_confident_plus_one import plus_one_draw

        s = self.base.scores(clue, list(candidate_words), sims, max(1, int(number)))
        if s is None:
            return None
        left_set = set(left)
        keep = [j for j, w in enumerate(candidate_words) if w in left_set]
        draw = plus_one_draw(s[keep], [candidate_words[j] for j in keep], self.confidence)
        if draw is None:
            return None
        words = sorted(draw)
        rng = np.random.default_rng([getattr(self.base, "seed", 0), zlib.crc32(clue.lower().encode()),
                                     zlib.crc32("|".join(sorted(w.lower() for w in candidate_words)).encode()),
                                     int(number), 1])
        p = np.array([draw[w] for w in words])
        return words[int(rng.choice(len(words), p=p / p.sum()))]

    def __repr__(self) -> str:
        return f"ConfidentPlusOneGuesser(base={self.base!r}, confidence={self.confidence})"
