"""A simulated guesser with blind spots, which goes back to an unfinished clue
with the +1 when it is sure of a word it sees
(docs/versions/gbt_blind_spot_plus_one.md).

**Blind spots.** For each clue (and board), each word is, independently, a
blind spot with probability `blind_rate`: the guesser does not connect it to
that clue. The draw is seeded by the guesser's seed, the clue and the board,
so the same clue on the same board has the same blind spots. The guesser
picks as the base guesser does (the GBT's scores over the whole board, pick
j from a softmax at the fitted temperature tau_j) but only among the words it
sees; blind words come last, after every word it sees. A blind spot for one
clue is an ordinary word for the next.

**The +1.** When a turn ends on a word that is not the team's, the rule is
gbt_confident_plus_one's over the words it sees: the softmax at temperature
1 over the clue's words still unrevealed and not blind; if the top
probability reaches `confidence`, it draws a word from that softmax and
takes it as the +1 at the end of its next clean turn (codenames/game.py).

gbt_blind_spot_plus_one infers the blind spots from the picks, with the same
rate, scores and rule; it cannot see them.
"""

from __future__ import annotations

import zlib

import numpy as np

from codenames.guessers.base import Guesser
from codenames.similarity import SimilarityTensor


class BlindSpotGuesser(Guesser):
    def __init__(self, base: Guesser, blind_rate: float = 0.2, confidence: float = 0.5):
        if not hasattr(base, "scores") or getattr(base, "pick_temperatures", None) is None:
            raise ValueError("the base guesser must be a sim: guesser with pick temperatures (sim:fresh_split)")
        if not 0.0 <= blind_rate < 1.0:
            raise ValueError("blind_rate must be in [0, 1)")
        self.base = base
        self.blind_rate = float(blind_rate)
        self.confidence = float(confidence)

    def _key(self, clue: str, words: list[str]) -> list[int]:
        return [getattr(self.base, "seed", 0), zlib.crc32(clue.lower().encode()),
                zlib.crc32("|".join(sorted(w.lower() for w in words)).encode())]

    def blind_spots(self, clue: str, candidate_words: list[str]) -> set[str]:
        """The words this guesser does not connect to `clue` on this board."""
        rng = np.random.default_rng(self._key(clue, candidate_words) + [2])
        u = rng.random(len(candidate_words))
        return {w for w, x in zip(sorted(candidate_words, key=str.lower), u) if x < self.blind_rate}

    def score_candidates(self, clue: str, candidate_words: list[str], sims: SimilarityTensor) -> dict[str, float]:
        return self.base.score_candidates(clue, candidate_words, sims)

    def rank_candidates(self, clue: str, candidate_words: list[str], sims: SimilarityTensor,
                        number: int | None = None) -> list[str]:
        words = list(candidate_words)
        n = len(words)
        k = max(1, int(number or 1))
        rng = np.random.default_rng(self._key(clue, words) + [k])
        s = self.base.scores(clue, words, sims, k)
        if s is None:
            return [words[i] for i in rng.permutation(n)]
        blind = self.blind_spots(clue, words)
        sees = np.array([w not in blind for w in words])
        left = sees.copy()
        temps = self.base.pick_temperatures
        order: list[int] = []
        for step in range(1, min(k, int(sees.sum())) + 1):
            z = np.where(left, s / temps[min(step, len(temps)) - 1], -np.inf)
            p = np.exp(z - z.max())
            p /= p.sum()
            i = int(rng.choice(n, p=p))
            order.append(i)
            left[i] = False
        rest = [i for i in np.argsort(-s) if left[i]] + [i for i in np.argsort(-s) if not sees[i]]
        return [words[i] for i in order + rest]

    def remember_after_miss(self, clue: str, candidate_words: list[str], left: list[str],
                            sims: SimilarityTensor, number: int) -> str | None:
        """The word to take with the +1 next turn, or None. `candidate_words`:
        the board at the start of the turn; `left`: those still unrevealed."""
        from codenames.spymasters.gbt_confident_plus_one import plus_one_draw

        s = self.base.scores(clue, list(candidate_words), sims, max(1, int(number)))
        if s is None:
            return None
        blind = self.blind_spots(clue, list(candidate_words))
        ok = set(left) - blind
        keep = [j for j, w in enumerate(candidate_words) if w in ok]
        draw = plus_one_draw(s[keep], [candidate_words[j] for j in keep], self.confidence)
        if draw is None:
            return None
        words = sorted(draw)
        rng = np.random.default_rng(self._key(clue, list(candidate_words)) + [int(number), 1])
        p = np.array([draw[w] for w in words])
        return words[int(rng.choice(len(words), p=p / p.sum()))]

    def __repr__(self) -> str:
        return (f"BlindSpotGuesser(base={self.base!r}, blind_rate={self.blind_rate}, "
                f"confidence={self.confidence})")
