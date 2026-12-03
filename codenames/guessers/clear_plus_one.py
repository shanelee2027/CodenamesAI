"""An LLM guesser that goes back to an unfinished clue with the +1 when the
clue clearly points at a word it has not taken (docs/versions/gbt_blind_spot_plus_one.md).

**Why.** The paper's guesser (an LLM ranking every unrevealed word, the turn
taking the top k) never uses the +1, so a spymaster that plans for the +1
cannot be tested against it as it is. Telling the LLM the game's history
would change how it guesses every turn, not only whether it goes back. This
guesser keeps the paper's guesser for every turn and adds only the +1.

**The +1.** When a turn ends on a wrong word, the guesser is asked the
relatedness question for that clue (codenames/relatedness.py: the clue
without its number and the board at the start of the turn; which words does
the clue clearly point at). If some of those "guess" words are still
unrevealed, the +1 is the one ranked highest in the turn's own ranking (the
same cached call the turn used, so no new ranking is bought); else no +1.
The game takes it at the end of the next clean turn (codenames/game.py).
The ranking for a clue is fixed once the clue is read, as in the GBT's model
of the guesser, so the question is asked about the start-of-turn board and
nothing about the game since is shown to the LLM.

With `plus_one_after = s` the +1 is taken after the new clue's s-th pick
instead of at the end (codenames/game.py, "The +1 in a slot").

Only "guess" counts, not "stretch": the +1 is for a word the guesser is
sure of. One relatedness call per turn that ends on a wrong word, cached in
cache/llm_store.db under the inner guesser's identity.
"""

from __future__ import annotations

from pathlib import Path

from codenames.guessers.base import Guesser
from codenames.guessers.openai_compat import OpenAICompatGuesser
from codenames.relatedness import PROMPT_VERSION, RelatednessAsker, RelatednessStore
from codenames.similarity import SimilarityTensor


class ClearPlusOneGuesser(Guesser):
    def __init__(self, inner: OpenAICompatGuesser, db_path: str | Path, version: str = PROMPT_VERSION,
                 plus_one_after: int | None = None):
        if inner.allow_stop:
            raise ValueError("the inner guesser must be the plain ranking guesser (no STOP)")
        self.inner, self.version = inner, version
        self.plus_one_after = plus_one_after
        self.asker = RelatednessAsker(inner, RelatednessStore(Path(db_path)), version)

    @property
    def cache_model_id(self) -> str:
        return self.inner.cache_model_id

    def score_candidates(self, clue: str, candidate_words: list[str], sims: SimilarityTensor) -> dict[str, float]:
        return self.inner.score_candidates(clue, candidate_words, sims)

    def rank_candidates(self, clue: str, candidate_words: list[str], sims: SimilarityTensor,
                        number: int | None = None) -> list[str]:
        return self.inner.rank_candidates(clue, candidate_words, sims, number=number)

    def remember_after_miss(self, clue: str, candidate_words: list[str], left: list[str],
                            sims: SimilarityTensor, number: int) -> str | None:
        """The word to take with the +1 next turn, or None. `candidate_words`:
        the board at the start of the turn; `left`: those still unrevealed."""
        guess, _ = self.asker.ask(clue, list(candidate_words))
        clear = set(guess) & set(left)
        if not clear:
            return None
        ranking = self.inner.rank_candidates(clue, list(candidate_words), sims, number=number)
        return next((w for w in ranking if w in clear), None)

    def __repr__(self) -> str:
        return f"ClearPlusOneGuesser({self.inner!r}, plus_one_after={self.plus_one_after})"
