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
instead of at the end (codenames/game.py, "The +1 in a slot"). With
`order = "clear"` the slot is chosen turn by turn: the guesser is also asked
which words the *new* clue clearly points at (one more relatedness call,
only on turns with a remembered word), takes the new clue's picks in order
while they are clear, then the +1, then the rest; when every pick is clear
the +1 stays at the end (docs/versions/gbt_blind_spot_ordered_plus_one.md).
With `order = "rank"` the slot comes from the +1 word's rank in its own
clue's ranking (`RANK_SLOTS`; the cached ranking of that turn, so no new
call): it goes after every new pick that is right more often than a +1 of
that rank (docs/versions/gbt_blind_spot_ranked_plus_one.md).

With `bank = True` (order "rank") the guesser keeps every word it would go
back for, across clues and turns, not only the top one of the last miss
(codenames/game.py, "The bank"; docs/versions/gbt_banked_plus_one.md): after
a miss, all the clue's clear words still unrevealed, in the clue's ranking;
each turn the +1 is the banked word ranked highest for its own clue (ties:
the most recent clue), placed by that rank. No new calls: the same
relatedness answer and cached rankings.

The inner guesser is the paper's one-call ranking guesser: gpt-oss
(OpenAI-compatible) or an Anthropic model (`LLMGuesser`, e.g. Sonnet 5.5 at
medium effort). Nothing about the +1 is fitted to the inner model: the
spymasters that plan for it model gpt-oss, and a Sonnet run is a transfer
test.

Only "guess" counts, not "stretch": the +1 is for a word the guesser is
sure of. One relatedness call per turn that ends on a wrong word, cached in
cache/llm_store.db under the inner guesser's identity.
"""

from __future__ import annotations

from pathlib import Path

from codenames.guessers.base import Guesser
from codenames.guessers.llm import LLMGuesser
from codenames.guessers.openai_compat import OpenAICompatGuesser
from codenames.relatedness import PROMPT_VERSION, RelatednessAsker, RelatednessStore
from codenames.similarity import SimilarityTensor

# The +1's slot by its rank in its own clue's gpt-oss ranking (6 = 6th or
# lower). Measured in the two finished +1 matches against gpt-oss
# (scripts/tools/plus_one_by_rank.py): a +1 ranked 2nd / 3rd / 4th / 5th /
# 6th+ was own 82 / 74 / 68 / 60 / 54% of the time, a clue's 1st / 2nd /
# 3rd / 4th+ picks 96 / 79 / 57 / 44%. Each +1 goes after the picks that beat
# it. A rank-1 word cannot be remembered (the turn always takes it).
RANK_SLOTS = {1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3}


def rank_slot(rank: int) -> int:
    return RANK_SLOTS[min(max(rank, 1), 6)]


class ClearPlusOneGuesser(Guesser):
    def __init__(self, inner: OpenAICompatGuesser | LLMGuesser, db_path: str | Path, version: str = PROMPT_VERSION,
                 plus_one_after: int | None = None, order: str | None = None, bank: bool = False):
        if bank and order is None and plus_one_after is None:
            order = "rank"
        if bank and order != "rank":
            raise ValueError("a banking guesser places its +1 by rank (order='rank')")
        if getattr(inner, "allow_stop", False):
            raise ValueError("the inner guesser must be the plain ranking guesser (no STOP)")
        if order not in (None, "clear", "rank") or (order and plus_one_after is not None):
            raise ValueError("order is None, 'clear' or 'rank', and neither takes a fixed slot")
        self.inner, self.version = inner, version
        self.plus_one_after = plus_one_after
        self.order = order
        self.banks = bool(bank)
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

    def bank_after_miss(self, clue: str, candidate_words: list[str], left: list[str],
                        sims: SimilarityTensor, number: int) -> list[str]:
        """Every word of the unfinished clue to bank: the "guess" words still
        in `left`, in the turn's ranking."""
        guess, _ = self.asker.ask(clue, list(candidate_words))
        clear = set(guess) & set(left)
        if not clear:
            return []
        ranking = self.inner.rank_candidates(clue, list(candidate_words), sims, number=number)
        return [w for w in ranking if w in clear]

    def old_rank(self, word: str, memory_of: tuple, sims: SimilarityTensor) -> int:
        """`word`'s rank (1 = top) in the ranking of the clue it was banked for."""
        old_clue, old_words, old_number = memory_of
        ranking = self.inner.rank_candidates(old_clue, list(old_words), sims, number=old_number)
        return ranking.index(word) + 1 if word in ranking else len(ranking) + 1

    def choose_from_bank(self, bank: list[tuple[str, tuple]], sims: SimilarityTensor) -> tuple[str, tuple]:
        """The banked (word, clue it is for) to take as this turn's +1: the
        best rank for its own clue; on a tie the most recent clue."""
        best = min(range(len(bank)), key=lambda i: (self.old_rank(bank[i][0], bank[i][1], sims), -i))
        return bank[best]

    def plus_one_slot(self, clue: str, candidate_words: list[str], attempts: list[str],
                      sims: SimilarityTensor, number: int, pending: str | None = None,
                      pending_from: tuple | None = None) -> int | None:
        """Where this turn's +1 goes: before attempts[slot]; len(attempts)
        (or None) means at the end of a clean turn. `pending_from`: the
        (clue, start-of-turn words, number) the +1 word was remembered for."""
        if self.order == "rank":
            if pending is None or pending_from is None:
                return None
            old_clue, old_words, old_number = pending_from
            ranking = self.inner.rank_candidates(old_clue, list(old_words), sims, number=old_number)
            return rank_slot(ranking.index(pending) + 1) if pending in ranking else None
        if self.order != "clear":
            return self.plus_one_after
        guess, _ = self.asker.ask(clue, list(candidate_words))
        clear = set(guess)
        return next((j for j, w in enumerate(attempts) if w not in clear), len(attempts))

    def __repr__(self) -> str:
        return (f"ClearPlusOneGuesser({self.inner!r}, plus_one_after={self.plus_one_after}, "
                f"order={self.order!r}, bank={self.banks})")
