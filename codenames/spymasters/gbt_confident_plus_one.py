"""gbt_win_value that plans for its guesser's +1 on a word it is sure of
(docs/versions/gbt_confident_plus_one.md).

**Why.** When a turn ends on a wrong guess, the guesser has not finished the
clue: it still has a next word for it. A human guesser takes that word with
the extra guess (+1) on the next turn, but only when one word clearly stands
out. With scores 8 7 6 2 1.5 1 for a 4, a guesser that missed on the 2 is not
sure of the 1.5; with GLOW's Bulb 6.2, Worm 3.6, Bug 2.4, Crystal 2.1, Wood
0.6, a guesser that missed on Crystal is sure of Bug. gbt_win_value does not
know any of this, so it clues the leftover again. gbt_slip_recovery tied the
memory to careless clicks only, which misses the second case: Crystal was a
believed pick, not a slip.

**The confident word.** When our previous turn ended on a wrong word (and
that word was not itself a +1), take the old clue's GBT scores as the guesser
had them, over the board at the start of that turn (the GBT's features are
relative to the board, and the guesser's ranking for a clue is fixed once
the clue is read), and the softmax at temperature 1 over the words still
unrevealed after the turn: the guesser's next pick for the clue. If the top
word's probability is at least `confidence`, the guesser is sure enough to go
back with the +1, and the word it takes is drawn from that softmax, like
every other pick in the GBT's model of the guesser: usually the top word,
sometimes another. Otherwise it takes no +1. Temperature 1, not the pick
temperatures: those model a guesser getting noisier through a turn, while
the +1 is decided on the next turn with fresh eyes. The spymaster sees the
same scores, so it knows the distribution the guesser draws from (exactly so
against the simulated guesser, codenames/guessers/confident_plus_one.py). A
drawn word the opponent has revealed since gives no +1.

**W with the +1** is gbt_slip_recovery's, with that distribution: every
turn that finds all k with own words left ends with the +1 on the drawn
word, if the turn did not already find it (ours: one word further ahead or a win;
neutral: no change; the opponent's: one word for them or a loss; the
assassin: a loss), the best `top_clues` clues re-scored with the turn
enumerated exactly. When no word reaches `confidence` the model is
exactly gbt_win_value.
"""

from __future__ import annotations

import numpy as np

from codenames.board import Role
from codenames.spymasters.base import PastTurn
from codenames.spymasters.gbt_slip_recovery import GbtSlipRecoverySpymaster, gbt_scores


def plus_one_draw(scores: np.ndarray, words: list[str], confidence: float) -> dict[str, float] | None:
    """{word: P(the +1 takes it)}, the softmax (temperature 1) over `words`,
    if its top probability is at least `confidence`; else None (no +1)."""
    if len(words) == 0:
        return None
    p = np.exp(scores - scores.max())
    p /= p.sum()
    if p.max() < confidence:
        return None
    return {w: float(q) for w, q in zip(words, p) if q > 0.0}


class GbtConfidentPlusOneSpymaster(GbtSlipRecoverySpymaster):
    """Reuses gbt_slip_recovery's search and +1 term; only `leftover` differs."""

    def __init__(self, *args, confidence: float = 0.5, **kwargs):
        kwargs.setdefault("slip_rate", 0.0)       # unused here
        super().__init__(*args, **kwargs)
        self.confidence = float(confidence)

    def leftover(self, board, history: tuple[PastTurn, ...], sims) -> dict[str, float] | None:
        prev_i = next((i for i in range(len(history) - 1, -1, -1) if history[i].ours), None)
        if prev_i is None:
            return None
        prev = history[prev_i]
        guesses = [g for g in prev.guesses if g in board.words]
        if not guesses or len(guesses) > prev.number:      # nothing guessed, or the last was itself a +1
            return None
        if board.role_of(guesses[-1]) not in (Role.NEUTRAL, Role.OPPONENT):
            return None
        since = {g for t in history[prev_i + 1:] for g in t.guesses}
        start = [w for w in board.words if not board.is_revealed(w) or w in since or w in guesses]
        keep, S = gbt_scores(self, [prev.clue], start, int(prev.number), sims)
        if not keep:
            return None
        left = [j for j, w in enumerate(start) if w not in guesses]
        draw = plus_one_draw(S[0][left], [start[j] for j in left], self.confidence)
        if draw is None:
            return None
        pi = {w: q for w, q in draw.items() if not board.is_revealed(w)}
        return pi or None
