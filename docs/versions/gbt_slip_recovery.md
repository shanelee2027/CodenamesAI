# gbt_slip_recovery

`codenames/spymasters/gbt_slip_recovery.py`; the guesser wrapper is
`codenames/guessers/slip.py` (spec `slip:<rate>:<guesser>`), and the memory
and the +1 are in `codenames/game.py`. Registry name `gbt_slip_recovery`.

## Why

The user's playtesting: guessing quickly, they sometimes click the first
word that seems to fit, scanning from the top left, or miss a word and see
right after which one was meant. The next clue from the paper model then
often points at the same word again. That feels bad, and it spends a turn's
capacity on a word the guesser already knows.

The rules' extra guess (+1) exists for exactly this. But our LLM guessers
never need it: every wrong guess they make is one they believed, a mistake
and never a slip (Norman 1981; Reason 1990). And when they are shown the
history they barely use it (docs/log.md, the clue-history probes). So a
spymaster that plans for the +1 cannot be tested with them as they are.

## The guesser: slips, and the +1

`SlipGuesser` wraps any guesser, without changing its prompt or adding a
call. The base guesser's ranking is its careful ranking.
- **A slip.** With probability e (the slip rate) a pick is a scan click: of
  the plausible words (the first number + 2 - i of the careful ranking not
  yet picked, at pick i counted from 0), the one first in board order. This
  is satisficing (Simon 1956): the first word that fits, not the best. A
  scan click that lands on the careful pick is not a slip.
- **The realisation.** When a slip ends the turn on a word that is not ours,
  the guesser remembers the top unrevealed word of its careful ranking. A
  wrong guess that was the careful pick (a mistake) is not remembered.
- **The +1.** On its team's next turn, if the turn ends clean (every
  announced word found, own words still left) and the remembered word is
  still unrevealed, it is guessed as the extra guess. The memory lasts one
  turn.

Both teams use this guesser in a match. Only the spymasters differ.

## The spymaster

`gbt_win_value` plus the +1 in W. It knows e, but not whether the guesser
slipped. When our last turn ended on a wrong word w at pick J (w not itself
a +1), Bayes gives P(slip | w) from the GBT's model of the guesser at pick
J: the careful pick is a tempered softmax, and a scan click lands on each
plausible word with equal chance, since board order has nothing to do with
the clue. The word then remembered is the careful ranking's top word. Both
come from 4,000 sampled rankings, seeded by the position. Words the
opponent has revealed since cannot be taken.

In W, a turn that finds all k with own words left ends with the +1, on the
remembered word w' with probability q x P(w'), if w' was not found in the
turn: ours, one word further ahead (or a win); neutral, no change; the
opponent's, one word for them (or a loss on their last); the assassin, a
loss. "Not found in the turn" needs the found set, so the search's best 30
clues are re-scored at every number with the turn enumerated exactly. With
no leftover, which is most turns, the model is exactly `gbt_win_value`.

So the model can leave the leftover to the +1 and clue other words, when
that is worth more than clueing the leftover again.

## Results

**Simulated GBT guesser, e = 0.2** (free; the spymaster's model of the guesser
is exact here, so this is the best case). 400 test-word boards, both
seatings, 23 minutes. Both teams use the slipping guesser.

| | gbt_slip_recovery | gbt_win_value |
|---|---|---|
| win rate | **50.2% [47.9, 52.5]** | 49.8% |
| turns with a remembered word from the last turn | 353 | 375 |
| of those, the clue re-targets it (found within the number) | **96 (27%)** | 165 (44%) |
| +1 taken | 114 | 42 |
| +1 was ours | 102 (89%) | 30 (71%) |
| mean number | 2.53 | 2.64 |

Boards won both ways 46 against 44, split 310 (sign test p = 0.92).

The behaviour changes as intended: the model re-clues the remembered word
much less often and lets the +1 take it, and the +1 lands on our word 89% of
the time. The win rate does not move. A remembered word comes up on about
one turn in eight, the model changes its clue on a fraction of those, and
each change is worth a little either way (the +1 needs a clean turn, which
re-clueing does not), so the total is far below what 400 boards can detect
(about +-2.3 points).

**Whole pairings, simulated GBT guesser, e = 0.2** (1,000 test-word boards,
both seatings; both teams' guessers slip, only one recovers). A paired
bootstrap over boards gives the differences.

| match (recovering side first) | win rate | +1 taken (ours) | remembered word re-clued |
|---|---|---|---|
| gbt_slip_recovery + recovering vs gbt_win_value + not recovering | **51.1% [49.5, 52.8]** | 333 (89%) | 222 / 958 (23%) |
| gbt_win_value + recovering vs gbt_win_value + not recovering | **50.3% [49.7, 51.0]** | 115 (65%) | 408 / 984 (41%) |

Boards won both ways 144 against 121 (p = 0.18) and 26 against 19 (p = 0.37).
The second interval is narrow because both sides are the same spymaster with a
seeded guesser, so the two seatings of a board mostly mirror each other.

So of the full pairing's +1.1 points, the guesser's recovery alone gives about
+0.3 and the spymaster planning for it +0.8 [-0.8, +2.4] (paired over boards).
Neither is significant. Planning triples how often the +1 is taken and makes it
land on our word more often, but a remembered word comes up on about one turn
in eight, so the total stays near one point.
