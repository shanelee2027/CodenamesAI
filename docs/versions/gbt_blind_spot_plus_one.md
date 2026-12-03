# gbt_blind_spot_plus_one

`codenames/spymasters/gbt_blind_spot_plus_one.py`; the guesser is
`codenames/guessers/blind_spot.py` (spec `blindspot:<rate>:<confidence>:<guesser>`).
Registry name `gbt_blind_spot_plus_one`; on the play page as
"GBT + policy iteration + blind-spot +1 (history-aware)".

## Why

The user's playtesting, seed 881991103. After TASTY 2 (meant for Pie 5.24
and Goat 2.58), the guesser took Pie, then China (-0.57). gbt_confident_plus_one
then gave Goat 0.74 of the +1 and spent the next clue, SHORES 1, on Coast
alone. The user's reading: someone who takes a -0.57 word over a 2.58 one
probably does not connect Goat to TASTY at all, so they will not come back
for it, and the next clue should treat Goat as open. After INSECTS 3 (Ant
7.95, Worm 4.28, Bat 2.60) and the miss on Virus (2.46), on the other hand,
Virus and Bat were nearly tied, so Bat is still in contention.

gbt_confident_plus_one cannot draw this inference, by construction. Under
Plackett-Luce each pick is a fresh softmax over the words left, so which
wrong word was taken says nothing about how the remaining words compare
(independence of irrelevant alternatives).

## The model

**Blind spots.** For each clue, each word the guesser did not pick is,
independently, a blind spot with prior probability b (`blind_rate`, 0.2,
set by hand: there is no data to fit it, since the LLM guessers almost
never go back to old clues). The guesser does not connect a blind spot to
that clue. Picks are Plackett-Luce over the words it sees, pick j at the
GBT's fitted temperature tau_j. Blindness is per clue: a blind spot for
TASTY is an ordinary word for the next clue, so the spymaster may clue
Goat again with something else.

**The posterior.** After our last turn ended on a wrong word, Bayes over
the blind set B: prior b^|B| (1-b)^(n-|B|) times the likelihood of the
turn's picks with B removed. Only the 8 highest-scoring unpicked words are
enumerated (256 sets); lower words barely change any pick probability.

**The +1.** For each blind set, the guesser's next pick for the clue is
gbt_confident_plus_one's rule over the words it sees: the softmax at
temperature 1, taken with the +1 only if its top word reaches 0.5. The
leftover is the posterior mixture of those draws. Everything else is
gbt_confident_plus_one's. Within a turn the model of the guesser is
unchanged (the GBT, no blind spots); blind spots only enter through the
inference after a miss.

**The simulated guesser** draws its blind spots per clue and board (seeded),
picks only among the words it sees (blind words last), and goes back with
the +1 under the same rule over the words it sees. The spymaster has the
same rate, scores and rule but cannot see the draw.

## Seed 881991103

| | confident +1 | blind-spot |
|---|---|---|
| after TASTY: P(+1 on Goat) | 0.74 | 0.43 (P(Goat blind) 0.46) |
| after INSECTS: P(+1 on Bat) | 0.74 | 0.52 (P(Bat blind) 0.32) |
| red's clue at turn 6 | SHORES 1 (W 0.840) | SHORES 1 (W 0.706) |

The posterior moves as intended, but the clue does not change. With only
Coast and Goat left, a 2-clue would win at once, but the GBT finds none
that works: CLIFF scores Goat 0.81, below Death 1.33, Point 1.05 and the
assassin Pool 0.90; the best 2-clue, ROCKY 2, has W 0.625 against SHORES
1's 0.706. At this position the GBT's associations decide the clue, not
the +1.

## Results

**Against gpt-oss, with an LLM +1** (2026-12-02, label
`blindspot01-vs-gbtw-gptoss-test-p1`). This model at b = 0.1, its guesser
`clearplusone:deepinfra:openai/gpt-oss-120b:low` (codenames/guessers/clear_plus_one.py:
the paper's ranking guesser, plus, after a miss, the +1 on the highest-ranked
word the old clue clearly points at, if one is left), against gbt_win_value
with plain gpt-oss, which never takes a +1. 300 test-word boards, both
seatings, gpu_trees on both, no board discarded, 36 minutes, about $0.09.

| | blind-spot + LLM +1 | GBT + policy iteration |
|---|---|---|
| win % | 50.7 [48.0, 53.3] | 49.3 |
| mean k | 2.49 | 2.66 |
| own words per clue | 1.89 | 1.88 |
| assassin (% of games) | 9.8 | 10.3 |

95% interval: bootstrap over boards. Boards won in both seatings 35
against 31 (234 split), sign test p = 0.71.

The +1 in these games: 848 of the history side's 2,103 turns ended on a
wrong word; after 353 of them (42%) gpt-oss still had a word it called
clear; it took the +1 110 times (the next turn has to be clean). The +1
was its own word 74 times, neutral 29, the opponent's 4, the assassin 3.

Thus no measurable gain. The simulated pairing (gbt_confident_plus_one,
stopped at 1,475 games) was ahead by about 5 points; the upper end here is
+3.3, so the +1 is worth less against gpt-oss than against the simulated
guesser. It is rare: a +1 in about one turn in twenty, about 0.12 extra
own words per game net of the opponent's words, and three of the history
side's losses came from a +1 on the assassin. The spymaster's side of it
(smaller numbers, 2.49 against 2.66, when it leaves a word to the +1) does
not show in the win rate either.

Not run: the simulated match against gbt_confident_plus_one with
`blindspot:0.2:0.5:sim:fresh_split` on both sides.
