# gbt_blind_spot_ranked_plus_one

`gbt_blind_spot_plus_one` for a guesser that places the +1 by how good a bet
it is, read off the word's rank for its own clue (the user, 2026-12-03:
use fitted placements, one per rank of the +1 word).

## Why

Measured in the two finished +1 matches against gpt-oss
(scripts/tools/plus_one_by_rank.py, cached rankings only): a remembered word
ranked 2nd / 3rd / 4th / 5th / 6th or lower for its own clue was the team's
82 / 74 / 68 / 60 / 54% of the time; a clue's 1st / 2nd / 3rd / 4th+ picks
96 / 79 / 57 / 44%. The clear rule (gbt_blind_spot_ordered_plus_one) treats
every remembered word alike.

## The guesser

`clearplusone:order=rank:deepinfra:openai/gpt-oss-120b:low`. The +1 goes
after every new pick that is right more often than a +1 of its rank
(`RANK_SLOTS` in codenames/guessers/clear_plus_one.py):

| +1's rank for its clue | right | taken after the new clue's |
|---|---|---|
| 2nd | 82% | 1st pick (96%) |
| 3rd to 5th | 74-60% | 2nd pick (79%) |
| 6th or lower | 54% | 3rd pick (57%) |

With a number at or below the slot, at the end of a clean turn. The rank is
the word's place in that turn's own gpt-oss ranking, which is cached, so no
new call. The game passes the guesser which clue its memory is for
(`TurnResult.memory_of`, codenames/game.py).

**Caveat.** The table was measured on the same 300 test-word boards the
match is played on (in the two earlier matches). It is five numbers read
off rates, not a fitted model, but the result is slightly optimistic for
that reason.

## The model

The spymaster cannot see gpt-oss's ranking, so it ranks the leftover words
by the old clue's GBT scores over the start-of-turn board. The blind-spot
leftover pi is split by slot; W's +1 term is the sum over slots of the turn
enumerated with that part of pi at that slot (`slot_turn_value`) minus the
turn without a +1, or the end-of-turn term when the slot is not before the
number (`ranked_correction`; each +1 word is drawn once, so the value is
linear in pi and the split is exact; tested).

## Results

**Against gpt-oss** (2026-12-03, label `blindspot-ranked-vs-gbtw-gptoss-test-p1`,
same 300 test-word boards and protocol, 34 minutes, about $0.01;
scripts/tools/plus_one_match_report.py): **52.0% [49.3, 54.7]** against
gbt_win_value; boards won both seatings 40, lost both 28 (p = 0.18); mean k
2.53 against 2.65; assassin 9.8% against 10.8%. The +1 was taken 163 times:
before the new clue's 2nd pick 25, 3rd 74, 4th 1, at the end 63; own 109,
neutral 41, opponent 10, assassin 3.

| +1 placement | win % vs gbt_win_value | +1 taken | own |
|---|---|---|---|
| end of a clean turn | 50.7 [48.0, 53.3] | 110 | 74 |
| after the 2nd pick | 51.8 [49.2, 54.7] | 163 | 111 |
| before the first unclear pick | 50.8 [48.2, 53.5] | 177 | 123 |
| by its rank (this model) | 52.0 [49.3, 54.7] | 163 | 109 |

Paired by board: +1.3 points [-0.8, +3.7] against the end of turn, +0.2
[-1.5, +1.8] against the fixed slot, +1.2 [-0.7, +3.2] against the clear
rule. The highest of the four, but no placement is measurably better than
another, and none measurably beats gbt_win_value on 300 boards.

**300 more boards** (seeds 300-599, label `blindspot-ranked-vs-gbtw-gptoss-test-p2`,
61 minutes since nothing was cached, about $0.26): **49.5% [46.5, 52.5]**,
boards won both seatings 40, lost both 43. The +1 taken 163 times, own 124.
These boards are clean of the caveat above: RANK_SLOTS was read off games on
seeds 0-299. Pooled, 600 boards: **50.7% [48.8, 52.8]**, boards both ways 80
against 71 (p = 0.52). Thus the 52.0% on the first 300 boards was partly
noise; the history-aware pairing is within a point of gbt_win_value.
