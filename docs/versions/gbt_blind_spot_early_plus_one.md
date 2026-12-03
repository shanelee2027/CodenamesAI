# gbt_blind_spot_early_plus_one

`gbt_blind_spot_plus_one` for a guesser that takes the +1 after the new
clue's second pick instead of at the end of a clean turn. A crude step,
not meant as the final model: the slot is fixed for every clue, where the
better version would compare the +1 word with the clue's next word turn by
turn (the user, 2026-12-03).

## Why

Against gpt-oss (`blindspot01-vs-gbtw-gptoss-test-p1`, 600 games) the word
the guesser remembered after a miss was its own 70% of the time (353
words). A clue's picks were own 96%, 79%, 57% and 44% at the 1st, 2nd, 3rd
and 4th or later. So the +1 word is a worse bet than a clue's second pick
but a better one than its third, and waiting for a clean turn wastes it:
the +1 was taken after 110 of the 353 misses.

## The guesser

`clearplusone:after=2:deepinfra:openai/gpt-oss-120b:low`
(codenames/guessers/clear_plus_one.py): the paper's ranking guesser; after a
miss, the remembered word is the highest-ranked word gpt-oss calls clear for
that clue, if one is left. On the next turn, when the clue's number is above
2, it is taken after the clue's second pick, if both were right; then the
clue's picks go on. A wrong +1 there ends the turn with the clue
unfinished, so the guesser remembers that clue's next clear word, as after
any miss. With a number of 1 or 2 the +1 stays at the end of a clean turn
(codenames/game.py, "The +1 in a slot").

## The model

Three changes from `gbt_blind_spot_plus_one`
(codenames/spymasters/gbt_blind_spot_early_plus_one.py):

1. **W.** For a number above 2, the turn is enumerated with the +1 drawn
   from the leftover after the second pick, and the clue's picks resumed
   (pick 3 at tau_3) on the board without it (`slot_turn_value`). The
   correction added to `gbt_win_value`'s exact W is that value minus the
   same enumeration without a +1, so the pruning of small branches cancels.
   For 1 and 2 the end-of-turn term is unchanged.
2. **Reading the last turn.** The game records which guess was the +1
   (`PastTurn.plus_one`). The clue's picks are the guesses without it; the
   clue was left unfinished when the turn ended on one of its picks, or on
   a wrong +1 before its picks ran out. The blind-spot posterior uses the
   clue's picks only, so a wrong +1 is not read as a surprising pick.
   (In the test, a neutral +1 at score -3 after two right picks of a 3:
   P(blind) of the clue's third word 0.19, against 0.68 when read as a pick.)
3. **Prior** b = 0.1, as on the play page.

## Results

**Against gpt-oss** (2026-12-03, label `blindspot-early-vs-gbtw-gptoss-test-p1`):
this model with `clearplusone:after=2:deepinfra:openai/gpt-oss-120b:low`
against `gbt_win_value` with plain gpt-oss, the same 300 test-word boards
and protocol as `blindspot01-vs-gbtw-gptoss-test-p1`, both seatings,
gpu_trees on both, no board discarded, 33 minutes, about $0.02.

| | early +1 | +1 at the end (previous match) |
|---|---|---|
| win % against gbt_win_value | 51.8 [49.2, 54.7] | 50.7 [48.0, 53.3] |
| boards won both seatings / lost both | 40 / 29 (p = 0.23) | 35 / 31 (p = 0.71) |
| mean k | 2.50 | 2.49 |
| assassin (% of games) | 9.2 | 9.8 |
| a word remembered after a miss | 372 | 353 |
| +1 taken | 163 (89 in the slot, 74 at the end) | 110 |
| +1 own / neutral / opponent / assassin | 111 / 40 / 9 / 3 | 74 / 29 / 4 / 3 |

Paired by board, early minus end: +1.2 points [-0.8, +3.2].

Thus the slot does what it was for: the +1 is taken 163 times instead of
110, still own 68% of the time. The win rate moves up a point, inside the
noise of 300 boards. Neither version beats gbt_win_value measurably.
