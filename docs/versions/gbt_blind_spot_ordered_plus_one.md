# gbt_blind_spot_ordered_plus_one

`gbt_blind_spot_plus_one` for a guesser that takes the +1 where it stops
being sure of the new clue: before the first of the clue's picks it does
not call clear, or at the end of a clean turn if it calls them all clear.
The step after `gbt_blind_spot_early_plus_one`, whose fixed slot (after the
second pick) the user called crude: this compares the +1 word with the
clue's next word turn by turn (2026-12-03).

## Why

Against gpt-oss the remembered word was its own 70% of the time; a clue's
1st, 2nd, 3rd and later picks 96%, 79%, 57% and 44%. So whether the +1
should come before the clue's next word depends on how sure the guesser is
of that word, which differs from clue to clue.

## The guesser

`clearplusone:order=clear:deepinfra:openai/gpt-oss-120b:low`
(codenames/guessers/clear_plus_one.py). After a miss it remembers the
highest-ranked word gpt-oss calls clear for that clue, as before. On a turn
with a remembered word it is also asked which words the new clue clearly
points at (the relatedness prompt, no number, start-of-turn board; one
call, only on such turns). It guesses the new clue's words in its ranking
while they are clear, then the +1, then the rest. Nothing about the game is
shown to the LLM.

## The model

1. **Clear, as the spymaster sees it.** A word is clear for a clue when its
   GBT score is at least `clear_cutoff` = 2.2. Fitted on 12,000 stored
   gpt-oss clear-set answers (graded-v2), test words' labels left out,
   126,593 words (scripts/tools/fit_clear_cutoff.py): best cutoff on the even
   positions, 92.8% right on the odd ones, against 87.8% for "never clear".
   The share gpt-oss calls clear by score: 3% below 0, 14% at 0-1, 33% at
   1-2, 59% at 2-3, 79% at 3-4, 91% at 4-5, 99% above 5. The score minus
   the board's top score did no better (91.7%), and a logistic fit on both
   no better than the cutoff.
2. **W.** The turn is enumerated exactly (`ordered_turn_value`): before
   each pick, if the +1 is not taken yet and the word about to be picked is
   below the cutoff, the +1 is drawn from the leftover first; a turn whose
   picks are all clear and right takes it at the end. The correction is
   that value minus the same enumeration without a +1. With every word
   clear it equals the end-of-turn term of gbt_confident_plus_one (test).
   Checked against a simulation to 0.01.
3. **Reading the last turn** and the prior (b = 0.1) as in
   gbt_blind_spot_early_plus_one.

## Results

**Against gpt-oss** (2026-12-03, label `blindspot-ordered-vs-gbtw-gptoss-test-p1`,
same 300 test-word boards and protocol as the other +1 matches, 34 minutes,
about $0.02; scripts/tools/plus_one_match_report.py):

| +1 placement | win % vs gbt_win_value | +1 taken | own / neutral / opp. / assassin |
|---|---|---|---|
| end of a clean turn (gbt_blind_spot_plus_one) | 50.7 [48.0, 53.3] | 110 | 74 / 29 / 4 / 3 |
| after the 2nd pick (gbt_blind_spot_early_plus_one) | 51.8 [49.2, 54.7] | 163 | 111 / 40 / 9 / 3 |
| before the first unclear pick (this model) | 50.8 [48.2, 53.5] | 177 | 123 / 43 / 7 / 4 |

Here: boards won both seatings 37, lost both 32 (p = 0.63); the +1 came
before the new clue's 1st pick 16 times, 2nd 69, 3rd 29, later 3, at the
end 60. Paired by board: +0.2 points [-2.2, +2.7] against the end of turn,
-1.0 [-2.8, +1.0] against the fixed slot.

Thus the clear rule takes the +1 most often (177 times, own 69%), and the
win rate does not move. All three placements are within a point of each
other and of 50%.
