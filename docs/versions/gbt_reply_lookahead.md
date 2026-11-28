# gbt_reply_lookahead

`codenames/spymasters/gbt_reply_lookahead.py`; offset table
`cache/reply_offset_gbt.npz` (`scripts/data/build_gbt_reply_offset.py`).
Registry name `gbt_reply_lookahead`.

## What changed from gbt_win_value

`gbt_win_value` values the position after our turn by V(a, b), which reads
only the score. Which of our words are still up changes what the opponent can
safely clue: our unrevealed words are its danger words. This model looks one
move ahead to see that, as `reply_lookahead_listener` did on the old pipeline.

1. gbt_win_value's search (shortlist 1000) ranks clues by W(c, k). The best 8
   clues are scored at every number, and the best 6 (clue, number) pairs go on.
2. Each pair's turn is enumerated exactly under the GBT with its per-pick
   temperatures: which own words are found, and which word ends the turn.
3. On each outcome with P >= 0.01 (at most 12 per pair) that does not end the
   game, the opponent's best reply is found. The opponent is taken to be
   gbt_win_value: its search runs once per move from its side, its top 30
   clues are kept, and on each after-board their W is recomputed with the
   revealed words dropped. Our value there is 1 - its best W, minus a
   per-score offset. Other outcomes keep V's value.
4. The pair with the highest value is played.

**Offset.** The mean of (lookahead value - V's value) at each score after our
turn, over every outcome of the best 8 clues at every number at 1,000 turn
starts of the round-4 self-play games (tuning words), shrunk toward 0 with
the weight of 50 outcomes. Cells lie between -0.07 and +0.04; the
outcome-weighted mean is +0.008.

**Cost.** Two searches a move instead of one: about 2 s more per move.

## Result: gpt-oss guessing

300 boards from the 250 test words, both seatings, both sides at shortlist
1000 with GPU trees, gpt-oss-120b (low) guessing (label
`gbtla-vs-gbtw-test-p1`). 28 minutes, about $0.13.

| | gbt_reply_lookahead | gbt_win_value |
|---|---|---|
| Win rate | **47.7%** [44.3, 50.8] | 52.3% |
| As A / as B | 45.0% / 50.3% | 49.7% / 55.0% |
| Assassin (share of its games) | 11.2% | 8.5% |
| Mean number | 2.65 | 2.61 |
| Own words per clue | 1.85 | 1.87 |
| Own share of guesses | 79.8% | 80.9% |

Boards won in both seatings: 43 against 57, split 200 (sign test p = 0.19).
The opening clue differed on 107 of the 300 boards.

The lookahead does not help: the point estimate is below even, and the
interval excludes the +2.7 and +3.9 points the old pipeline's version
measured. It changes the clue often (over a third of openings), so it is not
that it does nothing; what it changes the clue for does not pay off with
gpt-oss guessing. Possible reasons, untested: the reply is computed from the
GBT's model of gpt-oss, and the gain it predicts (a few hundredths of win
probability per outcome) is the same size as that model's errors; and the
opponent's W is a max over 30 clues, which the offset corrects only on
average.

## Open

Not adopted. The paper model stays gbt_win_value.
