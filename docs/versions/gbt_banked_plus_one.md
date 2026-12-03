# gbt_banked_plus_one

`gbt_clear_spot_plus_one` for a guesser that banks every word it would go
back for, with W valuing the bank left after the turn (2026-12-03, after
the night's +1 matches, toward the largest win-rate gain from history-aware
play).

## Why

Every +1 model so far valued a clue only by its own turn plus the one +1.
The guesser kept one word, for one turn. So a clue whose top word is
neutral but whose next three words are clearly ours (scores 10, then 5s,
then 0s, the 10 neutral) was worth almost nothing: the guesser takes the
neutral word, the turn ends, and at most one of the 5s comes back. The
night's matches put the +1 at about 0.2 own words a game and 1-2 points of
win rate, not separable from 50%.

## The guesser

`clearplusone:bank:<spec>` (codenames/guessers/clear_plus_one.py,
codenames/game.py "The bank"). After a miss it asks the same relatedness
question as before and keeps *all* the clue's clear words still unrevealed,
not only the top one. The bank is kept per team across turns and clues, and
words leave it when revealed. The rules allow number + 1 guesses, so each
turn it takes one banked word as the +1: the one ranked best for its own
clue (gpt-oss's cached ranking; ties go to the most recent clue), placed by
that rank as in `gbt_blind_spot_ranked_plus_one`. No new kind of call: the
relatedness answer and the rankings are the ones the +1 guesser already
bought.

## What a bank is worth: D(a, b, mo, mw)

scripts/data/build_bank_value.py, cache/bank_value.npz. No API calls.

First we fit a turn model. From the 12,601 turns gbt_win_value played with
plain gpt-oss in the night's six +1 matches, K(a, b) is the distribution of
(own words the clue found, how the turn ended: clean, win, neutral, the
opponent's word, the assassin) from score (a own, b opponent words left).
Each cell is shrunk toward the pooled cells of its a with the weight of 20
turns. Both teams play K; the opponent has no bank.

Then we add the bank. On our turn with mo own and mw wrong banked words,
the +1 is own with probability mo / (mo + mw). It is taken after the clue's
s-th pick, with s = 1, 2, 3 in the shares of remembered words ranked 2nd,
3rd-5th and 6th or lower in the ranked matches (134, 699, 132). With fewer
picks in a clean turn it is taken at the end. Own: one word further, and
the clue goes on as K says. Wrong: the turn ends after min(x, s) own picks,
on a neutral, the opponent's word or the assassin in the shares the
matches' wrong +1s hit (195, 45, 14). A clue that misses before pick s
takes no +1 and the bank stays. Future clues add nothing to the bank in
this chain, so D is the worth of the bank held now.

V (us to move) and O (opponent to move) are solved by value iteration over
(a, b, mo, mw), mo up to min(a, 4), mw up to 3, and D = O(a, b, mo, mw) -
O(a, b, 0, 0).

**Check.** With an empty bank the chain should give the win probabilities
the spymaster already uses. O(a, b, 0, 0) against 1 - V_round4[b, a] (the
GBT's policy-iteration table) agrees within about 0.05 in nearly every
cell. One difference is real data: a team with one word left won on its
turn 760 times in 762, so O is 0.00 when the opponent needs one word,
against 0.01-0.02 in V.

Some values. At (5, 5) one sure own banked word adds 0.21, two 0.24 (the
second waits a turn); finding one more word now instead (O(4, 5) - O(5, 5))
is 0.17. One sure wrong banked word costs 0.08. At (7, 6): 0.14 for one own
word, 0.28 for two.

## W

codenames/spymasters/gbt_banked_plus_one.py.

**The bank as the spymaster sees it.** For each of our past turns that
left its clue unfinished, `clear_posterior` (the clear-set model of
`gbt_clear_spot_plus_one`, given that turn's picks) gives each word left
unrevealed a probability of being banked. Across clues, beta_w = 1 -
prod(1 - P). The word taken this turn is the banked one ranked best for its
own clue (GBT rank, ties to the most recent clue). So P(w is this turn's
+1) is beta_w times the probability that no better-ranked word is banked,
and in that case the better words are not in the bank.

**The turn.** For each number k, the turn is enumerated exactly with this
turn's +1 fixed (each possible word, and none) at its rank's slot. Each
ending is valued with 1 - V(b, a) plus D(a, b, mo, mw), where mo and mw are
the expected own and wrong words in the bank left after the turn. When the
turn ends on a wrong word with the clue unfinished, these include each of
this clue's unrevealed words j, banked with the clear-set prior
sigmoid(1.0745 s_j - 2.3061). D is interpolated linearly at fractional
counts. What this adds is that value minus the same enumeration with no +1
and no bank term, added to gbt_win_value's exact W, so the pruning cancels.

Thus the 10 / 5s / 0s clue now scores what its banked 5s are worth
(tests/test_gbt_banked_plus_one.py checks this case).

## What could go wrong

- D assumes the spymaster's clues do not change with a bank, and that
  banked words stay as accurate as fresh ones. gpt-oss's rank-6+ words were
  own 55% of the time; old banked words are mostly low-ranked.
- The spymaster uses the expected bank, not its distribution. D is concave
  in mo, so a guess of 1.5 own words is valued a little above the average
  of 1 and 2.
- The turn's +1 is at most one word. A large bank pays out over several
  turns, and the opponent can reveal banked words meanwhile.
- With simulated guessers (4 boards, a timing check only) it already
  plays bolder clues: mean number 3.21 against 2.55.

## Results

Match against gbt_win_value with plain gpt-oss (label
`banked-vs-gbtw-gptoss-test-p1`, seeds 0-299, both seatings, 50 min, usage
$0.71 -> $0.92): **46.0% [42.3, 49.7]**, boards won both ways 50 against 74
lost both ways (sign test p = 0.04). Paired by board: -5.7 [-9.5, -1.7]
points against gbt_clear_spot_plus_one, -4.8 [-8.5, -1.2] against the
no-planning diagnostic. The first history-aware model measurably *worse*
than the incumbent.

| | gbt_banked_plus_one | gbt_clear_spot_plus_one |
|---|---|---|
| mean number | 3.16 | 2.54 |
| numbers 4 or more | 38% of clues | 17% |
| own words per clue | 1.93 | 1.91 |
| own share of guesses | 75.7% | 81.3% |
| first pick wrong | 6.5% | 3.8% |
| turns ending on a miss | 1,111 of 2,032 | 807 of 2,098 |
| games lost to the assassin | 12.8% | 10.0% |
| +1 taken (own) | 246 (172) | 153 (98) |

Thus the bank term bought bolder clues that found no more words and missed
more often.

**Why D overvalued the bank.** What happened to the 903 banked words:

| banked word | taken as +1 | picked by a later clue | revealed by the opponent | never revealed |
|---|---|---|---|---|
| own (587) | 172 | 228 | 15 | 172 |
| wrong (316) | 74 | 22 | 92 | 128 |

The chain treats a banked own word as one more word on top of what later
clues find. In play, 39% of them were found by a later clue anyway: the
spymaster clues the same words again, so the bank and the next clue
overlap. Only 29% were the extra word D counts on, and 29% were never
reached before the game ended. D was built as if every banked own word
were nearly a free word (+0.21 at (5, 5), more than finding one now), so
any clue that might end unfinished on clear own words looked cheap.
