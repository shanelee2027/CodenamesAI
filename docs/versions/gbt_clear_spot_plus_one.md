# gbt_clear_spot_plus_one

`gbt_blind_spot_ranked_plus_one` with the +1 predicted the way the gpt-oss
guesser actually decides it: from the words gpt-oss calls clear, without the
0.5 gate (2026-12-03, overnight, toward the largest win-rate gain from
history-aware play).

## Why

The guesser in the +1 matches (`clearplusone:...`) goes back for the
highest-ranked leftover word gpt-oss calls clear, whenever there is one. The
blind-spot model predicts a +1 only when one word holds half the next pick,
and gives every word the same prior chance of being unseen. On the 1,605
history-side misses of the first two +1 matches
(scripts/tools/compare_plus_one_predictors.py):

| the blind-spot model's P(go back) | 0-0.3 | 0.3-0.6 | 0.6-0.9 | 0.9+ |
|---|---|---|---|---|
| gpt-oss went back | 32% | 57% | 49% | 59% |

Its top word was gpt-oss's word half the time. And the no-planning
diagnostic (gbt_win_value with the same +1 guesser, 50.8% [49.3, 52.3]
against plain gbt_win_value) put the spymaster's planning at about one point
of the +1 variants' 51-52%, so a better prediction is the planning's lever.

## The prediction

Each leftover word is clear for the old clue with prior c(s) =
sigmoid(1.0745 s - 2.3061), a logistic fit on the 126,593 stored gpt-oss
clear-set labels of scripts/tools/fit_clear_cutoff.py (test words' labels
left out). The picks are Plackett-Luce over the words picked or clear (pick
j at tau_j), so a surprising pick makes the skipped words likely unclear,
as in the blind-spot model; the posterior is enumerated over the top 8
unpicked words, the rest taken as not clear. Given the clear set, the
guesser goes back if any clear word is left, to one drawn from the softmax
of the clear leftover words.

Mean log-likelihood of gpt-oss's actual choice (no +1, or which word) on the
same misses:

| prediction | mean log-likelihood |
|---|---|
| blind-spot, b = 0.1, 0.5 gate (current) | -1.672 |
| clear words alone (top clear word, no picks) | -1.709 |
| clear words, scaled to the right rate | -1.484 |
| clear-set posterior (this model) | **-1.461** |

The four were compared on these test-board games, so the margin is mildly
optimistic; nothing in the prediction was fitted on them.

Placement of the +1 (by its rank for its own clue), W's term and the
reading of the last turn are gbt_blind_spot_ranked_plus_one's.

## Results

**Against gpt-oss** (2026-12-03, label `clearspot-vs-gbtw-gptoss-test-p1`,
seeds 0-299 as the other +1 matches, 34 minutes, about $0.02):
**51.7% [49.3, 54.0]** against gbt_win_value; boards won both seatings 32,
lost both 22 (p = 0.22); mean k 2.54 against 2.66. The +1 taken 153 times
(own 98, neutral 43, opponent 9, assassin 3). Paired by board: -0.3 points
[-2.7, +1.8] against gbt_blind_spot_ranked_plus_one (same placement,
blind-spot prediction), +0.8 [-1.5, +3.2] against the no-planning
diagnostic, +1.0 [-1.7, +3.7] against the first +1 model.

Thus the better prediction of gpt-oss's +1 does not show in the win rate.
