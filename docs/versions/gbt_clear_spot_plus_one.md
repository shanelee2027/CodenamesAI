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

**Against Sonnet** (2026-12-03, label `clearspot-full-vs-gbtw-sonnet-test-p1`,
Section 5's protocol: both spymasters at full search, Sonnet 5.5 at medium
guessing for both, seeds 0-99 of the test words, both seatings; 51 minutes,
980 new Sonnet calls, ~$3.04 estimated). The +1 guesser wraps Sonnet: Sonnet
ranks as in Section 5 and answers the relatedness question after a miss.
Nothing in the spymaster is fitted on Sonnet; its clear curve and +1
placement are gpt-oss's. **52.0% [47.0, 57.0]** against gbt_win_value; boards
won both seatings 15, lost both 11 (p = 0.56); mean k 2.55 against 2.66;
assassin 10.5% of its games against 8.0%. Of 273 turns ending on a miss,
Sonnet named a pending word after 158; the +1 was taken 66 times (own 46,
opponent 10, neutral 6, assassin 4). Per game that is 0.33 +1s and 0.23
own words, against 0.26 and 0.16 with gpt-oss; own 70% against 64%.

Thus with Sonnet the +1 is used a little more often and a little more
accurately than with gpt-oss, but four of the 21 assassin games came from a
+1, and the win rate is within noise of 50%, as with gpt-oss.

**Against the Sonnet spymaster** (2026-12-03, label
`clearspot-full-vs-sonnet-test-p1`): Section 5's match with this model in
gbt_win_value's seat. Full search, Sonnet 5.5 (medium) guessing for both,
the +1 guesser on our side, seeds 0-99 of the test words, both seatings; 27
minutes, ~$2.06 estimated (pilot included; many of Sonnet's clues came from
Section 5's cache). **63.5% [57.5, 69.5]**; boards won both seatings 36,
lost both 9 (p = 7e-5). Mean k 2.39 against Sonnet's 2.34, own words per
clue 1.94 against 1.81, assassin 8.0% against 9.0%. The +1 taken 66 times
(own 45, neutral 10, opponent 8, assassin 3); Sonnet named a pending word
after 142 of 253 misses. Paired by board with gbt_win_value's 60.5% on the
same boards: **+3.0 points [-2.0, +8.0]**.

Thus against the paper's opponent the +1 model gains about the 1-3 points
the gpt-oss matches suggested, again not separable from zero at 100 boards.

**With the same +1 guesser on both teams** (2026-12-07, label
`clearspot-vs-gbtw-bothplusone-gptoss-test-p1`, seeds 0-299 of the test words,
both seatings, `clearplusone:order=rank` on gpt-oss for both teams; 34
minutes, about $0.01). This isolates the planning: the earlier gpt-oss
matches gave the +1 guesser to the history side only. **51.0% [48.7, 53.3]**
against gbt_win_value; boards won both seatings 27, lost both 21 (p = 0.47).
Mean k 2.56 against 2.66; own words per clue 1.92 against 1.91; assassin
9.2% of its games against 9.8%. Its +1 taken 155 times (own 101, neutral 42,
opponent 9, assassin 3): 57 at the end, 28 before the new clue's 2nd pick,
70 before its 3rd.

Thus, given a guesser that goes back, planning for it is worth about one
point with gpt-oss, as the indirect comparison suggested (+0.8), and not
separable from zero at 300 boards.

**Against the Sonnet spymaster, +1 guesser on both teams** (2026-12-10, label
`clearspot-full-vs-sonnet-bothplusone-test-p1`): as above, but Sonnet's team
also uses `clearplusone:order=rank` with Sonnet, so only the spymasters differ.
**63.0% [56.5, 69.5]**; both seatings won 39, lost 13. Each team took the +1
64 times (own 46 ours, 44 Sonnet's). Paired by board: −0.5 points [−5.0, +4.0]
against the one-sided 63.5%, +2.5 [−4.0, +9.0] against gbt_win_value's 60.5%.
