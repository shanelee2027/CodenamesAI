# gbt_endgame_guess

`codenames/spymasters/gbt_endgame_guess.py`; the rule is
`endgame_random_guess` in `codenames/game.py`. Registry name
`gbt_endgame_guess`.

## What changed from gbt_win_value

The user's idea: with 3 own words left against the opponent's 1, a clue for
all 3 may be hopeless while one for 2 is easy. Clue the 2, and have the
guesser take one more guess at random. Stopping after the 2 almost surely
loses, so a 1 in 8 chance can be worth more.

- **The convention.** When the opponent has exactly one word left and the
  guesser has found every word the clue announced with own words left, one
  more unrevealed word is revealed, uniformly at random (seeded by the board).
  The LLM guesser's prompt is unchanged. Only this model sets the flag.
- **The spymaster** counts the guess in W(c, k): finding all k and stopping,
  1 - V(1, a - k), becomes the expectation over the random word (ours: win if
  it was the last, else 1 - V(1, a - k - 1); neutral: as stopping; the
  opponent's last word or the assassin: 0). It clues fewer words than it has
  left only when that beats its best clue for all of them.

Before the match: gbt_win_value already announces every word it has left
when the opponent is at one word (525 of 525 such turns), and at 3 v 1
gpt-oss's third pick is ours 28% of the time given the first two, against
12% for a blind guess.

## Result: gpt-oss guessing

300 test-word boards, both seatings, both shortlist 1000, gpt-oss-120b (low)
(label `gbteg-vs-gbtw-test-p1`). 21 minutes, about $0.02 (most guesser calls
from the store).

| | gbt_endgame_guess | gbt_win_value |
|---|---|---|
| Win rate | **50.5%** [49.7, 51.3] | 49.5% |
| Assassin (share of its games) | 9.8% | 10.0% |

Boards won in both seatings 5 against 2, the other 293 split (p = 0.45).

- Endgame turns (opponent at one word, us at 2 or more): 208. The
  convention was chosen on 12 of them (5.8%): 3 v 1 clued as 2 seven times,
  4 v 1 as 3 four times, 5 v 1 as 4 once.
- The guesser found the clued words on 6 of the 12, so 6 random guesses: 2
  ours, 4 neutral. 2 of the 12 games were won.
- Games that reached an endgame turn: won 23.1% (208) against 22.1% (208).

The convention is sound but rarely the better choice: the clue still steers
the guesser, so its next pick beats a random one (28% against about 12%,
and a random pick loses on the spot 2 times in 8). At 12 uses in 600 games
the effect is too rare to measure; +1 point, not significant.

## Open

Not adopted. A guess informed by earlier clues (the leftover of a missed
clue) instead of a random one is the stronger version and needs a guesser
prompt; see leftover_plus_one_listener.
