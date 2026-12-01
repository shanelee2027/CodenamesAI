# gbt_confident_plus_one

`codenames/spymasters/gbt_confident_plus_one.py`; the guesser is
`codenames/guessers/confident_plus_one.py` (spec `plusone:<confidence>:<guesser>`),
and the memory and the +1 are in `codenames/game.py`. Registry name
`gbt_confident_plus_one`, `confidence` 0.5.

## Why

The user's playtest (seed 2106190871): GLOW 4 for Bulb, Worm, Bug, Forest;
the user guessed Worm, Bulb, then Crystal (neutral), and meant to take Bug
with the +1 next turn. gbt_slip_recovery clued Bug again (STOMACH 2). It
remembers a word only after a careless click, and Crystal was a believed
pick: the GBT gave it 30% at that pick against Bug's 27%, so it put 4% on the
guesser holding Bug.

That was the wrong distinction. Any turn that ends on a wrong word leaves the
clue unfinished, and the guesser has a next word for it. But it takes that
word with the +1 only when it is sure of it (the user's example: 8 7 6 2 | 1.5
1 for a 4, a miss on the 2 does not make the 1.5 a sure word).

## The rule

After a turn ends on a wrong word (not itself a +1), take the old clue's GBT
scores over the board at the start of that turn, and the softmax at
temperature 1 over the words still unrevealed. If the top word has
probability at least `confidence`, the guesser remembers it and takes it as
the +1 at the end of its next turn, if that turn ends clean. Otherwise
nothing. In the GLOW game Bug has 0.62 (Wood 0.10).

The spymaster applies the same rule to the same scores, so it knows which
word the guesser holds, exactly so against the simulated guesser. Its W is
gbt_slip_recovery's +1 term with probability 1 on that word.

Scores are taken over the board at the start of the old turn, not after it:
the GBT's features are relative to the board, and scored over the smaller
board Bug falls to 0.49 (Wood 0.23), below the threshold.

## Results

(to come: the pairing gbt_confident_plus_one + `plusone:0.5:sim:fresh_split`
against gbt_win_value + `sim:fresh_split`, 1,000 test-word boards.)
