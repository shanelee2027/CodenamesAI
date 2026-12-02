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
probability at least `confidence`, the guesser goes back with the +1 at the end of its next
turn, if that turn ends clean, on a word drawn from that softmax (usually the
top word, sometimes another, like every other pick in the GBT's model of the
guesser). Otherwise there is no +1. In the GLOW game Bug has 0.63, Wood
(the opponent's) 0.10, Forest 0.07.

The spymaster applies the same rule to the same scores, so it knows the
distribution the guesser draws from, exactly so against the simulated
guesser. Its W is gbt_slip_recovery's +1 term with that distribution.

A first version took the top word with probability 1 once it passed the
threshold. The user pointed out that this treats the +1 as a guarantee; on
the GLOW position it valued BREASTS 1 (Chest, then Bug with the +1) at 0.559.
With the draw, BREASTS 1 is 0.501 and BEAT 2 (Alarm and another, then the +1)
0.500, against STOMACH 2's 0.468.

Scores are taken over the board at the start of the old turn, not after it:
the GBT's features are relative to the board, and scored over the smaller
board Bug falls to 0.49 (Wood 0.23), below the threshold.

## Results

(to come: the pairing gbt_confident_plus_one + `plusone:0.5:sim:fresh_split`
against gbt_win_value + `sim:fresh_split`, 1,000 test-word boards.)
