# Working log

Record what was expected vs. what actually happened as work proceeds,
oldest first, one entry per piece of work. The log starts at the first
threshold-based baseline; the board, similarity tensor, guesser and
evaluation infrastructure it builds on are described in `README.md` and
`docs/iteration-architecture.md`. See `docs/worklog.md` for a short
checklist of what has been tried, `docs/versions/` for the models, and
`docs/design-decisions.md` for standing rationale.


## z_threshold baseline and cache/clue_stats.npz

Built the fifth baseline (`docs/versions/z_threshold.md` has the design
and sanity check). Two new modules, one script, one registry entry:
`codenames/clue_stats.py` (`ClueStats` dataclass -- per-clue mean/std over
all 400 board words, a rarity percentile, and `z_for_board`),
`scripts/data/build_clue_stats.py` (writes `cache/clue_stats.npz` +
`cache/clue_stats_meta.json`), `codenames/spymasters/z_threshold.py`
(`ZThresholdSpymaster`), and a `z_threshold` entry in
`configs/spymasters.json` with `"roles": ["baseline"]`.

Expected: percentile-to-z-threshold conversion at construction
(`statistics.NormalDist`, no scipy), a risk term over Gaussian noise in
cosine space weighted by each role's real reward magnitude so an assassin
costs 10x a neutral at equal margin, and the two required fallbacks (no
valid clue -> ignore role thresholds; no eligible clue -> force the
single best own word). All landed as designed; 21 new tests
(`tests/test_clue_stats.py`, `tests/test_z_threshold_spymaster.py`)
cover threshold filtering, the `MAX_CLUE_NUMBER` cap, revealed-word
exclusion, both fallbacks, determinism, legality, the assassin-vs-neutral
risk asymmetry, rarity filtering, and `ClueStats` rejecting a vocabulary
hash mismatch. 335 tests pass (314 + 21).

**Judgment call: `ClueStats`/`clue_stats` as an extra keyword-only
constructor argument.** The spec's seven tunable parameters don't include
a cache location or a way to inject a pre-built `ClueStats`, but tests
need small synthetic fixtures rather than the real 256MB tensor + 2.7MB
cache, and `top_clues(ctx, sims, k)`'s signature is fixed by
`spymasters/base.py` -- there's nowhere else to pass one in per-call. Added
`cache_dir`/`clue_stats` as keyword-only, defaulting to the real load path,
so registry/production use is unaffected and tests can hand in a
synthetic instance directly.

**Sanity check surprised in one way, worth flagging even though it
checked out.** Every one of 10 real holdout boards announced number=4
(the max) for its top clue. Verified this isn't a single runaway "hub"
word dominating every board -- the true max own-word count across the
whole 111,440-word vocabulary per board was only 5-7, and hundreds to
~1,300 distinct clues cleared the k>=4 bar per board. It's simply common
for *some* clue among an 11,000-candidate pool to beat 4 of a random
9-word own set at only a 90th-percentile bar. Not a bug, but it means
`own_top=0.10` with `MAX_CLUE_NUMBER=4` makes "announce 4" the modal
outcome on a fresh board under the defaults -- worth a sweep before this
baseline's numbers get quoted as typical.

**Environment note, not a design issue:** this worktree's `cache/`
started empty (correctly gitignored) while the real ~256MB similarity
tensor lives in the main checkout's `cache/`. Symlinked the four
similarity-tensor files into this worktree's `cache/` to run
`build_clue_stats.py` and the sanity check against real data without
copying 267MB. Separately hit a real footgun worth recording: running
`python scripts/data/build_clue_stats.py` directly puts the script's own
directory first on `sys.path`, and an editable install of this package
(pointing at the main checkout) then shadows this worktree's `codenames/`
package entirely -- the first attempt silently computed against and wrote
into the *main checkout's* `cache/`, not this worktree's. Caught it by
checking where the output landed, deleted the stray files there, and
reran with the worktree root explicitly inserted ahead of the script's
directory on `sys.path`. Anyone running a `scripts/` entry point directly
(not via pytest, which doesn't hit this) in a worktree with an editable
install pointed elsewhere should watch for this.

## expected_words baseline: replaces z_threshold entirely

Implemented the threshold-free baseline `docs/versions/expected_words.md`
describes: `codenames/spymasters/expected_words.py`
(`ExpectedWordsSpymaster`), registry entry `expected_words`, and deleted
`z_threshold.py`/its test/its config entry/its registry entry/its doc
rather than keeping both around. One metric,
`score(clue, k) = gain(k) - penalty(k)`, replaces the old own/neutral/
opponent/assassin thresholds and their three-stage fallback chain --
every `(clue, k)` pair now scores finite, so there's no "no valid clue"
state to fall back out of.

**Refactored the metric's core algebra into a standalone pure function,
`gain_and_penalty(a, b, costs, tau_gain, tau_pen)`, not required by the
spec.** It takes plain numpy arrays (no `ClueStats`/`SimilarityTensor`),
so the sub-linear `gain` term -- the property the spec explicitly says
not to "simplify" away -- can be unit-tested against hand-computed
z-scores directly, instead of only observable indirectly through a full
board/clue-vocabulary fixture. `_score_all_clues` just calls it. Judgment
call, not a spec requirement; flagging since it's a structural choice
someone reviewing the diff might ask about.

**Judgment call: the spec's "assassin proximity penalised ~10x a
neutral" doesn't match `ROLE_REWARD` as written.** `ROLE_REWARD` gives
neutral=-0.2, opponent=-1.0, assassin=-10.0 -- assassin costs the
*opponent* role exactly 10x at equal margin, but a *neutral* 50x (10.0 /
0.2), not 10x. Wrote both tests: one asserting the exact 10x ratio
against `opponent` (matching the spec's number precisely), and one
asserting the actual 50x ratio against `neutral` (matching the spec's
role, documenting the real number rather than asserting a false "10x").
Did not change `ROLE_REWARD` -- that's `codenames/game.py`'s own reward
formula, out of scope here, and the task said implement the design
exactly.

**Verification numbers** (40 fresh `load_holdout_wordlist()` boards):
mean announced number 2.025 (expected ~2.0), distribution concentrated
on k=2 (37/40), median assassin margin +4.32 (expected ~+4.3), worst
+2.40 (expected ~+2.4) -- all within the validated design's targets.
Smoke test (`run_two_team_arena.py --n-boards 100`) against all three
synthetic guessers played legally and finished every game; assassin-hit
rate 0.0%/14.0%/23.0% for numberbatch/glove/wikipedia2vec respectively,
reproducing `z_threshold.md`'s cross-space-assassin pattern as expected
(inherited, not re-derived -- this model still selects on a single
space).

Hit the same editable-install-shadows-the-worktree footgun the previous
log entry already flagged, from the other direction: running
`scripts/pipeline/run_two_team_arena.py` directly picked up the *main
checkout's* `codenames` package (still had `z_threshold`, not
`expected_words`) even after clearing `__pycache__`, because the script's
own directory (not the repo root) is what Python puts on `sys.path[0]`.
Fixed by running with `PYTHONPATH=.` from the repo root rather than
editing `sys.path` in the script itself. 340 tests pass (335 - 17
deleted z_threshold tests + 19 new expected_words tests + 3 pre-existing
uncommitted changes already in this worktree at session start).

## Sizing the first paid evaluation

Before spending anything on the LLM guesser, measured what 50 two-team
games (baseline spymaster on both sides) would actually cost. Simulated
the games locally with a wrapper guesser that builds the exact prompt
`LLMGuesser` would send, records its size, then delegates the ranking to
`noisy_numberbatch` -- so the call count and prompt sizes are real
without spending anything.

**Measured:** 14.3 guesser calls per game (min 10, max 22), **715 calls**
for 50 games; mean 17.0 candidate words per call (not 25 -- most turns
happen after some words are revealed); prompt 533 chars ~ 165 tokens.
`LLMGuesser.max_tokens` is 512, which bounds worst-case output at 366k
tokens for the whole run regardless of how much the model thinks.

Priced the proposal to have the model return only the `n` words it would
guess instead of the full ranking. The full JSON array averages **158
chars ~ 44 tokens**; top-n only averages 11 chars ~ 3 tokens. Saving is
~41 tokens/call, **~$2.20 of a ~$20-27 run (~10%)**, because thinking
tokens bill as output and don't shrink when the answer does -- the model
still weighs all 17 words to name 1. Not taken: the full ranking is the
only way to see *where* the assassin sat when a clue fails, which is the
data that calibrates sigma, and `_parse_ranking`'s board-order fallback
would silently become the normal path for the unranked words. The
non-cost argument for top-n (it's the task a real guesser performs) is a
separate methodology question, not a budget one.

Note these dollar figures assume $15/$75 per Mtok and, more importantly,
*estimate* the thinking/text split rather than measuring it.
`scripts/tools/probe_llm_cost.py` settles it for a few cents: it runs
real board positions through the API, splits `usage.output_tokens` into
visible text (measured with the free `count_tokens` endpoint) and
inferred thinking, and projects to 715 calls. It also doubles as the
first live exercise of the eval path, which until now has only ever run
against mocks -- its last stage makes one real `LLMGuesser` call and
checks that the response parses, the disk cache writes, and a fresh
instance reads the same ranking back.

Rejected using the Claude subscription (`claude -p` / the Agent SDK)
instead of the API. It would be free at the margin, but ships the harness
system prompt and tool definitions with every 165-token request, spawns a
process per call, and -- the reason that actually decides it -- gives up
exact model pinning. `CLAUDE.md` already names `cache/llm_store.db` as
the only thing making past evaluations reproducible; "Messages API,
model=claude-opus-5, effort=medium" is defensible in a viva, "shelled out
to my IDE assistant" is not.

## Clue legality was letting near-identical clues through

Found while reading the first live Opus responses: for the clue `centre`
the guesser answered `["Center"]` -- the board word, in British spelling.
`is_legal_clue` only rejected substring/stem overlap, and neither
"centre" nor "center" contains the other.

Not a one-off. Over 60 fresh holdout boards, **6 (10%)** of the
baseline's chosen clues were forms of an intended word: `mexican`/Mexico,
`canadian`/Canada (x2), `changing`/Change, `led`/Lead, plus
`centre`/Center from the probe. Every one is illegal at a real table, and
every one scored **z between +8.8 and +12.5** against a typical winning
clue of +4 to +6 -- they win *because* they are the same word. Left in,
they would have inflated the paid evaluation by ~10% of turns, and Opus
takes them instantly.

**Rejected: fuzzy string similarity.** `SequenceMatcher(...).ratio() >=
0.8` was the obvious catch-all and is badly wrong here. It forbade
`able`/Marble, `after`/Water, `agree`/Green, `am`/Arm, `bar`/Bear,
`bat`/Beat -- coincidental letter overlap, not shared roots -- putting
**7.0%** of the admissible pool out of reach to catch two extra cases.
Short words are where it fails worst, since a single shared letter pair
moves the ratio a long way.

**Taken: shared prefix, plus targeted normalization.** Measured over the
full 11,145-clue admissible pool x 400 board words:

| rule | catches | pool affected |
|---|---|---|
| prefix >= 4 | 4/6 | 5.16% |
| **prefix >= 5 + spelling fold** | **4/6** | **1.04%** |
| prefix >= 6 + spelling fold | 1/6 | 0.18% |
| prefix >= 5 or ratio >= 0.8 | 5/6 | 6.99% |

Five characters is the knee. Added alongside it: British/American folding
(`-re`->`-er`, `-our`->`-or`, `-ise`->`-ize`) and suffix stripping with
`-e` restoration and consonant de-doubling, which reaches `coding`/Code
and `batter`/Bat.

Two mistakes worth recording, both caught by tests rather than by
reasoning. First, stripped stems were initially compared by *substring*,
which made `amazing`/Amazon illegal -- "amaz" sits inside "amazon"
sharing no root. Stems now participate only in equality and prefix
comparisons; whole surface forms keep the substring rule, where
containment means something. Second, spelling was folded before stripping
but not after, so `centres` never reached `center` and survived the first
fix; the fold now runs on both.

**Result:** 6/60 boards -> 1/60. The survivor is `led`/Lead, an irregular
past tense no dependency-free rule sees, documented as a known gap
alongside mouse/mice. Cost is a mean 2.4% of the clue pool per board
(min 1.6%, max 3.4%). 376 tests pass.

## Sonnet vs. Opus as the evaluation guesser

Asked whether the cheaper model would be much worse. Measured rather than
assumed: 25 real positions spanning openings through late game, each
model handed the exact prompt `LLMGuesser` sends, each ranking scored the
way `play_turn` would (walk it, count own words until the first non-own
word). `scripts/tools/compare_guesser_models.py`.

| model | own/turn | assassin | opponent | neutral | clean |
|---|---|---|---|---|---|
| claude-opus-5, medium | 1.36 | 0 | 2 | 4 | 19 |
| claude-sonnet-5, medium | 1.40 | 0 | 1 | 4 | 20 |

Paired difference **-0.04 own/turn, se 0.091, t = -0.44**, 95% CI
[-0.22, +0.14]. They produced identical guess sequences on 18/25
positions and the same top word on 22/25; of the 5 positions where yield
differed, Sonnet was ahead on 3. Assassin rank was median 12 for both,
reaching the top 3 twice for Opus and once for Sonnet.

No detectable difference, at roughly a fifth the cost (~$3.20 vs ~$16 per
50 games). **The sample cannot rule out a small gap** -- +/-0.22 on a base
of 1.4 is +/-16%, so this excludes "a lot worse", not "slightly worse".

Kept Opus for the headline evaluation anyway. Cost is not the binding
constraint at $16 paid once into a cache, and "evaluated against the
strongest available guesser" is the more defensible claim when the number
is being defended orally. Sonnet is the right choice for development
runs, where the same positions get replayed often.

**Correction: a claimed validation of the Poisson-binomial change was a
bug in the reporting script.** The first version of this entry reported
that only ~32% of revealed own words were the spymaster's intended top-k,
and read that as evidence for scoring N rather than a fixed top-k set.
Wrong. `collect_positions` built `intended` as `own[:number]` in *board
order*, never sorting by similarity -- so for the clue HILARIOUS it named
Ketchup (z -0.1) as intended while Comic sat at z +9.5. Almost every
"surprise" was the script mislabelling the correct answer.

Corrected: the intended hit rate is **76% (Opus) / 81% (Sonnet)**, and
only **2 of 25** positions had any unintended own word taken:

- `EXTREME 3` (seed 5008): took Cold +4.0, Scale +3.7, Center +2.3 where
  Nut +2.6 was intended -- a 0.3 near-tie, yield unchanged at 3/3.
- `TROUSERS 2` (seed 5021): took Pants +10.3 and **Fly +0.9** over Suit
  +5.1. Fly is the zip on a pair of trousers; Numberbatch has the
  category relation to Suit but not the part-of relation to Fly. Yield
  unchanged at 2/2.

The Poisson-binomial fix stands on its own terms -- it is verified
against a 3M-sample Monte Carlo to +/-0.002 (see 783f7da), which is a
mathematical result and does not depend on this measurement. It simply
does not have the empirical support claimed here. If anything the
opposite is worth chasing: 76-81% agreement with our own z-ordering
suggests **sigma = 2.5 is too pessimistic**, and is the first real
evidence available for choosing it.

## Polysemy is where a static embedding can't follow the guesser

Chased the one interesting divergence from the model comparison. On seed
5021, clue `TROUSERS 2`, the guesser took **Fly** (+0.9) over **Suit**
(+5.1) -- the zip on a pair of trousers. All three spaces rank it the
same way, so this is not a Numberbatch quirk:

| space | Pants | Suit | Fly |
|---|---|---|---|
| numberbatch | +10.32 | +5.15 | +0.88 |
| glove | +7.79 | +3.72 | +0.60 |
| wikipedia2vec | +7.50 | +3.44 | +0.62 |

Probing `Fly` against clues aimed at each of its senses shows why (z,
numberbatch / glove / wikipedia2vec): airplane 4.79/3.60/3.51, mosquito
4.56/2.03/2.93, insect 4.46/1.97/2.09, wing 4.29/2.03/2.53, fishing
2.86/2.34/2.44 -- against zipper 1.70/0.21/0.90, pants 1.11/0.77/0.83,
trousers 0.88/0.60/0.62, button -0.22/0.40/0.39.

Five senses (insect, aviation, fly-fishing, a baseball fly ball, the
garment) share one vector, which sits near the centroid of the frequent
ones. The garment sense is the rarest and contributes almost nothing --
even `zipper`, the most direct probe available, reaches only +1.70 in the
best space. The association is not absent, it is swamped. An LLM
disambiguates from context and simply does not have this failure.

Two consequences:

**The cross-space veto will not address this class of error.** It targets
spaces *disagreeing*; here all three agree and are all wrong together,
because they share the one-vector-per-type limitation and similar
training corpora. Still worth building for the assassin problem -- just
not for this.

**It is a structured deviation, not the noise the model assumes.**
`expected_words` posits zhat = z + eps with eps ~ N(0, sigma^2)
independent across words. Polysemy produces word-specific systematic
offsets: `Fly` is reliably underrated under any garment clue, in every
space, every time. This is the weakest assumption in
docs/clue-selection-theory.html and the one most likely to be challenged;
better to have measured it than to be asked about it cold.

It cuts favourably too. When the guesser sees a connection we don't, we
collect a word we didn't plan for -- and since 783f7da the objective
scores *any* own word clearing D, so that upside is counted. Before it,
it was not.

## 2026-09-15 — centroid vs expected_words, 100 games against Claude Sonnet

First head-to-head between two spymasters rather than self-play, and the
first paid run since the training pipeline was removed. 50 boards, each
played twice with the sides swapped (team A holds 9 words and moves
first, team B holds 8 — a one-sided run measures the seating), guesser
`claude-sonnet-5` at effort medium on both sides. 100 games, 220s at 48
workers, ~1,660 new API calls (~$8). Recorded in `cache/llm_store.db`
under `centroid-vs-expected_words+llm-sonnet|A=...`.

**Expected:** `expected_words` to win clearly. It is the model the
project is built around, it has an explicit distractor penalty, and
`centroid` has no assassin-avoidance of any kind.

**Got:** a coin flip on win rate, and a large, real difference in how the
games were lost.

| | win% (95% CI) | assassin% (95% CI) | mean k | own/clue | own% |
|---|---|---|---|---|---|
| `centroid` | 49 [39.4, 58.7] | 13 [7.8, 21.0] | 1.47 | 1.14 | 81.0 |
| `expected_words` | 51 [41.3, 60.6] | 3 [1.0, 8.5] | 1.16 | 1.07 | 93.2 |

The win rate is nothing: 51–49, CIs almost entirely overlapping. The
paired view is blunter still — of 50 boards, only **17 were won by the
same model under both seatings** (9 `expected_words`, 8 `centroid`), and
the other 33 flipped with the seat. Board and seating dominate the
spymaster difference at this sample size.

The assassin rate is real: 13% vs 3%, z = 2.61, **p = 0.009**. And the
mechanism is visible in the transcripts rather than inferred. Of
`centroid`'s 13 assassin losses, **7 were on the guesser's very first
pick** — `wool` → Australia, `queen` → England, `shoe` → Boot,
`smurfs` → Comic, `austria` → Czech, `filed` → Chocolate,
`straight` → Ruler. The clue's single nearest board word *was* the
assassin. That is exactly what a centroid of own-word vectors with no
distractor term should do, and it had never been demonstrated against a
real listener.

**Why the safety doesn't convert into wins.** `expected_words` is
strictly better per guess (93.2% own vs 81.0%) and 4x safer, but slower:
mean announced number 1.16 vs 1.47, words revealed per clue 1.07 vs 1.14.
It buys safety with pace, and over a full game the two cancel almost
exactly. Worth stating plainly because "safer model, same win rate" is a
result about the *reward function*, not about the model — at
`sigma = 2.5` the penalty term is pricing the assassin high enough to
suppress large `k` nearly everywhere.

**Caveat that limits what this shows.** Sonnet at medium effort is the
listener `sigma = 2.5` was itself chosen against
(`scripts/tools/sweep_sigma.py`, see `docs/versions/expected_words.md`).
So `expected_words` is playing to a listener it was calibrated for and
`centroid` is not. The frozen Opus suite remains the untainted
comparison; this run is a diagnostic, not an evaluation result.

**Incidental:** `expected_words` played the clue `rn` (seed 5), which is
not a word. The clue vocabulary is the intersection of three embedding
spaces with a rarity filter, and that still admits tokenization debris.
A part-of-speech / real-word filter on the clue vocabulary is worth
doing before any headline number is quoted.

## 2026-09-15 — why the matchup's mean k (1.16) is far below the sweep's (1.72)

Chasing a discrepancy noticed in the matchup above: `expected_words`
announced a mean number of 1.16 there, against 1.72 reported for
sigma=2.5 in `docs/clue-selection-theory.tex`'s sweep and 1.83 in
783f7da's commit message. Both numbers are correctly computed. They
measure different board distributions, and the difference is a flaw in
how sigma was chosen.

Reproduced the 1.72 exactly by running the current model over
`scripts/tools/sweep_sigma.py::positions()`, so the tex is right about
what it measured. Fresh boards give 1.54, and the clue vocabulary is not
involved: the default 400-word list and the 150-word holdout both give
1.54 on fresh boards.

**The cause.** `positions()` builds mid-game boards by revealing
`(i * 2) % 13` words chosen **uniformly at random** from all 25. But 16
of the 25 cards are distractors, so uniform reveals clear distractors
about 1.8x faster than own words, and the board gets *easier* as it
progresses. Real play does the opposite: the guesser picks an own word
93% of the time, so own words deplete first and the distractor field
stays dense. The board gets *harder*.

Live distractors at the same number of live own words:

| own left | `positions()` | real games |
|---|---|---|
| 9 | 14.5 | 16.0 |
| 8 | 13.1 | 15.1 |
| 7 | 12.1 | 14.4 |
| 6 | 10.4 | 13.2 |
| 5 | 10.2 | 12.3 |
| 4 |  9.8 | 10.9 |

**Decomposition of the 1.72 -> 1.16 gap:**

- **0.41 (72%)** — the positions are easier at a matched own-count, per
  the table above, so the model announces bigger numbers on them.
- **0.15 (28%)** — which positions occur at all. Real games spend 30% of
  turns at <= 3 own words left, where `k <= min(own, 4)` forces the
  number to 1; `positions()` puts 3% of its boards there and its
  `remaining(OWN) >= 2` filter excludes the rest. (That filter alone is
  minor: excluding those turns from the real games moves 1.16 to 1.17.)

Announced k by own words remaining, real games, 592 turns:

| own left | 9 | 8 | 7 | 6 | 5 | 4 | <=3 |
|---|---|---|---|---|---|---|---|
| turns | 50 | 62 | 65 | 77 | 80 | 78 | 180 |
| mean k | 1.54 | 1.56 | 1.22 | 1.12 | 1.06 | 1.05 | 1.00 |

**Why this matters beyond the discrepancy.** sigma=2.5 was selected by
that sweep — it is the only free parameter of the project's only model,
and it was tuned on a distribution of boards that real games never
visit. The sweep's reward-per-turn curve therefore peaks where it does
under systematically easy positions. Whether the peak moves under
realistic positions is unmeasured; the fix is to build sweep positions by
playing real games and snapshotting them, rather than by revealing cards
at random. That re-run costs API money and has not been done.

`positions()`'s own docstring says the intent was "boards spanning the
arc of a game, not just openings," so this is an implementation flaw in
the approximation, not a deliberate choice.

## 2026-09-17 — sigma re-swept on simulated positions: no basis to move it

Acting on the previous entry: `positions()` built sweep boards by
revealing cards at random, which made them easier than real play, so the
sigma that the only model's only free parameter was set to had been
chosen on a distribution real games never visit. Re-ran the sweep with
each sigma scored on positions its *own* play reaches
(`sweep_sigma.py --simulate 25`, Claude Sonnet at medium effort, 100
positions per sigma, 881 calls, ~$4).

**The correction validated first, for free.** Mean announced number at
sigma=2.5: 1.72 under random reveals, **1.20** under simulated positions,
1.22 under snapshots of recorded games — against **1.16** measured in the
100 real games of the centroid matchup. The diagnosis was right and the
new position source reproduces real play. The sweep's own table then
reported 1.16 at sigma=2.5, matching the matchup exactly.

**Expected:** a shifted optimum, since the old boards were systematically
easy. (I guessed it would move up, toward more caution. Wrong on two
counts.)

**Got:** no optimum worth acting on.

| sigma | announced | delivered | reward | s.e. | assassin | clean |
|---|---|---|---|---|---|---|
| 0.25 | 3.67 | 1.39 | 0.232 | 0.281 | 8 | 13 |
| 0.5 | 3.37 | 1.37 | 0.488 | 0.271 | 5 | 20 |
| **1.0** | 2.78 | 1.69 | **1.106** | 0.235 | 3 | 47 |
| 1.5 | 1.95 | 1.34 | 0.852 | 0.198 | 3 | 63 |
| 2.0 | 1.39 | 1.15 | 0.978 | 0.119 | 1 | 83 |
| 2.5 | 1.16 | 1.06 | 0.984 | 0.058 | 0 | 90 |
| 3.0 | 1.10 | 1.03 | 0.984 | 0.049 | 0 | 93 |
| 4.0 | 1.01 | 0.96 | 0.926 | 0.034 | 0 | 95 |
| 6.0 | 1.00 | 0.92 | 0.798 | 0.114 | 1 | 92 |
| 10.0 | 1.00 | 0.71 | 0.400 | 0.163 | 2 | 71 |

sigma=1.0 has the highest mean, and is not significantly better than
anything: vs 1.5 p=0.41, vs 2.0 p=0.63, vs 2.5 p=0.62, vs 3.0 p=0.61, vs
4.0 p=0.45. Its apparent lead is an artifact of its own variance.

**The errors are strongly heteroscedastic, and that is the lesson.**
Reward sd is 2.35 at sigma=1.0 against 0.58 at sigma=2.5, because a
larger announced number means occasional -10 assassin turns. Taking the
argmax of a noisy curve whose arms have 4-5x different variance
systematically favours the high-variance arm -- it has the most chances
to look good by luck. The original sweep reported no standard errors at
all, which is how sigma=2.5 (1.314) came to look like a clean peak over
2.0 (1.172) and 3.0 (1.174) when those three differ by less than one
s.e. The table now prints s.e. per row.

**Separating them is not affordable.** sigma=1.0 vs sigma=2.5 would need
~3,100 positions per arm for 80% power, roughly $253 for those two arms
alone, against $4 for the whole sweep at n=100.

**Decision: keep sigma=2.5.** Not because it won -- nothing won -- but
because it is statistically indistinguishable from the nominal best while
having the tightest error bar (0.058), zero assassin hits in 100
positions, and 90/100 clean finishes. Moving it would be chasing noise.
sigma=3.0 is an equally defensible choice on identical evidence (0.984,
s.e. 0.049, 93 clean); there is no reason to prefer either.

What genuinely changed is confidence in the number rather than the number
itself: sigma=2.5 was previously justified by a peak that the corrected
positions do not reproduce (1.314 there, 0.984 here), and is now
justified by being indistinguishable from every plausible alternative
while carrying the least risk.

**Incidental, on CPU cost.** The sweep needs ~7,000 full-vocabulary clue
searches at ~530ms each -- an hour serially. torch defaults to 8 intra-op
threads and they return almost nothing on this shape of work: 604ms on
one thread against 526ms on eight, 1.15x for 8 cores. One process per
core with `OMP_NUM_THREADS=1` set *before* torch imports (setting
`torch.set_num_threads(1)` afterwards is too late -- the OpenMP pool
already exists and busy-waits) brings it to ~7 min of CPU phase. Kernel
time stayed high (39 min) even after the fix, so something else is still
contending; not chased further.

## 2026-09-17 — sigma=1.5 beats sigma=2.5 by 19 points, and the sweep ranked them backwards

`expected_words[sigma=1.5]` vs `centroid`, 50 boards x both seatings, Claude
Sonnet at medium effort -- the same seeds, opponent and listener as the
sigma=2.5 matchup already in the store, so the two are directly comparable.

| | win% (95% CI) | assassin% | mean k | own/clue | own% |
|---|---|---|---|---|---|
| sigma=2.5 | 51 [41.3, 60.6] | 3 | 1.16 | 1.07 | 93.2 |
| **sigma=1.5** | **70 [60.4, 78.1]** | 6 | 1.93 | **1.33** | 78.9 |

+19pp, z = 2.75, **p = 0.006**. Paired by board it is the same story: sigma=1.5
won more games on 21 boards, fewer on 6, tied on 23 (sign test p = 0.006).

The mechanism is pace. sigma=1.5 is less accurate per guess (78.9% own against
93.2%) and hits the assassin twice as often (6% against 3%), but delivers 1.33
own words per clue against 1.07, and over a full game that compounds into a
decisive lead. sigma=2.5's caution was buying accuracy that did not pay.

**The part that matters beyond the parameter: the per-turn reward proxy ranked
these backwards.** The simulated sweep scored sigma=1.5 at 0.852 -- the *worst*
of the 1.0-3.0 range -- against sigma=2.5's 0.984. In real games sigma=1.5 wins
19 points more. That proxy is the only basis on which sigma has ever been
chosen, and it is now known to be anti-correlated with game outcomes over at
least part of the range. The likely cause: per-turn reward charges -10 for an
assassin and +1 per word, which overweights rare catastrophes against the
compounding value of pace, and it scores isolated turns that are never played
forward, so it cannot see a game lost on the clock.

Not yet acted on. Two things first: this is one weak opponent (faster play beats
a weak opponent more reliably than a strong one), and sigma=1.0 is untested but
announces bigger still (2.19 pooled) -- it may be better again or past the peak.

## 2026-09-17 — cache-blocking the clue search: tried, measured, reverted

`gain_and_penalty` scores all ~11k candidates at once, allocating ~68MB for one
intermediate. Candidates never interact, so blocking into cache-sized slices is
an exact refactor. An isolated benchmark showed 3.55x at block=128, bit-identical
output (max|diff| = 0).

**The 3.55x was a benchmarking error.** That test ran one process against
worst-case *fresh-board* array dimensions while 16 arc workers were saturating
memory bandwidth, so it measured a starved process rather than the workload.
A/B on the real thing -- the arc tool, 16 workers, 8 games per sigma each way:

    unblocked     94.69s wall, 1264.64 user, 33.79 sys
    blocked(128)  94.41s wall, 1272.04 user, 24.21 sys

No difference, and none on an idle single process either (507ms unblocked vs
525ms blocked). Real arc turns are mostly mid-game, where n_own and n_non_own
have shrunk and the arrays are already cache-resident; the optimization solved a
problem this workload does not have. Reverted rather than kept as harmless
complexity in the model's hot path.

**Where the 20 minutes actually goes**, since that was the original question:
85% core occupancy, so the pool is not the limit. Each clue search costs 0.60s
of CPU alone but 1.71s when 16 run at once -- memory-bandwidth contention -- so
effective speedup is 4.6x on 16 cores, not 16x. ~10,000 clue searches at that
rate is the runtime. Making it faster needs a cheaper search, not more workers,
and candidate blocking is not that lever.

## 2026-09-17 — gpt-oss-120B as a cheap listener: two silent bugs before any data

Goal: a listener cheap enough to afford a sigma sweep with enough games to
settle the sigma=1.5 vs 2.5 question that the per-turn proxy got backwards.
Picked `openai/gpt-oss-120b` on DeepInfra, wired through a new
`OpenAICompatGuesser`, and sampled 5 real recorded positions beside Sonnet
before spending anything at scale.

**Expected:** a qualitative read on how the open-weight model interprets clues.
**Got:** rankings that were identical to the board's own order in all five
positions, for *both* models on some of them. Two independent bugs.

**Bug 1 — the guesser fabricated rankings.** gpt-oss-120b is a reasoning model:
chain of thought goes in `reasoning_content`, the answer in `content`. Left
unset, `reasoning_effort` defaults to medium; with `max_tokens=512` it spent all
512 on reasoning and returned `finish_reason="length"` with `content=""`.
`LLMGuesser._parse_ranking` is deliberately tolerant -- it backfills anything the
model omitted from board order -- so an empty response became a complete,
well-formed, entirely fabricated ranking, cached to `cache/llm_store.db` as if
paid for. Nothing in the output said so.

Board order is role-shuffled (`codenames/board.py`), so in play this degrades to
a *random* guesser, not a biased one. That is the dangerous part: a sweep run
this way would have reported "the open-weight model is a weak listener" and
looked entirely normal. It would not have crashed.

Fixed by making `OpenAICompatGuesser` strict where the Anthropic guesser is
tolerant: reject `finish_reason="length"`, empty content, or a response naming
fewer than `min_coverage` (0.8) of the candidates; retry once at double budget,
then raise. Deliberately *not* done by changing `_parse_ranking`, which the
Anthropic path and 5,742 cached rows depend on and which is correct for its own
case. Defaults moved to `reasoning_effort="low"`, `max_tokens=4096`. Eight
regression tests added; the 5 poisoned rows were deleted from the store.

**Bug 2 — the sampler leaked the answer.** `sample_guesser.py` built its
candidate list by iterating the recorded board, which is stored grouped by role,
so the prompt listed every own word, then every opponent word, then neutrals.
That both hands the model block structure to exploit and makes a board-order
fallback score a perfect 4/4 for team A and 0/4 for team B -- which is exactly
the pattern the first run showed. Real play passes `board.words` order. The
original order is not recoverable from the record, so the fix is a per-position
shuffle seeded by (seed, clue).

**After both fixes, on the same 5 positions:** gpt-oss-120b took 11/16 intended
words, Sonnet 5 took 11/16. Identical top-3 on `munich` and `infrared`; gpt-oss
beat Sonnet 4/4 vs 3/4 on `accidentally` and ranked the assassin lower (safer) on
`mice` (8 vs 5). n=5 is anecdotal and is not evidence of parity -- it is only
evidence that the cheap model reads clues in the same kind of way.

**Cost, measured head to head on one 25-word position rather than from token
prices:** Sonnet 5 at effort=medium $0.00477/call (250 in, 427 out);
gpt-oss-120b at effort=low $0.000102 (555 completion tokens) -- **47x cheaper**;
at effort=medium $0.000775 (4509 completion tokens), only 6x cheaper. Per token
the open-weight model is ~55x cheaper, so most of the advantage is spent on
reasoning tokens. The effort setting, not the sticker price, is what decides
whether this is worth doing -- and an earlier note in this repo claiming
"~1/150th of Sonnet" was a per-token figure that ignored that entirely.

**Standing caution.** The tolerant parser is the right default for a guesser
that either answers or errors. It is the wrong default for anything that can
return a well-formed empty response. Any future listener on a reasoning model
needs the strict path, and any listener at all should be sampled on a handful of
real positions before a paid run -- this cost $0.0005 to find and would have
cost the whole sweep to miss.

## 2026-09-17 — sigma measured from cached rankings: ~2.0, and it is not constant

`expected_words`'s `sigma` had never been measured. It was picked from the
announced-number distribution on fresh boards, and the per-turn proxy that
later re-picked it turned out to rank values backwards against real outcomes.
Meanwhile DeepInfra caps us at ~0.6 calls/s (measured: 429 "Model busy" at
32-way concurrency), which puts a 4-arm game sweep at ~11 hours.

Shane's idea, and it is the better experiment: the model says a listener
perceives `z_w + eps_w` and picks the max, and cache/llm_store.db already
holds 5,747 rankings bought by earlier runs. That is a direct observation of
the thing sigma parameterises. No new API calls at all.

**Estimator.** Thurstone Case V with *known* utilities -- the z-scores come
from the tensor, so sigma is the only unknown. Scored on the listener's top
pick, where conditioning on the winner's own noise makes the field
independent and the probability is an exact 1-D Gaussian integral.

Two cheaper extensions were implemented, measured against planted sigmas, and
discarded. The "probability this is the max of what remains, multiplied along
the ranking" factorisation is exact only under Gumbel noise (Luce's axiom),
not Gaussian; the pairwise composite conditions each pair on the winner
having already won, which is a selection effect:

    true sigma   exact top-1   sequential   pairwise(top3)
          0.50         0.493       --             0.415
          1.00         1.003       --             0.783
          2.00         2.004      ~2.9            1.547
          4.00         4.121       --             2.927

Only the exact top-1 likelihood survives. `tests/test_listener_fit.py` plants
sigmas and checks recovery before any number off real data is believed.

**Result** (space=numberbatch, turn rankings only):

    listener                          n     sigma      95% LI   obs top1  sim top1
    claude-sonnet-5+effort=medium  3403     2.056  [2.00,2.11]     0.764     0.746
    claude-sonnet-5                 770     2.009  [1.90,2.13]     0.683     0.671
    deepinfra/gpt-oss-120b+low      352     2.195  [2.04,2.37]     0.798     0.770

**The calibration check passes**: simulated top-1 rates land within ~2 points
of observed and mean z-ranks within ~0.2, so sigma is measuring noise rather
than absorbing gross misspecification. Effort barely moves Sonnet (2.06 vs
2.01, overlapping intervals).

**gpt-oss-120b's interval overlaps Sonnet's.** That is much stronger support
for the cheap listener than the n=5 qualitative sample, and it cost nothing.

**But sigma is not constant**, which the single-parameter model assumes:

    by announced k:   k=1 1.97   k=2 2.00   k=3 2.17   k=4 2.63
    by board size:  9-13 1.84  14-18 2.04  19-25 2.18

Board size is already inside the model (more candidates, more chances a
distractor wins on noise), so sigma rising with n means real errors grow
faster than Gaussian noise predicts -- heavier tails. Two confounds keep this
from being a clean decomposition: k was chosen by the spymaster, so k=4 clues
are a selected subset where it believed four words were reachable and part of
that 2.63 is its own optimism regressing to the mean; and k and board size
are themselves correlated, since big boards are early game.

**What this does and does not settle.** The shipped sigma is 2.5; the
descriptive fit is ~2.06. But real games said sigma=1.5 beats sigma=2.5
70-30 against centroid. Those are not in conflict -- they answer different
questions. The listener genuinely behaves like sigma~2.0, and a spymaster
apparently still plays better believing sigma=1.5, i.e. being optimistic,
announcing bigger, and moving faster. In a race, tempo is worth more than the
per-turn expected-value objective (with its -10 assassin charge) credits.
Descriptive sigma and playing sigma are separate quantities and must be
reported as such; this measures only the first.

**Open, and now concrete:** sigma(k) rising with k means one global sigma is a
compromise that is over-optimistic about large-k clues. A `sigma = a + b*k`
variant is a real, data-grounded candidate for the next model -- but the
selection confound above has to be handled first, since fitting sigma(k) on
clues whose k the spymaster chose would bake its own optimism into the fit.

## 2026-09-17 — sigma=2.0 played for real: the measured sigma is not the best sigma

The listener fit put Sonnet at sigma=2.06 [2.00, 2.11]. Shipped is 2.5, and
the only head-to-head said 1.5 beat 2.5. So the obvious question was what the
*measured* value actually does in games. sigma=2.0 had never been played --
only simulated in the clue-number arc.

Ran it on the same footing as the others: 50 boards (seeds 0-49), sides
swapped, vs centroid, Sonnet at effort=medium. 1,014 newly billed calls out
of 1,120 clues (~10% cache hits on shared opening positions), ~$4.84.

    sigma   mean k (sonnet)   mean k (noisy_glove)   win% vs centroid
      1.5              1.93                   1.90              70.0%
      2.0              1.42                   1.43              57.0%
      2.5              1.16                   1.21              51.0%

Paired on matched (board seed, side), sign test on discordant pairs:

    1.5 vs 2.0   25-12 discordant   p=0.047
    1.5 vs 2.5   30-11 discordant   p=0.0043
    2.0 vs 2.5   17-11 discordant   p=0.345

**sigma=1.5 beats both; 2.0 and 2.5 are indistinguishable.** Three tests, so
under Bonferroni (0.0167) only 1.5-vs-2.5 survives -- 1.5-vs-2.0 is
suggestive, not established. Still one weak opponent, and the pairing is on
board and side only: the games diverge after the first move, so this is
matched, not controlled.

**The headline: descriptive sigma and playing sigma are genuinely different
numbers, now measured separately.** The listener really does behave like
sigma~2.06, and a spymaster that believes it plays no better than one that
believes 2.5, while one that believes 1.5 -- announcing 1.93 words a clue
instead of 1.42 -- wins more. Modelling the listener accurately is not the
objective; winning the race is, and tempo is worth more than the per-turn
expected-value objective (with its -10 assassin charge) credits.

**Useful side finding: mean clue number barely depends on the listener.**
1.42 vs 1.43 at sigma=2.0, 1.93 vs 1.90 at sigma=1.5, 1.16 vs 1.21 at 2.5 --
Sonnet against free noisy_glove. Clue choice never consults the guesser; only
the trajectory does, and the trajectories are close enough that the mean
survives. Mean k can therefore be swept for free from here on, and only win
rate needs paid games.

Not changing the shipped sigma on this. 1.5 is ahead on one weak opponent,
and sigma=1.0 remains untested and announces bigger still -- it may be better
again or past the peak. That, plus a second opponent, is what a shipping
decision needs.

## 2026-09-17 — the sigma curve has a plateau, and the failure mode moves along it

Filled in sigma=1.0 and 1.25 against centroid, Sonnet effort=medium, same 50
seeds and side-swap as every other arm. 2,043 billed calls, ~$9.75.

    sigma  win%  mean k | win/words  win/gift | loss/words  loss/assassin
      1.0   69%    2.67 |        56        13 |         17             14
     1.25   70%    2.27 |        59        11 |         22              8
      1.5   70%    1.93 |        60        10 |         24              6
      2.0   57%    1.42 |        47        10 |         41              2
      2.5   51%    1.16 |        38        13 |         46              3

**Win rate plateaus across sigma 1.0-1.5** at 69-70%, then falls off a cliff:
57% at 2.0, 51% at 2.5. Paired sign tests on matched (seed, side) put the
three plateau arms at p=1.0 against each other -- genuinely indistinguishable,
not merely close.

**But the failure mode moves along the plateau.** From 1.5 to 1.0,
losses-on-words fall 24 -> 17, so the extra tempo really does win more races;
assassin deaths climb 6 -> 14 and eat the entire gain. sigma=1.0 converts race
losses into catastrophic losses at close to par. The assassin difference is
established at 1.0 (14/100 vs 3/100 at sigma=2.5, Fisher p=0.009) where it was
not at 1.5 (6/100, p=0.498).

So within the plateau **sigma=1.25-1.5 dominates sigma=1.0**: the same win
rate for roughly half the assassin rate. That is a risk-adjusted preference of
exactly the kind docs/design-decisions.md argues for reporting separately
rather than collapsing into one number.

**The control worked.** Wins handed over by centroid's own assassin are flat
across every arm (13, 11, 10, 10, 13), which they must be -- our sigma cannot
change how centroid plays. So none of the spread is opponent-blunder luck; it
is all in the on-words columns.

**Multiplicity.** Ten pairwise tests. Under Bonferroni (alpha=0.005) only
1.5-vs-2.5 (p=0.0043) survives; 1.0-vs-2.5 (0.0096) and 1.25-vs-2.5 (0.0079)
do not. The weight of evidence is that all three plateau arms beat both
high-sigma arms consistently, not any single p-value.

**Where this leaves the shipping decision.** Shipped is 2.5, which is now
clearly the worst setting tested. The descriptive fit (sigma~2.06) is also in
the bad region -- more evidence that modelling the listener accurately is not
the objective. The plateau means the choice inside 1.25-1.5 cannot be made on
win rate against this opponent and should be made on risk, or on a second
opponent that is not centroid. Still not changing the config on one weak
opponent; that needs a docs/versions/ entry and a stronger test.

## 2026-09-17 — the model re-gives clues that just failed (found by random sampling)

Shane asked for a random sample of sigma=1.5 games rather than selected ones.
The curated picks had shown one game repeating 'forbes'; the random draw of 6
had a repeat in 2 of them, which prompted counting it properly.

**Clue repetition is systematic and scales with aggression:**

    arm          games with a repeat   repeated clues / all clues
    sigma=1.0              38%                14.2%
    sigma=1.25             32%                 9.0%
    sigma=1.5              30%                 8.6%
    sigma=2.0              25%                 6.6%
    sigma=2.5              19%                 4.1%
    centroid                 -                 3.2%

**Every repeat follows a miss.** Of 43 repeats at sigma=1.5: 24 came after a
neutral, 19 after an opponent word, and *zero* after a clean
`exhausted_guesses` turn. So the model never re-uses a clue that worked -- it
re-uses only clues that have just been shown not to work.

The mechanism is plain once seen: the failed guess removes a distractor from
the board, which *raises* that clue's score, so it returns as the argmax. The
guesser's demonstrated misreading is nowhere in the model's state, because
`expected_words` scores each turn from the board alone. One game gave 'forbes'
n=3 (took a neutral), then 'forbes' n=4 -- escalating the number after a
failure -- and hit the assassin.

The repeats do badly: 15/43 got no own word at all, 24/43 ended in another
miss, 1 in the assassin. 28/43 got at least one own word, so it is not pure
waste -- but re-running a known-failed experiment is not why.

This is exactly the gap docs/design-decisions.md names as the open direction:
"a clue only has to be distinguishable from the clues already given." It also
explains part of why low sigma is risky: bigger k means more partial failures,
which means more distractor removals, which feeds the repetition.

**Why this is a good next model.** The fix needs no lookahead and no LLM:
exclude (or penalise) clues already given in this game. `TurnContext` already
carries `turn_index`, so the plumbing for game state exists. Clue choice and
mean k are free to measure (established earlier today: mean k is within 0.01-0.05
between Sonnet and a free listener), so the whole change can be developed and
screened at zero cost, with paid games only to confirm the win rate.

## 2026-09-17 — distilled listener, tier 1: it works, it barely helps, and it found two bugs

Shane's idea: train a local model on a cheap LLM's rankings so sweeps cost
nothing. Built the pipeline and trained tier 1 on the 4,664 cached Sonnet
positions we already own.

**Formulation.** Conditional logit (McFadden). The model emits one scalar
utility per candidate word; a softmax over the board turns those into a
choice; the response is *which word the teacher picked* -- categorical over a
choice set that changes size every turn, so there is no regression target and
no fixed-width output. Each position contributes `k` choice events
(Plackett-Luce to depth k), which is exactly as deep as the game ever reads a
ranking: measured, 58.5% of turns read one word, 100% read at most four.

Features are computed ONCE on the full board and reused across the PL steps,
because `rank_candidates` is called once per turn and the game reads the top k
off a single ordering -- so training and inference score identically.

Note this uses Plackett-Luce as the *model*, after rejecting the same
factorisation as a biased *approximation* when estimating sigma earlier today.
Different roles: there it had to recover a Gaussian parameter, here `f` is an
arbitrary learned function with no Gaussian claim.

**Result: +0.0108 pooled, +0.0077 on step-1, over ranking by numberbatch z.**
Real but small, with early stopping and a board-seed split.

**Bug 1, mine, in the feature design.** Within a board,
`rank_numberbatch`, `gaptop_numberbatch` and all three `p_max_sigma` features
are monotone transforms of `z_numberbatch` -- measured within-group rank
correlation exactly 1.000. Four more (`k`, `n_candidates`, `peak_z`,
`lead_margin`) are constant within a board. So **nine of 21 features cannot
reorder anything**; they can only gate interactions. The `p_max_sigma`
features I argued hardest for -- the Gaussian model's own prediction -- encode
board context, and board context cancels in a within-board softmax. Only
`word_mean_sim` (rho 0.23), `word_sd_sim` (0.25), `rival_min_space` (0.41) and
the two weaker spaces (~0.51) carry independent ordering information.

**Bug 2, an evaluation bug that made a null model look excellent.** The target
sits at index 0 of every group (features are built in the teacher's ranked
order) and `np.argmax` returns the FIRST maximum -- so a constant-scoring
model grades 100% correct by tie-breaking. It surfaced as early stopping
choosing iteration 1 for every configuration, and as *more* regularisation
scoring *better* (8 leaves 0.675 > 15 leaves 0.649 > 31 leaves 0.633), which
is the giveaway: heavier regularisation means more tied leaves means more free
credit. Fixed by scoring ties as 1/(number tied), the expectation under random
tie-breaking. `tests/test_listener_features.py` asserts a constant model
scores chance.

**Also measured.** Without early stopping the model reaches 0.9951 training
accuracy while validation *falls below* baseline -- capacity was never the
problem. And the custom objective was a Python loop over ~6k groups per
boosting round; vectorising with `reduceat` gave a bit-identical 30x speedup
(21.70 -> 0.73 ms/round), which is the speedup that was actually available
here. GPU would not help: 97k rows by 21 features is far too small, and a
Python objective forces a host round-trip every round regardless.

**What this says about the plan.** Tier 1 was largely the baseline wearing 21
hats. The features carrying genuinely new within-board information are the
ones deferred to tier 2 -- cohesion (thematic grouping, for the k>=3 regime
where embeddings collapse to 0.36 top-1) and entity similarity (the 867k
discarded Wikipedia2Vec ENTITY vectors). Those are the next test, not more
data.

**Training distribution is a known gap.** Every cached position came from a
game where a spymaster chose a clue it believed was good, so the model has
never seen a clue that is irrelevant to the board, or one that points at the
opponent's words or the assassin. A spymaster's search scores ~111k candidate
clues per turn and most are bad, so collection must deliberately sample junk
and adversarial clues, not just clues a spymaster liked.

## 2026-09-17 — 8.6k adversarial positions bought; two feature hypotheses, both null

Collected 8,648 generated positions from gpt-oss-120b (2.6 h, $0.88, 4.2%
rejected by the strict guard). Deliberately adversarial: clues drawn 40/20/10/
10/20 across own / opponent / assassin / neutral / uniform-random, on boards
revealed to a random depth, from the 250-word training list at seeds >= 1e6.
Rejection was near-uniform by kind (93.6% retained on junk clues, 96-97%
elsewhere), so the adversarial half survived intact.

**The data did what it was bought to do.** Baseline agreement (rank by
numberbatch z) fell from 0.6030 on game-derived Sonnet positions to 0.4276 on
these -- numberbatch is a much worse predictor of a listener when the clue
points at the opponent or at nothing, which is exactly the regime a
spymaster's search must get right and which no game-derived data contains.

**But the model's lift barely moved.** +0.0139 pooled on 15,976 training
choice events against +0.0108 on 5,951. 2.7x the data, +0.003. That is a
feature ceiling, not a data ceiling, and it means another 10k positions would
have been wasted money.

**Cohesion (tier 2) is null.** "Is w part of the cluster the clue points at",
mean z of w against the clue's top-5 candidates, plus its rank and its margin
over w's own clue similarity:

    without cohesion   all 0.4416 (+0.0139)   step-1 0.6392 (+0.0060)
    with cohesion      all 0.4414 (+0.0137)   step-1 0.6396 (+0.0065)

`cohesion_minus_own` came 4th of 24 by gain importance -- the trees used it
heavily -- and held-out accuracy did not move. Gain importance measures
training-loss reduction, not generalisation, and this is a clean example of
the difference.

**Where that leaves the distilled listener.** It is barely beating "rank by
numberbatch z", which is a guesser the project already has for free. And the
sigma fit says a listener *is* numberbatch plus N(0, 2.06) (2.20 for gpt-oss),
with calibration passing. If that model is right, the calibrated distillation
is `noisy_numberbatch` at the fitted sigma -- no training, no features, no
data purchase -- and the GBT's only job is to beat it. That comparison is free
and is the next thing to run, ahead of extracting entity vectors.

Also note top-1 agreement may be the wrong yardstick: a guesser only has to
make the same GAME decisions, and the real test is whether it reproduces the
sigma ladder (69/70/70/57/51) better than noisy_glove's 54/41/26.

## 2026-09-17 — the teacher is 84-99% self-consistent: the gap is missing knowledge, not noise

Shane's read, against mine. I had argued the distillation plateau might be
irreducible: vague clues have no right answer, so 0.35 could already be the
ceiling. Measured it instead -- 750 collected positions re-asked with the
response cache bypassed, 150 per clue kind, $0.08 and 12 minutes.

    kind        n    teacher self-agreement   our model   headroom
    own       149      0.987 [0.97, 1.00]        0.729      26 pts
    assassin  145      0.952 [0.92, 0.99]        0.721      23 pts
    opponent  150      0.947 [0.91, 0.98]        0.726      22 pts
    neutral   149      0.933 [0.89, 0.97]        0.740      19 pts
    random    144      0.840 [0.78, 0.90]        0.352      49 pts

**The noise hypothesis is dead.** gpt-oss reproduces its own top pick on a
*meaningless* clue 84% of the time, and on targeted clues 93-99%. Weighting by
dataset composition the ceiling is ~0.94 against our ~0.64: about 30 points of
reproducible structure the features do not capture, worst by far on junk clues.

This is consistent with the earlier free estimate -- cross-model agreement
(0.756 on vague positions) lower-bounds self-consistency, and self-consistency
indeed came in above it.

**What it does and does not establish.** Self-consistency measures determinism,
not learnability: a teacher can be perfectly reproducible while relying on
knowledge no embedding holds. So this rules out "the residual is noise" and
makes "the residual is knowledge we lack" the live hypothesis -- which is what
justifies spending on new sources rather than more data or more model.

**Also measured: both teachers have a prompt primacy bias.** Mean normalised
position of the chosen word in the prompt list (0.5 = unbiased):

    gpt-oss-120b     0.4609 [0.454, 0.468]
    claude-sonnet-5  0.4772 [0.468, 0.486]

Both exclude 0.5. Part of what our features cannot explain is not semantic at
all -- it is where a word sits in the prompt. No embedding space will supply
it. Candidate order is board order, which is role-shuffled, so this adds noise
rather than bias to game outcomes, but it is a real property of the measuring
instrument and it is a free feature if we want fidelity over cleanliness.

**Also: adversarial clues are not the hard case.** Clues aimed at the
opponent (0.715 baseline) or the assassin (0.713) are predicted as well as
clues aimed at one's own words (0.727). The hard case is the absence of any
anchor: junk clues sit at 0.320. That was not what the adversarial collection
was expected to show.

**Next, in order.** SWOW free-association norms first: "what word comes to
mind given this cue" is precisely the junk-clue regime, where there is no
strong semantic anchor but the teacher is still 84% determined. Then the
Wikipedia2Vec ENTITY vectors already on disk, then ConceptNet graph edges.
Coverage of our 11,145-word clue pool has to be checked before any of them,
since a source that covers a tenth of the pool cannot move a pooled metric.

## 2026-09-17 — human association data closes half the gap: +23.7 points

Shane's call, over my recommendation to drop the distillation. He was right.

**The source.** SWOW-EN18 (De Deyne et al. 2019): 1.39M cue->response pairs
over 12,217 cues from ~90k participants -- what word people actually say when
cued with another word. That is the listener's task measured on humans, and it
is a different *kind* of evidence from an embedding. Embeddings measure
similarity (words used in similar contexts); association measures relatedness
(words that come to mind together). `nikon` and `Olympus` are not similar,
they are associated. Three embedding spaces cannot encode that, which is why
every feature block derived from them was redundant or null.

Checked the cheaper USF norms first and they are too thin: 32.4% clue-pool
coverage, 0.13 board words per 25-word board at one hop. SWOW: 59.2% coverage,
100% of board words reachable, 0.57 at one hop and **15.6 of 25 at two hops**.
Two hops is what makes it usable -- the density lives in intermediate words
that are on no board. Paths combine by sum of products, so several weak routes
accumulate rather than all but one being discarded (one sparse matmul,
scripts/data/build_swow_tables.py, 2.87M two-hop entries, 13.7 MB).

**Result, same 8,609 positions and same board-seed split:**

    baseline (numberbatch z)     pooled 0.4276   step-1 0.6332
    before SWOW                  pooled 0.4416   step-1 0.6392   (+0.014 / +0.006)
    with SWOW                    pooled 0.6642   step-1 0.7930   (+0.237 / +0.160)

`swow2_rank` is the top feature by gain, 4x the next. Against the measured
self-consistency ceiling (~0.94), the model has gone from 0.64 to 0.79 -- about
half the available headroom, from one feature block.

**Missing is NaN, never 0.** 41% of the clue pool never appears as a SWOW cue.
Zero would assert "these words are unrelated", which is a strong and wrong
claim; NaN says "no evidence" and LightGBM learns a split direction for it.
Conflating the two is the standard way a sparse source poisons a dense feature
set.

**What this says about the earlier null results.** Tier 1 and cohesion were
not failures of method -- they were all functions of the same three embedding
spaces, so they could only recombine information already present. The lesson
is that feature engineering within one information source has a low ceiling,
and the diagnosis that matters is which *kind* of evidence is missing.

Data is CC BY-NC-ND 3.0, lives under gitignored data/, and only the derived
table is cached. Cite De Deyne, Navarro, Perfors, Brysbaert & Storms (2019),
Behavior Research Methods.

**By clue kind, with SWOW** (same positions, board-seed split; ceiling is the
measured teacher self-consistency):

    kind         n    baseline   model    lift    ceiling   left
    random    1861      0.320    0.667   +0.347    0.840    0.173
    own       3390      0.727    0.863   +0.136    0.987    0.124
    opponent  1605      0.715    0.842   +0.128    0.947    0.105
    neutral    894      0.737    0.843   +0.106    0.933    0.090
    assassin   537      0.713    0.832   +0.119    0.952    0.120

The junk-clue regime was the whole story, exactly as the earlier diagnosis
said: 0.320 -> 0.667 where the 49-point gap lived, with every other category
gaining a uniform +11 to +14. Weighted remaining headroom is ~12.7 points.

Worth noting for the defense: the association data helps most precisely where
embeddings have least to say. A clue with no strong semantic anchor still has
strong human associations, and that is what a listener follows.

## 2026-09-17 — CORRECTION: the SWOW and entity results above were a leak

**The two entries above (commits 942d6ec, 308bf00) report numbers that are
wrong.** They are left in place because this log records what was believed and
when, but nothing in them should be cited.

**The bug.** `_ranks(np.nan_to_num(x, nan=-inf))` on a column that is entirely
NaN returns `[0, 1/(n-1), 2/(n-1), ...]` -- the candidate's position in the
list -- because `argsort` on equal values returns index order. Features were
extracted with candidates in the TEACHER'S RANKED ORDER and the target at
index 0 of every group, so that column *was* the answer. It fired on the 41%
of clues SWOW does not cover and the 71% entity does not, which is most of the
data.

**What the numbers actually are**, with candidates shuffled and `_ranks` made
NaN- and tie-safe:

    baseline (numberbatch z alone)          pooled 0.4276   step-1 0.6332
    embedding-derived features only (~24)   pooled 0.4414   (+0.014)
    all 32, with SWOW and entity            pooled 0.4589   (+0.031)

So SWOW plus entity contribute about **+1.7 points**, not the +23.7 claimed.
Leak-free ablation:

    all 32                 0.4589      pruned 20 (with entity)  0.4545
    no entity (29)         0.4555      pruned 17 (no entity)    0.4506
    SWOW + entity ALONE    0.2944   <- far WORSE than numberbatch alone

That last row is the clearest refutation: under the leak "SWOW only" scored
0.607. These sources are a weak supplement, not a replacement.

**Root cause, and it is the second time.** The target sat at a fixed index, so
any positional artifact became the answer. The earlier tie-breaking bug in the
accuracy metric had the same cause -- a constant model scored 100%. Patching
`_ranks` fixes this instance; SHUFFLING the candidate order before extracting
features kills the class, and that is what is now done. `targets` tracks where
each of the teacher's picks landed.

**What survives from the entries above**, because none of it used features:
teacher self-consistency (84-99%), the sigma fit and ladder, the prompt
primacy bias, and every coverage measurement (SWOW 59.2% of clues, 15.6 of 25
board words at two hops; USF too thin at 32.4%; entity 29.2% and 18% of pairs).

**What does not survive**: that association data closes half the distillation
gap, the by-kind table (junk clues 0.320 -> 0.667), and the Sonnet replication
at +0.138. All three need re-measuring leak-free.

**Lesson worth keeping.** Both bugs were caught by distrusting an
implausibly good number -- but only after it had been reported and committed.
A feature covering 18% of pairs cannot be worth +19 points, and one block
should not take a model from +1.4 to +23.7. That reflex needs to fire before
the write-up, not after.

## 2026-09-17 — which accuracy number is representative: neither of the two I was quoting

Shane pushed back that step-1 accuracy under-represents play, since clues with
k>1 make the guesser read deeper. He is right, and checking the weights showed
our pooled figure is wrong in the other direction.

    step   baseline   model   our weight   game weight
      1      0.6332  0.6614      40.6%        65.1%
      2      0.3371  0.3777      29.7%        27.0%
      3      0.2434  0.2639      19.3%         6.6%
      4      0.2240  0.2605      10.3%         1.2%

Game weights come from recorded turns: 58.5% read one word, 31.4% two, 8.2%
three, 1.9% four, so across 1000 turns there are 1000 step-1 events, 415
step-2, 101 step-3, 19 step-4.

Our pooled metric weights steps by the COLLECTED data's clue-number mix, and
`collect_listener_data.py` samples k uniformly from 1-4. That puts 29.6% of the
weight on steps 3-4 where play reads them 7.8% of the time -- so pooled is
pessimistic, and step-1 is optimistic.

    pooled (our k mix)   baseline 0.4276   model 0.4589
    step-1 only          baseline 0.6332   model 0.6614
    GAME-weighted        baseline 0.5517   model 0.5824   <- report this one

**Accuracy collapses with depth: 0.66, 0.38, 0.26, 0.26.** Predicting the
teacher's second choice is nearly twice as hard as its first. Every feature is
a variant of "how close is this word to the clue", which explains a top pick
and not a runner-up.

The lift is stable across all three framings (+0.031, +0.028, +0.031), so the
choice of metric moves the headline by 12 points but not the verdict on
whether a feature block helps.

**And all three are still proxies.** In a real turn the guesser stops at the
first non-own word, so step 2 only happens if step 1 was right: errors truncate
rather than average. A model at 0.66 then 0.38 does not deliver their mean, it
delivers a turn that usually ends after one word. Only playing games measures
that, which is the argument for the ladder replay that has still never been run.

## 2026-09-18 — tripled the data again: pooled accuracy identical to 4 decimals

Bought 16,951 more gpt-oss rankings (4.4 h, $1.73, 4.1% rejected), taking the
store to 25,714 and the training set to 19,032 positions / 47,389 choice
events -- 2.95x the previous run, with SWOW and entity features in place.

    positions   choice events   pooled   step-1
        6,450          15,976   0.4589   0.6614
       19,032          47,389   0.4589   0.6554

**Pooled accuracy is identical to four decimal places, and step-1 is slightly
worse.** Feature-to-data ratio is now 595 positions per feature, which is
comfortable, and it changed nothing.

The hypothesis being tested was that partial-coverage sources need more
examples to exploit -- SWOW covers 59% of clues, entity 29%, so a feature
present a third of the time gets a third of the effective sample. That was
wrong; tripling the sample did not help them.

**Three data scales, three feature blocks, same plateau.** This is a feature
ceiling and no longer an open question. The remaining budget should not go on
collection.

Where that leaves the distilled listener: 0.4589 pooled, 0.6554 step-1, ~0.58
game-weighted, against a measured teacher self-consistency ceiling of ~0.94.
It recovers roughly a third of the way from chance to what the teacher can
reproduce of itself, and no amount of the evidence available to it closes the
rest.

## Per-block ablation: what is numberbatch alone worth?

The `baseline` line the training script has always printed is the *raw*
`z_numberbatch` argmax, which conflates two different questions: how much does
a learned model add over a linear rule, and how much do the non-numberbatch
sources add over numberbatch. Added `--blocks` to
`scripts/pipeline/train_listener.py` so the four blocks can be selected
independently; columns are dropped after extraction, so every run below sees
identical rows, groups, split and seed, and the only thing that changes is what
the trees may look at. gpt-oss teacher, 47,171 train / 15,766 val choice events.

| model                     | features | pooled | step-1 |
|---------------------------|---------:|-------:|-------:|
| raw numberbatch z argmax  |        1 | 0.4229 | 0.6364 |
| GBT, numberbatch only     |       15 | 0.4387 | 0.6419 |
| + glove, wiki2vec         |       24 | 0.4446 | 0.6462 |
| + SWOW, entity            |       23 | 0.4526 | 0.6604 |
| all blocks                |       32 | 0.4611 | 0.6618 |

Paired bootstrap over the 15,766 validation events (2,000 draws), since every
model is scored on identical boards and an unpaired SE overstates the spread:

    nb          -> nb+spaces    +0.0058  [+0.0019, +0.0099]
    nb          -> nb+swow+ent  +0.0139  [+0.0098, +0.0180]
    nb+spaces   -> all          +0.0165  [+0.0120, +0.0210]
    nb+swow+ent -> all          +0.0084  [+0.0044, +0.0126]

All four intervals exclude zero, so every block is carrying something. The
ordering is the useful part: the association/entity block is worth about three
times what the two extra embedding spaces are worth (+0.0139 vs +0.0058), and
it carries essentially all of the step-1 gain (+0.0240 of the +0.0254). That is
consistent with the original motivation -- glove and wiki2vec measure the same
kind of thing numberbatch does, so they mostly re-ask a question already
answered, while free-association is a different kind of evidence.

**This corrects a claim made earlier in the session.** After the leak fix I
described the SWOW/entity/cohesion group as worth ~+1.7 points and as "the kind
of feature block that has now produced nothing twice". The +1.7 figure came from
a leave-one-out against a different feature set; measured properly as a block,
SWOW+entity is the single largest contributor of the three additions
(0.4446 -> 0.4611), not the smallest. The leak destroyed the original +23.7
claim, but it did not make the block worthless, and I overcorrected.

The blocks are slightly superadditive (spaces alone +0.0058, swow+ent alone
+0.0139, both +0.0224 > 0.0197), which is what you would expect if the trees use
one source to decide when to trust another.

## Scoring the listener as a probability model instead of an argmax

Shane's observation, and it reframes the whole distillation effort: top-1
accuracy is not what the spymaster consumes. `expected_words` never looks at
the listener's favourite word -- it needs P(guess w) over the whole board for
gain and penalty, and a turn where the top word is 95% likely and one where it
is 40% likely are completely different turns that score identically under
accuracy.

The incumbent is therefore not "numberbatch argmax". It is the Gaussian
`perceived = z + N(0, sigma)` that `expected_words` already assumes, i.e.
`listener_features.p_is_max`, and the honest question is whether the GBT's
softmax beats it as a *distribution*. `scripts/tools/eval_listener_calibration.py`,
gpt-oss teacher, 15,766 validation choice events, every baseline's free
parameter fitted on held-out training boards:

| model                      | log loss | Brier  | top-1  | mean conf |
|----------------------------|---------:|-------:|-------:|----------:|
| uniform                    |   2.5413 | 0.9084 | 0.0929 |    0.0916 |
| numberbatch softmax T=1.4  |   1.9052 | 0.7268 | 0.4229 |    0.4304 |
| Gaussian p_is_max s=2.5    |   1.8961 | 0.7262 | 0.4229 |    0.3869 |
| GBT                        |   1.7286 | 0.6784 | 0.4535 |    0.4581 |

Gaussian -> GBT is +0.1675 nats, 95% CI [+0.1588, +0.1764] by paired bootstrap.
Against uniform the Gaussian captures 0.645 nats and the GBT 0.813, so the
distilled model recovers **26% more information than the incumbent** -- a much
larger relative gain than the +3.1 accuracy points, because accuracy was
measuring the wrong thing.

**The GBT needs no temperature correction: T* = 1.0.** The group-softmax
objective is a proper scoring rule, so it produces calibrated probabilities
directly. ECE 0.0087, and the reliability table is close to the diagonal in
every bin. This was nearly missed: fitting the temperature on the GBT's *own*
training scores gives T*=0.8 and makes validation worse (1.7443 vs 1.7164),
because overfit training scores make the fit conclude the model should be
sharpened. The temperature has to be fitted on boards the model never saw.

**The Gaussian is miscalibrated in a way that matters for clue choice.**
ECE 0.0550, six times the GBT's, and it is not a uniform shift:

    predicted 0.35 -> actual 0.43   (underconfident in the middle)
    predicted 0.45 -> actual 0.53
    predicted 0.85 -> actual 0.74   (overconfident at the top)
    predicted 0.95 -> actual 0.82

It compresses everything toward the middle -- it calls the top word >0.8 on
only 8.1% of turns where the GBT does so on 14.0% -- and then over-trusts the
confident end it does reach. Both halves push `expected_words` the same way:
the safe turns it cannot recognise as safe, and the turns it does call safe are
riskier than it thinks. That is a plausible contributor to the assassin deaths
observed at low sigma, and it is a bug the accuracy metric could never surface.

The practical consequence is that wiring the GBT into `expected_words` in place
of `p_is_max` is now the best-motivated next change to the spymaster -- and,
unlike the feature work, it does not need any more teacher data.

### Clarification: three different sigmas, and one coincidence

The calibration table above reports the incumbent as "Gaussian p_is_max
sigma=2.5", which invites the reading that it is the shipped config value.
It is not. That sigma was grid-searched against the gpt-oss rankings, and it
landed on 2.5 only because the grid was coarse (..., 2.0, 2.5, 3.0). On a fine
grid the pooled optimum is **2.4**, and the agreement with the config was an
artefact of grid resolution. Grid widened in the script so it cannot mislead
again.

Three quantities in this project are all called sigma:

1. **Config sigma = 2.5** -- what `expected_words` assumes and what the
   `noisy_glove` synthetic guesser plays at. A *shipping* choice, currently
   the worst of the five values the arena ladder tested.
2. **Descriptive sigma** -- which Gaussian best *describes* a real listener.
   `listener_fit.py` reports 2.06 for Sonnet and 2.20 for gpt-oss by exact
   top-1 MLE.
3. **The calibration fit** -- which Gaussian best predicts the teacher's pick
   by log loss over all choice events.

(2) and (3) estimate the same thing by different criteria on different events,
and they disagree because the answer depends on which events you score:

        gpt-oss, fine grid      pooled NLL      step-1 NLL
        sigma = 2.1               1.9061          1.3430  <- best step-1
        sigma = 2.2               1.9000          1.3452
        sigma = 2.4               1.8955  <- best  1.3579
        sigma = 2.5               1.8961          1.3674

Step-1 alone wants 2.1, matching listener_fit's 2.20 top-1 MLE as it should --
same estimand. Pooling later steps pushes the answer to 2.4: choices from a
partly-revealed board are noisier than the opening pick, so a single Gaussian
splits the difference. That is itself a small argument against the fixed-sigma
model, which has no way to express "later steps are noisier".

None of these is the *playing* sigma. The arena ladder had Sonnet winning most
at 1.25--1.5 while behaving descriptively like 2.06; a listener model and a
listener assumption you should optimise against are different objects.

**The calibration conclusion is unaffected.** The Gaussian's NLL at its true
optimum 2.4 is 1.8955, against 1.8961 at 2.5 -- 0.0006 nats, next to the GBT's
0.1675 advantage. The curve is flat across 2.2--2.6, so no choice of sigma
rescues it; the deficit is the functional form, not the parameter.

## Does the listener hold up on a mostly-revealed board?

Shane asked how the model generalises when fewer than 25 words remain. The
honest worry was data: the collector reveals a random number of words, so
small candidate sets are rarer (2--8 words is 22% of training choice events,
2--4 alone only 4%). And the Gaussian already shows an n-dependence -- step-1
alone wants sigma 2.1 while pooling pushes it to 2.4.

Answer: **board size is not the problem. Step index is.** Reported as nats
captured over uniform, because chance moves with n and raw log loss across
bins is not comparable. `scripts/tools/eval_listener_calibration.py` now
prints this breakdown.

    candidates      step      n  available   Gauss     GBT  GBT share
     2- 8      1 (first)   1080      1.876   0.935   1.057     56.4%
     2- 8             2+   2418      1.703   0.092   0.196     11.5%
     9-16      1 (first)   2482      2.509   1.200   1.342     53.5%
     9-16             2+   3646      2.509   0.188   0.373     14.9%
    17-25      1 (first)   2763      3.039   1.474   1.671     55.0%
    17-25             2+   3377      3.006   0.359   0.559     18.6%

At step 1 the GBT captures 56.4% / 53.5% / 55.0% of the available information
as the board shrinks -- flat to within noise. The Gaussian is equally flat at
~48--50%. Neither model degrades with board size at all in relative terms, and
the GBT's edge over the Gaussian survives everywhere (paired, +0.110 at 2--8
words, +0.168 at 9--16, +0.199 at 17--25, all CIs clear of zero).

What collapses is depth into the turn:

      step      n  available   Gauss     GBT
         1   6325      2.632   1.275   1.437
         2   4704      2.547   0.373   0.559
         3   3167      2.455   0.106   0.271
         4   1570      2.331   0.020   0.152

The Gaussian captures 0.020 nats at step 4 -- indistinguishable from knowing
nothing. The GBT is better at every depth but also falls off a cliff.

**This is a property of the teacher, not of the models.** Once gpt-oss has
taken the words it actually wants, the rest of its ranking is close to
arbitrary, and it matches the measured self-consistency: re-asking the same
position agreed on the top pick 84--99% of the time depending on clue kind, and
there is no reason the tail should be anywhere near that stable.

**Two consequences worth acting on.**

1. Every pooled number in this log is dominated by near-noise. Steps 3 and 4
   are 4,737 of 15,766 validation events (30%) carrying 0.271 and 0.152 nats.
   The pooled 0.4611 accuracy and 1.7286 log loss are real but they are mostly
   a measurement of how well we fit a coin flip.
2. The PL expansion weights step 4 exactly as heavily as step 1 in the
   objective, so a meaningful share of model capacity is spent fitting the
   teacher's arbitrary tail. Mean k in real games is 1.42, so steps 3+ barely
   occur in play. Down-weighting or truncating later steps is a training-side
   change needing no new data, and it is the obvious next experiment.

## Raw rival z-scores: a negative result, reverted

Shane's question: does the hand-engineering earn its keep, or would the trees
do better handed the similarities themselves? Every competition feature here
collapses the board to order statistics (`rival_min_space`, `gaptop_*`,
`lead_margin`), so the test is to add the raw numbers and see.

Two design problems had to be solved before it was worth running.

**Fixed columns per board word leak position.** Laying out `sim_word1,
sim_word2, ...` makes the column index list position, which is arbitrary --
the same failure that produced the `_ranks` leak. Fixed by sorting rivals and
emitting order statistics, which is permutation-invariant by construction.

**Sorting per space destroys cross-space structure**, which Shane spotted
before it was built: a board where one rival leads in every space and a board
where two rivals each lead in one produce identical per-space sorted vectors,
and telling those apart is the entire point of `rival_min_space`. Fixed by
ranking rivals *once*, by mean z across the three spaces, then emitting each
rival's full triple in that shared order. The mean is only a sort key; no value
is averaged into a feature. Ties fall through to numberbatch, glove, wiki2vec
rather than to `argsort`'s index order.

Depth 5 (Shane's call), so 15 features, 32 -> 47.

    32 (no raw5)   trees=177   R2 0.3249   step-1 R2 0.5517
    47 (+raw5)     trees=186   R2 0.3229   step-1 R2 0.5498

    pooled log-loss change: -0.0051  95% CI [-0.0076, -0.0028]
    step-1                  -0.0050  95% CI [-0.0083, -0.0016]

Both intervals lie entirely below zero, so this is a real if small **harm**,
not a null. Accuracy could not resolve it (0.4589 -> 0.4588 pooled), which is
another instance of the metric being the wrong one.

Best explanation: the 15 columns are largely redundant with order statistics
the model already has, and they dilute `feature_fraction=0.8` -- each tree now
samples 38 of 47 columns rather than 26 of 32, so a larger share of every
tree's candidate splits are on near-duplicate information.

Reverted. This is the fourth feature block to measure null or negative
(Tier-1 redundant, cohesion null, entity ~2% of SHAP contribution, raw5
negative). The only block that ever moved the metric materially was SWOW, and
the pattern across all five is that a genuinely different *kind* of evidence
helps and another view of distributional similarity does not.

## Reverse SWOW: the largest single feature gain so far

Hypothesis from the block pattern: four blocks measured null or negative and
the only one that moved anything was SWOW, so what helps is a different *kind*
of evidence, not another view of distributional similarity. The cheapest test
of that was sitting in data already on disk.

Association is asymmetric. "nurse" cues "doctor" far more often than "doctor"
cues "nurse". `build_swow_tables.py` only ever walked clue -> intermediate ->
board word, which asks the *spymaster's* question: does the clue bring this
word to mind? The reverse walk asks the *listener's* question: does this word
bring the clue to mind -- and the listener is the thing being modelled. Same
edges, same intermediate layer, traversed the other way. No download, no new
data, one extra sparse multiply (rev one-hop 39,131 nnz, rev two-hop 1,806,450).

Five features: `swow_rev1`, `swow_rev2`, `swow_rev2_rank`, `swow_rev2_share`,
and `swow_asym` (the gap between the directions, as shares rather than raw
strengths -- the two walks traverse different numbers of edges and their scales
are not comparable).

    32 baseline          trees=177   R2 0.3249   step-1 R2 0.5517
    37 +reverse          trees=282   R2 0.3365   step-1 R2 0.5628
    32 rev-only (-fwd)   trees=231   R2 0.3282   step-1 R2 0.5528

    pooled gain: +0.0294 nats  95% CI [+0.0250, +0.0342]
    step-1 gain: +0.0291 nats  95% CI [+0.0227, +0.0354]

**Reverse is worth more than forward.** Forward SWOW was +0.0139 nats when it
went in; reverse adds +0.0294 *on top of* forward and everything else. And the
rev-only arm (0.3282) beats the fwd-only baseline (0.3249) on equal feature
count, so this is not simply more columns. Direction is doing real work, and
the direction that matters is the listener's.

Worth stating plainly for the defence: this was free. The data has been on disk
since the SWOW download and half of it was being discarded because the build
script was written from the spymaster's point of view.

## LM pointwise mutual information: +0.019 nats, and complementary to SWOW

SWOW's weakness is coverage: 12,217 cues, so 41% of the clue pool has no row
and the feature is NaN. The hypothesis was that a language model measures the
same syntagmatic axis -- which words come to mind together -- from a corpus
rather than from people, and covers the whole vocabulary.

**Cross-encoders were tried first and rejected.** `cross-encoder/stsb-roberta-large`
scores bare word pairs in a 0.009-0.075 band and puts schmidt/table above
schmidt/scorpion. STS is trained for paraphrase similarity between sentences,
which is the wrong objective and out of distribution on single words; sentence
templating widened the range but not the discrimination. Deleted rather than
kept as a null arm, because it never got as far as a measurement.

**PMI, not the raw conditional.** The conditional alone is dominated by
tokenisation: "platypus" is " plat" + "ypus" and the second token is nearly
certain given the first, so a length-normalised score ranked it above "camera"
as an associate of "nikon", and king/stapler above king/queen. Summing instead
of averaging keeps that bias, but the unconditional term carries exactly the
same bias and it cancels:

    PMI = log P(w | "The word <clue> reminds me of the word")
        - log P(w | "The word reminds me of the word")

On a probe set every related pair then outranks every unrelated one, and it
recovers schmidt -> scorpion (2.19 vs 0.79 for schmidt -> table), the
encyclopedic link the entity vectors were added for and largely failed to give.

gpt2-large on the RTX 5080, 11,145 clues x 400 board words in 22.8 min, 100%
coverage. Four features: `pmi`, `pmi_rank`, `pmi_gaptop`, `pmi_share`.

    37 no-PMI          trees=282   R2 0.3365   step-1 R2 0.5628
    41 +PMI            trees=298   R2 0.3439   step-1 R2 0.5687
    31 PMI, no SWOW    trees=190   R2 0.3177   step-1 R2 0.5379

    pooled gain: +0.0188 nats  95% CI [+0.0147, +0.0230]
    step-1 gain: +0.0155 nats  95% CI [+0.0099, +0.0209]

**PMI does not replace SWOW, it adds to it.** Dropping both SWOW blocks and
keeping PMI scores 0.3177, well below the 0.3365 that SWOW alone reaches, so
the corpus version is the weaker of the two despite its full coverage -- human
association is measuring something a language model does not reproduce. Both
are worth keeping.

Running total for the session: R2 0.3249 -> 0.3439 on 32 -> 41 features,
step-1 0.5517 -> 0.5687, entirely from evidence sources rather than from more
views of the three embedding spaces. gpt2-large is the smallest sensible model
here and an obvious upgrade path if this line is pushed further.

## Two more embedding spaces: small but real, and my prediction was wrong

Shane asked whether newer versions of the three tensor spaces exist. Mostly
not: GloVe has had no release since 2014, Numberbatch 19.08 is current, and
Wikipedia2Vec's newest pretrained dump is the enwiki_20180420 we already use.
But the tensor carries `glove.6B` -- Wikipedia+Gigaword, 400k tokens, the
*weakest* GloVe release -- where `glove.840B` (Common Crawl, 2.2M cased) exists.
Added that plus fastText (Common Crawl, 2M words, subword).

Built as side tables (`cache/extra_sims.npz`), not as tensor slots. The tensor's
vocabulary is deliberately the intersection of its spaces, so adding to it would
shrink the legal clue set and silently invalidate every cached rollout and every
number in this log. Z-scoring happens at build time over all 400 board words, so
the feature cannot accidentally become "normalised over whatever is still
unrevealed". Coverage is 100% of the clue pool and 396/400 board words -- the
four misses are the multi-word board entries, same as everywhere else.

    41 no-extra            trees=298   R2 0.3439   step-1 R2 0.5687
    47 +extra              trees=382   R2 0.3469   step-1 R2 0.5722
    38 extra, no glove/wiki trees=198  R2 0.3437   step-1 R2 0.5674

    pooled gain: +0.0078 nats  95% CI [+0.0042, +0.0112]
    step-1 gain: +0.0093 nats  95% CI [+0.0047, +0.0140]

**I predicted this would land inside the noise and it did not.** The claim was
that five null blocks had established that another view of distributional
similarity buys nothing; the interval here excludes zero comfortably. The
correct version of the claim is weaker: another view of distributional
similarity buys *little*, about a quarter of what reverse SWOW bought and under
half of LM PMI, but not nothing.

The third arm is the interesting one. Dropping glove and wiki2vec from the
tensor features while keeping the two new spaces scores 0.3437 against the
41-feature baseline's 0.3439 -- statistically the same model on three fewer
features. So glove840 and fastText are straight substitutes for glove.6B and
wiki2vec, and it is only their *union* that adds anything.

Session running total: R2 0.3249 -> 0.3469 (32 -> 47 features), step-1
0.5517 -> 0.5722. Of the +0.022, roughly +0.012 came from the two association
directions, +0.007 from LM PMI, +0.003 from the new embedding spaces.

## Concreteness norms and WordNet taxonomy: both help, and partly overlap

Two blocks, measured separately so either could come back null.

**Concreteness (Brysbaert, Warriner & Kuperman 2014).** Motivated directly by
the SHAP attribution: `word_mean_sim` and `word_sd_sim` rank second and third
by contribution per feature, and both describe the word with no clue involved.
That says the model wants word-level priors, and concreteness is the
best-attested one -- a listener told "animal" and looking at LION and SPIRIT has
a reason to prefer the one they can picture. The same file carries SUBTLEX
frequency and percent-known, so all three priors came free. Five features:
`conc`, `conc_rank`, `conc_sd`, `pct_known`, `log_freq`. Board coverage 91.5%.

**WordNet.** Neither distributional nor associative: a hand-built is-a hierarchy
knows LION and WHALE are both mammals with no corpus evidence and no human
free-association. Sense ambiguity is handled by taking the max over sense pairs
rather than disambiguating -- which is not a compromise here but the right
model, since a listener who sees a link acts on it whether or not it was the
sense the spymaster meant, and that is exactly how Codenames goes wrong.
`lcs_depth` is emitted alongside the Wu-Palmer ratio because "both are dogs"
(depth 13) and "both are entities" (depth 1) are very different evidence and
the ratio alone does not separate them. Three features. Coverage was much better
than feared: board 98.8%, clues 94.1%, 62.2% of pairs with a nonzero score.

    47 neither     trees=382   R2 0.3469   step-1 R2 0.5722
    52 +norms      trees=170   R2 0.3496   step-1 R2 0.5716
    50 +wordnet    trees=344   R2 0.3496   step-1 R2 0.5751
    55 both        trees=158   R2 0.3507   step-1 R2 0.5734

    +norms   +0.0067 nats  95% CI [+0.0032, +0.0103]
    +wordnet +0.0068 nats  95% CI [+0.0035, +0.0099]
    +both    +0.0097 nats  95% CI [+0.0058, +0.0133]

Equal in size, and sub-additive: together they buy 0.0097 of a possible 0.0135,
so roughly 30% of what each carries the other also carries.

**The two help in different places.** WordNet improves step-1 (0.5722 ->
0.5751) while concreteness slightly does not (0.5716), yet concreteness improves
the pooled figure just as much. So the norms are earning their keep at steps 2+,
which is what you would expect: once the clue's own signal is spent on the
obvious word, what is left to separate the remaining candidates is properties of
the words themselves.

Note the tree counts collapse from 382 to 158 once both blocks are in. The
model reaches its plateau far sooner with these features available, which is
another sign they carry information the rest of the set was working hard to
approximate.

Session running total: R2 0.3249 -> 0.3507 (32 -> 55 features), step-1
0.5517 -> 0.5734.

## Pruning: 19 of 55 features go for free, and extract() halves

`scripts/tools/prune_listener_features.py`. Leave-one-out rather than SHAP,
because SHAP says how much the fitted model *uses* a feature and not whether it
could do without it -- and with five overlapping association and similarity
blocks that is the entire question. Selection on the calibration boards, final
comparison on val.

    calib: full 0.3583 (55 feat) -> pruned 0.3566 (36 feat)   delta -0.00169
    val  : full 0.3495           -> pruned 0.3500             delta +0.00047

Nineteen features are free to drop. Accuracy moves the other way by a hair
(0.4775 -> 0.4739 val top-1) while R2 does not, which is the two metrics
disagreeing inside the noise; R2 is the one the model is trained on and the one
the spymaster consumes.

**What went, and why it makes sense:**

- **All three within-board `rank_*` columns.** The `gaptop_*` columns already
  encode the ordering *and* how far behind each word is; a rank throws the
  distance away. Same story for `swow2_rank`, `swow_rev2_rank`, `cohesion_rank`,
  `conc_rank`, `ft_rank`, `pmi_rank` -- seven of the nineteen are ranks whose
  underlying value is also present.
- **Two of the three `p_max` sigmas.** Carried originally so the trees could
  interpolate between noise levels; 1.0 and 3.0 are both leave-one-out negative.
- **Three of the four PMI features**, leaving only `pmi_gaptop`. That is the
  right survivor: PMI is a log ratio, so a difference is a ratio of ratios.
- **`rival_min_space` and `gap_vs_rival_min`**, which is a straightforward
  negative result on a feature block this project argued for at length in
  listener_features.py's own docstring.

**The prune buys real inference time**, unusually for a parsimony exercise:
`extract()` drops from 1647 to 752 us per clue, because two of the three
49-point `p_is_max` quadratures are gone and those dominated the cost. A
full-pool turn falls from 18.4 s to 8.4 s.

Verified numerically rather than by eye: a snapshot of all 55 columns over nine
(board, clue, k) cases was taken before editing `extract`, and every surviving
column matches it exactly.

SHAP on the pruned model, for the record -- note `pmi_gaptop` alone now carries
13.9% of total attribution:

    block              n  sum |SHAP|   share  per feature
    nb                11      0.8507   36.0%       0.0773
    pmi                1      0.3292   13.9%       0.3292
    spaces             4      0.2564   10.9%       0.0641
    extraspaces        5      0.2381   10.1%       0.0476
    swowrev            4      0.2114    9.0%       0.0528
    norms              4      0.2027    8.6%       0.0507
    swow               3      0.1947    8.2%       0.0649
    wordnet            2      0.0562    2.4%       0.0281
    entity             2      0.0204    0.9%       0.0102

**A process note worth keeping.** The first run of the prune tool deadlocked
for 16 minutes with zero output: it fitted the full-feature baseline in the
parent before creating the worker pool, which starts LightGBM's OpenMP threads,
and the forked children then inherited a mutex held by a thread that does not
exist in them. Eight workers at exactly 00:00:00 CPU was the tell, and
instantaneous %CPU was not -- cumulative CPU time is the diagnostic. The
baseline is now a pool job like any other, and the hazard is documented in
`loo`'s docstring. The earlier hyperparameter sweep avoided this by accident.

## Early stopping was watching the wrong metric

Found while measuring the lexical blocks, and it matters more than they do.

The model is **trained** on group softmax (log loss), **reported** on McFadden
R2, and was **early-stopped** on tie-aware group accuracy. Three different
quantities. Accuracy is a step function that plateaus and jitters, so the
stopping point wandered badly: arms differing by three features stopped
anywhere between 138 and 652 trees.

The noise that introduced was large enough to invent a result. Measuring three
new blocks under the old procedure gave each one a clear individual gain and
the combination of all three a clear *loss* (-0.0067, CI entirely below zero) --
an apparently interesting interaction that was nothing but a premature stop at
138 trees.

    block            before (acc stop)        after (log-loss stop)
    36 baseline      0.3512  200 trees        0.3531  393 trees
    37 +polysemy     0.3538  377              0.3538  377
    41 +orth         0.3537  652              0.3544  393
    40 +gloss        0.3540  327              0.3542  370
    44 all           0.3486  138              0.3538  390

Stopping now uses `mcfadden_on`, which is the reported metric and -- since the
null is a constant for a fixed validation set -- exactly equivalent to stopping
on log loss, i.e. on the training objective. Tree counts settle into a 370-393
band. The baseline alone gains +0.0019 for free.

**What this invalidates.** Every block measurement in this session was made
under accuracy-based stopping. The large gains are far outside this noise and
stand: reverse SWOW +0.0294, LM PMI +0.0188. The small ones are not, and are
re-measured in the next entry: extra embedding spaces (+0.0078), concreteness
norms (+0.0067), WordNet (+0.0068), and the 55->36 prune, whose leave-one-out
values were all under 0.005 and therefore comparable to the stopping noise.

## Re-measuring every block under log-loss stopping

Leave-one-block-out against the full 44-feature set, so every number is
directly comparable and produced under the corrected stopping rule. Positive =
what dropping that block costs, in nats.

    block dropped    n      R2  step-1   cost of dropping
    nb              11  0.3437  0.5690   +0.0256 [+0.0203,+0.0310] REAL
    swowrev          4  0.3474  0.5727   +0.0162 [+0.0118,+0.0210] REAL
    swow             3  0.3483  0.5727   +0.0141 [+0.0095,+0.0184] REAL
    norms            5  0.3498  0.5750   +0.0103 [+0.0069,+0.0141] REAL
    pmi              1  0.3501  0.5752   +0.0095 [+0.0055,+0.0136] REAL
    extraspaces      5  0.3506  0.5776   +0.0082 [+0.0045,+0.0119] REAL
    spaces           4  0.3518  0.5764   +0.0052 [+0.0018,+0.0087] REAL
    wordnet          2  0.3530  0.5774   +0.0020 [-0.0013,+0.0051] null
    lexical          7  0.3538  0.5778   +0.0001 [-0.0029,+0.0031] null
    entity           2  0.3546  0.5802   -0.0021 [-0.0051,+0.0010] null

Seven of ten blocks are real. Notably `pmi` is one feature (`pmi_gaptop`) doing
+0.0095, the best value-per-feature in the set. The three that had to be
re-measured survive: extraspaces, norms and spaces all still clear zero.

**The joint check reversed the obvious conclusion, which is the point of
having one.** wordnet, lexical and entity are each individually null, and the
tempting move is to drop all eleven features. Measured over three seeds:

    44 full     R2 0.3545  (0.3538, 0.3544, 0.3553)   step-1 0.5793
    33 pruned   R2 0.3516  (0.3513, 0.3517, 0.3517)   step-1 0.5759

    cost of dropping all three: +0.0075 nats  95% CI [+0.0047, +0.0102]

Dropping them **costs** 0.0029 R2. Each is individually redundant because the
other two cover it, and removing all three removes information nothing else
carries. Leave-one-out is systematically blind to this and would have thrown
away a real +0.0075; the lesson is that a block is only droppable once the
*combination* has been measured, never on its own LOO value.

(The verdict label in the checking script was written with the sign backwards
and printed "dropping HELPS". The R2 columns are unambiguous and were what
caught it. Noting it because a mislabelled verdict is exactly the kind of thing
that survives into a writeup.)

All 44 features stay. Best val R2 this session: **0.3545** (3-seed mean), from
0.3249 at the start, with step-1 0.5517 -> 0.5793.

**What was and was not affected by the stopping bug.** `prune_listener_features.py`
and `sweep_listener_params.py` both already early-stopped on McFadden R2, so the
55->36 prune and the hyperparameter sweep were never affected -- an earlier note
in this log saying the prune needed re-measuring was wrong. Only the ad-hoc
block-ablation scripts went through `train_listener.train`, and those are the
ones re-run here.

## Down-weighting later choice events: +0.010 nats at step 1, free

The PL expansion turns one teacher ranking into k choice events and weighted
them all equally. Two independent arguments say it should not: steps 3 and 4
score R2 0.11 and 0.07 because the teacher's ranking tail is near-arbitrary
once it has taken the words it wants, and they are 30% of the training signal;
and mean k in real games is 1.42, so those steps barely occur in play.

Four schemes, weights applied inside the objective (explicitly, rather than via
LightGBM's `weight=`, so the scaling cannot depend on whether a given version
forwards dataset weights into a custom objective's output):

    scheme                trees   pooled   step-1   step-2
    uniform (current)       390   0.3538   0.5795   0.2563
    step-1 only             155   0.3275   0.5790   0.2212
    1/(1+step)              351   0.3525   0.5842   0.2530
    0.5^step                354   0.3502   0.5833   0.2513
    0.75^step               380   0.3539   0.5834   0.2561

    0.75^step  step-1 +0.0102 [+0.0061,+0.0143]   pooled +0.0003 [-0.0026,+0.0032]
    1/(1+step) step-1 +0.0123 [+0.0078,+0.0170]   pooled -0.0034 [-0.0066,+0.0000]

Adopted `0.75**step`: a real step-1 gain with pooled statistically unchanged.

**The `step-1 only` arm is the informative one, and it refutes the strong form
of the hypothesis.** If later steps were pure noise, training on step 1 alone
should be best for step 1. It is not -- it is indistinguishable at step 1
(-0.0014, CI spanning zero) while destroying pooled (-0.0668). So the noisy
tail is still useful training signal and merely must not dominate. Truncation
is the wrong move; down-weighting is the right one. Worth stating plainly for
the defence, because "later steps are noise, so drop them" is the intuitive
conclusion and it is wrong.

Val top-1 with weighting: 0.4759 pooled, 0.6727 step-1, against 0.4589/0.6599
at the start of the session.

## Seed ensembling, and a second hyperparameter sweep that changed nothing

**Ensembling: +0.0066 nats, real.** Five models differing only in seed,
combined by averaging raw scores.

    single-model mean  R2 0.3540  (spread 0.3535-0.3543)
    2-model            R2 0.3556   step-1 0.5845
    3-model            R2 0.3559   step-1 0.5847
    5-model            R2 0.3566   step-1 0.5850

    5-model vs mean single: +0.0066 nats  95% CI [+0.0065, +0.0066]

The interval is unusually tight because it is paired against the seed average
rather than against one draw. Most of the gain is the second model (1->2 is
+0.0016 R2, 2->3 is +0.0003, 3->5 is +0.0007), so 2-3 members is the sensible
operating point if this is ever wired in. Geometric (average raw scores) and
mixture (average probabilities) averaging are a wash: 0.3566 vs 0.3567 pooled,
reversed at step 1. I expected the mixture to win on log loss, being the
principled predictive distribution; it does not, meaningfully.

**Second sweep: no change adopted.** The first sweep ran at 32 features and put
all ten of its top configs at lambda_l2=10.0, the largest value tried, so the
optimum was unresolved at the grid edge. Re-run at 44 features with step
weighting and l2 extended to 300:

    leaves  min_leaf     l2  trees   calib R2
        31       250   10.0   1166     0.3587   <- sweep winner
        31       100   30.0    975     0.3577
       127       100   10.0   ~400     0.3562   <- current, rank 34 of 48

The edge worry resolves: the winner sits at l2=10 with the top ten spread over
10-100, so the optimum was inside the original range all along. The apparent
change was num_leaves 127 -> 31.

But the val gain was +0.0008, which is exactly the seed spread measured above,
and the sweep picked on one seed. Re-measured over three seeds, paired:

    current 127/100/10  trees [380, 404, 386]   R2 0.3538   step-1 0.5830
    swept    31/250/10  trees [1311,1107, 991]  R2 0.3545   step-1 0.5814

    +0.0018 nats  95% CI [-0.0001, +0.0037]  indistinguishable

Indistinguishable pooled, *worse* at step 1, and roughly 3x the trees to
predict. Kept 127/100/10. This is the third time this session that a
single-seed difference would have driven a change that does not survive
replication -- after the phantom block interaction and the mislabelled joint
prune. Any config decision from here needs multiple seeds.

## Learning rate, PMI templates, and two rejected ideas

Four things tried. Two landed, two did not, and the one that landed biggest was
the one I had never looked at.

**Learning rate: +0.0027 R2, and it had been fixed at 0.05 since the first fit.**
Three seeds per arm:

    lr=0.1     R2 0.3505   step-1 0.5791
    lr=0.05    R2 0.3538   step-1 0.5830   <- previous
    lr=0.02    R2 0.3559   step-1 0.5844
    lr=0.01    R2 0.3565   step-1 0.5849   <- adopted, ~2300 trees
    lr=0.005   R2 0.3570   step-1 0.5853      ~4800 trees
    lr=0.003   R2 0.3569   step-1 0.5850      ~7300 trees

Monotone to 0.005, then flat. 0.005 beats 0.01 by +0.0005, inside the seed
noise band, for 2.1x the trees -- inference cost the spymaster pays on every
clue, so 0.01 is the operating point. Worth recording plainly: this is a bigger
gain than four of the evidence sources that cost hours of work and gigabytes of
download, and it is the one major hyperparameter never swept.

The round cap was raised 3000 -> 8000 at the same time. At lr=0.01 the model
wants ~2300 trees; a cap that binds looks exactly like convergence.

**PMI template averaging: +0.0030 R2.** One prompt is one arbitrary way of
asking. On a 14-pair probe no single template separates related from unrelated
pairs cleanly -- each gets some hard pair backwards, but a different one -- so
averaging cancels the prompt-specific part. Three templates, chosen by probe
margin (`Things related to {}:`, `The word {} reminds me of the word`,
`Word association. {} ->`); `{} and` and `{} makes me think of` were measured
and dropped.

    single-template  R2 0.3565 (0.3565, 0.3565, 0.3565)  step-1 0.5849
    3-template avg   R2 0.3595 (0.3596, 0.3594, 0.3595)  step-1 0.5866

    +0.0075 nats  95% CI [+0.0052, +0.0099]

Tested at lr=0.01 rather than earlier, because measuring a feature change at a
stale learning rate measures the wrong model. Note how tight the seed spread
is at this learning rate -- 0.0002, against 0.0008 at lr=0.05.

**Ensembling: rejected, and it was mostly an artifact.** At lr=0.05 a 5-seed
ensemble bought +0.0026 R2. At lr=0.01 it buys +0.0006. A lower learning rate
is itself a variance-reduction mechanism and absorbs most of what ensembling
was doing, so the case for 5x the training and inference disappears.

**Diverse ensembling: rejected.** Members varying in `num_leaves` and
`feature_fraction` rather than seed were indistinguishable from seed-only
(+0.0003 nats, CI [-0.0004, +0.0011]). The hypothesis that decorrelated members
would beat seed jitter is simply not supported here.

Session total: R2 0.3249 -> 0.3595, step-1 0.5517 -> 0.5866.

## The clean holdout: what twenty-five selections on val actually cost

1,910 positions were collected from a board-seed range beyond everything used
for training or selection (`collect_listener_data.py --start 40000`), after
every modelling decision was frozen. The planner reported 0 of 1,910 already
cached, confirming the boards were untouched. $0.19, 31.5 min, 41 errors.
Trained on the old train and val together (those decisions are already made),
scored once.

    model                    test R2    step-1
    uniform                   0.0000    0.0000
    Gaussian p_is_max 2.4     0.2260    0.4423
    distilled GBT             0.3458    0.5583   (seeds .3456 .3460 .3459)

    Gaussian -> GBT: +0.3039 nats  95% CI [+0.2808, +0.3272]

**The val number was optimistic, by about what you would guess.** Pooled
0.3595 -> 0.3458 (-0.0137), step-1 0.5866 -> 0.5583 (-0.0283). That gap is
larger than most individual feature blocks bought, which is the honest cost of
selecting ~25 times on one validation set. Any future claim about this model
should quote 0.346, not 0.360.

**But the comparison that matters got better, not worse.** The Gaussian
incumbent drops further on these boards than the GBT does -- 0.2541 -> 0.2260
against 0.3595 -> 0.3458 -- so the test set is simply harder, and most of the
GBT's shortfall is difficulty rather than overfitting. Measured against the
baseline on the same events:

                     val      test
    GBT - Gaussian   0.105    0.120
    GBT / Gaussian   1.41x    1.53x

On boards nothing was ever selected on, the distilled listener captures 53%
more of the available information than the model `expected_words` currently
assumes. That is the defensible headline, and it is stronger than the
within-val version of the same claim.

Caveat on precision: 4,671 test choice events against 15,766 in val, so the
intervals are wider. The +0.30 nat gap over the Gaussian is far outside them.

## Expected reward under the learned listener

`docs/clue-selection-learned.tex` (and its PDF) derives the expected reward of
a clue when the guesser model is the distilled scoring function rather than
Gaussian noise on similarities; `codenames/pl_reward.py` implements it.

The question that motivated it: the listener gives a distribution over the
guesser's *next* pick, but a turn is a sequence -- each first pick opens a
subtree of second picks with renormalised probabilities, and so on, at
O(n**K) paths. Enumerating that is not affordable inside a clue search.

**It does not have to be enumerated.** The distilled model is a Plackett-Luce
model: `train_listener.py` computes the feature matrix once per position and
later steps merely drop rows, so scores do not depend on which words remain --
removal changes only the normalising sum. Under that, giving each word an
independent Exp(exp(score)) clock reproduces the whole selection tree exactly,
by memorylessness. The turn then becomes minima of independent exponentials:

    T = min over non-team clocks,  W = argmin,  N = #{own words before T}

and the guesser reveals min(k, N) of ours, hitting W exactly when N < k. This
is deliberately the same shape as spymasters/expected_words.py's derivation, so
the two guesser models are swappable behind one `(gain, penalty)` interface.

**It is cheaper than the Gaussian version, not dearer.** For independent
exponentials the minimum and its argument are independent, so which non-team
word ends the turn does not depend on when -- the expected miss cost is one
constant per clue instead of a hazard ratio at every quadrature point, and |B|
leaves the integral. And u = exp(-Lambda t) maps the integral to [0,1] exactly,
so there is no interval to pick and no tail to wave away, unlike the Gaussian
model's [t_0, t_M] with its GRID_PAD sigmas.

**The exactness claim is tested, not asserted.** `tests/test_pl_reward.py`
brute-forces the selection tree by recursion on small boards and demands
agreement, across six (own, bad, k) shapes and every k in one pass, plus a
200k-trial simulation of the race itself. All pass. Also asserted: shift
invariance of the scores, monotonicity and the min(k, N) cap, and no overflow
at +/-300 logits.

**Quadrature is the only approximation, and it is first order**, because
p_i(u) carries u**(lambda_i/Lambda) whose derivative is unbounded at u = 0.
Error against brute force roughly halves per doubling: 4.7e-4 (gain) and
2.8e-3 (penalty) at the default 96 cells. That sounds marginal but the search
consumes the *ordering* of clues, and on 500 competing clues over a 9-own /
16-other board the argmax, the top ten and the chosen k all match an 8192-cell
reference from 48 cells upward. 96 costs 7 ms per 500 clues.

Not yet wired into a spymaster: that needs the two-stage shortlist (extract()
is 752 us/clue, so scoring all 11,145 is 8.4 s/turn against 0.17 s for a
shortlist of 100) and belongs in its own module.

## First real games: the learned listener against Sonnet

`learned_listener` (docs/clue-selection-learned.tex + codenames/pl_reward.py,
searched two-stage in codenames/spymasters/learned_listener.py) against the
`expected_words` baseline, 20 boards played twice with the sides swapped,
Claude Sonnet 5 as the guesser for both. 40 games, 204 s.

    spymaster           win%    as A    as B  assassin%  clues  mean k  own/clue    own%
    expected_words     10.0%   10.0%   10.0%       2.5%    192    1.29      1.15   90.9%
    learned_listener   90.0%   90.0%   90.0%       0.0%    207    1.97      1.56   84.6%

36-4. Identical as A and as B, so the side advantage is not doing the work.

The mechanism is visible in the columns: the learned listener gives more
ambitious clues (mean k 1.97 against 1.29) and converts more words per clue
(1.56 against 1.15) while being slightly *less* precise per guess (84.6%
against 90.9%). It is not guessing better, it is trusting the guesser further
and being right often enough that the trade pays. It also never hit the
assassin, against 2.5% for the baseline.

**Checked for a positional leak before believing it.** The spymaster passes
candidates as own-words-first, while training used a per-position shuffle --
exactly the asymmetry that produced the `_ranks` leak earlier in this project.
Feeding shuffled candidate orders and comparing scores under the inverse
permutation gives a maximum deviation of 0.0: the features are exactly
order-invariant, so own-first ordering hands the model nothing.

**Two caveats, both real.**

The baseline here runs at sigma=2.5, which the sigma ladder measured as the
worst of five values tested; sigma=1.5 won 70-30 against centroid. So part of
this margin is beating a badly configured opponent rather than beating the
approach, and a sigma=1.5 rematch is running.

`number` is passed to the feature extractor as K_max = min(n_own, 4) before the
clue's own best k is known, so the scores used to evaluate every k were
computed under one value of that feature. `k` is constant within a board and
therefore cannot change the softmax over words -- it only gates tree
interactions -- so this cannot leak which word is ours, but it does mean the
per-k rewards share one scoring pass rather than each getting its own.

## The sigma=1.5 rematch, extended: 72% over 100 games

Extending the learned_listener vs expected_words[sigma=1.5] arm from 20 boards
to 50 settles what 40 games could not. Win rate 72%, 95% Wilson [0.63, 0.80] --
the interval now excludes 0.5, where at 40 games it was 65% and p = 0.07 on the
paired sign test.

The head-to-head summary against all three opponents, Sonnet guessing:

    opponent                games   win%   95% CI
    centroid                   40    82%   [0.68, 0.91]
    expected_words sigma=2.5   40    90%   [0.77, 0.96]
    expected_words sigma=1.5  100    72%   [0.63, 0.80]

**The mechanism is clean at equal ambition.** Against sigma=1.5 the two models
give almost identically bold clues -- mean k 1.97 against 1.93 -- so the win is
not aggression:

    model                    mean k   own%   opp%   assassin%
    expected_words sigma=1.5   1.93    79%    10%        6.0%
    learned_listener           1.97    87%     5%        1.0%

Same number of words attempted per clue, eight points more of them correct,
half the opponent words, and a sixth of the assassin losses.

`notebooks/arena_results.ipynb` renders all of this from cache/llm_store.db
with no API calls: the sigma ladder with Wilson intervals, mean k and assassin
rate across the ladder, the three head-to-heads, and guess composition by role.
It deduplicates by (label, seed) -- the sigma=1.5 arm was extended in place, so
its first 20 seeds appear twice in the table and would otherwise be
double-counted.

### Per-turn efficiency metrics

Three metrics added to the results notebook, all per turn (a turn is one clue):
own cards achieved, card advantage (own minus opponent), and reward under the
game's own scoring (+1 own, -0.2 neutral, -1 opponent, -10 assassin).

    model              own/turn  advantage/turn  reward/turn
    centroid               1.20            1.08         0.80
    sigma=1.0              1.48            1.24         0.85
    sigma=1.25             1.43            1.23         1.01
    sigma=1.5              1.33            1.17         1.01
    sigma=2.0              1.17            1.10         1.05
    sigma=2.5              1.07            1.04         0.98
    learned listener       1.65            1.55         1.50

These separate two things win rate conflates.

**Across the sigma ladder the three metrics disagree, and that is the finding.**
Own cards per turn falls monotonically with sigma (1.48 -> 1.07) because higher
sigma means smaller k. But reward per turn is flat at 0.98-1.05 for every sigma
from 1.25 up: the extra words a bold setting wins are almost exactly cancelled
by the opponent words and assassins it also hands over. sigma=1.0 is the one
clear loser on reward (0.85) despite the second-highest productivity, because
its 14% assassin rate is charged at -10.

So the ladder's win-rate differences (69/70/70/57/51) are NOT explained by
per-turn reward, which barely moves. They come from tempo: a turn taking 1.48
words finishes the board in fewer turns than one taking 1.07, and the race is
what decides the game.

**The learned listener is the only model that separates on all three.** 1.65
own per turn (the most productive of any model), 1.55 advantage, and 1.50
reward -- half again the best sigma setting on reward, where every sigma value
sits within 0.07 of every other. It is not trading productivity for safety; it
has more of both at once.

### The theory paper's results section, corrected

`docs/clue-selection-theory.tex` chose sigma = 2.5 from a per-turn reward
sweep over 100 positions, and that section is now followed by one reporting the
full-game result, which nearly reverses the ordering: 69/70/70/57/51 percent
for sigma = 1.0/1.25/1.5/2.0/2.5 against centroid over 100 games each.

The original sweep is kept rather than rewritten. It was not measured badly and
the paper is more useful with the disagreement visible than with the losing
answer quietly deleted. What the new section adds is why the two disagree:
per-turn reward is flat (0.98-1.05 for every sigma from 1.25 up) because a bold
setting's extra words are cancelled by the opponent words and assassins it
concedes, so it cannot discriminate, and the peak at 2.5 was inside that
flatness. Words per turn is what varies, 1.48 down to 1.07, and Codenames is a
race -- a per-turn proxy prices a turn in isolation and is blind to how many
turns the game will last.

The paper now takes sigma = 1.5: the cautious end of the win-rate plateau,
since 1.0 and 1.25 win no more often while hitting the assassin more than twice
as often.

**Not changed: `configs/spymasters.json` still sets sigma = 2.5 for the
`expected_words` entry.** Changing it would silently redefine what "the
baseline" means for every result already recorded against it, which
CLAUDE.md's iteration rules forbid doing quietly. It needs its own
`docs/versions/` entry, and that is a separate decision.

## Does the Plackett-Luce assumption actually hold for this model?

Shane's question: we compute logits once over the unrevealed board and drop
revealed rows from the softmax, but the GBT is a black box whose output can
move sharply when inputs change -- so a renormalised softmax is not the model's
true conditional. Correct, and now measured.

Seventeen of the 44 features change when a word is removed: all three
`gaptop_*`, `n_candidates`, `peak_z`, `lead_margin`, `p_max_sigma2`, both
`cohesion` features, `pmi_gaptop`, `swow_rev2_share`, `swow_asym`, and the four
rank columns. Removing the top-scoring word and comparing the renormalised
frozen logits against a genuine re-extraction, over 1,400 positions:

     words left     n  same top-1  Spearman       KL   max dp  logit shift
     4-6          175      84.6%    0.8868   0.0162   0.0577        0.492
     7-9          189      82.0%    0.9208   0.0157   0.0487        0.511
    10-13         271      85.6%    0.9477   0.0158   0.0425        0.513
    14-18         308      78.6%    0.9581   0.0161   0.0368        0.523
    19-24         387      78.0%    0.9672   0.0158   0.0337        0.512

So IIA fails: one removal flips the model's favourite word about a fifth of the
time, which a true Plackett-Luce model can never do, and logits move 0.51 on
average. The ordering is more disturbed on small boards (Spearman 0.967 ->
0.887) while KL stays flat.

**This does not mean the spymaster is stale.** It re-extracts features every
turn -- `_score_all_clues` builds candidates from the currently unrevealed
words -- so between turns its scores always describe the board in front of it.
The frozen assumption applies only to the k-step lookahead that prices a clue's
expected reward, and at k=1 it does not apply at all, since a single step needs
no lookahead. Late turns are almost entirely k=1 (mean k 1.19 by turn 5, 1.07
by turn 6), so the approximation bites least exactly where the board is
smallest, and most on turn-1 clues at k~3.

**The artifact is a different story, and this is where the observed
deterioration comes from.** It ships one scoring of the full 25-word board and
renormalises for the whole game, across turns as well as within them. Measuring
that directly -- full-board scores restricted to a shrunken board, against
scores computed for that board:

     words left     n  same top-1  Spearman       KL
     4-6          166      71.7%    0.7676   0.0520
     7-9          169      74.6%    0.8623   0.0414
    10-13         219      81.3%    0.9106   0.0367
    14-17         212      83.5%    0.9417   0.0217
    18-20         134      91.8%    0.9575   0.0148

Monotone, unlike the single-removal table: nearly exact at the opening, wrong
about the best word 28% of the time by the endgame. So the webpage's late clues
really are worse than the model's, and an earlier conclusion here -- that
refreshing would not help late -- was right about the deployed model and wrong
about the artifact.

**Some late-game decline is genuine and affects every spymaster.** Across
recorded games the best similarity available anywhere in the clue pool falls
12.47 -> 10.51 by turn 6, because the easily-clued words go first and the
remainder is harder to point at; and k is capped by own words remaining, which
is down to 1.4. Per-guess accuracy actually *rises* over a game (83.7% -> 100%
for learned_listener). What falls is productivity, not correctness.

`train_listener.py --refresh-features` re-extracts at every step rather than
slicing one full-board matrix, so the training-side version of this question
can be measured; that run is in progress.

## Local play server, and the k=1 rule in the artifact

`scripts/tools/play_server.py` serves one page and calls
`LearnedListenerSpymaster` directly, so there is no port and no fixed board
pool: boards are generated at random from the full word list and each clue is
the one the arena would see. Stdlib `http.server` rather than Flask -- three
endpoints, and no web framework is in the dependencies. Measured 0.5-1.1 s per
clue, 1.1 s to load the model.

State lives in the client, not the server: the page sends back the seed and the
revealed words, and `Board.generate(seed)` reconstructs the position exactly.
Refreshing mid-game loses nothing and two browsers can play the same seed.
`k1_max_similarity` is ON here (`--no-k1` disables it) and stays off in
`configs/spymasters.json`, where flipping it would redefine the baseline under
every recorded result.

The artifact got the same rule. It cannot be computed in the browser the way
Python computes it -- `_swap_k1` scans the whole 11,145-clue pool by raw
numberbatch cosine, not the Gaussian shortlist -- but it does not have to:
legality is fixed by the board, so the rule's answer is one clue word per board
word and `export_board_inputs.py` now resolves it exactly and ships it as `k1`.
Checked against Python on six forced-k=1 positions: all six identical
(shark/boundary/consecutive/buildings/hat/dying). The base clue differs on two
of the six because the browser's candidate pool is a subset, which is the
port's existing approximation, not a new one.

Shipping the k=1 table meant re-exporting, and the previous `--top` was not
recorded. At the default 260/side the file came to 24.7 MB, over the 16 MB
per-file artifact limit; `--top 145` gives ~250 clues per board and 13.2 MB,
a wider pool than the 208/board that was previously shipped.

## 2026-09-20 — role costs: the incumbent wins, and the sweep only looked one way

Eleven cost settings played the incumbent (neutral 0.2, opponent 1.0, assassin
10.0) head to head, 100 boards each both ways, gpt-oss-120b guesser, 1,826
games in 115 min for about $2. **Nothing beat it.** Ten of eleven lost:

    ass=5    56.9%  p=0.052      neu=0.7  43.3%  p=0.027
    neu=0.4  49.5%  p=1.000      neu=1    42.9%  p=0.023
    neu=0.1  49.4%  p=1.000      opp=2.5  42.7%  p=0.024
    opp=1.5  44.7%  p=0.052      opp=3    41.8%  p=0.009
    opp=2    44.0%  p=0.080      ass=20   36.8%  p=0.000
                                 ass=40   34.7%  p=0.000

The prior going in -- an opponent card is a two-card swing, so 1.0 underprices
it -- is not supported. Raising it is monotonically worse (44.7 -> 41.8 as the
cost goes 1.5 -> 3.0), and every penalty increase on every axis hurts. The
gradient points at a *more aggressive* model, not a more careful one.

The mechanism is doing what it should, which is the check that says the
parameter is wired up: mean k runs 2.31 at ass=5 down to 1.70 at ass=40, and
own/clue tracks it.

**The sweep bracketed opponent on one side only** -- 1.5/2.0/2.5/3.0, nothing
below 1.0, while neutral and assassin both straddle the incumbent. So the one
direction the data points to, on the axis the question was about, is the one
never tested. Next run: opp 0.5/0.75, ass 2/7.

Two reasons not to bank any of it yet. `ass=5` is p=0.052 and the best of
eleven comparisons, where ~0.6 false positives are expected. And the discard
question below is unresolved, worst exactly where the effects are largest.

### The guesser degenerates, and the retry does not help

gpt-oss discarded 6-32 boards per setting. It is not a refusal, a content
filter, or truncation -- finish_reason is `stop` and the JSON is well formed.
It repeats one token instead of ranking:

    clue 'gross', 20 words -> ["gross","gross","gross", ... ]  (19x)

`_query` retries once at double the token budget on the documented assumption
that truncation is the only failure. It isn't, and no temperature or seed is
set, so attempt two resamples identically -- visible in the errors, where both
attempts report the same count ("named only 1/19" twice). Doubling the budget
is a no-op for this failure.

Mostly transient: 'loan' and 'treasure' both returned full rankings when
retried later, though 'gross' reproduces.

**The censoring is arm-specific, which is the shape that biases a comparison.**
Of 61 boards lost in at least one arm, *zero* were lost in all seven then
complete -- if these were simply hard boards, every arm would lose the same
ones. And corr(boards lost, |win% - 50|) = +0.82 over 7 settings: the arms with
the most discards have the most extreme results. That is not proof of bias --
a setting that changes play a lot plausibly produces both more unusual clues
and a genuinely different win rate -- but n=7 cannot separate the two.

Cheap to settle: the cache key is (model, clue, candidates, number) and does
**not** include temperature, so a re-run after fixing the retry replays every
successful call from cache and only re-queries the ~10-20% that degenerated.

## 2026-09-20 — the k=1 rule becomes a tiebreak, and acronyms leave the pool

**The max-similarity rule was unsafe and is gone.** It took the
highest-raw-cosine legal clue for the word the model meant, which ignores the
rest of the board entirely. The failure is concrete: with CHICK and EAGLE both
up and EAGLE the last word needed, the most obvious clue for EAGLE in
isolation is BIRD, which hands CHICK to whoever owns it. Raw similarity cannot
see CHICK.

`k1_tiebreak` replaces it. Candidates must first come within
`k1_tie_tolerance` of optimal under the full board-aware expected reward --
which is computed over every remaining word and its role -- and similarity
only breaks ties among those. A clue that also points at CHICK is marked down
by exactly that much and leaves the tie set before similarity is consulted.
The tolerance is therefore not a tuning knob so much as a statement of how
much expected reward we will spend to be more obvious.

**Tolerance 0.1, after getting it wrong at 0.5.** Over 18 forced-k=1 positions:

    tol    changed   mean spend   max spend
    0.1      9/18       0.0302      0.0934
    0.25    10/18       0.0648      0.2190
    0.5     11/18       0.1146      0.3782
    1.0     11/18       0.1146      0.3782
    2.0     11/18       0.1146      0.3782

0.5 was the first default and it was wrong. The unit is own-words and the
best k=1 clue scores 0.96 on average (0.845-0.997), so a k=1 turn is worth
about one own word and the tolerance has to be read as a share of that:

    tol    fires    worst spend    as % of the turn
    0.1     9/18       0.093             9.5%
    0.25   10/18       0.219            23.2%
    0.5    11/18       0.378            37.9%

Clues 38% apart in expected reward are not tied, and swapping between them is
not a tiebreak -- it is choosing a materially worse clue because it reads
better. The argument originally given for 0.5 was that the effect saturates
there, 1.0 and 2.0 changing nothing more; that is an argument against going
higher and says nothing about 0.5 against 0.1. 0.1 still fires on half the
positions, so the rule does what it exists for, and caps the damage at a tenth
of a turn. A test now asserts the default stays at or under 0.15.

Larger tolerances also widen the door to the failure the rule was written to
avoid: on a contrived board with EAGLE against CHICK/HAWK/DUCK, off gives
BALD, 0.5 gives PATRIOT, and 2.0 reaches OWL. The regression test asserts that
progression.

A first attempt to measure the spend read the score off the swapped array,
where `_swap_k1` has inflated it by +1 to outrank the incumbent, so the
subtraction cancelled to 0.000 by construction. The real numbers come from an
independent un-inflated scoring pass.

### Acronyms

The model played `phd` 29 times, `uk` 29, `nasa` 21, `gm` 20, `rn` 14,
`hsbc` 8. All legal one-word clues, all bad at a table.
`scripts/data/build_acronym_mask.py` flags 9,128 of 111,440 vocabulary entries
(4.2% of the admissible pool after the rarity filter).

Detection reads WordNet's *casing*, which is the only surviving signal that a
word is conventionally written in caps: flag when every lemma spelling is ALL
CAPS or dotted (CIA, PhD, U.S.A.), plus a no-vowel test for `gm`/`hsbc` and a
short-and-absent test for `nba`/`wwe`. Three earlier attempts failed and are
worth recording. Requiring *any* caps spelling flagged `cat`, `pet`, `zip`,
`shape` and `led`, all of which carry an acronym sense beside the ordinary
word. Using WordNet membership alone flagged `australia`, `germany`, `limbs`
and `gods` -- proper nouns and plurals. Testing vowels without `y` flagged
`rhythm`, `sky`, `myth` and `fry`. The final rule leaves `laser`, `radar` and
`scuba` alone, lexicalised and lower-cased in WordNet, and its residual false
positives are short names WordNet lacks (`jill`, `joey`) plus `the` and
`when`, which are no loss.

**It is a pool restriction, not a rule of Codenames** -- applied like
`max_rarity` rather than in `is_legal_clue`, because legality is identical for
every model and every recorded result was produced under the current
definition. Moving this into the rules would silently redefine what those runs
measured. `exclude_acronyms` defaults to True, so this does change the shipped
model; it needs a docs/versions entry before it is treated as the baseline.

## 2026-09-22 — an absolute anchor: PASS is inert, decoys work

The listener's softmax normalises over board words only, so a clue is scored
on the ranking it induces and never on how confidently it induces it: z=1 over
four own words and z=3 over the same four are indistinguishable to it. Two
candidate anchors were measured before committing to a re-collection, on 40
boards x 3 clue grades, with the grades verified genuinely far apart (Gaussian
percentile 99.65 / 97.19 / 48.83, the last with *negative* expected reward).

**PASS -- asking the teacher where it stops recognising a connection -- is
dead.** Correlation with clue quality r = -0.068, p = 0.47. The damning
figure: on clues with negative expected reward gpt-oss claims to recognise 7.4
of 25 words; on strong clues, 8.5. It cannot separate its own best pick from a
random word by introspection, which was the stated risk of asking a model to
report its own uncertainty.

**Decoys work, but only at the top of the ranking.** Real board-vocabulary
words that are not on this board, mixed into the candidate list. At 5 decoys
the averages were flat (best-decoy rank r = +0.007) and only the rare event of
a decoy outranking every board word discriminated (0% / 8.6% / 18.4%,
p = 0.0122). At 15 decoys that becomes a strong signal:

    grade     decoy wins   in top3       (chance: 37.5%, 1.12)
    top            9.5%      0.62
    mid           25.0%      0.86
    random        56.1%      1.17

    decoy_wins      r = -0.305  p = 0.0014
    decoys_in_top3  r = -0.269  p = 0.0016
    top_decoy       r = -0.002  p = 0.985     <- the average, still inert

The flat average has a structural cause worth keeping: a decoy competes with
the ~21 *unrelated* board words, not with the intended ones, so its typical
rank tracks the size of that soup rather than the clue. Clue quality only
moves the top few positions. "An off-board word beat everything on the board"
is the outside-option event we wanted, reached behaviourally rather than by
introspection -- which is precisely why it survives where PASS did not.

Confound recorded: 56.1% sits *above* the 37.5% chance line, which a neutral
clue should not. `is_legal_clue` removes clues sharing a stem with any board
word, so a random *legal* clue is mildly anti-selected away from the board.
That inflates the random grade. The top grade (9.5% against 37.5%) is
unaffected and is the number to quote.

Not yet decided, and the reason nothing has been collected: how many decoys to
use at training versus inference time, and whether a decoy win should be
modelled as the turn ending at cost 0 or as the guesser picking on regardless
-- a human does not pass, they guess wrong, so cost 0 may understate it.

## 2026-09-22 — role costs, measured cleanly: the incumbent stands

The sweep re-run on the acronym-free model, with the guesser's retry fixed and
the arm-specific censoring gone -- discards fell from 6-32 boards per setting
to a mean of 2.6. 15 settings, 100 boards each both ways.

    ass=2    54.5%  p=0.188      opp=1.5  46.4%  p=0.248
    ass=5    54.0%  p=0.185      opp=2    45.5%  p=0.188
    opp=0.5  52.2%  p=0.608      neu=1    44.8%  p=0.099
    ass=7    50.5%  p=1.000      opp=2.5  44.4%  p=0.071
    neu=0.1  50.0%  p=1.000      neu=0.7  44.3%  p=0.061
    opp=0.75 49.0%  p=0.832      opp=3    43.4%  p=0.029
    neu=0.4  48.0%  p=0.503      ass=20   37.1%  p=0.000
                                 ass=40   36.6%  p=0.000

**Nothing beats the incumbent.** The best challenger is p=0.188 and is the
best of 15 comparisons, where ~0.8 false positives are expected.

The opponent axis now has both sides and is monotone across all six values:
52.2 / 49.0 / [50 by definition] / 46.4 / 45.5 / 44.4 / 43.4 as the cost goes
0.5 -> 3.0. The prior that an opponent card is underpriced at 1.0 is not just
unsupported, it is backwards -- and the other direction, which the first sweep
never tested, buys 2.2 points at p=0.61. There is nothing here.

Fixing the censoring shrank the effects, as the +0.82 discard/effect-size
correlation warned it would: ass=5 read 56.9% at p=0.052 under the biased run
and 54.0% at p=0.185 clean. Acting on the first run would have been acting on
the bias.

One result worth keeping for later. `ass=2` walks into the assassin **32 times
against the incumbent's 6** -- more than five times as often -- and still
finishes ahead on win rate. Cheap assassin insurance buys tempo that mostly
pays for the losses. It is a genuinely higher-variance strategy rather than a
straightforwardly better one, and win rate alone hides that.

The mechanism check holds throughout: mean k runs 2.50 at ass=2 down to 1.72
at ass=40, own/clue with it.

### The decoy anchor is incremental -- the case is made

Two further probes closed the question the three-grade result left open.

**Within the shortlist**, where the confound is gone by construction (80 boards
x 4 clues drawn from the listener's own top 50, 271 usable positions):

                        n   top pick OWN   ends turn   assassin
    decoy won          52          63.5%       36.5%       3.8%
    no decoy won      219          90.9%        9.1%       0.5%
                                        Fisher p = 4.6e-06

Among clues the deployed model would actually play, a decoy win costs 27
points of accuracy, quadruples the chance the turn ends, and multiplies the
assassin rate by 7.6.

This mattered because the pooled three-grade figure (34.3% vs 73.5%,
p = 0.00014) was partly measuring the grade: decoy wins are common on random
clues and random clues fail anyway. Broken out, the effect was absent within
`random` (27% vs 22%) and rested on n=4 within `top`.

**And the anchor is incremental, which is the whole case.** Against the
listener's own predicted P(pick is own):

    decoy won      model predicted 73.1%, actual 63.5%   (gap -9.7%)
    no decoy win   model predicted 86.0%, actual 90.9%   (gap +4.9%)

    within one band of model confidence:
      0.50-0.70   decoy won 47% actual  |  no decoy win 73%
      0.70-0.85   decoy won 69% actual  |  no decoy win 89%

The model is overconfident precisely where a decoy wins and slightly
underconfident elsewhere -- a ~15 point swing in calibration error that it
cannot currently see. Had decoy_wins merely tracked the model's own score,
there would be nothing to collect.

Thin cells worth naming: the 0.95+ band has n=3 on the decoy-won side (33%
actual, dramatic and unreliable) and the sub-0.5 band has n=5/6. The evidence
is the 0.50-0.85 range, where n is adequate.

Open, and the reason no collection has started: how many decoys at training
versus inference, and whether a decoy win should end the turn at cost 0 or
have the guesser pick on regardless. A human does not pass, they guess wrong
-- and the 36.5% turn-ending rate above suggests cost 0 understates it.

## The decoy cut-point was chance, and the signal is the first pick alone

The previous entry left decoy collection blocked on two questions. Answering
them retracted a headline number from it.

**Retraction: "mean cut 1.89 words" was not a finding.** It was read off
`probe_shortlist.json`, which is D=15. With 15 decoys among 25 board words, a
uniformly random ranking already puts 25/16 = 1.56 board words before the
first decoy. Observed: 1.63. Ratio 1.05 -- chance. The cut was then compared
against the model's mean announced k of 2.2-2.5 and read as "the model claims
more words than the guesser can find." That comparison put a D-dependent
statistic against a D-free one, and the D-dependence was essentially all of
it. Nothing about announced k was measured.

**What is real is confined to the first pick.** Per-position hazard against
the depletion-implied chance rate, 272 shortlisted boards at D=15:

    pos    P(decoy) obs     null    obs/null
      0            0.195    0.375      0.52      z = -6.1
      1            0.367    0.380      0.97
      2            0.354    0.380      0.93
      3            0.408    0.381      1.07
      4-7          ~0.39    ~0.38      0.95-1.14

And it tracks clue quality: the listener's own best shortlisted clue puts a
decoy first at 0.36 of chance, the worst at 0.58.

So gpt-oss at low effort identifies one word and is at chance thereafter.
That is consistent with the earlier `decoy_wins` results (r = -0.305;
63.5% vs 90.9% own) -- it just locates the effect, and narrows the claim: the
anchor informs *whether the top word is findable*, not *how many* are.

**D dilutes the signal, as predicted, and cannot be chosen from the data.**
Subsampling the 15 collected decoys down (valid under Luce/IIA):

    D'     1     2     3     5     8    10    15
    O/N  0.43  0.45  0.45  0.47  0.48  0.49  0.52
    gap  0.22  0.28  0.26  0.25  0.25  0.24  0.22

More decoys, more chances one relates to the clue by accident and outranks
the word the clue meant, so the deficit from chance erodes. But `obs/null` is
feature-blind and the fitted model is not -- a decoy that wins on genuine
relatedness has similarity features saying so -- and the discriminative gap is
flat from D=2 to D=10. The curve cannot settle D, and picking a compromise
would hide the assumption rather than test it.

**So D is randomised over {2,5,10}, which makes IIA measurable.** Under IIA
the fitted level is a property of the clue and must not move with D.
`scripts/tools/analyze_decoy_invariance.py` subsamples the collected D=10
positions down to 2 and 5 and compares against positions actually collected
at 2 and 5 -- same clue distribution, same prompt, differing only in whether
the decoys were absent when the teacher answered or removed afterwards. A
systematic gap is IIA failing, which would invalidate reading a level off
decoys at all.

**Collection design** (`scripts/data/collect_decoy_data.py`, 1,704 positions):
the clue number is GIVEN and randomised over 1-5, because `k` is already a
feature and -1 ("no number") is a regime the spymaster never operates in.
Rankings are truncated at and including the first decoy; below that line
own-rate is 33.2% against a 36% base rate, i.e. zero information. Decoys are
screened against the board via `is_legal_clue` but never against the clue --
screening on clue relatedness makes the reference distribution clue-dependent,
which destroys the fixed anchor and would have to be reproduced at inference
using the same embedding similarity the model is judged against.

It buys through the ordinary response cache under the real guesser prompt.
The cache key is (model, clue, candidates, number) and decoys are part of
`candidates`, so these cannot collide with existing rows. `probe_anchors.py`
had to bypass the cache because it asked a different question under the same
key; this asks the same question with a longer candidate list.

**One blocker dissolved.** Whether a decoy win means the guesser stops or
guesses wrong anyway affects only the reward computation -- the PL likelihood
needs nothing but the observed orderings. It does not block collection and is
revisable without re-collecting.

**Still open:** what the outside option *means* at inference, where there is
no off-board choice. Either a scale reference ("how strongly does this clue
point at anything"), under which a lucky decoy is legitimate evidence; or the
mixing weight on a "guesser is lost" component of the reward, under which it
is contamination. The two want different treatment of exactly the case above,
and the reward code has to pick one.

## The decoy level is invariant to D, so D can be chosen for efficiency

1,679 positions collected (25 guesser refusals, 1.5%, discarded).
`scripts/tools/analyze_decoy_invariance.py`:

    D    source        n     O/E    95% CI
    ---------------------------------------
    2    collected   588    0.50   [0.37,0.66]
    5    collected   535    0.50   [0.40,0.60]
   10    collected   556    0.50   [0.42,0.59]

    2    from D=10   556    0.48   gap vs collected -0.02
    5    from D=10   556    0.48   gap vs collected -0.02

O/E is observed decoy-first events over the sum of per-row chance rates, which
handles the varying board size; 1.00 is no information.

**Both halves came out clean.** The level is the same at every D -- 0.50, 0.50,
0.50 -- so mixing in more decoys does not move where the teacher's boundary
sits. And subsampling D=10 down reproduces the collected figures to within
0.02, far inside the intervals, so removing decoys after the fact gives the
same answer as never having shown them. Decoys do not interact.

**This settles how to pick D, which the earlier subsample curve could not.**
Contamination from accidentally-related decoys is a real mechanism -- the
probe's subsample showed observed/chance drifting 0.43 to 0.52 from D=1 to
D=15 -- but over D in [2,10] it does not bite: the level is flat and only the
precision changes, with the CI narrowing from 0.29 wide at D=2 to 0.17 at
D=10 for the same number of positions. So D=10 is both unbiased and the most
efficient of the three, and the choice costs nothing. This should NOT be
extrapolated past 10; the probe's drift was measured at 15 and the range
above 10 is untested here.

**Announced k does not move the boundary either.** Mean cut by k over the
first 444 rows: 3.46, 3.50, 3.46, 3.58, 3.65 for k=1..5, with the ratio to
chance flat at 1.13-1.24. Telling the teacher to name more words does not make
it name more real ones. Two consequences: the boundary is a property of the
clue and board rather than of the prompt, which is the k-analogue of the
invariance above; and the earlier justification for randomising k -- "so the
fit observes positions past where the teacher stops knowing" -- was wrong, as
the teacher stops in the same place regardless. Randomising k remains
necessary because `k` is a feature and the fit must not extrapolate at
inference, but it buys no observations past the boundary.

Overall cut 3.52 against a null of 2.99, ratio 1.18 -- genuinely above chance,
unlike the D=15 probe's 1.05. The difference is that these boards are
partially revealed and carry fewer decoys.

**Truncation is an adapted stopping time**, so dropping the tail after the
first decoy costs no validity, but it does keep more terms when the clue is
good (decoy late) than when it is bad. That is an implicit weighting toward
good clues in the likelihood; weighting rows by 1/terms would remove it if it
turns out to matter.

Next: fit the scorer with these rows in the PL denominator and check that the
fitted level, not just the nonparametric O/E, is invariant to D.

## The fitted level is invariant to D too, and the scale is ~3.4 nats

`scripts/tools/fit_decoy_level.py`, decoy positions only (1,176 train / 503
val, split by board seed; 5,286 / 2,291 PL groups truncated at the first
decoy):

      D     n    level (nats)      predicted   observed    gap
      2   169     -3.46 +-0.11        0.071      0.071  +0.000
      5   174     -3.52 +-0.10        0.141      0.144  -0.003
     10   160     -3.35 +-0.12        0.241      0.244  -0.003

    val McFadden R2 0.1901   top-1 0.315   best iter 388

`level` is the mean decoy score minus the best board score. Flat across D --
spread 0.17 nats against standard errors of ~0.11, and not even monotone --
so the fitted scale is a property of the clue and board rather than of how
many decoys were mixed in. `D` is not a feature, so nothing forces this.

The calibration columns are the stronger statement: one fitted function
reproduces the observed decoy-first rate at 2, 5 and 10 decoys to within
0.003, without being told which regime it is in. That is invariance in the
form the spymaster will actually consume.

**The number this was all for.** A word drawn at random from the vocabulary
sits about 3.4 nats below the board's best word -- roughly 3% of its rate in
the softmax. That quantity was previously unidentified: the board-normalised
softmax is shift-invariant, so nothing in the old training signal pinned it.
It is now estimated.

**Two corrections made on the way.** The first `level` statistic was
logsumexp(decoy scores) - best board score, which reported -2.60/-1.58/-0.67
and looked like a large trend. It is not a defect in the fit: the total decoy
mass grows like log(D) whatever the model does, and logsumexp is dominated by
the largest of D draws, so even dividing log(D) out leaves an extreme-value
term. A statistic carrying either cannot test invariance. The mean has no
such term. Separately, `n_candidates` is overwritten with the board count
before fitting -- extract() computes it over whatever list it is given, so
leaving it alone would let the model read D straight off a feature and make
the whole test vacuous.

R2 0.19 against the deployed model's ~0.35 is expected and not a regression:
this is fitted on 1,176 positions where the deployed model has ~9k, and on
truncated rankings. It is a measurement instrument, not a candidate model.

Next: retrain the deployed listener with these rows added to the existing
positions and check the level survives at full data, then decide how
`pl_reward` consumes it -- scale reference or lostness weight (previous
entry).

## Decoys at full data: the level holds at ~4.1 nats and boards do not suffer

`train_listener.py --decoys` now mixes the collected positions into the
distillation. Both runs below use the gpt-oss teacher and an IDENTICAL board
validation split (see the split note further down).

    run                     board acc (all steps)   step-1
    baseline, no decoys                    0.4766   0.6755
    + 1,679 decoy positions                0.4781   0.6713
    numberbatch z alone                    0.4340   0.6521

    R2 (decoy run)   boards 0.3559   decoys 0.2046   pooled 0.3147

Board accuracy is unchanged -- +0.0015, noise. That is the safety check the
whole integration needed: decoys buy a quantity the model could not previously
represent without costing anything on the task it already did.

Level invariance on the deployed-size model, validation only:

      D     n   level (nats)    predicted   observed
      2   142     -4.09 +-0.15       0.055      0.035
      5   118     -4.14 +-0.16       0.123      0.127
     10   159     -4.09 +-0.15       0.223      0.226

Flat to 0.05 nats against standard errors of 0.15. Calibration is near-exact
at D=5 and D=10; the D=2 arm over-predicts by 0.020, which is ~1.3 SE on about
5 events and is the low-D arm being noisy exactly as the CI widths predicted.

**The level is ~4.1 nats, not the 3.4 from the decoy-only fit.** A model that
also sees 8,869 board positions scores board words higher relative to a random
word, so the gap widens. 4.1 nats is about 1.7% of the best board word's rate.
The decoy-only figure was a measurement instrument on 1,176 positions; this is
the number that should be quoted.

**Three pipeline decisions worth naming**, all of which would have quietly
produced a wrong answer:

1. *The board and decoy splits are drawn separately*, so the board half is
   byte-identical whether or not `--decoys` is passed. Pooled, adding 1,679
   seeds changes the draw for all of them -- the first attempt at this
   comparison reported 0.4766 -> 0.4716 and that -0.005 was partly a different
   validation set. Drawn apart it is +0.0015.
2. *Decoy positions are exempt from the 0.75**j step decay.* The decay exists
   because the teacher's ranking tail is arbitrary; truncation already removes
   that tail, and the decoy term sits at the deepest kept step, so the decay
   would fall hardest on the one observation each position was collected for
   (mean cut 3.5 weights it 0.75**3.5 = 0.37).
3. *`n_candidates` is overwritten with the board count.* extract() computes it
   over whatever list it is given, so otherwise the model reads D straight off
   a feature and the invariance check above is vacuous.

Also noted: `DEFAULT_MODEL` in train_listener.py is `claude-sonnet-5`, but the
store holds 62k gpt-oss responses against 10k sonnet, and the arena guesser is
gpt-oss. Both runs here passed `--model deepinfra/openai/gpt-oss-120b+effort=low`
explicitly. Distilling sonnet while playing against gpt-oss would be modelling
the wrong guesser; the default looks stale and should be settled.

**Not deployed.** `cache/listener_gbt.txt` is untouched; both models are in the
scratchpad. Shipping this is a new model under the naming convention -- a
`docs/versions/` entry and a `configs/spymasters.json` entry -- and it has not
been played in the arena yet, which is the only test that matters. The open
question from the previous entry still decides the reward: scale reference or
lostness weight.

## The outside option in the reward: a non-team word that costs nothing

Decided (Shane): if the guesser hits the outside option its EV is zero --
equivalent to passing. That makes the implementation exact rather than
approximate, because `pl_reward` already has the right shape for it: the
outside option is a non-team word with cost 0. `gain_and_penalty(...,
s_out=)` appends it to `s_bad` with a zero cost, and omitting it is
bit-identical to every run made before it existed.

Two effects, both intended:

  * `big_lambda` rises, so the turn ends sooner and `gain` falls -- a vague
    clue no longer gets promised four words.
  * `cbar` falls, because some endings are now free -- so a vague clue is
    driven toward ZERO reward rather than toward a large penalty.

**The weak flank, recorded rather than hidden.** Because the outside option
competes with the assassin for the same probability mass, a clue that mostly
pointed at danger now mostly points at a harmless nothing, and its expected
reward goes UP. That is a direct consequence of costing it at zero, and it
runs against the measurement: in the probe, turns where a decoy won had 7.6x
the base assassin rate, so a guesser wandering off is more dangerous, not
less. The reward is therefore optimistic for exactly the clues it should fear
most. `tests/test_pl_reward.py::test_a_DANGEROUS_clue_is_worth_MORE_once_wandering_is_priced`
pins the behaviour so it cannot drift silently, and it is the argument for
eventually pricing the outside option above zero.

**`outside_n` is a free parameter, not a measurement.** The decoy training
identifies the LEVEL of an outside word (~4.1 nats below the best board word)
but not how many such alternatives a game contains -- a real game contains
none, since the guesser must pick from the board. So it joins `sigma` and the
role costs as something swept against play. It matters a lot:

    outside_n        0     1     5    10    25
    same clue as 0  12/12 11/12 10/12 9/12  5/12

At 1 the outside option takes under 1% of the rate and barely moves the
argmax; at 25 it changes seven clues in twelve and drops the announced number
from 3-4 to 2, which is the risk-aversion the whole exercise was after. The
default is 0, so nothing changes until a sweep says what to set.

Inference draws the outside words UNIFORMLY from the vocabulary, matching how
training sampled them -- a top-similarity draw would be cheaper but would
measure a different quantity, since the level was estimated against uniform
draws. The draw is seeded from a blake2b of the board's words rather than
`hash()`, whose string seed is randomised per process: the arena builds a
fresh spymaster in every worker, so a process-dependent draw would make the
same board score differently from one worker to the next.

**A caveat on how the arena result should be read** (Shane): this change may
do worse against an LLM guesser and better against humans. Humans stop being
able to order words by similarity after a few positions; gpt-oss keeps
producing a full ranking of 30-40 words whether or not it knows anything --
measured above, its decoy-vs-board hazard is at chance from the second pick
onward. The outside option exists to model exactly the behaviour gpt-oss does
not exhibit. So a flat or slightly negative head-to-head against gpt-oss is
not a verdict on the idea, and should not be treated as one.

## The outside option loses to gpt-oss, monotonically -- and the mechanism works

`outside_n` swept against the incumbent (`outside_n=0`), both arms on the
decoy-trained booster, 300 boards each played both ways, gpt-oss guesser,
paired sign test on decisive boards (2,820 games, 84 min):

    setting   win vs base    95% CI      swept    sign p   assassin   own/clue  mean k
    out=1        48.1%    [0.44,0.52]   20-31     0.161    38 v 37     1.60     2.00
    out=5        47.9%    [0.44,0.52]   40-52     0.251    34 v 38     1.58     1.93
    out=10       44.7%    [0.41,0.49]   28-58     0.002    30 v 37     1.52     1.84
    out=25       36.0%    [0.32,0.40]   19-96    <0.001    22 v 23     1.45     1.68
    out=50       31.3%    [0.28,0.35]   20-123   <0.001    15 v 28     1.35     1.54

(assassin = challenger's assassin losses v the base's.)

**The control behaved.** `out=1` takes under 1% of the softmax rate and lands
at 48.1%, p = 0.16 -- indistinguishable from the null.

**The mechanism does what it was built to do.** Announced k falls
monotonically, 2.00 -> 1.54, and at `out=50` the challenger loses to the
assassin 15 times against the base's 28. Pricing "the guesser has stopped
knowing" makes the spymaster claim fewer words and walk into the assassin
less. The pl_reward test that pinned the "dangerous clue becomes MORE
attractive" flank describes a real property of the reward, but in play the
drop in k dominates it.

**And against this guesser it costs more than it saves.** Own words per clue
fall 1.60 -> 1.35, and the win rate falls with them, monotonically, reaching
significance at 10 (p = 0.002, inside a Bonferroni threshold of 0.01 for five
comparisons) and collapsing to 31% at 50. The swept-board margins at 25 and
50 (19-96, 20-123) are far too large for the unbalanced discards (3 boards at
out=1, 18-25 elsewhere -- arm-specific censoring, since refusals depend on the
clue) to explain.

**This is the same shape as the role-cost sweep.** There, every price that
made the spymaster more cautious lost to gpt-oss -- opponent cost monotone
worse from 0.5 to 3.0, assassin 20 and 40 the two worst results. Two
independent levers now say the same thing: gpt-oss rewards tempo over caution.
It ranks every word whether or not it knows anything (its decoy-vs-board hazard
is at chance from the second pick on), so a clue that promises three words
gets three guesses, and conservatism simply leaves words on the table.

**What this does not settle** (raised by Shane before the run): whether a
human guesser rewards the caution. A human stops when they stop recognising a
connection; gpt-oss does not. The outside option models exactly the behaviour
this guesser lacks, so a monotone loss here is evidence about gpt-oss, not a
verdict on the idea. Its case now rests entirely on human play, which the
arena cannot provide.

`outside_n` stays at 0. The decoy-trained booster itself is not tested by this
sweep -- both arms used it -- and is not deployed.

**Infrastructure, found on the way:** the run used 6 processes x 16 threads
pulling from a shared queue (codenames/two_team_arena.py), after three wrong
diagnoses of why it was slow. Fixed chunks left five of six workers idle on
one worker's stragglers; an unguarded first stage peaked at 13 GB for two
processes; and the evidence first cited against threads compared new
llm_store rows during a cache replay, which counts nothing. Measured CPU-bound
at ~15.6 of 16 cores, versus an estimated 12 hours on the old 14-process
setup.

## A blind one-clue study, because the arena cannot answer the outside-option question

The outside_n sweep left the idea's case resting on human play: it models a
guesser who stops when they stop recognising a connection, and gpt-oss never
stops. So `scripts/tools/play_server.py` now serves `/eval`: one position, one
clue from one of two spymasters, the human guesses under real turn rules,
next. `scripts/tools/analyze_human_eval.py` compares the arms.

Design choices, each protecting the data rather than the page:

- **The arm and the key never reach the browser.** Each pick is a round trip
  that returns that one card's role. Checked over 40 served positions: every
  payload has exactly {token, words, clue, number, revealed, recorded}, no
  value names an arm or a model file, and mid-turn picks return only {role}.
- **Arms are assigned in shuffled blocks**, so they stay balanced to within one
  position (tested over 40; the driven run came out 26 v 26).
- **Stop is a recorded outcome, and there is no skip.** Stopping is the
  behaviour under test. A skip would let people drop the clues they dislike,
  and if they dislike one arm's clues more that is arm-specific censoring --
  the same worry the guesser-refusal discards raised in the sweeps.
- **Positions span a game**: 0-8 non-assassin cards pre-revealed, at least two
  own words left, as the listener's training positions were.

Default arms are `decoy` v `decoy_out25`: the same booster, differing only in
the outside option -- the exact comparison the arena made. The game page also
gained a spymaster menu (the incumbent and the decoy booster at every sweep
value); the decoy variants share one loaded booster, so six options cost 1.5
GB for the server.

From 52 scripted test turns (random clicking, not data): the four metrics
behave, and **reward is the noisiest** (sd ~2.1, dominated by -10 assassin
hits), so a pilot will resolve on first-pick-own and stopping rate sooner. The
plan is ~100 positions, then fix the full sample size from the observed gap
BEFORE collecting more -- choosing it after peeking would inflate the false
positive rate.

## The eval guesser is Sonnet, not Opus

Shane's call, on cost: the frozen eval suite (`configs/eval_suite.json`,
`holdout_v1`) now points at `configs/guesser_pool_llm_sonnet.json`, and
`llm_model` is `claude-sonnet-5`. Opus is kept for the very last stage, when
final numbers are produced, and not before.

This reverses the choice made in "Sonnet vs. Opus as the evaluation guesser"
above, which kept Opus for defensibility even though 25 paired positions
showed no detectable difference (-0.04 own/turn, 95% CI [-0.22, +0.14]) at
about a fifth of the price. That measurement is what makes the switch
reasonable: it rules out "a lot worse", though not "slightly worse".

Nothing is invalidated. `llm_model` is part of `EvalSuite.suite_id`, so the
switch does change the suite's identity -- but the suite has never been run
(zero suite-tagged rows in `game_records`), so there were no recorded games to
orphan.

**One cost worth naming.** Sonnet is also the listener that `expected_words`'
sigma was chosen against, so that baseline is now evaluated on the guesser it
was tuned for. `docs/versions/expected_words.md` says so. The learned listener
is distilled from gpt-oss-120b, so for it Sonnet is still a transfer test.

`scripts/tools/compare_guesser_models.py` still defaults to comparing Opus
and Sonnet. It is a diagnostic tool, not the suite, and was left alone.

## Cleanup: the spymasters that predate centroid are gone

Removed the three simple spymasters that predate `centroid` (code, registry
entries, config entries, tests), per Shane: nothing current compares against
them, and the worklog now starts at `centroid`. `centroid` was the only
remaining user of `spymasters/_util.py`, so its two helpers moved into
`centroid.py` and the module is gone. Arena tests that used the random
spymaster as a stand-in now use `CentroidSpymaster`.

This drops one argument `docs/design-decisions.md` used to make: that a
random spymaster catches harness bugs that would make every model look
equally good. `centroid` now plays that role, less sharply, since a harness
bug could plausibly flatter a real strategy more than a random one.

References to the earlier trained models were removed from every doc and
docstring, and this log's entries from before the `z_threshold` baseline
were cut (git history keeps them).

## Cleanup, part two: what was unused, what was wasted, and a runnable benchmark

Removed, because nothing current reads them: four synthetic guessers (blend,
rank-based, confidence-threshold, history-aware) and their three pool configs,
the single-team arena, the GPU two-team arena and the batch-scoring protocol
that existed only for it, the orphaned inspector page (its server was deleted
long ago), and four one-off probes. Kept at Shane's request: the scratch
notebooks, and `clue_number_arc.py`, which one of them plots.

**The history-aware guesser's bookkeeping was spending real money.** After
every turn, `game.py` called `Guesser.update_history`, which re-asked the
guesser to rank each earlier clue that had ended on a miss, against the words
still on the board -- so a guesser like `HistoryAwareGuesser` could decide
whether an earlier clue still "owed" a word. Only that guesser ever read the
answer. Every other guesser, the LLMs included, paid for the call and threw
the result away. Counted in the store: every response with no clue number is
exactly this shape (an earlier clue, a strict subset of its candidates), and
there are **3,354 of 10,176 Sonnet calls (33%, roughly $16) and 20,442 of
88,077 gpt-oss calls (23%)**. No game outcome was affected -- the answer was
never used -- but sweeps spent about a quarter of their guesser calls on it.
The mechanism is gone; sweeps now make only the calls a turn needs.

**The frozen suite is now runnable, and plays what the sweeps play.** It was
built on the GPU arena as self-play (one spymaster on both sides) and nothing
called it. It is now a head-to-head matchup on the held-out boards in both
seatings (`scripts/pipeline/run_eval_suite.py`), each game stored under its
seating, so a board counts as done only when both seatings are recorded and a
rerun pays only for what is missing. A spymaster's identity hashes its
parameters and the bytes of its booster (`Spymaster.model_files`).

**Guessers are one spec string**, e.g. `anthropic:claude-sonnet-5:medium` or
`deepinfra:openai/gpt-oss-120b`, replacing one JSON file per model. Checked
before switching: the specs reproduce the stored cache identities exactly
(`claude-sonnet-5+effort=medium`, `deepinfra/openai/gpt-oss-120b+effort=low`),
so every past game still replays from cache. The suite's identity is now its
name plus that spec; it had never been run, so nothing was orphaned.

Consolidated: `codenames/stats.py` (Wilson, sign test, Fisher, bootstrap,
permutation), `codenames/headtohead.py` (pairing recorded games by board),
and `codenames/listener_training.py` (everything above `main()` in
`train_listener.py`, which four tools imported by resetting `sys.argv` and
putting the repo on `sys.path`). Scripts now import only the package, through
the editable install. `DEFAULT_MODEL` for training is now the gpt-oss teacher
rather than Sonnet, which every real run had to override by hand.

**One bug fixed on the way:** a `--resume`d role-cost setting reported
own/clue and mean k pooled over *both* arms rather than the challenger's.
Only resumed rows were affected; freshly played rows were always right.

`docs/design-decisions.md` said "the LLM guesser never appears in training".
That stopped being true when the listener was distilled from gpt-oss; the
guard that survives, and is now stated, is that the *evaluation* guesser is
never the teacher.

## Qwen3-8B as the whole teacher: scoring set-up

**Expected:** a local model gives every candidate's probability at every
step, so a listener could learn from full distributions rather than one
sampled pick. **Decision (user):** Qwen is the *whole* teacher. Scoring
along gpt-oss's pick order would smuggle gpt-oss into steps 2+, and fitting
a temperature to gpt-oss or Sonnet picks would make them part of the
teacher. So step j conditions on Qwen's own argmax at steps 1..j-1
(`--source own`), labels are used at T=1, and Sonnet is used only to
evaluate. A second scoring pass along Sonnet's actual picks (`--source
<sonnet id>`) exists only to score raw Qwen as a predictor of Sonnet.

**Calibration, measured before deciding anything:** on 3,026 first picks,
Qwen's top word matched gpt-oss's 75% of the time when Qwen was 99%+ sure,
39% at 90–99%, 49% overall at a mean confidence of 0.86, and gave gpt-oss's
actual pick a median 0.002 when they disagreed. Overconfident as a model of
another guesser, which is the reason to distil rather than use it raw.

**FP8 numerics.** Batching prompts of different lengths needs a padding
mask, and the mask switches PyTorch to a different attention kernel. On this
FP8 checkpoint that moved candidate log-probs by ~1 nat, even for the
unpadded row. vLLM, with its own kernels, differed from HF by up to 0.6 in
probability. The HF backend now batches only prefixes of identical token
length (bit-identical to the same computation run one request at a time, and
2× faster than before);
vLLM works but is not used, since one dataset must come from one set of
kernels.

**Throughput.** `--max-rows` bounds candidates per forward pass; each copies
the prompt's key/value cache. At 80: 5.6 positions/s. At 120: 1.3/s, peak
15.9 of 16 GB -- under WSL the driver spills GPU memory into system RAM
instead of failing, so too large a batch is silently 4× slower rather than
an out-of-memory error. 80 it is.

## Qwen as the teacher: the distilled listener is worse, and the distributions add nothing

**Expected:** a listener trained on Qwen3-8B's full distributions would at
least match one trained on its argmax, and might approach the gpt-oss-taught
incumbent on Sonnet's picks, since neither teacher is Sonnet.

**Set-up.** Same 24,915 positions, same features, same split, same training
recipe as the incumbent (`cache/listener_gbt_oss_recipe.txt`, gpt-oss
one-hot). Only the labels change: `qwen_soft` learns Qwen's full distribution
at T=1, `qwen_hard` only Qwen's argmax, both along Qwen's own pick path.
Scored against **observed** picks (`scripts/tools/compare_listeners.py`),
McFadden R^2:

| Model | Sonnet pooled | Sonnet step 1 | Sonnet steps 2+ | gpt-oss holdout pooled | gpt-oss step 1 |
|---|---|---|---|---|---|
| incumbent (gpt-oss labels) | **0.553** | **0.735** | **0.300** | **0.342** | **0.553** |
| Qwen soft | 0.476 | 0.653 | 0.230 | 0.229 | 0.426 |
| Qwen hard | 0.476 | 0.654 | 0.231 | 0.226 | 0.427 |
| Qwen raw, T=1 | -0.262 | -0.016 | -0.601 | -- | -0.582 |

Sonnet: 6,318 positions, 10,771 choice events. gpt-oss holdout: 1,837
positions, 4,671 events (raw Qwen at step 1 only there: only own-path
distributions exist for it).

**What it says.**
- The Qwen-taught listener loses to the gpt-oss-taught one by ~0.08 R^2 on
  Sonnet, the guesser neither was trained on. A bigger teacher transfers
  better; the free local teacher is not a substitute.
- Soft and hard are indistinguishable (0.4755 vs 0.4761 on Sonnet; 0.3778 vs
  0.3757 on their own validation labels). Qwen's distributions are so peaked
  (mean top probability 0.86) that they carry almost nothing beyond the
  argmax, so the "we get the full distribution for free" advantage does not
  materialise with this model at T=1.
- Distillation is what makes Qwen usable at all: raw, it is worse than
  uniform against either guesser, because it is confidently wrong; the
  booster, which can only reach the answer through the 44 features, is
  smoothed into a reasonable predictor.
- Aside: the incumbent predicts Sonnet (0.553) better than it predicts its
  own teacher's held-out picks (0.342). Sonnet's picks are the more
  predictable of the two.

**A bug found on the way (fixed before the numbers above).** The first
`qwen_hard` scored R^2 0.01: 102 of 62,301 steps had a label that summed to
zero. Cause: Qwen's logits are bf16, which near 40 resolve only 0.25, so exact
ties happen (Horse vs Horseshoe, both -0.7334). The scorer broke a tie one
way, and the loader recomputed "the argmax" and broke it the other, so later
steps' labels sat on a word training had already removed. Targets and the T=0
label now follow the path read off the stored data (`scored_path`), with a
test. The soft run moved by 0.0003.

**Numerical noise, checked while chasing it.** FP8 Qwen's cached-prefix
computation and a plain full forward pass give slightly different logits
(0.75 on one token here). Over 40 positions, stored step-1 distributions vs
full-pass ones: median total variation 0.000, mean 0.004, max 0.124, argmax
agreement 39/40. Negligible for training.

## Does the prompt change the teacher's picks? Four ways of asking gpt-oss

**Question (from the professor).** Every listener is trained on one prompt:
clue and number, "rank ALL the words", with the ranking's j-th entry taken as
the step-j pick. Entry 2 is an exact sample of "what the model names second,
having already named entry 1" -- but that need not equal "what it guesses when
entry 1 is gone", which is what play asks. The hope is that it does not
matter.

**Set-up** (`scripts/data/collect_prompt_variants.py`, analysis
`scripts/tools/compare_prompt_methods.py`). 300 gpt-oss holdout positions,
8 samples per prompt at temperature 1.0:

- `ranked`: the training prompt.
- `ranked_nonumber`: the same without the number.
- `single`: name ONE word; step 2 re-asks with the first word silently removed.
- `single_feedback`: step 2 only; the first word removed and the prompt says it
  was guessed and was correct.

Step 2 is conditioned on the stored ranking's first word. For the ranked
prompts, only samples that began with it are kept (79%).

10,583 calls, none failed, 1.88M tokens in / 2.30M out. Stored in
`cache/prompt_variants.db`, never in `llm_store.db`.

**Found on the way: the training data is near-greedy.** With no temperature
in the request -- how all 88k gpt-oss rankings in the store were bought --
DeepInfra answers an identical prompt identically in runs (four sequential
calls: two identical pairs, same text, same token count). With
`temperature=1.0` every call differed. So the stored rankings are close to
the model's mode, not samples from its distribution. The listener is
therefore fitted to a sharper teacher than gpt-oss at T=1. It is also why
these samples set the temperature explicitly: otherwise 8 "samples" would be
far fewer independent draws, and the self-agreement noise floor would be
inflated.

**The measure.** Per position, `D = within(X) + within(Y) - 2 cross(X,Y)`,
built from the unbiased agreement estimators. It is an unbiased estimate of
||p_X - p_Y||^2, zero in expectation when two prompts share a distribution
however noisy the samples. For scale, disjoint distributions have D = 2.

| step | pair | agree | D | 95% CI |
|---|---|---|---|---|
| 1 | ranked vs ranked_nonumber | 0.770 | 0.011 | [-0.001, 0.023] |
| 1 | ranked vs single | 0.762 | 0.034 | [0.019, 0.052] |
| 1 | ranked_nonumber vs single | 0.759 | 0.038 | [0.022, 0.055] |
| 2 | ranked vs ranked_nonumber | 0.636 | 0.012 | [-0.011, 0.038] |
| 2 | ranked vs single | 0.542 | 0.127 | [0.088, 0.168] |
| 2 | ranked vs single_feedback | 0.545 | 0.121 | [0.084, 0.163] |
| 2 | single vs single_feedback | 0.543 | 0.061 | [0.038, 0.087] |

Self-agreement: step 1 is 0.78 for all three prompts. Step 2 is 0.63
(ranked), 0.65 (ranked_nonumber), 0.58 (single), 0.57 (single_feedback).

The incumbent listener's McFadden R^2 on each prompt's picks:

| step | ranked | ranked_nonumber | single | single_feedback |
|---|---|---|---|---|
| 1 | 0.613 | 0.603 | 0.607 | -- |
| 2 | 0.301 | 0.298 | 0.305 | 0.278 |

**Conclusions.**
- **Step 1 does not depend on the prompt.** The number changes nothing
  measurable. Asking for one word instead of a ranking moves the distribution
  by a small, significant D = 0.03, and the listener scores all three within
  0.01. Step 1 is 65% of what play reads.
- **Step 2 does.** Continuing a list and re-asking with the word removed
  differ by D ~0.12, about 5 points of agreement below self-agreement. Being
  told the first guess was correct moves it again (D = 0.06).
- **The re-ask is the more Plackett-Luce-like of the two.** With step 1's top
  word removed, the re-asked step-2 pick is step 1's runner-up 62% of the time
  (60% with feedback); the list continuation, only 51%. A list drifts toward
  words that go with the one it just wrote; a fresh question falls back to the
  next-best answer, which is what "remove it and renormalise" assumes.
- **For the listener it is roughly a wash.** Its R^2 on step-2 picks is 0.301
  (ranked, what it trained on) against 0.305 (single) and 0.278
  (single_feedback). The latter is 0.02 lower, the one hint that the most
  realistic step 2 is predicted slightly worse; no interval was computed.
- **Which step 2 is "right" depends on the guesser.** The arena's LLM guesser
  asks once per turn and reads its ranking top-down, so for arena evaluation
  the ranked continuation is exactly the matching data. A human guesser sees
  the first card turned over before guessing again, which `single_feedback`
  imitates.

**Caveat.** The kept ranked step-2 samples are selected: they are the 79% that
agreed with the stored first word, which may make them more concentrated
(self-agreement 0.63 vs 0.58).

**The distributions compared directly, with no listener involved.** Total
variation (TV) is the share of probability that has to move to turn one
distribution into the other. With 8 draws a side, two samples of the SAME
distribution already differ, so each pair's TV is set against a permutation
null (pool both prompts' draws, reshuffle, recompute). "Excess" is the part
that belongs to the prompts.

| step | pair | TV | noise | excess [95% CI] | same modal word |
|---|---|---|---|---|---|
| 1 | ranked vs ranked_nonumber | 0.129 | 0.120 | +0.009 [-0.002, +0.020] | 89% |
| 1 | ranked vs single | 0.148 | 0.123 | +0.025 [+0.013, +0.038] | 87% |
| 2 | ranked vs ranked_nonumber | 0.214 | 0.208 | +0.007 [-0.010, +0.024] | 78% |
| 2 | ranked vs single | 0.329 | 0.242 | +0.087 [+0.065, +0.110] | 66% |
| 2 | ranked vs single_feedback | 0.327 | 0.239 | +0.089 [+0.065, +0.112] | 67% |
| 2 | single vs single_feedback | 0.286 | 0.236 | +0.050 [+0.033, +0.069] | 70% |

Shape at step 2: the re-ask is flatter than the list continuation (entropy
0.93 vs 0.73 bits, 2.5 vs 2.1 distinct words in 8 draws, modal share 0.72 vs
0.76). At step 1 all three prompts share one shape (modal share 0.85,
0.46-0.47 bits).

Per position, the test has little power at 8 draws. The share of positions
individually significant at p < 0.05 is 1-3% at step 1, below the 5% a
permutation test gives when nothing differs (it is conservative on discrete
data), and 9-14% for the step-2 list-vs-re-ask pairs. The differences are
real in aggregate; per position, 8 draws cannot pin most of them down.

The largest step-2 gaps are sense changes, not reshuffles. For "exploring",
with Himalayas removed:
- list continuation: Africa 8/8;
- re-ask: Mercury 5, Saturn 2;
- told Himalayas was correct: Saturn 6, Mercury 2.

For "plaza", with London removed:
- list continuation: Embassy 5;
- re-ask: Stadium 8;
- told London was correct: Embassy 5, Stadium 3.

A list stays on the reading its first word committed to. A fresh question
can switch reading, and being told the first word was right sometimes pulls
it back (plaza, atlanta) and sometimes not (exploring). In aggregate the
feedback prompt is as far from the continuation as the silent re-ask is
(excess 0.089 vs 0.087).

## Association counts: an unnormalised target for the per-clue level

**Problem.** The board softmax is invariant to adding a constant to every
word's score for one clue. So a clue that points strongly at one word and
weakly at two (4, 2, 2) and a vague one (2, 0, 0) look identical. The
professor suggested a Bregman divergence. A loss on the normalised
distributions cannot help, because cross-entropy/KL already is one and they
all see the same probabilities. What can help is a Bregman divergence on
**unnormalised** targets, which needs a target that is not normalised over
the board.

**Target** (`scripts/data/collect_associations.py`). gpt-oss is asked for "the
25 words that *clue* most strongly makes you think of", with no board, at
temperature 1, 5 samples per clue. That is 9,494 clues and 47,444 lists
(136 failed on first pass; 66 persistently, for clues like "aa"), costing
5.0M tokens in and 5.7M out. A board word's count is how many lists name it,
matching plurals and ignoring case and punctuation. The base rate is 0.021 per
list per board word.

**Loss.** Row count y ~ Poisson(R · exp(a·s + b)), added to the board
softmax on step-1 rows only, so each (clue, word) enters once per position:

- The Poisson deviance is the generalized KL, the Bregman divergence of
  x log x.
- s is the listener's own score, so the term constrains the level the
  softmax leaves free.
- a = 0.87 is fixed from the incumbent: a Poisson GLM fit of its scores to
  the counts gives 0.865.
- b is the log base rate, so no trees are spent on a global shift.

Gradient checked against finite differences (`tests/test_association_term.py`).
`<out>.assoc.json` keeps a and b.

**Evaluation** (`scripts/tools/eval_association_level.py`). Each model gets its
own best (a, b) on training rows, so the incumbent is judged on what its
scores know, not on an arbitrary level. Validation is the incumbent's board
split; Sonnet and the gpt-oss holdout come from `compare_listeners.py`.

| Model | board R^2 | Sonnet R^2 | gpt-oss holdout R^2 | decoy R^2 | assoc D^2 | level ρ | unseen-clue D^2 | unseen-clue level ρ |
|---|---|---|---|---|---|---|---|---|
| incumbent | 0.3548 | 0.5528 | 0.3415 | 0.2129 | 0.696 | 0.577 | 0.600 | 0.414 |
| weight 0.3 | 0.3514 | 0.5542 | 0.3367 | 0.2070 | 0.785 | 0.710 | 0.669 | 0.513 |
| weight 1 | 0.3421 | 0.5472 | 0.3250 | 0.1969 | 0.807 | 0.746 | 0.673 | 0.542 |
| weight 3 | 0.3266 | 0.5346 | 0.3081 | 0.1801 | 0.811 | 0.765 | 0.655 | 0.556 |

- **Level ρ** is the Spearman correlation between a board's predicted total
  association mass, Σ_w R·exp(a·s_w + b), and the observed total, over 6,241
  validation boards. That is the per-clue number the softmax cannot learn.
- **Unseen clues** (902 validation positions) guard against a leak: the split
  is by board, clues repeat across boards, and counts depend only on
  (clue, word).

**Conclusions.**
- **The incumbent already knows part of the level.** Its ρ is 0.58 (0.41 on
  unseen clues). Its score is one function shared across all boards, and
  several features are raw rather than board-relative, so some absolute
  information leaks in despite the loss.
- **The Poisson term adds a lot of it, and at weight 0.3 almost for free.**
  Unseen-clue ρ goes 0.41 -> 0.51. Board-choice prediction is unchanged on
  Sonnet (+0.001) and slightly lower on gpt-oss (-0.003 val, -0.005 holdout).
  Higher weights buy more level (0.54, 0.56) at a growing board cost
  (Sonnet -0.006, -0.018).
- **Decoys cannot see this.** Decoy-board R^2 falls slightly as the weight
  rises. A decoy group is still a softmax within one clue, and a clue-level
  shift moves the random words' scores too, so the decoy data pin the level
  relative to "a random word under this clue", which is a different reference
  from an absolute association rate. Which reference "passing" should be
  priced against is a modelling choice for the reward, not settled by either
  dataset.
- **Not yet shown:** that a better level makes better clues. That needs the
  level in the reward, e.g. a fixed pass rate against exp(a·s + b) in place of
  the decoy-based outside option, and then games.

## The learned listener beats a Sonnet spymaster on the frozen suite

**Question (Shane's).** Can the learned listener beat Sonnet at the
spymaster's job, with Sonnet guessing for both sides?

**Set-up.**
- `sonnet_spymaster` (`codenames/spymasters/llm_spymaster.py`) is Claude
  Sonnet 5 at medium effort. It is shown the board with every card's team
  and asked for a one-word clue and a number from 1 to 4.
- It is told this arena's rules, not the tabletop ones: the guesser takes
  exactly N guesses, stops at the first miss, and cannot pass. The learned
  listener's reward assumes exactly that, so leaving Sonnet to assume the
  tabletop rules would handicap it.
- It uses the same legality rule as every spymaster, and an illegal answer
  is re-asked with the reason. None were needed: all 755 clues were legal
  on the first attempt.
- It may use any English word; the learned listener searches its ~11k-word
  clue pool.
- Played on `holdout_v1`: 100 held-out-vocabulary boards, each in both
  seatings, with the suite's Sonnet guesser (`anthropic:claude-sonnet-5:medium`).
- A 5-board pilot measured the cost first. Total: $7.75 for 200 games
  ($5.06 spymaster at 458 in / 635 out tokens per clue; about $2.69 guesser
  at 195 / 142 per ranking).

**Result.**

|  | win% | 95% CI | boards swept | assassin losses | mean k | own/clue | own% |
|---|---|---|---|---|---|---|---|
| learned_listener | **58.0%** | [0.51, 0.65] | **28** | **13** | 2.20 | 1.67 | 83.5% |
| sonnet_spymaster | 42.0% | [0.35, 0.49] | 12 | 31 | 2.24 | 1.60 | 80.2% |

Sign test on the 40 decisive boards (60 split): **p = 0.017**. Assassin losses:
Fisher p = 0.006.

**Where the margin comes from.**

| How the game ended | listener won | Sonnet won |
|---|---|---|
| other side's guesser hit the assassin | 31 | 13 |
| otherwise | 85 | 71 |

In the 156 games without an assassin, the listener wins 54.5%, an edge too
small to be significant on its own. Most of the difference is that Sonnet's
clues sent its own guesser into the assassin 31 times, against 13. That is
the thing the listener's reward prices explicitly (the assassin cost in
`pl_reward.py`) and a spymaster clueing by intuition does not. Per clue,
the two are close: 1.67 vs 1.60 own words, similar mean k.

**Why this is a strong result.** The setup favours Sonnet. It writes clues
for a copy of itself, while the listener was distilled from gpt-oss, so
predicting Sonnet is a transfer test for it.

**Caveats.**
- One effort level for Sonnet (medium); a higher-effort spymaster might
  weigh the assassin better.
- The 95% CI on the game win rate treats games as independent, but they are
  paired by board. The sign test is the paired comparison and the one to
  quote.

## The association listener as a spymaster, and a side-by-side compare page

**What was built.** `association_listener` (codenames/spymasters/
association_listener.py; docs/versions/association_listener.md) plays the
weight-0.3 association GBT. Its pass is a *fixed* outside score: the score at
which a word would be named in `pass_rate` of free-association lists,
s_out = (log(pass_rate) − b)/a, with (a, b) = (1.097, −4.636) refit on
training rows. `pass_rate=None` is the scores-only control. The decoy outside
option priced "a random word under this clue", which moves with the clue; this
one is a constant, so it can see a clue-wide level.

**Expected vs. observed on two smoke boards.** Expected: with the pass off,
clues drift toward high-k vague ones, since the retrained scores alone don't
punish vagueness. Observed: seed 11 incumbent BIBLE 3 → association MARRYING 4,
and seed 13 FUEL 2 → INFRASTRUCTURE 4. With the pass at 0.05 both went back to
the incumbent's clue. Two boards is anecdote, not evidence. Pass rate 0.05 is
not swept. It was picked because 58% of positions have no board word named in
any of five lists, while named targets sit at 0.6–1.0.

**`/compare` (scripts/tools/play_server.py).** Pick two spymasters. The page
deals mid-game positions (the same dealer as /eval: 0–8 cards pre-revealed)
until the two give a different clue or number, and says how many boards it
dealt past. It shows the board in spymaster view, and for each clue:
- the own words it is meant for: the top-`number` own words by that model's
  own listener;
- the listener's first-guess distribution, including the pass;
- for association models, the predicted share of lists naming each word;
- expected net words.

Votes (left / right / tie / both bad, plus a note) go to
`cache/compare_votes.jsonl`.

Choices worth knowing:
- **Blind by default.** Sides are shuffled. Names and probabilities stay on the
  server until the vote, so before it you judge the clue and its targets, not
  the model's confidence. The pass row would give an association model away in
  any case.
- **Displayed values come from `LearnedListenerSpymaster.listen`.** It rebuilds
  the search's view of one clue: same features at K_max, same outside option.
  tests/test_listen.py pins it to the search's score. The expected-words
  figure is recomputed from those scores rather than taken from the search,
  because with the k=1 tiebreak on, a swapped clue's search score is an
  artificial "best + 1".
- **"Meant for" is our reading, not something the model states.** The
  reward has no explicit targets. It prices every guess order. The top-`number`
  own words are the most likely correct run, and a target can still sit at 3%
  first-guess probability: in the first test deal, the incumbent's STORY 3 was
  meant for Plot (92%), Tail (4%) and Skyscraper (3%).

## The association listener against the incumbent, with gpt-oss guessing

**Set-up.** `configs/eval_suite_gptoss.json` (`holdout_v1_gptoss`) uses
holdout_v1's 100 boards, both seatings, with `deepinfra:openai/gpt-oss-120b`
as the guesser. It is a cheap screen before any Sonnet run, and a separate
suite, so these numbers never mix with holdout_v1's. Tiebreak off on both
sides (config default). `run_eval_suite.py` now parses `none` as None, for
`pass_rate=None`. After one retry, gpt-oss still refused to rank on 1 and 3
boards; those are left out.

**Expected.** No pass: roughly a tie, since the level the retraining adds is
unused without an outside option; possibly worse, if the two smoke-test
boards' drift to vague 4-word clues is typical. Pass 0.05: worse. gpt-oss
always takes all N guesses and never stops, so a spymaster that expects the
guesser to give up lowers its numbers for nothing (the outside_n sweep's
pattern).

**Observed.**

| Challenger vs incumbent | boards | win% | swept (ch. vs inc.) | sign p | assassin losses | mean k | own% |
|---|---|---|---|---|---|---|---|
| assoc, no pass | 99 | 48.0% | 16 vs 20 | 0.62 | 10 vs 14 | 2.20 vs 2.21 | 81.0 vs 82.1 |
| assoc, pass 0.05 | 97 | 41.8% | 12 vs 28 | **0.017** | 6 vs 13 | 1.89 vs 2.14 | 85.5 vs 81.9 |

- **No pass: no detectable difference.** Mean k is the same (2.20 vs 2.21),
  so the drift to vague 4-word clues on the two smoke boards was not typical.
- **Pass 0.05: loses clearly.** It works as designed: lower numbers (k 1.89 vs
  2.14), more of its guesses land (85.5% vs 81.9%), half the assassin losses.
  But against a guesser that never stops, the caution only costs tempo.
  Fewer own words per clue (1.54 vs 1.60) loses races.

**What this does and does not say.** The retrained scores are safe to use:
no loss when the level is unused. The arena cannot judge the pass, because
the behaviour it models, a guesser who stops, does not exist here. This
result is about the arena's rules, not humans; /eval, where a human can stop,
is where the pass can win. It does say 0.05 is not free: if humans don't stop
as often as the pass assumes, it costs about 8 points of win rate.

## Human guesser: incumbent vs assoc_pass, and decoy vs decoy_out25 (/eval, one player)

**Set-up.** All rounds in `cache/human_eval.jsonl` were played by one player (the
author) on the blind one-clue page, with the k=1 tiebreak on. Session 3bda2791
played the default pair, decoy vs decoy_out25 (61 each). Session 40185f28
played incumbent vs assoc_pass (66 vs 67).

**Expected.** If the pass models real human stopping, assoc_pass should lose
less to wrong guesses and give-ups, and win on reward despite lower numbers.

**Observed, incumbent vs assoc_pass.**

| per clue | assoc_pass | incumbent | perm p |
|---|---|---|---|
| reward | 1.74 | 2.00 | 0.13 |
| own words found | 1.85 | 2.12 | 0.086 |
| mean k | 2.48 | 2.94 | |
| found all N | 57% | 42% | |
| gave up short of N | 22% | 33% | |
| ended on a wrong card | 21% | 24% | |

The pass does what it models: smaller clues (9 fours against 21), completed
more often, abandoned less. But the incumbent's ambitious clues still net
more words. Stopping costs nothing, so a 4 that half-lands beats a 2 that
fully lands. The direction matches the gpt-oss arena, where pass 0.05 lost at
p = 0.017. The human did stop more on the incumbent's vague clues, so the
behaviour is real; 0.05 appears to charge it too heavily. Not significant
yet: about 90 more rounds per arm for the words-found gap, if it holds.

**Judging vs. playing.** On /compare (15 of 16 votes blind) the same player
preferred assoc_pass's clues 8–3 (5 ties, sign p ≈ 0.23). Clues that look
cleaner to a judge who can see the key did not produce more words for the
same person guessing blind.

**Observed, decoy vs decoy_out25.** Nothing significant: reward 1.41 vs 1.08
(p = 0.42, with 3 assassin hits against 1), own 1.77 vs 1.74. Give-ups short
of N were 11% in both arms.

**Measurement note.** analyze_human_eval.py's "stopped" includes declining the
bonus guess after finding all N, which is most stops. Real give-ups, counted
as `own_found < number`, are the figure that bears on the pass.

## assoc_pass (0.05) against the incumbent on holdout_v1, Sonnet guessing

**Set-up.** The frozen suite: 100 held-out boards, both seatings, Sonnet 5
(medium) guessing for both sides, tiebreak off. llm_store.db backed up first
(`cache/backups/llm_store_2026-09-25_pre_assoc_sonnet.db`).

**Expected.** A loss, as with gpt-oss (41.8%, p = 0.017). The arena guesser
must take exactly N guesses and never stops, so the pass only lowers numbers.

**Observed.** All 100 boards played, none refused.

| | win% | 95% CI | swept | assassin losses | mean k | own/clue | own% |
|---|---|---|---|---|---|---|---|
| assoc_pass (0.05) | 39.5% | [0.33, 0.46] | 10 | 7 | 1.90 | 1.57 | 87.0% |
| incumbent | **60.5%** | [0.54, 0.67] | **31** | 11 | 2.14 | 1.68 | 85.0% |

Sign test on 41 decisive boards: **p = 0.0015**. Assassin losses 7 vs 11,
Fisher p = 0.47.

Same pattern as with gpt-oss, and stronger. Sonnet completes slightly more of
the pass model's guesses (87% vs 85%), but it gives smaller clues (k 1.90 vs
2.14) and finds fewer own words per clue (1.57 vs 1.68), and loses races.

**Three guessers, one direction.** gpt-oss (p = 0.017), Sonnet (p = 0.0015)
and the author guessing blind (1.85 vs 2.12 own words per clue, p = 0.086)
all favour the incumbent. The pass works as designed, but at 0.05 it costs
more words than it saves, including for the one human tested, who can stop.

Cost: 1,463 new Sonnet guesser calls (the rest were cached), about $2.65 at
the measured 195 in / 142 out tokens per call.

## Does a noisier guesser rescue the pass? assoc_pass vs incumbent with gpt-oss at temperature 1 and 1.5

**Hypothesis (the author's).** The incumbent may be overfitted to how LLMs
guess: near-greedy, and never stopping. Against a noisier guesser, the pass
model's more conservative clues might hold up better and close the gap.

**Set-up.** `OpenAICompatGuesser(temperature=...)`, with the temperature part
of the cache identity (`+temp=<t>`). Suites `holdout_v1_gptoss_t1` and
`holdout_v1_gptoss_t1.5`: holdout_v1's 100 boards, both seatings, one sampled
ranking per position. llm_store.db backed up first
(`cache/backups/llm_store_2026-09-26_pre_hot_guesser.db`). All 100 boards played
at both temperatures; the 2 boards refused at 1.5 went through on the retry.

**How much the temperature changes the guesser.** On positions answered both
near-greedy and hot, the first word differs 20% of the time at T=1 and 15% at
T=1.5, and the first N words in order differ about half the time at both. So
these are genuinely different guessers, but 1.5 is no noisier than 1.
Presumably the reasoning step settles on similar answers whatever the
sampling, or the host limits the temperature. Guess accuracy barely moves: the
incumbent's own% is 81.9, 81.1 and 81.9 at default, T=1 and T=1.5.

**Observed.**

| Guesser | assoc_pass win% | swept (pass vs inc.) | sign p | assassin losses | mean k (pass vs inc.) | own/clue |
|---|---|---|---|---|---|---|
| gpt-oss, default (near-greedy) | 41.8% | 12 vs 28 | 0.017 | 6 vs 13 | 1.89 vs 2.14 | 1.54 vs 1.60 |
| gpt-oss, T = 1 | 42.0% | 10 vs 26 | 0.011 | 5 vs 13 | 1.89 vs 2.18 | 1.51 vs 1.60 |
| gpt-oss, T = 1.5 | 40.5% | 14 vs 33 | 0.008 | 10 vs 13 | 1.93 vs 2.16 | 1.56 vs 1.63 |

**Not supported over this range.** The gap does not move: about 41% at every
temperature, significant at each. The pass model makes its guesser land more
often (85% vs 81–82%) and loses fewer games to the assassin at T=1 (5 vs 13,
Fisher p = 0.089). But it still finds fewer words per clue and loses races.

**Caveat.** Temperature makes gpt-oss choose differently, not badly. Its
errors stay about as frequent, so this is not an erratic guesser. A truly
error-prone guesser, or one allowed to stop (option B, not yet run), could
still behave differently.

## Does a guesser that may stop rescue the pass? assoc_pass vs incumbent with a stop-capable gpt-oss

**Hypothesis.** This is option B from the entry above. The incumbent never had
to fear a guesser declining its clue, because no guesser in the arena could.
A guesser allowed to end its turn early might punish the incumbent's riskier,
higher-number clues and favour the pass model's.

**Set-up.** `OpenAICompatGuesser(allow_stop=True)`, with cache identity
`+stop`. A STOP entry is added to the candidates, and a note asks the model to
rank the words it would actually guess above STOP. The game plays the words
ranked above STOP (at most N) and ends the turn there; STOP ranked first is an
outright pass. Suite `holdout_v1_gptoss_stop` uses holdout_v1's boards.
llm_store.db was backed up first
(`cache/backups/llm_store_2026-09-26_pre_stop_guesser.db`). The note's first
wording ("rank above STOP only the words you would guess") made gpt-oss list
one word and nothing else, which the coverage check refuses. The final wording
("still rank every entry, STOP included") gave 20/20 usable answers in a probe.
Even so, 11 of 100 boards are still refused after one retry pass, so the
results cover 89 boards.

**The guesser does use STOP.**

| Clues from | turns ended by STOP | outright passes | stop rate at N = 1 / 2 / 3 / 4 |
|---|---|---|---|
| incumbent | 13.7% | 9.0% | 1% / 20% / 12% / 21% |
| assoc_pass | 11.6% | 8.0% | 2% / 19% / 11% / 14% |

**Observed.** assoc_pass wins 42.7% (95% CI 0.36–0.51), sign p = 0.050. It
sweeps 10 boards to the incumbent's 22. It loses to the assassin 3 times to
13 (Fisher p = 0.019). Mean k is 1.94 vs 2.20, own% 86.2 vs 82.5, and own
words per clue 1.41 vs 1.44.

On the same 89 boards, assoc_pass wins 43.6% near-greedy (86 of them played),
41.6% at T = 1, 41.6% at T = 1.5, and 42.7% with stopping.

**Not supported.** Stopping does not close the gap. The guesser does stop
somewhat more often on the incumbent's clues, most of all at N = 4 (21% vs
14%), and the pass model's assassin advantage is the largest yet (3 vs 13).
But the incumbent still wins the race. Stopping costs it about as much as
guessing wrong did before: own words per clue fall for both models (1.60 to
1.44 for the incumbent, 1.54 to 1.41 for assoc_pass) and the gap barely
changes.

**Caveats.**
- The STOP note changes the prompt itself, not only the options the guesser
  has, so these rankings are not the near-greedy guesser's with a stop option
  bolted on.
- The 11 refused boards are the ones where gpt-oss would not rank every entry
  around STOP. If those skew toward clues it wanted to pass, they are missing
  from the result.

## gptoss_reward_policy: design

**Goal (approved plan).** A spymaster that is a trained policy: pi(clue | board)
over the incumbent's 10,674-clue pool, reading only raw clue-word evidence (no
listener score, no expected_words probability), warm-started by imitating the
incumbent and then fine-tuned by REINFORCE on the reward gpt-oss's guesses
actually earn. The imitation-only policy is registered too, as the control for
what RL adds. The case for it: the listener was fitted to clues someone else
chose, and the search then goes looking for clues where the listener is
overconfident; a policy trained on the guesser's response to its own clues
cannot be fooled that way.

**What I expect.** Imitation should get close to the incumbent without matching
it: it has to rebuild the listener's 44 features' worth of evidence and the
search in one network, from 25 raw inputs per pair. The RL stage has a small
budget against a large action space and a noisy reward (an assassin costs 10),
so its gain, if any, is more likely to come through the number chosen and
through avoiding clues gpt-oss misreads than through new clues. A tie with the
incumbent on Sonnet is the likely outcome; a loss for the imitation control is
likely.

Structural choices, two options each:

**1. How the number is chosen and trained.**
- (a) As planned literally: a head regressing the four scalar rewards r_1..r_4
  (MSE). Breaks: the game's reward values get fitted into the head, against
  design-decisions' "reward values are a scoring-time knob"; and four
  correlated regressions on a heavy-tailed target (-10 for the assassin).
- (b) An outcome head: a 13-way categorical over how the ranking plays out from
  the top (j = 0..3 own words, then a neutral, opponent or assassin miss; or
  K_max own in a row). One ranking is one category, and the category fixes the
  reward for every k. Expected reward for any k and any role costs follows in
  closed form, so the costs enter at scoring time. Breaks: during imitation
  the incumbent supplies expected rewards, not outcome distributions, so the
  head is fitted there through its implied expectations, which do not pin the
  distribution down; the real categories only arrive with RL.
- **Chosen: (b).** The number announced is argmax_k of its expected reward.
  **Flag:** the clue head is still trained by REINFORCE on the game's reward,
  so the risk appetite of *which clue* is baked in at the game's values
  (neutral 0.2, opponent 1, assassin 10, the same as the incumbent's costs).
  Changing the costs for this model means retraining the clue head. That part
  of the plan does not fit the scoring-time-knob rule, and the rule is left as
  it stands.

**2. What number the gpt-oss prompt announces.**
- (a) The policy's chosen k, as the arena does. Breaks: OpenAICompatGuesser
  accepts a response that names only k + 2 words and fills the rest in board
  order, so rewards for larger k could be read off fabricated entries, with no
  way to tell after caching.
- (b) No number ("rank ALL of the words"; the guesser then requires 80% of the
  board named). Breaks: not the arena's prompt. But the prompt comparison
  above found withholding the number indistinguishable from giving it (D =
  0.011 at step 1, 0.012 at step 2, both CIs covering 0).
- **Chosen: (b).** One call then gives a genuine ranking deep enough for every
  k. These calls are cached under a key with no number, so they never collide
  with arena entries.

**3. The network.**
- (a) A self-attention block over the 25 words, per clue. Lets words interact
  (the cohesion a listener uses at k >= 3). Breaks: 25 x 25 per clue times
  10,674 clues per board, with gradients, on every training board.
- (b) DeepSets with order-statistic pooling: a per-(clue, word) encoder gives a
  vector and a salience; per clue, the own words are sorted by salience and the
  top four kept, each non-own role is max- and logsumexp-pooled, plus a mean
  and the counts. A turn is decided by exactly these order statistics (does
  the k-th own word beat the strongest dangerous one). Breaks: words interact
  only through the clue.
- **Chosen: (b).** (a) is the upgrade if imitation falls well short.

**4. The imitation target.**
- (a) The incumbent's pick only (cross-entropy on one clue per board). Breaks:
  one label out of 10,674 per board, and nothing to train the outcome head on.
- (b) The pick plus the incumbent's expected reward for every k of its 200
  shortlisted clues (`clue_policy.incumbent_targets`). Breaks: the listener's
  values become a training target. They are not an input, and nothing of the
  listener runs at play time, so the plan's constraint holds.
- **Chosen: (b).** Cross-entropy on the pick, plus MSE between the head's
  expected rewards and the incumbent's on the shortlist.

**Other settings.**
- RL reward: the reward at the k the policy itself announces, not max_k (which
  would be hindsight). All k train the outcome head.
- Positions: training vocabulary only, 0-8 cards pre-revealed as /eval deals
  them, team A on even seeds and team B on odd ones, and disjoint seed ranges
  for imitation, RL and validation.
- The guesser is `deepinfra:openai/gpt-oss-120b:low:temperature=1.0`, as
  planned.
- Legality: `is_legal_clue` rules a clue out word by word, so the board's mask
  is the AND of a precomputed (word x clue) table. The test compares the mask
  against `is_legal_clue` directly; 0.13% of pairs are illegal.
- Inputs (`scripts/data/build_policy_features.py`): 25 per pair and 12 per
  word, 213 MB at float16.

## imitation_policy trained; RL pilot

**Imitation data** (`scripts/data/collect_imitation_data.py`). The incumbent
was run on 30,000 training positions and 2,000 validation positions, with
disjoint seed ranges and the training vocabulary only. Its numbers were 1–4
in 2% / 43% / 33% / 21% of positions. No LLM is involved.

The run takes 70 min at 7 positions/s. That rate plateaus above about 8
workers: the incumbent's first stage (expected_words over the whole pool)
appears to be memory-bandwidth bound, and one thread per worker made no
difference. The first attempt was killed at 26k of 30k when the terminal
closed. The collector held everything in memory and lost it all, so it now
writes a shard every 2,000 positions and a rerun resumes from them. Long
jobs now run detached (`setsid nohup`).

**Imitation training** (`scripts/pipeline/train_imitation_policy.py`). 12
epochs at batch 16, 2.3 min per epoch on the RTX 5080. The kept checkpoint is
epoch 9, chosen by validation cross-entropy. On the 2,000 validation positions:

| val CE | same clue as incumbent | same clue and k | policy's clue in incumbent shortlist | regret (incumbent's values), where priced |
|---|---|---|---|---|
| 1.52 | 51.9% | 44.9% | 95.8% | 0.110 |

Expected: close but short of the incumbent. It is closer than I expected on
the clue: half the time it picks the incumbent's exact clue out of 10,674,
from raw evidence alone. The number is the weaker part: with the same clue it
also matches k 87% of the time.

**Validation reward with gpt-oss** (`scripts/tools/eval_policy_reward.py`).
The first 500 validation positions, `gpt-oss-120b:low:temperature=1.0`, no
number in the prompt, each turn scored at the announced number.

| spymaster | reward/turn | SE | own words | mean k | all N found | ended on neutral | on opponent | on assassin |
|---|---|---|---|---|---|---|---|---|
| learned_listener | 1.827 | 0.061 | 2.11 | 2.75 | 59.1% | 22.4% | 17.8% | 0.6% |
| imitation_policy | 1.749 | 0.061 | 2.05 | 2.66 | 58.9% | 20.2% | 20.2% | 0.6% |

The paired difference is -0.078 [-0.203, +0.047] over 499 positions; the two
gave the same clue on 47%. So the imitation policy is slightly behind the
incumbent, within noise.

**RL pilot** (`scripts/pipeline/train_reward_policy.py`, 20 iterations x 64
boards, lr 3e-5, KL weight 0.05). llm_store.db was backed up first
(`cache/backups/llm_store_2026-09-29_pre_rl_pilot.db`).

- **Cost and speed.** 1,252 new calls (1,331 requests with retries),
  268k prompt / 478k completion tokens, about $0.09, 6.4 min. That is ~12k
  calls/hour, not the 3k/hour budgeted from older collection runs; the
  batch waits on its slowest call, and 64 run at once. One call in 1,280 was
  refused.
- **Validation.** Paired on the same 300 positions, the greedy policy went
  from 1.762 to 1.829: +0.067 [-0.02, +0.15]. It kept the imitation policy's
  clue on 96% of them, and the clue and k on 88%. So the early movement is
  mostly in the number, which the outcome head now learns from real
  rankings. The direction is right; the size is not yet significant.
- **Sampling costs reward.** The sampled clues averaged 1.63 at the
  announced k, against 1.76 greedy. Hindsight-best k would have given 2.14,
  which is the ceiling a perfect number choice could reach on those clues.
- **The policy barely moved** (KL 0.003 after 20 steps). The full run
  resumes from the pilot with lr 1e-4, for 500 iterations (~32k calls,
  about $2.3, ~2.5 h), well under the $20 limit that requires asking.

## imitation_policy against the incumbent on holdout_v1, Sonnet guessing

**Expected.** A loss or a tie. On gpt-oss validation positions it was -0.08
reward per turn behind, within noise.

**Observed.** All 100 boards played in both seatings. The run took 158 s,
because the incumbent's side of most positions was already in the cache.

| | win% | 95% CI | swept | assassin losses | mean k | own/clue | own% |
|---|---|---|---|---|---|---|---|
| imitation_policy | 42.5% | [0.36, 0.49] | 15 | 20 | 2.34 | 1.68 | 79.8% |
| learned_listener | **57.5%** | [0.51, 0.64] | **30** | 12 | 2.21 | 1.68 | 84.1% |

Sign test on 45 decisive boards: **p = 0.036**. Assassin losses 20 vs 12,
Fisher p = 0.20.

The policy loses, and the difference is in how much it asks for, not in its
clues' reach. Own words per clue are identical (1.68). But it announces more
(k 2.34 vs 2.21), a smaller share of its guesses land (79.8% vs 84.1%), and
it loses more games to the assassin. That matches the imitation diagnostics:
its clues match the incumbent's half the time, and the number is where it is
weakest. Its outcome head was fitted to the listener's expected values only,
through their means. This is the control: what the policy form costs before
RL. The RL stage's outcome head learns the number from real rankings, which
is where the pilot's early gain was.

## gptoss_reward_policy: the full RL run, stopped at iteration 275

**Expected.** A slow climb in validation reward from the pilot's +0.07.

**Observed.** Flat. The greedy policy's reward on the 300 validation
positions was 1.762 at iteration 0. After that it went 1.775 (it 50), 1.759
(100), 1.757 (150), 1.769 (200) and 1.788 (250). Every paired difference
from iteration 0 is inside ±0.03. The policy did move: KL to the imitation
policy reached 0.2-0.3, and by iteration 200 about a fifth of its greedy
clues had changed. But reward did not. The whole run cost about $1.3 across
its two sessions.

One gpt-oss sample per board, on a reward whose SD is about 2 per turn, is
too noisy to steer 10k-way clue logits in a few thousand steps. Shane stopped
the run to change the objective (next entries).

## The clue-number cap, made a parameter

**Why.** The cap of 4 was a convention of ours, not a rule of the game, and
the trained policy should be free to announce every own word left.
`board.clue_number_cap(n_own, max_number)` is now the one place the cap
lives.

**What changed.**
- `learned_listener` (so `association_listener` too) and `expected_words`
  take `max_number`: 4 by default, `None` for uncapped.
- The clue policy's outcome head and top-own pooling are sized by a
  `max_number` stored in the checkpoint config. `POLICY_MAX_NUMBER` = 9 for
  new policies; old checkpoints have no key and load as 4.

**Two structural options:**
1. **Change the default to uncapped.** This silently changes every
   registered model. The eval store's identity hashes params and model
   files, not code, so stored holdout_v1 results would then describe a
   model that no longer plays that way.
2. **Keep 4 as the default and make uncapped an explicit
   `max_number=None`.** Its identity is then a different spymaster.

Chose 2.

**Caveat.** The listener's k feature was only ever trained on k = 1-4, so
its expected values above 4 are an extrapolation.

**Where to try them.** The play server offers uncapped twins of
`incumbent`, `decoy_out25`, `assoc`, `assoc_pass` and `assoc_pass_strong`.
It also offers the two trained policies, which are still capped at 4.

On 30 fresh boards, uncapped the incumbent gave a 5 and a 6, and `assoc`
gave three 5s and a 6. The pass models stay conservative: `assoc_pass`
gave one 5 and `assoc_pass_strong` none.

The uncapped imitation data was not collected. Shane stopped it: the policy
model as it stands is not the one to train next, because the objective is
moving to win probability. The collector and trainer default to the uncapped
files for whenever a policy is imitated again.

## win_actor_critic: design

**Goal.** Maximise the probability of beating the learned listener in full
games. No hand-set per-turn reward values anywhere: the only reward is win
(1) or loss (0) at the end of a game.

**Shane's rule.** The model must never optimise against the learned
listener's probabilities, or against any learned model of the guesser. It
may start by imitating the listener's picks, as a guideline. The listener
may be the opponent.

**Two structural options** (discussed with Shane, 2026-09-29):
1. **Model-free actor-critic.** A policy picks (clue, k). A critic V(board,
   side to move) = P(mover wins) is learned by TD(lambda) from real gpt-oss
   games against the listener. The actor is pushed by the change in win
   probability its turn produced. Nothing predicts what a guesser does with
   a clue. It is slow to learn: one real outcome per clue played.
2. **Model-based.** The same critic, plus an outcome head, trained on real
   gpt-oss rankings, that predicts how a clue's turn plays out. Clues are
   chosen by searching that head against V. It is more sample-efficient,
   but it optimises against a learned guesser model, which is the thing the
   rule forbids.

Chose 1.

**What makes it affordable, within the rule:**
- **Every k from one call.** On our turns gpt-oss ranks every unrevealed
  word with no number announced (as in the per-turn run). That one real
  ranking fixes the board after k = 1, 2, ... exactly. The critic scores
  each of those real after-boards, so the k choice gets an exact expected
  gradient: sum over k of pi(k) Q(k), with no sampling noise from k. No
  guesser model is involved.
- **Branching.** At each of our turns, B clues are sampled from the same
  board and each is ranked for real. One branch continues the game; the rest
  give leave-one-out comparisons on the same board. That targets the
  one-noisy-sample-per-board problem that kept gptoss_reward_policy flat.

**The actor.** The clue policy network (raw similarities, no listener
outputs), with its outcome head replaced by a k head: pi(k | board, clue)
over 1..min(own left, 9). It is warm-started by imitating the uncapped
incumbent's (clue, k) picks only. The listener's expected values, which the
first imitation_policy also regressed on, are left out.

**The critic's inputs.** They keep magnitudes, gaps and each source
separately, so the board nuances Shane raised stay representable. Per word:
role relative to the side to move, and the word features the policy uses.
Per pair of unrevealed words, for each of 9 similarity sources (5 embedding
z-scores, SWOW forward and reverse, PMI, WordNet), taking the best legal
clue for the pair (max over clues of the pair's weaker similarity):
- that clue's level;
- its margin over the nearest other unrevealed word of each role;
- how many other words of each role sit within 0.5 sd of it.

**The network.** Attention over the unrevealed words, with the pair
features as attention biases and messages. The readout is pooled per role,
plus counts and a flag for whether the side to move is our agent.

**Flags.**
- On our turns gpt-oss ranks with no number (what makes every-k exact). The
  opponent's turns and the final evaluation announce the number.
- V estimates the win probability against the learned listener only.
- TD targets use V(next state) = 1 - V(state as the other side sees it):
  the game is zero-sum, and timeouts are dropped.

## win_actor_critic: critic pilot

**Imitation warm start** (`train_imitation_policy.py --head k`, 8 epochs, 30k
positions from the uncapped incumbent). On 2,000 held-out positions:
- its clue is the incumbent's 51.6% of the time;
- it lands inside the incumbent's 200-clue shortlist 96% of the time;
- given the incumbent's clue, it picks the same number 88% of the time.

The uncapped incumbent announced 5 or more on about 5% of positions.

**Pilot games.** 800 games with the initial policy sampling against the
learned listener: $0.39, 11.7 min at 160 games at once. That is $0.0005
per game, 8.1 half-turns on average, and about 1 in 150 games lost to a
DeepInfra error.

**Expected.** A critic reading the board would beat a counts-only model.

**Observed.** It did not. Held-out log loss, 20% of games by seed, scored
against the real results:

| | log loss | Brier |
|---|---|---|
| constant | 0.693 | 0.250 |
| counts only (LightGBM on role counts and mover) | 0.408 | 0.126 |
| board critic (attention, d 64, 3 layers), best lambda 0.5 | 0.547 | 0.181 |

The critic memorised about 640 games: train loss reached 0.0006 at
lambda = 1.

The zero-average-change check (mean change in the mover's win probability
per half-turn) also failed:
- lambda = 1 gave -0.12 and lambda = 0.8 gave +0.12, each ± 0.005, so
  V(s) + V(next) was not close to 1;
- lambda = 0.5 passed (-0.007).

Bootstrapping from 1 - V(next) enforces that consistency. At this data size
the network does not learn it on its own.

The actor-critic step was stopped after 15 games (about $0.02) rather than
trained on a signal worse than counts.

**Fix.** The critic is now a counts MLP (role counts, which roles are left,
mover flag) plus a board correction:
- the board correction is attention, d 32, 2 layers, with dropout 0.2;
- its output layer starts at zero;
- it has weight decay 0.05, against 1e-4 on the counts part.

Refit on the same ~815 games, held-out log loss is 0.432 (board, lambda 1)
and 0.434 (board, lambda 0.5), against 0.424-0.429 for the counts part alone
and 0.411 for LightGBM on counts. It is calibrated to within a few points in
most bins, and lambda 0.5 passes the drift check (-0.002). The board adds
nothing yet at about 650 training games. The counts network was still
improving at its 30th and last epoch.

**Is the no-number ranking a handicap?** On our turns gpt-oss ranks with no
number; the opponent's turns announce it. To test it, the incumbent played
the agent's side against itself on the 300 validation seeds, with its own
clue and number, ranked the agent's way. Seats alternate with seed parity,
so with no handicap it should win half.

It won **50.0%** [44.4, 55.6] (149 of 298). The no-number ranking costs
nothing measurable.

**So the initial policy is simply weak against the incumbent.** Greedy on
the same seeds, it won **27.1%** [22.4, 32.5]. Paired by seed, the
incumbent-as-agent won 98 seeds the policy lost, and lost 30 the policy
won: sign p < 0.001.

| agent (greedy, 295 paired seeds) | assassin | turn ended neutral | turn ended opponent | own words per turn | mean k |
|---|---|---|---|---|---|
| initial policy | 38 | 403 | 168 | 1.60 | 2.39 |
| incumbent | 15 | 265 | 147 | 1.69 | 2.22 |

The policy asks for more and lands less. It hits the assassin two and a half
times as often, and ends more turns on a neutral. When its clue differs from
the incumbent's (about half the time), the replacement is clearly worse. This
is the same pattern imitation_policy showed with Sonnet (42.5%), but larger
with gpt-oss. So there is a lot of room for actor-critic to gain, and the
starting point is 27%, not 50%.

## win_actor_critic: critic on 3,800 games, and the first actor-critic steps

**More critic data.** 3,000 more pilot games cost $1.48 (still $0.0005 per
game), for 3,800 in all.

Held-out log loss, lambda 0.5:

| | log loss |
|---|---|
| board critic | 0.4539 |
| counts network | 0.4551 |
| LightGBM on counts | 0.4530 |

The critic is calibrated to within 3 points in every bin, and its drift is
+0.009 ± 0.002.

**Regularisation sweep** (board correction only, training split, lambda
0.5):

| board weight decay / dropout / size | held-out log loss |
|---|---|
| 0.05 / 0.2 / d 32, 2 layers (current) | 0.4474 |
| 0.005 / 0.1 / d 32, 2 layers | 0.4476 |
| 0.0005 / 0 / d 32, 2 layers | 0.4535 |
| 0.005 / 0.1 / d 64, 3 layers | 0.4583 |
| LightGBM on counts | 0.4525 |

Looser settings overfit, so the current ones stay. This fit and the one
above differ by about 0.006, so the board's edge over counts is small next to
run-to-run variation.

**Does board structure matter, and does the critic see it?** (probe:
scripts/tools/probe_win_critic.py, 6,357 held-out positions)
- **A hand-built measure** of each side's best clean pair: how far its best
  shared clue sits above the nearest non-own word, averaged over the five
  embeddings. Adding it to the counts model moves log loss from 0.4525 to
  0.4517. Our clean pair counts +0.11 logit per sd, the opponent's -0.10.
  The nuance is real but small next to game noise.
- **The critic's board correction**, within positions with identical counts,
  correlates +0.11 with our clean pair and -0.05 with the opponent's.
- **The critic's overall gain over counts** (0.4525 to 0.4474) is about six
  times the hand-built measure's, so it reads more than clean pairs. Its
  corrections have sd 0.8 logits, and some of that is likely still noise.

**Short actor-critic** (`train --budget 0.8 --games 112 --steps 3`): 6
iterations, $0.81, 2.4 min and $0.14 per iteration of about 110 games with 4
proposals per agent turn (2.8 distinct).
- KL to the initial policy grew 0.001 -> 0.08.
- Win rate by iteration: 26, 20, 26, 24, 21%. That is no trend, as expected
  at 6 iterations with ±4 points per iteration.
- The budget ran out in the 6th iteration. Only 42 games finished, the short
  ones, and 57% of them were won, a biased sample that still got an update.
  The trainer now skips the update when an iteration is cut short.

## win_actor_critic: the longer run, and validation

**Expected.** More iterations should lift the win rate above the starting
policy's 27%. The incumbent (learned_listener as the agent, also ranking with
no number) wins 50% on the same seeds, so that is the bar.

**Training** (`train --resume --budget 5.3 --games 112 --threads 112 --steps
3`, continuing the 6 short iterations): iterations 7-40, $4.4, 83 min, about
$0.13 per iteration of 110 games.

| iterations | won (sampled policy) | entropy | KL to start |
|---|---|---|---|
| 7-12 | 33% | 2.1 -> 1.9 | |
| 13-18 | 44% | 1.9 -> 1.75 | |
| 19-30 | 46% | 1.8 -> 1.5 | ~0.8-1.0 |
| 31-40 | 46% | 1.5 -> 1.4 | ~1.0-1.26 |

The win rate climbed until about iteration 18 and was flat after. KL and
entropy kept moving, so later steps changed the policy without improving it.
The budget ran out in iteration 41, whose 17 finished games were not trained
on.

**Validation** (300 greedy games on the validation seeds, $0.07, 3.4 min;
scripts/tools/analyze_win_games.py):

| agent | won | assassin hits | own words / turn | mean k |
|---|---|---|---|---|
| starting policy (imitation) | 27.1% [22.4, 32.5] | 38 | 1.60 | 2.39 |
| trained policy | 47.8% [42.2, 53.5] | 35 | 1.80 | 2.60 |
| incumbent, no number | 50.0% [44.4, 55.6] | 15 | 1.69 | 2.22 |

- **Against the starting policy**, paired on 294 seeds: the trained policy
  alone won 86, the start alone 24 (sign test p < 0.001). Training worked.
- **Against the incumbent**, paired on 297 seeds: 46 against 54 (p = 0.48).
  They are indistinguishable, so the trained policy has caught up with the
  search it began by imitating, but it is not better.
- **Its style differs.** It gets more words per turn and clears its board
  more often in fewer turns (3.7 against 4.0). But it hits the assassin more
  than twice as often (35 against 15) and ends more turns on an opponent
  word. The incumbent's caution toward the assassin is something the policy
  has not learned. Assassin games are rare per turn, so their signal in
  110-game iterations is weak.

**Spend.** DeepInfra meter so far across all win_actor_critic steps: about
$7.5 of the $10.

## A neural listener: raw embeddings and board attention against the GBT

**Question** (Shane): can a deep model beat the LightGBM listener by reading
the raw embedding vectors, not only statistics derived from them?

**Expected.** Raw vectors can say *which direction* of similarity a guesser
follows, which the derived columns flatten. The risk is the 250 training board
words: a network given word vectors could learn which of those words get
picked, which is worthless on held-out words. Attention across the board
might also help, since the GBT scores each word from its own row.

**Built** (no API calls; everything is cached rankings):
- `scripts/data/build_word_vectors.py`: `cache/word_vectors.npz`, frozen,
  L2-normalised vectors in five spaces (glove, numberbatch, wikipedia2vec,
  glove840, fasttext) for 11,311 clue words and the 400 board words. Coverage
  is complete except 3 clue words.
- `codenames/listener_net.py`:
  - Per space, 4 learned low-rank similarities <A c, B w> (rank 16) between
    clue and word, plus the plain cosine, and both minus the best available
    word's value.
  - These are concatenated with the 44 listener features.
  - Then 2 attention layers across the unrevealed words, with a bias from
    their pairwise cosines.
  - A word vector never enters on its own, only through a similarity, to
    limit memorising training words.
  - Optional residual: the output layer starts at zero and adds to the GBT
    logit.
- `scripts/pipeline/train_listener_net.py`:
  - `base` refits the GBT with the incumbent's recipe, and cross-fits its
    logits over 4 seed folds for the residual's training rows. An in-sample
    logit would be overconfident.
  - `fit` trains a network.
  - `eval` scores the GBT and any saved networks on the same events with one
    metric function: R², top-1 accuracy, NLL, calibration (ECE) over all
    candidates and the top pick, and reliability tables.
- `listener_training.load_positions(holdout_boards=100)` now also resolves
  rankings on the frozen suites' boards, which use only the 150 held-out
  words. This found 2,752 gpt-oss positions (holdout_v1_gptoss) and 4,155
  Sonnet positions (holdout_v1) that were already paid for. It is off by
  default, so no training set picks them up.

**Sets.** Train and val are the incumbent's split, by board seed: 47,223 and
15,638 events. The test sets:

| set | events | what it tests |
|---|---|---|
| new boards (seed 1,040,000+) | 4,671 | new boards, training words |
| held-out words, gpt-oss | 5,499 | new words, same teacher |
| held-out words, Sonnet | 8,617 | new words, another guesser |

Held-out-word R² runs higher for every model (0.54 against 0.36), because
suite clues are real spymaster clues and the training set has many
deliberately bad ones. So only compare numbers within a row.

**Results** (McFadden R², `eval`, same events and code for every row; mean
over 3-4 training seeds, spread about ±0.003):

| model | val | new boards | held-out words | held-out words, Sonnet |
|---|---|---|---|---|
| GBT (refit, same split) | 0.3643 | 0.3425 | 0.5391 | 0.5456 |
| network alone, features + vectors + attention | 0.3736 | 0.3486 | 0.5436 | 0.5270 |
| network alone, no vectors | 0.3330 | 0.3106 | 0.5340 | 0.5228 |
| GBT + correction, attention only (no vectors) | 0.3682 | 0.3457 | 0.5449 | 0.5481 |
| GBT + correction, vectors + attention | 0.3820 | 0.3562 | 0.5503 | 0.5496 |
| **GBT + correction, vectors, no attention** | **0.3845** | **0.3573** | **0.5486** | **0.5504** |

Top-1 accuracy, GBT against the no-attention residual: val 48.1% against
49.5%, new boards 46.7% against 48.1%, held-out words 63.6% against 64.3%,
Sonnet 62.9% against 63.4%.

**What it says.**
- **Raw vectors help, used as learned similarities.** On top of the GBT they
  add +0.020 R² on val, +0.015 on new boards and +0.010 on held-out words
  (gpt-oss). This is not memorising training words: the gain holds on words
  no model has seen, at about half the size.
- **Transfer to Sonnet is small:** +0.005, at the edge of seed noise. What the
  vectors learn is partly specific to gpt-oss.
- **A network alone is worse than trees at the 44 derived features** (0.333
  against 0.364 without vectors). On Sonnet held-out words it is worse
  overall (0.527 against 0.546). Keeping the GBT and learning a correction is
  what works.
- **Attention across the board adds nothing measurable** (vectors with and
  without attention are within noise). The IIA violation the GBT is known for
  does not cost fit that attention can recover, at this data size.
- **Calibration is the same.** ECE over all candidates is ≤ 0.01 for every
  residual model and the GBT. All of them are overconfident at the top on
  held-out-word boards: the top pick is predicted 0.75 and happens about
  0.63-0.65 of the time. The standalone network is best calibrated (top-pick
  ECE 0.035 against 0.08) but less accurate. A temperature fitted on val would
  not fix this, because val is not overconfident; the boards differ.

**Bug found on the way.** GBT scores were stored per (board, clue,
candidates, number). gpt-oss and Sonnet often got the same clue on the same
suite board (the same spymaster's first clue), and their rows are ordered
differently, so 337 of 2,752 gpt-oss positions got Sonnet's misaligned
scores. The key now includes the row order. All numbers above are from after
the fix.

**Not done.**
- No spymaster uses this listener yet. The no-attention residual scores each
  word independently, so it drops into pl_reward's closed-form reward like the
  GBT does. The attention variant does not.
- Using it in play means scoring about 200 shortlisted clues x 25 words per
  turn through the network. That is cheap on the GPU, but it needs the
  vectors in the spymaster process.
- Deploying it is a new model under the naming rule, then arena and suite
  games.

## Is the listener as sure of its later picks as it should be?

**Question** (Shane): the incumbent will clue something for 4 with pick-1
probabilities like 95 / 3 / 1 / 1. The reward renormalises frozen scores after
each pick (Plackett-Luce), so pick 1's confidence carries into picks 2-4.
Are real guessers that predictable later in a turn?

**Measured** (`scripts/tools/listener_step_calibration.py`, free). The GBT
refitted with the incumbent's recipe, scored as the reward scores it: frozen
scores, renormalised over the words left. "top pred" is the mean probability
of the model's favourite; "acc" is how often it is the pick.

| pick | val: top pred / acc | new boards | held-out words, gpt-oss | held-out words, Sonnet |
|---|---|---|---|---|
| 1 | 0.670 / 0.679 | 0.653 / 0.651 | 0.807 / 0.789 | 0.782 / 0.756 |
| 2 | 0.435 / 0.401 | 0.431 / 0.403 | 0.685 / 0.561 | 0.647 / 0.594 |
| 3 | 0.385 / 0.303 | 0.384 / 0.312 | 0.532 / 0.343 | 0.494 / 0.362 |
| 4+ | 0.372 / 0.269 | 0.380 / 0.258 | 0.466 / 0.222 | 0.447 / 0.300 |

- **Pick 1 is calibrated. Every later pick is overconfident, increasingly
  so.** On held-out words the favourite at pick 3 is predicted 53% and picked
  34%. At pick 4+ it is 47% against 22%.
- **Temperature fitted on val per pick:** 0.95, 1.10, 1.25, 1.45. The
  softmax should be progressively flatter.
- **With those temperatures:**
  - Sonnet's top-word ECE at pick 3 falls 0.133 -> 0.049 and R² rises
    0.224 -> 0.247.
  - On gpt-oss held-out words it falls 0.189 -> 0.088, but pick 2 is still
    overconfident (0.64 against 0.56). Those boards carry real spymaster
    clues, while val has many deliberately bad ones, so a temperature fitted
    on val undershoots there.
- **Re-scoring does not fix it.** The attention network re-runs on the words
  left at every pick and is just as overconfident (pick 3 on held-out words:
  0.530 against 0.363). The problem is not the IIA violation. The teacher's
  later picks are genuinely noisier than its first, and one score scale
  cannot express both.

**Consequence for play.** The reward overvalues clues whose words after the
first are weak. That is the "for 4" pattern Shane saw.

**Next** (option A of the two discussed): per-pick temperatures in the
reward. The exponential-clock closed form needs fixed scores, so the reward
becomes an explicit enumeration over own-word paths (a wrong pick ends the
turn). Then count how often the chosen clue or number changes, then games.

## pick_temperature_listener: calibrated later picks lose games

**Expected.** Shane's point: the reward carries pick 1's confidence into
picks 2-4 and overvalues clues whose later words are weak. The previous entry
confirmed that the listener is overconfident after pick 1. So a reward with
per-pick temperatures should prefer honest numbers and win more.

**Built.** `codenames/spymasters/pick_temperature_listener.py`.
- Pick j is softmax(score / tau_j), with tau = 1.0, 1.1, 1.3, 1.5 fitted for
  the deployed `cache/listener_gbt.txt` on the clean-holdout boards. It was
  fitted there because a `--booster` run of the calibration tool shows that
  listener was trained on both train and val (R² 0.657 on each).
- With the temperatures, top-pick ECE at pick 3 falls 0.18 -> 0.07 on
  held-out words (gpt-oss) and 0.12 -> 0.06 on Sonnet.
- The reward is an exact recursion over the set of own words picked so far.
  It matches brute force and pl_reward at tau = 1.
- The incumbent got a `_gain_and_penalty` hook and is otherwise unchanged.

**Choices** (600 real game states): 32% differ. The mean number falls
2.37 -> 2.03, and 4s fall from 95 to 26.

**Games** (holdout_v1_gptoss, 97 boards both ways, 194 games, about $0.10):
the new model wins 44.3% [0.38, 0.51] against the incumbent's 55.7%. Boards
won both ways: 8 against 19, sign test p = 0.052. Own-word precision is 85.4%
against 82.5%, but own words per clue are 1.56 against 1.61, and it swept a
board 8 times against 19.

**What it says.**
- **Better calibration made the spymaster worse at winning.** The costs
  (0.2 / 1 / 10) were swept under the overconfident reward. The
  overconfidence was a hidden bonus for aggression, and aggression pays in a
  race, which the per-turn objective does not see. Fixing one error exposed
  the other.
- **To use calibrated probabilities,** the objective has to value tempo: a
  lower neutral cost, or something closer to win probability. The costs
  should be re-swept under this reward before calling it.
- **A single temperature per pick** also flattens genuinely good multi-word
  clues. A pick-by-pick listener conditioned on the guessed words is the
  version that can tell them apart.

## Screening a second cheap guesser: Nemotron-3-Super against gpt-oss

**Question** (Shane): is there a model of similar size and price to gpt-oss,
trained by a different lab, that could be a second evaluation guesser? The
listener is distilled from gpt-oss and the RL runs play against it, so
results may overfit to it, and Sonnet is expensive. Shane asked for a
reasoning model, since gpt-oss reasons.

**Candidate.** NVIDIA Nemotron-3-Super-120B-A12B: 120B parameters, 12B
active (gpt-oss: 117B / 5B). DeepInfra lists it at $0.085 / $0.40 per
million tokens, against $0.037 / $0.17. It reasons by default and accepts
`reasoning_effort=low`, which does not visibly shorten its reasoning.

**Screen** (`scripts/tools/screen_guessers.py`). 200 positions Sonnet
already ranked on holdout_v1 boards (held-out words only), with Sonnet's exact
clue, candidate order and number, run through the project's guesser code. The
table compares each model's ranking with Sonnet's:

| | first pick agrees | top-k overlap | same k words | Kendall tau | refused | completion tokens | $ per 1k rankings |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b, low | 0.814 | 0.793 | 0.573 | 0.448 | 1 | 308 | 0.06 |
| Nemotron-3-Super, low | 0.775 | 0.817 | 0.620 | 0.431 | 0 | 1,491 | 0.61 |

- **Neither is clearly closer to Sonnet.** gpt-oss matches the first pick
  more often. Nemotron matches the words a turn reads (top k) slightly more
  often. At n = 200 both gaps are within noise (a proportion's standard error
  is about 0.03).
- **Nemotron is about 10x gpt-oss's cost per ranking,** because it reasons
  about 5x longer at 2.4x the output price. It is also about 3x slower
  wall-clock, and it throttles ("model busy", 429) above about 12 parallel
  requests. The screen now retries those with backoff.
- **It is still about 10x cheaper than Sonnet.** Its value would be
  independence: a lab whose guesser nothing in the project was fitted to.

Spend: about $0.15 (pilot plus screen).

## pick_temperature_listener with Nemotron guessing

**Question** (Shane): was the per-pick temperature model's loss to the
incumbent (44% against 56% with gpt-oss guessing) specific to gpt-oss?

**Set-up.** `configs/eval_suite_nemotron.json` (`holdout_v1_nemotron`): the
same 100 held-out-word boards as holdout_v1, both seatings, with Nemotron-3-
Super-120B-A12B (reasoning, effort=low) guessing.

**First attempt failed on throttling.** At 16 parallel requests the host
answered "model busy" (429) for minutes. That outlasted the client's retries
and discarded 86 of 100 boards. The guesser now re-sends a request refused as
busy after 15, 30, 60, 120 and 240 s (with jitter, `BUSY_WAITS` in
codenames/guessers/openai_compat.py). Only the transport is retried, so no
answer can change. The rerun used 8 parallel requests and played every
board. Rankings from the failed attempt were reused from the cache.

**Result** (100 boards, 200 games, 65 min for the last 85 boards, about $0.86
in Nemotron rankings across both attempts):

| | win% | boards won both ways | assassin losses | mean k | own words / clue | own% |
|---|---|---|---|---|---|---|
| pick_temperature_listener | 47.0% [0.40, 0.54] | 15 | 15 | 1.98 | 1.51 | 82.8% |
| learned_listener | 53.0% [0.46, 0.60] | 21 | 20 | 2.24 | 1.58 | 79.6% |

Sign test on the 36 decisive boards: p = 0.41.

**What it says.**
- **The same direction as with gpt-oss, smaller and not significant.**
  gpt-oss gave 8 against 19 boards won both ways; Nemotron gives 15 against
  21. Pooled over the two guessers that is 23 against 40, a sign test p of
  about 0.04. The games are separate but share boards and spymasters, so
  read that as supporting evidence, not a clean test.
- **The loss is not specific to gpt-oss.** The temperature model's style
  holds under both guessers: more accurate guesses (own% +3), fewer words per
  clue, fewer assassin losses here. It still does not win the race.
- **So the conclusion stands:** calibrating later picks, with the costs
  unchanged, does not help. The costs need re-tuning for this reward, or the
  objective needs to value tempo.

## Where the listener's unexplained variance is

Free diagnostics (`scripts/tools/listener_diagnostics.py`) on the refitted
GBT, out of sample.

**1. Invented tails in the labels.** The parser appends words the guesser did
not name in prompt order, and the store keeps only the parsed ranking. So an
invented tail is a suffix in prompt order; one of 4 or more occurs by chance
with probability 1/24. The check counts positions where such a tail reaches
into the first k picks, the ones the listener trains on:

| set | positions affected | GBT R² on them | on the rest |
|---|---|---|---|
| train | 322 (1.7%) | | |
| val | 92 (1.5%) | 0.235 | 0.367 |
| new boards | 43 (2.3%) | 0.247 | 0.346 |
| held-out words (gpt-oss) | 8 (0.3%) | 0.186 | 0.540 |
| held-out words (Sonnet) | 95 (2.3%) | **-0.743** | **0.595** |

- **gpt-oss.** These are probably answers stored before the rule that a
  usable answer must name k + 2 words. They are noise in the training labels
  at 1.5-2%.
- **Sonnet.** The Anthropic guesser (`LLMGuesser._query`) has no such rule.
  When Sonnet names fewer than k words, the rest of its "ranking" is board
  order. Excluding those positions raises the listener's Sonnet held-out R²
  from 0.546 to 0.595, so every Sonnet R² reported so far understates the
  listener.
- **Consequence for games:** in the frozen Sonnet suite, a turn where Sonnet
  named fewer than k words kept guessing in board order. Sonnet was
  effectively passing, and the game turned that into random guesses. That
  affects about 2% of turns, and more for spymasters that announce high
  numbers.

**2. Prompt position.** Board order is random with respect to meaning, so
this effect is not confounded with the clue. At pick 1, words in the first
fifth of the list are picked 1.17-1.18x as often as chance and words in the
last fifth 0.85-0.91x, for gpt-oss and Sonnet alike. At later picks the effect
is weak. Adding position to the GBT score (per-pick coefficients fitted on
val) gains +0.003 R² on new boards and +0.004 on held-out words (gpt-oss),
almost all at pick 1. It is real but small. It is also a quirk of the model,
so it belongs in predicting the arena, not in choosing clues.

**3. Error analysis** (val + new boards):
- **By pick,** R² is 0.585, 0.264, 0.149 and 0.087 for picks 1-4. Most of
  the unexplained variance is in later picks, and how much of it is
  explainable at all (gpt-oss's own consistency) is unmeasured.
- **By clue part of speech** (pick 1): noun 0.616, verb 0.593, adjective
  0.560, adverb 0.406. **Clues not in WordNet score 0.335** (5% of first
  picks). They are mostly proper nouns and plurals: greeks, oxford, midwest,
  romania, connecticut. Their WordNet features are missing and nothing
  replaces them.
- **Multi-word targets** (Ice cream, New york): 0.441 against 0.587, on 95
  events.
- **Announced number and clue rarity:** no effect.
- **The worst first picks are real choices,** not garbled labels. Their
  rankings are complete, not prompt-ordered: greeks -> Pan, movie -> Rock (The
  Rock), king -> Greece. They are sense and entity associations the features
  miss, plus sampling noise. The picked word was first in the prompt 14% of
  the time among the worst 100, against 6% by chance.

## Category clues: members against associates

**The question.** On Tiger, Whale, Octopus (ours) and Africa (not ours), a
person reads "animal 3" as exactly the three animals. Africa is close to
"animal" in every embedding space, though. Does the listener rate it a likely
pick, price "animal 3" as risky and never give it? The same question applies
to "country" with Field beside America, China and Russia.

**Expected.** Some leak of probability onto the associate. Unknown: whether
it was enough to change which clue gets given.

**Probe** (`scripts/tools/category_probe.py`, free apart from 50 gpt-oss
calls, well under a cent):
- Ten cases. Tiger and Russia are not board words, so Bear and Germany stand
  in.
- Each case uses 20 boards. The three members are ours. The associate is
  neutral, opponent or the assassin. The other 21 words are fillers from
  outside every case's theme.
- Each board has a control: the same board with the associate swapped for a
  filler of the same role.

**Results.** The incumbent's listener (cache/listener_gbt.txt), with
P(3 members) the frozen-score probability that the first three picks are
exactly the members:

| clue (members \| associate) | p(associate) pick 1 | control filler | P(3 members) | control | incumbent gives it (associate neutral) |
|---|---|---|---|---|---|
| animal (Bear/Whale/Octopus \| Africa) | 0.082 | 0.008 | 0.14 | 0.23 | 0/20 |
| animal (… \| Forest) | 0.065 | 0.028 | 0.16 | 0.22 | 1/20 |
| country (America/China/Germany \| Field) | 0.091 | 0.004 | 0.43 | 0.70 | 0/20 |
| country (America/China/India \| Berlin) | 0.023 | 0.002 | 0.62 | 0.67 | 0/20 |
| planet (Mercury/Saturn/Jupiter \| Moon) | 0.142 | 0.001 | 0.34 | 0.77 | 1/20 |
| fruit (Orange/Lemon/Apple \| Pie) | 0.141 | 0.001 | 0.25 | 0.83 | 0/20 |
| instrument (Piano/Flute/Organ \| Concert) | 0.058 | 0.001 | 0.58 | 0.83 | 7/20 |
| metal (Iron/Gold/Copper \| Mine) | 0.008 | 0.001 | 0.59 | 0.63 | 1/20 |
| city (London/Tokyo/Rome \| England) | 0.058 | 0.001 | 0.26 | 0.44 | 6/20 |
| continent (Europe/Africa/Antarctica \| Egypt) | 0.018 | 0.000 | 0.78 | 0.90 | 12/20 |

On the same boards, with the associate neutral and the number 3, **gpt-oss
put the three members first on 50 of 50 boards.** The associate came 4th on
half of them and was never above a member.

- **The listener mixes up "is a kind of" and "goes with".** It ranks Pie above
  at least one fruit on average (Pie's mean rank 2.2), and Moon (3.0) and
  Africa (3.4) likewise. Across the ten cases, the associate cuts P(3 members)
  from 0.62 to 0.41 on average. For fruit it falls from 0.83 to 0.25, and for
  planet from 0.77 to 0.34. The guesser's ordering makes the true figure
  close to 1 in all of them.
- **The listener undervalues category clues even without an associate.**
  "animal" for Bear/Whale/Octopus gets P(3 members) 0.22 on control boards,
  against gpt-oss's 10/10. The members' total first-pick mass is 0.8, and the
  rest is spread over unrelated fillers.
- **The cost is paid where it matters.** With the associate as the assassin,
  the clue's value at 3 goes negative in 8 of 10 cases (fruit -5.2, planet
  -4.0). Stage one, the Gaussian shortlist, often drops it before the
  listener sees it. Planet with Moon as an opponent is shortlisted on 0/20
  boards, against 20/20 when Moon is neutral.
- **What the incumbent gives instead** is often a near-synonym that carries
  the same risk: marine, overseas, asia, juice, metallic, continental. It is
  sometimes junk from the fillers (uranium 4, compassion 4, pasta 2).

**Takeaway.** The failure the user described is real and large for this
listener, and gpt-oss does not share it. No current feature says "c is a
kind of w". Wu-Palmer similarity is symmetric and embedding cosine is
thematic. That makes the WordNet hypernym and ConceptNet IsA features the
next thing to try. Caveats:
- These are ten hand-built cases, not a sample of real play.
- How often a real board offers a clean category is unmeasured.

## isa_listener: directional is-a features for the listener

**Expected.** The category probe showed the listener confusing "is a kind of"
with "goes with". The prediction was that directional WordNet features
would fix most of that on the probe boards and give a small R² gain overall,
since category clues with members on the board are a minority.

**Built.**
- `scripts/data/build_isa_sims.py` builds `cache/isa_sims.npz` in 8 s.
- Three features follow the noun hypernym and instance-hypernym tree:
  - `isa`: the board word is a kind of the clue, scored 1/(1+d);
  - `isa_rev`: the reverse direction;
  - `isa_n`: how many candidates are members.
- They are appended to FEATURE_NAMES. Every listener spymaster now selects
  its booster's own columns by name (`booster_columns`), so the incumbent and
  every older booster score exactly as before. All 450 tests pass.
- A spot-check on the probe cases separates members from associates on all
  of them: Pie, Moon, Africa and Field score 0, and Berlin reaches "country"
  only via its "area" sense at d = 5, against d = 2 for China.

**Results** (full tables in docs/versions/isa_listener.md):
- **Fit,** same recipe with and without the features, on identical rows:
  - R² on new boards 0.3425 → 0.3448, held-out words 0.5475 → 0.5492, Sonnet
    0.5456 → 0.5469, val +0.0002.
  - On events whose clue is a category of a candidate: +0.003 to +0.012.
  - Calibration is unchanged.
- **Probe:** P(3 members) with the associate present rises 0.41 → 0.57, and
  on controls 0.62 → 0.74. A same-recipe booster without the features gets
  0.43, so the gain is the features', not the newer recipe's. "planet" is
  given on 10 of 20 Moon boards, against 1.
- **Games,** holdout_v1_gptoss over 94 boards: 52.1% vs 47.9%, boards won
  both ways 19 vs 15, sign p = 0.61. Level with the incumbent. It cost about
  $0.10; six boards are discarded because gpt-oss refused to rank.

**Reading.** The flaw was real and is largely fixed, but it decides few
games. isa_listener is a better model of the guesser at no measurable cost,
and not a measurable win. The larger remaining gap is that the listener
spreads ~15% of pick-1 mass over unrelated words even for a clean category,
where gpt-oss is certain.

## How much is left to explain: the ceiling

**Question.** How much of gpt-oss's choice could any listener predict? It
bounds what more features can buy.

**Method** (`scripts/tools/listener_ceiling.py`, free). It reuses
cache/prompt_variants.db: 8 rankings per position at temperature 1 under the
training prompt, with the identical prompt every time, for 300 clean-holdout
positions. The spread between the draws is the guesser's own randomness, so
it bounds what any listener can do:
- **Plug-in:** the draws scored on themselves, an upper bound.
- **Leave-one-out:** each draw predicted from the other seven. This is
  achievable, so the ceiling is at least this.

At default temperature, which is how the training labels were bought,
identical prompts come back byte-identical. So the near-greedy labels are, if
anything, more predictable than these draws.

**Result.**

| | ceiling, plug-in | ceiling, leave-one-out | incumbent listener | isa listener |
|---|---|---|---|---|
| pick 1 accuracy | 0.854 | 0.825 | 0.678 | 0.681 |
| pick 1 R² | 0.873 | 0.609 | 0.612 | 0.614 |
| pick 2 accuracy | 0.747 | 0.681 | 0.398 | 0.411 |
| pick 2 R² | 0.780 | 0.470 | 0.286 | 0.290 |

Pick 2 is conditioned on the modal first word; 283 positions.

**Reading.**
- Accuracy brackets the ceiling tightly. The leave-one-out R² with add-0.5
  smoothing is a crude predictor, so the R² bracket is wide.
- There is about 15 points of accuracy left at pick 1, and about 30 at pick
  2. The second pick is where the listener is furthest from the guesser, the
  same place the per-pick calibration found overconfidence.
- That is a structural gap, not a feature gap. Pick 2 is modelled as pick 1
  with the first word removed, while gpt-oss's second list entry follows the
  reading its first entry committed to (docs/log.md, the prompt comparison:
  "A list stays on the reading its first word committed to").

## ConceptNet and phrase features: conceptnet_listener

**Expected.**
- ConceptNet's typed edges would add a little beyond WordNet is-a, since
  numberbatch already blurs ConceptNet in.
- Its phrase lexicon would help the clues WordNet does not know. Those are
  mostly first names, brands and abbreviations (william, donald, porsche,
  nyc, youtube), and they work through phrases: Donald Duck, William
  Shakespeare.

**Built.**
- The public ConceptNet 5.7 assertions dump (498 MB, free) was filtered to
  3.4M English-English edges in 34 s.
- `scripts/data/build_conceptnet_sims.py` builds seven clue × board tables in
  26 s: is-a both ways, part-whole, specific relations, any edge, and phrase
  "clue word" / "word clue".
- They are appended to FEATURE_NAMES. Every booster still reads its own
  columns by name, and 450 tests pass.
- ConceptNet's is-a is noisy ("moon IsA planet"), so it is kept apart from
  WordNet's.

**Results** (docs/versions/conceptnet_listener.md; ablation
`scripts/tools/eval_feature_blocks.py`, same recipe, identical rows, paired
bootstrap over boards):
- **R² gains, both sources together:** new boards +0.0028 [+0.0008, +0.0047],
  held-out words +0.0040 [+0.0018, +0.0061], Sonnet +0.0052
  [+0.0029, +0.0074].
- The sources are additive: ConceptNet alone gives +0.0007, +0.0028 and
  +0.0035; is-a alone gives +0.0023, +0.0019 and +0.0013.
- **All-pick accuracy** rises by +0.5 to +1.0 points.
- **Not as expected:** the non-WordNet clues did not improve (0.197 →
  0.193). The phrase and any-edge features help ordinary clues. ConceptNet's
  is-a and part-whole features are nearly unused.
- **Games,** holdout_v1_gptoss over 96 boards: 54.7% vs 45.3%, boards won both
  ways 24 vs 15, sign p = 0.20. This is the best result against the incumbent
  so far, but not significant. Cost about $0.10.

## Picks within a turn: within_turn_listener

**Question (Shane's).** Two outcomes are treated as the same:
- clue for 2, and the guesser picks A and then B;
- clue for 1, the guesser picks A; then a new clue on the same board with A
  revealed, and it picks B.

The reward treats pick 2 as pick 1 with A removed and the same scores
renormalised. The ceiling above says that is where the listener is weakest.

**Expected.**
- A per-pick model would fit later picks much better.
- The reward would claim fewer words on clues whose later words are weak,
  and more on coherent sets.
- Whether that wins against gpt-oss was doubtful from the start: every
  earlier lever that made the spymaster more cautious lost to it.

**Built** (`codenames/sequential_listener.py`,
`scripts/pipeline/train_sequential_listener.py`,
`codenames/spymasters/within_turn_listener.py`). At pick j ≥ 2 the logits are

    alpha_j * s + beta_j * fit(w, picked) [+ gamma_j * same_sense]

with alpha_j = exp(a_j + b_j * drop). Here:
- `drop` is the best score left minus the best score picked;
- `fit` is the maximum cosine to a word already picked;
- `same_sense` uses the new `cache/wordnet_senses.npz`.

There are three parameters per pick (2, 3, and 4+), fitted on val by LBFGS.
The reward stays exact: every term depends on the set of own words picked,
so the subset DP of pick_temperature_listener still applies with per-state
logits. It is checked against brute-force enumeration in
`tests/test_sequential_listener.py`.

**Fit** (McFadden R² on later picks; held-out words, gpt-oss):

| Arm | pick 2 | pick 3 | pick 4+ |
|---|---|---|---|
| frozen (today) | 0.416 | 0.167 | 0.044 |
| temperature per pick | 0.428 | 0.208 | 0.117 |
| + drop | 0.442 | 0.217 | 0.127 |
| + fit | **0.461** | **0.235** | **0.147** |
| + sense | 0.461 | 0.235 | 0.148 |
| fit only (alpha = 1) | 0.428 | 0.174 | 0.051 |

The same ordering holds on new boards and Sonnet. Fitted values:
- beta ≈ 5 at every pick, a strong pull toward the words already picked;
- a runs −0.24, −0.44, −0.58, so later picks get flatter;
- sense adds nothing once fit is in.

**Clue choice.** Against conceptnet_listener on 600 positions:
- the same clue and number 56% of the time;
- mean number 2.38 → 2.10, and clues for 4 fall from 105 to 43.

**Games** (holdout_v1_gptoss, against learned_listener, about $0.10 each):

| Challenger | win% | boards won both ways | sign p | mean k |
|---|---|---|---|---|
| conceptnet_listener (old reward, for reference) | 54.7% | 24 vs 15 | 0.20 | 2.19 |
| within_turn_listener (+ fit arm) | **41.6%** | **11 vs 27** | **0.014** | 2.00 |
| within_turn_listener, fit only | 49.0% | 17 vs 19 | 0.87 | 2.19 |

**Reading.**
- **A better model of the guesser made a worse spymaster against it.** The
  loss comes from the flattening terms: they lower k, as every cautious
  lever has, and the result is the same significant loss.
- **The coherence term alone is neutral.** It keeps k at 2.19. It does not
  keep conceptnet_listener's lead, but 17–19 against 24–15 is inside the
  noise.
- **So the reward is the bottleneck, not the listener.** The reward is
  myopic: expected own words minus role costs, for this turn only. It
  cannot see tempo. The old model's overconfidence at later picks inflated
  high-k clues, and that was, in effect, paying for tempo.
- Pricing a turn correctly needs a value of the position it leaves. That is
  the win-rate actor-critic direction. The within-turn model is the right
  description of the guesser for it to use, even though it cannot help
  inside today's reward.
- **Human guessers stop when unsure,** and for them the flatter later picks
  may be right. The arena cannot say.
- **An infrastructure bug seen on the way.** A small retry pass (8 boards
  across 6 × 16 threads) crashed in two_team_arena's task queue with
  "`'NoneType' object cannot be interpreted as an integer`" inside
  multiprocessing's send. It looks like a manager shutdown race. The rerun
  with `--max-workers 2` resumed cleanly, and the game store lost nothing.

## Free associations and clue senses as listener features

**Expected.**
- **gpt-oss's free associations** (five lists of 25 words per clue, the clue
  shown alone) would help. They are the guesser's own associative memory,
  which no embedding reproduces exactly. They were already in the cache as
  association_listener's training target, but only for about 9,500 teacher
  clues. A feature must exist for every clue the spymaster can give.
- **Sense agreement** would help a little. It asks whether a word shares its
  best WordNet sense of the clue with the board's other strong candidates
  (the "bank": River vs Money case).

**Built.**
- `collect_associations.py --pool` bought the lists for the rest of the clue
  pool: 8,400 lists, 61 refused (mostly profanity), about $0.20. Every pool
  clue now has lists.
- `build_assoc_sims.py` gives `assoc_share` (share of lists naming the word)
  and `assoc_rank` (mean 1/position). Only 0.83% of (clue, board word) pairs
  are named at all.
- `build_wordnet_senses.py` stores the best clue sense per pair (62.7% have
  one). `listener_features._sense_agreement` gives `sense_agree` and
  `sense_spread`.
- Ablation: `eval_feature_blocks.py --arms senses_assoc`, each arm
  conceptnet_listener's recipe plus the named block, on identical rows. It
  now reports a paired bootstrap over boards itself.

**Result** (R² gain over conceptnet_listener's recipe, 95% interval):

| Set | + senses | + assoc | + both |
|---|---|---|---|
| val | −0.0002 [−0.0008, +0.0004] | **+0.0043** [+0.0029, +0.0057] | +0.0039 [+0.0025, +0.0054] |
| new boards | −0.0006 [−0.0017, +0.0006] | **+0.0046** [+0.0023, +0.0071] | +0.0039 [+0.0014, +0.0063] |
| held-out words (gpt-oss) | +0.0008 [−0.0003, +0.0019] | **+0.0118** [+0.0088, +0.0148] | +0.0126 [+0.0098, +0.0154] |
| held-out words (Sonnet) | +0.0003 [−0.0007, +0.0014] | **+0.0034** [+0.0007, +0.0062] | +0.0042 [+0.0014, +0.0070] |

**Reading.**
- **Associations are the largest single feature gain since ConceptNet.**
  On held-out words it is three times ConceptNet's gain. Pick-1 accuracy
  rises 0.805 → 0.814 there, and top-pick calibration error falls
  0.077 → 0.067.
- **It is not only gpt-oss predicting itself.** Sonnet's rankings improve
  too (+0.0034, interval clear of 0). The gain is about a third of the
  gpt-oss gain, as expected when the lists come from the guesser being
  predicted.
- **Sense agreement buys nothing,** here and in the within-turn model.
  Numberbatch's cohesion features probably already carry "the strong
  candidates agree".
- The model built from this is **assoc_feature_listener**: conceptnet_listener
  + assoc, without senses. The name keeps it apart from association_listener,
  which used such lists as a training target, not as inputs.
- Clue choice against conceptnet_listener on 300 positions: the same clue
  and number 65% of the time, with mean number 2.39 vs 2.41. It picks
  different clues, not more cautious ones.
- **Games** (holdout_v1_gptoss, 96 boards, about $0.10):
  - assoc_feature_listener vs the incumbent: 53.1% vs 46.9%, boards won
    both ways 23 vs 17, sign p = 0.43, mean k 2.19 vs 2.29;
  - conceptnet_listener for comparison: 54.7%, 24 vs 15.
- **Not as expected:** the listener's largest R² gain so far buys no
  visible extra win rate. Every listener-feature challenger lands in the
  same 52–55% band, never significant. Either 100 boards cannot resolve a
  few points, or the myopic reward limits play (within_turn_listener points
  that way).

## conceptnet_listener with Nemotron guessing

The overnight retry loop (`cache/training_data/nemotron_retry_loop.sh`)
finished in its first pass, taking 91 minutes through the host's intermittent
overload. Every board was played, and the cost was about $0.86.
- **Nemotron:** conceptnet_listener 54.5% vs learned_listener 45.5%, boards
  won both ways 19 vs 10, sign p = 0.14. Assassin losses 8 vs 12.
- **gpt-oss, same boards:** 54.7%, 24 vs 15, p = 0.20.

**Reading.** The lead is the same size under a guesser that nothing in the
project was fitted to. That makes "it only helps against gpt-oss" unlikely.
Pooled over both guessers the count is 43 vs 25 (p = 0.04). The suites share
boards, so a board that favours one model counts twice. Read the pooled
figure as suggestive, not as a test. This is the first challenger with a
consistent lead across two guessers.

## assoc_feature_listener with Nemotron guessing

**Result.** On the same 100 boards (about $0.86, one pass, 47 minutes),
assoc_feature_listener won 48.5% against the incumbent's 51.5%. Boards won
both ways were 13 vs 16, sign p = 0.71, and assassin losses were 15 vs 14.

| Guesser | conceptnet_listener | + gpt-oss associations |
|---|---|---|
| gpt-oss | 24 vs 15 | 23 vs 17 |
| Nemotron | 19 vs 10 | 13 vs 16 |

**Reading.**
- Adding the associations lost the lead under the second guesser and
  gained nothing under gpt-oss.
- This matches the fit table: the R² gain was 0.012 on gpt-oss's rankings
  and a third of that on Sonnet's. So the features teach the listener
  gpt-oss in particular more than they teach it guessing in general.
- Each cell is noisy, and the change from 19–10 to 13–16 is not itself
  significant.
- conceptnet_listener stays the better-supported challenger: the only one
  with a lead under both guessers.
- A listener feature derived from the evaluation guesser is a risk worth
  remembering. It improves the fit exactly where the fit is measured
  against that same guesser.

## win_prob_listener: design

**Question (Shane).** Replace the objective with the probability of winning,
using the GBT listener to estimate it. With one objective fixed, listeners
can be compared without the reward confounding them. The opponent is fixed
as the incumbent throughout.

**The earlier rule is lifted.** The 2026-09-29 rule, "never optimise
against the listener's probabilities", was scoped by Shane as "NLP before
game theory". The NLP side has now had its run, so that order is done. This
is the model-based design that was set aside then.

**Two structural options:**
- **A:** V from the score position only, P(win | own left, opponent left,
  side to move), estimated from recorded games.
  - Cheap: an ending for k has at most about 20 distinct score positions.
  - It captures tempo.
  - **What breaks:** it is blind to which words remain.
- **B:** a board-reading V, such as win_actor_critic's critic.
  - **What breaks:** speed. There are hundreds of thousands of distinct
    after-boards per move.
  - That critic was also trained on the RL policy's games, not on the
    search spymaster's.

**Chose A first.**

**Why not solve the game with the listener as the guesser.** With a perfect
guesser model and infinite compute, backward induction would solve it. The
state is Markov: the LLM guesser sees only the clue, the unrevealed words
and the number (codenames/guessers/llm.py). Two things stand in the way:
- search amplifies the model's errors, the optimiser's curse, and more so
  the deeper it goes;
- the listener is weakest at later picks.

So the design is a one-turn search with the listener and an empirical V
after it. That keeps one part of the objective tied to real outcomes.

**Built.**
- **V** (`scripts/data/build_win_value.py`, `cache/win_value.npz`):
  - from 10,266 finished games, 86,287 turn states;
  - the games are the incumbent against cost and outside-option variants of
    itself, plus the gpt-oss suite, all with gpt-oss guessing;
  - each cell's rate is shrunk toward a logistic fit (prior weight 20
    games), then projected onto monotone tables by weighted 2-D isotonic
    regression.
- **Why the projection matters.** Raw corners break the order: V(9, 2) =
  0.16 against V(8, 2) = 0.01, from games where a side still had 9 words
  because it was losing on luck. A non-monotone V would reward hitting
  fewer own words. The projection moves the game-weighted mean by 0.0005.
- **What V shows:**
  - the first mover at 9 against 8 wins 0.48;
  - 2 against 2 is 0.79 to the mover;
  - 4 against 4 is 0.70.

  Tempo is worth a lot.
- **The objective** (`codenames/win_value.py`) is the sum over turn endings
  of P(ending) × W(ending). The ending probabilities come from the
  spymaster's own reward model, through its `_gain_and_penalty` called with
  indicator costs (opponent words, then the assassin). So it works for
  frozen scores and for the within-turn model alike.
  - Tests check it against exact enumeration of pick sequences.
  - pl_reward's grid approximation is within 0.0003 of exact.
- **The spymaster** (`codenames/spymasters/win_prob_listener.py`) uses
  conceptnet_listener's booster by default.
  - `model_path` swaps the booster, and `turn_model=frozen|within_turn`
    swaps the model of later picks.
  - learned_listener gained a `_clue_values` hook, which does nothing for
    the incumbent.
  - The k=1 tie-break tolerance, 0.1 own words, is converted to win
    probability by what one own word is worth at the current score.

**Clue choice, before any games** (600 validation positions, against
conceptnet_listener: the same listener, the old objective):
- mean number 2.38 → **2.74**;
- clues for 4 rise from 105 to 187;
- nearly every change is upward (2→3 ×83, 3→4 ×52, 2→4 ×37).

Some new picks look like the optimiser's curse on the frozen model's
overconfident later picks ("institutional 4", "sacked 4", "drivers 4").
The within-turn model corrects exactly that. So both turn models are
played against the incumbent.

## win_prob_listener: games

holdout_v1_gptoss, against learned_listener, about $0.10 per arm:

| Challenger | win% | boards won both ways | sign p | assassin losses | mean k |
|---|---|---|---|---|---|
| win_prob, `turn_model=frozen` | **57.5%** | **24 vs 10** | **0.024** | 25 vs 11 | 2.62 vs 2.33 |
| win_prob, `turn_model=within_turn` | 55.7% | 22 vs 11 | 0.080 | 30 vs 9 | 2.43 vs 2.31 |
| conceptnet_listener (same listener, old objective) | 54.7% | 24 vs 15 | 0.20 | 11 vs 10 | 2.19 vs 2.27 |

**Reading.**
- **The first significant win over the incumbent on the gpt-oss suite.** It
  is 0.048 after Bonferroni for the two arms.
- **The objective was the bottleneck.** The same listener gains once the
  reward values tempo.
- **It pays in assassins,** more than twice the incumbent's rate. That is
  the ass=2 trade from the role-cost sweep, now reached without a
  hand-tuned cost.
- **The within-turn model buys nothing here.** Its lead is slightly smaller
  and its assassin count the highest. The difference is noise-level.
- **Next:**
  - check the listener's predicted assassin probability on the chosen clues
    against the realised rate (free);
  - run Nemotron (about $0.86);
  - re-estimate V from the new model's own games (policy iteration step 2).

## win_prob_listener: are the extra assassins a price or an error?

`scripts/tools/check_turn_calibration.py` (free, 5 s) rebuilds every turn
of the gpt-oss suite matchup. For each turn it asks the listener of the
spymaster that gave the clue what it predicted for the number announced,
and compares that with what gpt-oss did.

| Per turn | win_prob predicted | win_prob actual | incumbent predicted | incumbent actual |
|---|---|---|---|---|
| P(assassin) | 0.0255 | 0.0338 (25 / 740) | 0.0131 | 0.0155 (11 / 710) |
| P(ends on an opponent word) | 0.147 | 0.180 | 0.118 | 0.137 |
| own words | 1.85 | 1.72 | 1.81 | 1.68 |

win_prob's assassin rate by predicted risk:

| Predicted risk | turns | predicted | actual |
|---|---|---|---|
| < 1% | 312 | 0.3% | 0 |
| 1–3% | 229 | 1.9% | 2.6% (6) |
| **3–6%** | **116** | **4.3%** | **8.6% (10)** |
| ≥ 6% | 83 | 10.3% | 10.8% (9) |

**Reading.**
- **Mostly a price, partly an error.**
  - win_prob chose clues its listener rated twice as risky (0.0255
    against 0.0131 per turn). That accounts for about 9.6 of the 14 extra
    assassin hits: a deliberate trade.
  - The rest is under-prediction. There were 25 hits against 18.9
    expected, Poisson p = 0.10. The incumbent's listener shows the same
    lean more mildly (11 against 9.3, p = 0.33).
- **The optimiser's curse is visible in the middle bin.** At 3–6% predicted
  risk there were 10 hits against 5.0 expected (p = 0.03). Clues the
  listener rates moderately risky are the ones where its errors most often
  favour the argmax. The top bin is calibrated.
- **Both listeners are overconfident across the board.** Own words are
  over-predicted by 0.13 per turn, and opponent endings under-predicted by
  about 20%. The search leans on these numbers directly, not just on their
  ranking, so this matters more now than it did under the old objective.
- **Possible fix:** recalibrate the listener's turn-ending probabilities
  before the objective uses them. For example, fit one temperature or one
  bad-word offset on recorded turns so that predicted endings match
  realised ones. This is the within-turn idea done as calibration of the
  whole turn, not of later picks.

## win_prob_listener: every booster under the same objective

Shane's comparison: V held fixed, the booster swapped
(`--challenger-param model_path=...`, `turn_model=frozen`). Each is played
against learned_listener (its own booster, the old objective) on
holdout_v1_gptoss, about $0.10 each.

| Booster + V | win% | boards won both ways | sign p | assassin losses | mean k | own% |
|---|---|---|---|---|---|---|
| incumbent (44 features) | 51.5% | 17 vs 14 | 0.72 | 31 vs 9 | 2.68 | 76.4% |
| isa (47) | 53.1% | 22 vs 16 | 0.42 | 31 vs 7 | 2.63 | 77.3% |
| conceptnet (54) | 57.5% | 24 vs 10 | 0.024 | 25 vs 11 | 2.62 | 77.5% |
| assoc (56) | **59.1%** | **28 vs 10** | **0.005** | 21 vs 10 | 2.59 | 79.4% |

**Reading.**
- **This corrects the previous entry.** The objective alone is not the gain.
  The incumbent's own booster under V is level with the incumbent (17 vs 14).
  The win comes from the objective and a better listener together.
- **Why they interact.** The old objective used the listener mostly to rank
  clues. The new one uses its probabilities directly: how likely the turn
  reaches k, and how likely it hits the assassin. That pushes the spymaster
  toward bigger numbers, and a worse listener's errors on those bigger
  numbers cost games.
- **Assassin losses fall with every listener step:** 31, 31, 25, 21.
  Meanwhile own% rises from 76.4% to 79.4%. The better listeners take
  tempo with fewer blunders.
- **The ladder is monotone in both win rate and listener fit.** This is the
  comparison of listeners with the reward confound removed that the
  objective was built for. The features that looked flat in games under the
  old objective (conceptnet 24 vs 15, assoc 23 vs 17) matter under this
  one.
- **Significance.**
  - Five win_prob arms have now been played: four boosters plus the
    within-turn model.
  - assoc's p = 0.005 survives a Bonferroni threshold of 0.01.
  - conceptnet's 0.024 does not.
  - The arms share boards, so the ladder itself is suggestive, not tested.
- **Caveat on assoc:** its features are gpt-oss's own associations, and the
  guesser here is gpt-oss. The top rung is the one most likely to be
  guesser-specific (docs/versions/assoc_feature_listener.md: no lead under
  Nemotron with the old objective).
- **Confound in the bottom rung:** the incumbent's booster is an older
  recipe on less data. The other three share one recipe and split.

## Does the board predict wins beyond the score? (method B go/no-go)

`scripts/tools/eval_board_value.py` (free, about 12 minutes; features cached
in `cache/training_data/board_value_features.npz`).
- **Data:** 93,612 turn states from 700 boards, from the same games as
  V(a, b). The gpt-oss suite has grown since V was built, so this now
  includes the win_prob challengers' suite games; one side is always the
  incumbent.
- **Folds:** 5, grouped by board.
- **Board features:** from the clue policy's clue × word tables, with
  s = mean z over five embedding spaces and only legal clues counted. Per
  side:
  - `best_k`: the cleanest k-clue's margin over the best non-own word;
  - `worst_word`, `mean_word`: one-word margins;
  - `assassin_pair`: how easily an own word and the assassin share a clue.

| Arm (out of fold) | log-loss | Brier |
|---|---|---|
| count table (rebuilt per fold) | 0.5072 | 0.1714 |
| GBT on counts | 0.5072 | 0.1714 |
| GBT on counts + board | **0.5033** | **0.1698** |

- **The board adds a little, and significantly:** log-loss +0.0039 per
  state, 95% [+0.0011, +0.0070] over boards. The share of a constant
  prediction's loss explained goes 0.267 → 0.273.
- **A methodological catch on the way.** The first run early-stopped on a
  by-row split inside the training folds. Boards recur across games, so the
  trees memorised boards unchecked, and the board model came out worse
  (0.5167). Splitting early stopping by board fixed it.
- **Decision relevance is larger than the log-loss gain suggests.** Within
  a score cell, the board term moves V by sd 0.048. It is over 0.05 for 25%
  of states and over 0.10 for 5%. Within one move, after-boards with the
  same score differ only by this term. A shift of 0.05 is about a third of
  one own word's value, and larger than the gap between top clues. Some of
  the spread is estimation noise.
- **The most-used features are assassin closeness** for both sides, then
  the best 2-clue margins.
- **Verdict: go, cautiously.** The board carries a real but modest signal,
  mainly about the assassin. Plugging it in needs:
  - the subset DP to output P(own words found, ending word) per clue;
  - after-board features batched on the GPU. The per-state loop here runs
    at about 7 ms per state, far too slow for about 4,000 after-boards per
    move.

## win_prob_listener + assoc booster with Nemotron guessing

holdout_v1_nemotron, all 100 boards, about $0.86, 67 minutes at 6 × 4
concurrency (5 boards refused in pass 1 for "Model busy" and retried in pass
2). Against learned_listener: **59.5% vs 40.5%, boards won both ways 28 vs
9, sign p = 0.003.** Assassin losses 35 vs 18 (Fisher p = 0.02). Mean k 2.58
vs 2.37.

| assoc booster | gpt-oss | Nemotron |
|---|---|---|
| old objective (assoc_feature_listener) | 23 vs 17, p = 0.43 | 13 vs 16, p = 0.71 |
| win-probability objective | 28 vs 10, p = 0.005 | **28 vs 9, p = 0.003** |

**Reading.**
- **The lead holds under a guesser nothing was fitted to,** and is as
  large as on gpt-oss.
- The associations looked gpt-oss-specific under the old objective. Under
  V they carry over. The objective is what lets a better listener turn into
  wins.
- **The assassin price persists under Nemotron,** roughly double the
  incumbent's rate. That motivates the calibration step next.

## win_prob_listener: turn calibration

**Why.** The listener was optimistic on the clues win_prob chose:
- own words over-predicted;
- opponent endings and assassin hits under-predicted, worst at the
  moderate risks the search likes.

The objective uses these probabilities directly, so they need correcting.

**Design.** Every listener score becomes s′ = α·s + β_role, with
β_neutral = 0.
- α corrects overall confidence.
- The role offsets correct the search's selection bias. The guesser cannot
  see roles, but on chosen clues the listener's errors line up with role:
  the search picks the clues whose own words it overrates and whose bad
  words it underrates.
- The fit must therefore use turns that the calibrated policy itself chose,
  and never the eval suite's games.

**Data.** `calib_winprob_assoc_v1`: win_prob with the assoc booster against
the incumbent on training boards (seeds 0–299, full vocabulary), with
gpt-oss guessing. The first 300 games gave 1,169 win_prob turns on 171
boards, 44 of them ending on the assassin. Collection continues to 600
games; those games are also the data for policy iteration round 2.

**Fit** (`scripts/pipeline/fit_turn_calibration.py`, maximum likelihood of
the actual pick sequences, out of fold over 5 board-grouped folds):

| Arm | NLL / pick | P(assassin) pred / actual | P(opponent end) pred / actual | own words pred / actual |
|---|---|---|---|---|
| uncalibrated | 1.3085 | 0.0270 / 0.0376 | 0.128 / 0.161 | 1.865 / 1.760 |
| α only | 1.3040 | 0.0298 / 0.0376 | 0.141 / 0.161 | 1.789 / 1.760 |
| α + role offsets | **1.3018** | **0.0364 / 0.0376** | **0.156 / 0.161** | **1.726 / 1.760** |

**Saved** (`cache/turn_calibration_assoc.json`, fitted on all turns):
α = 0.977, β_own = −0.264, β_opponent = +0.077, β_assassin = +0.188.

**Reading.**
- The confidence was about right (α ≈ 1). The error is selection: own
  words on chosen clues are overrated by about a quarter of a logit.
- With the offsets, every turn-level rate matches out of fold.
- The likelihood gain per pick is small; the gain on the turn outcomes the
  objective prices is large.
- The assassin is still under-predicted in the top risk bin: 0.138
  calibrated against 0.159 actual, 23 events.
- **Games** (holdout_v1_gptoss, 97 boards, against learned_listener):

  | assoc + V | win% | boards won both ways | sign p | assassin losses | mean k | own% |
  |---|---|---|---|---|---|---|
  | uncalibrated | 59.1% | 28 vs 10 | 0.005 | 21 vs 10 | 2.59 | 79.4% |
  | **calibrated** | 54.1% | 22 vs 14 | 0.24 | 24 vs 6 | 2.39 | 80.4% |

  Paired against the uncalibrated arm on the same 100 boards: the
  uncalibrated arm won more games on 20 boards, the calibrated on 9
  (p = 0.06).
- **Not as expected.** Calibration made the turn predictions match reality
  but probably made play worse, and it did not reduce assassin losses (24
  against 21).
  - Its main effect was a lower number: mean k 2.59 → 2.39.
  - This is the same pattern as every caution lever against gpt-oss, now
    even with probabilities that are correct.
- **So something else in the objective still undervalues tempo,** and the
  listener's optimism was offsetting it. Candidates:
  - **V is the incumbent's value.** It assumes the incumbent plays both
    sides from the next turn on, while the real game has win_prob on our
    side. Policy iteration round 2 tests this: V from win_prob's own games,
    a separate table for each side.
  - **V is blind to the board,** which method B addresses.
- **Calibration is not adopted.** The uncalibrated assoc + V stays the
  leader. `calibration_path` stays available as a parameter.

## win_prob_listener: turn-model head-to-heads and policy iteration round 2 (2026-10-01)

**Question.** Under the win-probability objective, which listener is
better when they play each other directly, not each against the
incumbent? The objective is the same on both sides, so only the listener
differs. Two tests, on holdout_v1_gptoss:
- **A:** within-turn vs frozen turn model, both on the conceptnet booster.
  Only the turn model differs.
- **B:** within-turn on the conceptnet booster vs frozen on the
  incumbent's booster (`cache/listener_gbt.txt`). The whole listener
  differs (booster and turn model), so this cannot say which change matters.

**Expected.** The within-turn model fits picks 2+ better out of sample, and
the ladder against learned_listener had conceptnet + V at 24 vs 10 and
incumbent + V at 17 vs 14. So A level or slightly positive, B positive.

| Test | Boards | win% | boards won both ways | sign p | assassin losses | mean k |
|---|---|---|---|---|---|---|
| A: within-turn vs frozen (conceptnet) | 96 | 49.0% | 16 vs 18 | 0.86 | 24 vs 29 | 2.62 vs 2.75 |
| B: within-turn conceptnet vs incumbent booster | 98 | 51.5% | 17 vs 14 | 0.72 | 24 vs 29 | 2.62 vs 2.80 |

**Reading.**
- **The turn model makes no difference to play** (A). Its better fit on
  later picks does not reach the clue choice. The within-turn model stays
  a parameter, not the default.
- **B is not significant either.** The ladder's gap between the boosters
  (24 vs 10 against 17 vs 14) did not show in a direct game. Both results
  are compatible with a real but modest booster effect that 100 boards
  cannot resolve, so a direct game is the stricter test and the ladder
  should not be read as a ranking.

**Policy iteration round 2.** V2 (`cache/win_value_vs_winprob.npz`,
`scripts/data/build_win_value.py --label calib_winprob_assoc_v1 --no-suite
--mover learned_listener --prior-table cache/win_value.npz`):
- built from the 530 calibration games of win_prob (assoc) against the
  incumbent;
- counts only positions with the incumbent to move: after our turn, the
  incumbent always moves next, so this is the table the objective reads;
- shrunk toward V1, then made monotone.

V2 is lower than V1 near the diagonal by 0.10–0.15, e.g. (3,3) −0.11,
(4,4) −0.15, (6,6) −0.13. The incumbent wins less against win_prob than
against itself.

**Expected.** If V1 undervalued tempo because it assumed the incumbent on
our side too, V2 should play more aggressively and win more.

| assoc + V, against | Boards | win% | boards won both ways | sign p | assassin losses | mean k |
|---|---|---|---|---|---|---|
| learned_listener, V1 (earlier) | 99 | 59.1% | 28 vs 10 | 0.005 | 21 vs 10 | 2.59 |
| learned_listener, V2 | 96 | 52.6% | 19 vs 14 | 0.49 | 23 vs 11 | 2.54 |
| V1 directly, V2 | 96 | 49.0% | 11 vs 13 | 0.84 | 22 vs 29 | 2.71 vs 2.77 |

**Reading.**
- **Not as expected: V2 is no better than V1.** Head to head it is level,
  with only 24 decisive boards. It did not raise the number (2.54 against
  2.59).
- Against learned_listener V2 looks worse (19 vs 14 against 28 vs 10), but
  the direct game does not confirm a gap. The difference is within the
  noise of two separate 100-board runs.
- The likely reason it changes little: V2 lowers V roughly evenly across
  the positions a turn can lead to, so the differences between endings,
  which are all the clue choice reads, barely move.
- **V1 stays the default.** Policy iteration on the count-only V has
  converged as far as this suite can tell. Further gains from V would have
  to come from the board (method B), not from re-estimating the counts.

Cost: four 100-board runs on gpt-oss, about $0.40.

## Joint refit of the booster and the within-turn model (2026-10-01)

**Question (Shane).** The booster is trained on every pick of a turn under
the frozen model, so its scores compromise between pick 1 and the flatter
later picks. The within-turn parameters, fitted afterwards, repair picks 2+
but not that compromise. If the booster is retrained knowing how later picks
will be read (pick 1 at temperature 1, pick j at alpha_j * s + beta_j * fit),
does it get better, at pick 1 in particular?

**Built.** `scripts/pipeline/train_joint_listener.py`. Alternation:
- fit (a, b, beta) on val with the current booster's scores;
- retrain the booster from scratch with them fixed, through a custom
  objective whose gradient for a later pick's row is alpha * (p - y);
- three rounds.

Everything else is held at the control's values: the incumbent's 44
features, the rows and split of train_listener_net.load_sets, the recipe of
listener_training.train, and the 0.75-per-pick weights.

**The control is a fresh booster, not the incumbent's.** The deployed
`cache/listener_gbt.txt` has an older recipe (380 trees) and was trained on
val too, which is why its val R² below is inflated. The control is the same
recipe on the same rows with the frozen objective, so the comparison
isolates the objective.

**Expected.** A small gain at pick 1, and picks 2+ at least as good as the
control with post-hoc within-turn parameters.

**Convergence.** The parameters settle by round 2:

| | alpha at drop 0 (picks 2 / 3 / 4+) | beta |
|---|---|---|
| control, post hoc | 0.79 / 0.65 / 0.56 | 5.15 / 5.82 / 4.11 |
| round 3 | 0.74 / 0.59 / 0.49 | 5.99 / 6.57 / 4.87 |

**Fit** (McFadden R²; the last line is the joint model's gain over control +
within-turn, 95% board bootstrap):

| Set | control, frozen | control + within-turn | joint | pick 1, control → joint | joint gain |
|---|---|---|---|---|---|
| val | 0.3643 | 0.3867 | 0.3889 | 0.5938 → 0.5948 | +0.0022 [+0.0012, +0.0031] |
| new boards | 0.3425 | 0.3672 | 0.3696 | 0.5557 → 0.5544 | +0.0023 [+0.0006, +0.0040] |
| held-out words (gpt-oss) | 0.5482 | 0.5746 | 0.5735 | 0.7591 → 0.7580 | −0.0011 [−0.0022, +0.0001] |
| held-out words (Sonnet) | 0.5456 | 0.5627 | 0.5619 | 0.7227 → 0.7199 | −0.0008 [−0.0020, +0.0004] |

**Reading.**
- **Not as expected: pick 1 does not improve.** It is unchanged within
  0.003 on every set. The compromise in the frozen booster's scores was
  already negligible, probably because the 0.75-per-pick weights already let
  pick 1 dominate its training.
- The joint model gains a little at picks 2+ on training-vocabulary boards
  (+0.002) and loses as little on held-out words. Its later picks are
  flatter and pull harder toward the picked words than the post-hoc fit's.
  The retrained booster hands more of the later picks to the within-turn
  terms, which helps where the vocabulary is familiar and not on new words.
- Almost all of the within-turn gain (+0.025 on new boards, +0.026 on
  held-out words) comes from fitting the parameters after the fact. Joint
  training adds nothing to it that transfers.
- Test A already showed that the post-hoc within-turn model does not
  change play. With pick 1 unchanged, there is nothing here for the clue
  choice to use, so no game was played and the assoc booster was not
  refitted.
- A side result: the control, the current recipe on the 44 features, is
  slightly better than the deployed incumbent booster on new boards (0.3425
  against 0.3362) and equal on held-out words.

**Temperature only** (`--arm temperature`, Shane's question as asked: per-pick
temperatures, no drop slope and no pull toward the picked words, which the
incumbent does not have either).

| | temperature at picks 2 / 3 / 4+ |
|---|---|
| control, post hoc | 0.91 / 0.79 / 0.70 |
| round 1 | 0.83 / 0.70 / 0.61 |
| round 2 | 0.79 / 0.66 / 0.57 |
| round 3 | 0.76 / 0.63 / 0.54 |

| Set | control, frozen | control + temperatures | joint | pick 1, control → joint | joint gain |
|---|---|---|---|---|---|
| val | 0.3643 | 0.3683 | 0.3693 | 0.5938 → 0.5930 | +0.0010 [+0.0002, +0.0018] |
| new boards | 0.3425 | 0.3469 | 0.3457 | 0.5557 → 0.5500 | −0.0012 [−0.0028, +0.0003] |
| held-out words (gpt-oss) | 0.5482 | 0.5592 | 0.5610 | 0.7591 → 0.7569 | +0.0019 [+0.0006, +0.0030] |
| held-out words (Sonnet) | 0.5456 | 0.5523 | 0.5518 | 0.7227 → 0.7185 | −0.0005 [−0.0018, +0.0004] |

- **Pick 1 gets slightly worse, not better,** on every set (−0.002 to
  −0.006). So the temperature compromise was not holding pick 1 back.
- **The alternation does not settle.** Each round the booster sharpens and
  the later-pick temperatures fall to match. Pick 1 should anchor the scale,
  but its pull is weak against the later picks' (60% of events), and the
  booster drifts toward serving them. More rounds would not help pick 1.
- Post-hoc temperatures alone buy +0.004 to +0.011 R², under half of what
  the temperatures plus the pull buy (+0.025). Most of the within-turn gain
  is the pull toward picked words, not the flattening.
- **Conclusion for both arms:** retraining the booster around the
  within-turn model does not help. The post-hoc fit is the whole gain, and
  that gain does not reach play (test A).

**Shared objective** (`--arm temperature --theta-on train`, 6 rounds; the
fix proposed for the drift: temperatures fitted on the train events with the
booster's own weights, so both steps lower one loss).

**Not as expected: it diverges, the other way.** Fitted on train, the
later-pick temperatures come out *above* 1 from the start (1.57 / 1.41 /
1.22 on the control) and grow every round, to 6.8 / 5.6 / 4.4 by round 6.
The booster shrinks to match (2,590 trees to 1,076) and its scores flatten.
Out of sample everything collapses:

| Set | control + temperatures (val-fitted) | joint, round 6 | joint, temperatures refit on val | pick 1, control → joint |
|---|---|---|---|---|
| new boards | 0.3469 | 0.2397 | 0.2794 | 0.5557 → 0.4353 |
| held-out words (gpt-oss) | 0.5592 | 0.3442 | 0.4635 | 0.7591 → 0.6391 |

**Why.** On its own training rows the booster has memorised which words were
picked, later picks included. So in sample, sharpening later picks pays,
and the temperature fit rewards that memorisation. Each round then lets the
booster leave more of the later picks to the temperatures and flatten its
scores, which costs pick 1. "One shared loss" is only sound on scores that
are not in sample. The correct version fits the temperatures on cross-fitted
(out-of-fold) train scores, at 4 booster fits per round.

**Conclusion.** Not pursued further. Three forms of the joint refit (with the
pull, temperature only on val, temperature only on train) gave nothing at
pick 1, and the within-turn model's post-hoc gain does not reach play.

## Pick index as a listener feature (2026-10-01)

**Idea (Shane).** Tell the booster which pick of the turn it is scoring, so
its trees can learn a different shape for each pick, instead of one
flattening factor laid over shared scores. gpt-oss ranked whole boards
(15 words on average) while the announced number is 1-4, so every stored
ranking also carries picks beyond k that no booster has used.

**Built.** `scripts/pipeline/train_pick_index_listener.py`.
- Still a sequence of conditional choices: pick x is a softmax over the
  words left, so the reward stays exact.
- Two extra features: `x` and `x_minus_k`.
- The marginal framing ("which word is the x-th choice, among all words")
  was rejected. Per-position probabilities cannot give P(picks 1..j all
  own), and with one own word and the assassin ranked either way half the
  time, independence gives 0.25 where the truth is 0.
- Arms: `depth k` (picks 1..k, 47k train events) and `depth 9` (picks
  1..min(9, n-1), 159k events).
- Same 44 features, rows, split, recipe and 0.75-per-pick weights as the
  control. All arms are scored on picks 1..k.

**Expected.** Better than post-hoc temperatures, since it can do more than
flatten; depth 9 better than depth k on the later picks.

| Set | control | + temperatures | + within-turn | depth k | depth 9 | pick 1: control / depth 9 |
|---|---|---|---|---|---|---|
| val | 0.3643 | 0.3683 | **0.3867** | 0.3728 | 0.3782 | 0.5938 / 0.5949 |
| new boards | 0.3425 | 0.3469 | **0.3672** | 0.3516 | 0.3549 | 0.5557 / 0.5532 |
| held-out words (gpt-oss) | 0.5482 | 0.5592 | **0.5746** | 0.5617 | 0.5610 | 0.7591 / 0.7593 |
| held-out words (Sonnet) | 0.5456 | 0.5523 | **0.5627** | 0.5514 | 0.5504 | 0.7227 / 0.7191 |

Against control + within-turn (95% board bootstrap), depth 9 is −0.012
[−0.017, −0.008] on new boards and −0.014 [−0.018, −0.009] on held-out
words gpt-oss. Gain share: x 7.3%, x_minus_k 1.3% (depth 9).

**Reading.**
- **The pick index beats the post-hoc temperatures,** as expected: +0.008
  on new boards with depth 9, +0.003 on held-out words gpt-oss. The trees do
  learn more than a flattening.
- **It loses clearly to the within-turn model,** which has the pull toward
  the words already picked. The booster's features are computed on the
  full board, so it knows which pick it is on but not which words were
  taken. Most of the within-turn gain is that pull, as the
  temperature-only refit already suggested.
- **Depth 9 helps on boards with the training vocabulary** (val +0.005,
  new boards +0.003 over depth k), not on held-out words. The extra events
  past k add data but not transferable signal.
- Pick 1 is unchanged, as with every later-pick change.
- Not played: it is worse than a listener that test A showed does not
  change play.

## History features: the listener sees the words already picked (2026-10-01)

**Question (Shane).** The pick-index booster lost to the within-turn model
because it knows which pick it is on but not which words were taken. Give
it the history as features: is a flexible model of the pull worth more than
the within-turn model's one linear term? This is an offline upper bound:
in play the features depend on the picked set, so the booster would run
about 130 times per clue at k <= 4.

**Built.** `scripts/pipeline/train_history_listener.py`, on the pick-index
model at depth 9 (x, x - k, picks up to 9), so the gain over it is the
history alone. For each word left, from the words picked before it:
- `embeddings` arm: highest cosine to a picked word in each of the five
  spaces, its mean over spaces (the within-turn model's `fit`), and the
  cosine to the most recent pick;
- `all sources` arm adds SWOW (one hop both ways, two hops forward),
  ConceptNet (any relation) and gpt-oss's free associations (both ways).

**Expected.** Clearly better than the within-turn model everywhere, since it
has the same information and more flexibility.

| Set | within-turn | pick index | history, embeddings | history, all sources | gain of all sources over within-turn |
|---|---|---|---|---|---|
| val | 0.3867 | 0.3782 | 0.3988 | 0.3998 | +0.0130 [+0.0110, +0.0150] |
| new boards | 0.3672 | 0.3549 | 0.3808 | 0.3828 | +0.0156 [+0.0122, +0.0191] |
| held-out words (gpt-oss) | 0.5746 | 0.5610 | 0.5745 | 0.5747 | +0.0001 [−0.0026, +0.0028] |
| held-out words (Sonnet) | 0.5627 | 0.5504 | 0.5560 | 0.5560 | −0.0066 [−0.0102, −0.0032] |

By pick on new boards, within-turn → all sources: pick 2 0.299 → 0.321,
pick 3 0.193 → 0.217, pick 4 0.133 → 0.176. Pick 1 is unchanged on every
set.

Gain share in the embeddings arm: similarity to the last pick 6.6%, the mean
fit 4.9%, the per-space cosines 8.5% together. In the all-sources arm the
non-embedding links take 2.0% between them, most of it SWOW two hops.

**Reading.**
- **Only partly as expected.** On boards built from the training
  vocabulary, the history booster beats the within-turn model at every
  later pick (+0.014 to +0.016).
- **On held-out words it does not:** a tie on gpt-oss's rankings and a
  significant loss on Sonnet's. The trees learn how the pull behaves for
  familiar words, through interactions with the word-level base features,
  and that does not transfer. The single linear term transfers as well or
  better.
- **This matters for play:** the eval suites are built from the held-out
  words. On them the history booster buys nothing over the within-turn
  model, which test A already showed does not change play. So no playable
  version (per-set booster runs or a separate pairwise model) is worth
  building.
- **The other sources add almost nothing** (+0.002 on new boards, 0 on held
  out). The pull is about distributional similarity, which the embeddings
  already carry.
- **Similarity to the most recent pick** is the most used history feature.
  The within-turn model only has the maximum over all picked words; a
  recency term is a cheap addition if later picks are revisited.

## A generated held-out-words test set (2026-10-01)

**Why (Shane).** The held-out-words R² (about 0.55) is far above new boards'
(about 0.34), which makes held-out words look easier, not harder. But the
two sets differ in more than vocabulary:
- `new boards` are generated positions (collect_listener_data.py): 40%
  clues for own words, the rest aimed at the opponent, the assassin,
  neutrals or nothing, with k drawn from 1-4;
- `held-out words` are gpt-oss's rankings from the eval games, where every
  clue was a spymaster's best, so the picks are far easier to predict.

So the two R²s say nothing about overfitting. A held-out set generated
exactly like new boards does.

**Built.** `collect_listener_data.py --vocab holdout`: the same generator
(mix, reveals, k), boards from the 150 held-out words only, seeds from
5,000,000 (`listener_training.HOLDOUT_COLLECTED_BASE`). 1,899 planned,
44 refusals, $0.19. Loaded as `held-out words, generated` (1,807
positions, 4,491 events), added to the cached sets without rebuilding the
others, so earlier numbers stay comparable. Compared by
`scripts/tools/compare_vocab_gap.py`.

The two sets match in shape: mean k 2.54 vs 2.49, 15.1 vs 15.4 words, 39%
vs 40% of events at pick 1.

**Expected.** A gap of a few hundredths if the per-word features memorise
anything, larger for boosters with more word-level features.

| Booster | new boards R² [95% CI] | held-out generated R² [95% CI] | gap | pick 1: new / held-out | picks 2+: new / held-out |
|---|---|---|---|---|---|
| incumbent (deployed) | 0.3362 [0.320, 0.353] | 0.3186 [0.302, 0.336] | −0.018 | 0.551 / 0.556 | 0.189 / 0.149 |
| 44 features, current recipe | 0.3425 [0.326, 0.359] | 0.3212 [0.305, 0.339] | −0.021 | 0.556 / 0.559 | 0.196 / 0.151 |
| + within-turn | 0.3672 [0.354, 0.382] | 0.3491 [0.334, 0.363] | −0.018 | 0.556 / 0.559 | 0.238 / 0.199 |
| isa | 0.3448 [0.328, 0.361] | 0.3231 [0.305, 0.340] | −0.022 | 0.558 / 0.561 | 0.198 / 0.154 |
| conceptnet | 0.3453 [0.329, 0.363] | 0.3235 [0.305, 0.340] | −0.022 | 0.560 / 0.562 | 0.198 / 0.153 |
| assoc | 0.3499 [0.334, 0.366] | 0.3340 [0.317, 0.351] | −0.016 | 0.566 / 0.577 | 0.202 / 0.161 |

**Reading.**
- **The earlier contrast was clue quality, not vocabulary.** On generated
  positions, held-out words score a little *below* training words, not 0.2
  above.
- **The gap is small and lives entirely in picks 2+.** Pick 1 is the same or
  slightly higher on held-out words for every booster (+0.003 to +0.011).
  Picks 2+ fall by about 0.04 for all of them. The pooled gap (−0.016 to
  −0.022) is within each set's interval, but the same sign for every
  booster.
- **So pick 1, which drives clue choice, shows no sign of overfitting the
  training words.** Whatever is lost on new words is in the later picks,
  for every listener alike, including the within-turn model. It may be
  memorisation through the board-level features or a property of the
  held-out boards; this set cannot separate the two.
- **The boosters keep their order on new words.** assoc is best on both
  sets and has the smallest gap; its pick-1 lead over conceptnet grows on
  held-out words (+0.015 vs +0.006). The gpt-oss associations generalise
  to new words rather than memorising old ones.
- **Use this set, not `held-out words`, when an R² is compared with new
  boards.** The game-ranking sets remain the right check for the clues play
  actually gives.

## Turn models on the generated held-out set (2026-10-03)

**Question.** The history booster (pick index + history features) beat the
within-turn model on new boards (+0.016) but tied on held-out words and lost
on Sonnet. Those held-out sets are rankings of clues spymasters chose. Does
the gain survive on held-out words generated exactly like new boards?
`scripts/tools/score_turn_models.py` scores every saved turn model on both
generated sets (44 features, picks 1..k; gain over within-turn with a 95%
board bootstrap).

| Model | new boards R² | gain over within-turn | held-out generated R² | gain over within-turn |
|---|---|---|---|---|
| frozen | 0.3425 | −0.0247 | 0.3212 | −0.0279 |
| + temperatures | 0.3469 | −0.0203 | 0.3298 | −0.0193 |
| within-turn | 0.3672 | | 0.3491 | |
| pick index, depth 9 | 0.3549 | −0.0123 | 0.3356 | −0.0135 |
| pick index + history, embeddings | 0.3808 | +0.0136 [+0.0103, +0.0169] | 0.3562 | +0.0072 [+0.0035, +0.0106] |
| pick index + history, all sources | 0.3828 | +0.0156 [+0.0120, +0.0192] | 0.3569 | +0.0079 [+0.0042, +0.0114] |

Per pick on held-out generated, within-turn → history (all sources): pick 2
0.263 → 0.271, pick 3 0.151 → 0.170, pick 4 0.093 → 0.111. Pick 1 is 0.559
or 0.560 for every model.

**Reading.**
- **On generated positions the gain partly transfers:** about half of the
  new-boards gain survives on new words, and it is significant. The
  earlier "it does not transfer" was too strong; it held for the
  game-ranking sets, not for new words as such.
- **It still vanishes on the clues spymasters actually choose** (tie on
  held-out gpt-oss games, loss on Sonnet). On good clues the guesser's later
  picks are already well described by the linear pull; the trees' extra
  shape helps mostly on mixed and bad clues.
- **The ordering is the same on both generated sets:** frozen < temperatures
  < pick index < within-turn < pick index + history. The pick index without
  history always loses to the within-turn model, so the history is what
  matters, as claimed.
- **For play,** the gain over within-turn (+0.008) is under a third of
  within-turn's own gain over frozen (+0.028) on the same set, and test A
  found that larger gain did not change games. A playable history model
  (about 130 booster runs per clue) is still not worth building on this
  evidence.

## Turn models on the assoc booster's features (2026-10-03)

**Question (Shane).** Do the assoc features (better pick 1) and the history
features (better later picks) add up? The same turn models as above, retrained
on the assoc booster's 56 base features (`--features-from
cache/listener_gbt_assoc_features.txt --name assoc`), with within-turn and
temperature baselines fitted on the assoc booster
(`cache/sequential_listener_assoc*.json`). The three boosters trained in
parallel at 5 threads each. Scored by `score_turn_models.py --base assoc`.

| Model | new boards (44 → 56) | gain over within-turn (56) | held-out generated (44 → 56) | gain over within-turn (56) |
|---|---|---|---|---|
| frozen | 0.3425 → 0.3499 | −0.0240 | 0.3212 → 0.3340 | −0.0250 |
| within-turn | 0.3672 → 0.3739 | | 0.3491 → 0.3590 | |
| pick index, depth 9 | 0.3549 → 0.3615 | −0.0123 | 0.3356 → 0.3447 | −0.0143 |
| pick index + history, embeddings | 0.3808 → 0.3867 | +0.0129 [+0.0094, +0.0163] | 0.3562 → 0.3655 | +0.0065 [+0.0028, +0.0102] |
| pick index + history, all sources | 0.3828 → 0.3887 | +0.0148 [+0.0112, +0.0183] | 0.3569 → 0.3654 | +0.0064 [+0.0026, +0.0104] |

Pick 1 on held-out generated: 0.577 for the assoc booster against 0.559 for
the 44 features, unchanged by any turn model.

**Reading.**
- **The two gains add.** The assoc features lift every turn model by about
  the same amount (+0.006 on new boards, +0.009 to +0.010 on held-out
  generated), and the history booster's lead over the within-turn model is
  the same as on the 44 features (+0.015 / +0.006).
- **Best listener so far by fit:** pick index + history on the assoc
  features, 0.389 on new boards and 0.365 on held-out generated, against
  0.343 and 0.321 for the 44-feature frozen booster.
- The extra history sources still add nothing over the embeddings.
- For play this is still a later-pick gain over a model test A found does
  not change games, and it would need about 130 booster runs per clue.

## Exploratory feature blocks on the assoc booster (2026-10-03, overnight)

**Question (Shane).** Are there more features that add to the assoc booster
(56 features)? Exploratory: three blocks, each added to the same rows, split
and recipe, plus all three together (`scripts/tools/eval_extra_features.py`,
boosters saved as `cache/listener_gbt_assoc_extra_{A,B,C,ABC}.txt`). Scored
frozen, gain over the assoc booster with a 95% bootstrap over boards.

- **A, board-relative association / ConceptNet** (11): rank on the board,
  share of the board's total and margin over the best other word, for
  `assoc_share`, `assoc_rank`, `cn_any`; plus how many board words the clue's
  lists name and how many have a ConceptNet edge. The reason to expect a gain:
  the embedding features already come in board-relative form and those
  versions carry much of the gain.
- **B, the clue itself** (8): how vague gpt-oss finds the clue (distinct
  words across its 5 lists, overlap between lists, how often they open with
  the same word), and its rarity, concreteness, familiarity, frequency and
  WordNet senses. Board constants, so they can act only through interactions.
- **C, reverse associations** (3): gpt-oss's lists *from* each board word —
  share naming the clue, reciprocal position, rank on the board. Cost about
  $0.01 (205 new board-word lists; most were already owned).

| Gain over assoc (R²) | val | new boards | held-out generated | held-out words | Sonnet |
|---|---|---|---|---|---|
| +A | −0.0000 | −0.0009 | −0.0003 | −0.0001 | +0.0001 |
| +B | +0.0043 | +0.0052 | +0.0034 | +0.0028 | +0.0028 |
| +C | +0.0011 | +0.0012 (CI spans 0) | +0.0026 | +0.0030 | +0.0058 |
| +A+B+C | +0.0046 | **+0.0061** [+0.0035, +0.0088] | **+0.0076** [+0.0052, +0.0103] | **+0.0079** [+0.0052, +0.0106] | **+0.0092** [+0.0066, +0.0118] |

Absolute R² for +A+B+C: 0.3560 new boards, 0.3417 held-out generated,
0.5715 held-out words, 0.5634 Sonnet (assoc: 0.3499, 0.3340, 0.5637, 0.5542).
The gain is at pick 1 and at picks 2+ alike (pick 1 +0.005 to +0.009).

**Reading.**
- **A is null everywhere.** The trees already build the board-relative
  versions from the absolute features plus the softmax; the hypothesis was
  wrong.
- **B helps on every set** (+0.003 to +0.005), the first clue-level signal
  that has: a clue's vagueness changes how sharply the guesser picks.
- **C is small on generated clues and largest on the held-out game sets**
  (+0.006 Sonnet), where clues are good and the question is which of a few
  close words the guesser reads it as.
- **Together they give about the sum of B and C**, a little more on two of
  the held-out sets (held-out generated +0.0076 against
  B + C = +0.0060; held-out words +0.0079 against +0.0058). The gain is
  *larger* on held-out vocabulary than on new boards from training words, so
  it is not memorisation.
- Not deployed. Using it in play means computing B and C in
  `listener_features.py` (B needs the clue's 5 association lists, which the
  assoc spymaster already fetches; C needs reverse lists for every board word,
  one gpt-oss call per new word). It is a ~+0.007 fit gain on top of a
  booster whose own +0.009 pick-1 gain over the 44 features has not yet been
  tested in head-to-head play.

## Simulated games: simulator fidelity (2026-10-03, overnight)

**Setup.** Part of method B (a board-reading V): the guesser is replaced by
a fitted listener that samples rankings (`sim:assoc`: assoc booster, pick 1
from its softmax, later picks from its within-turn model), so games cost
compute only. Games are recorded in `cache/sim_games.db`, never the LLM store.

**Fidelity check.** The matchup whose real gpt-oss result is known — V1 with
the incumbent booster (`win_prob_listener`, `model_path=cache/listener_gbt.txt`,
`turn_model=frozen`) against `learned_listener` — replayed on the gpt-oss
suite's 100 boards with the simulated guesser
(`configs/eval_suite_sim_assoc.json`), 200 games in 383 s on 4 workers.

| | win% challenger | assassin losses (V1 vs inc.) | mean k | own words / clue | own % of guesses |
|---|---|---|---|---|---|
| gpt-oss (real) | 51.5% (17 vs 14 boards) | 31 vs 9 | 2.68 vs 2.32 | 1.72 vs 1.71 | 76.4 vs 81.7 |
| simulated | 55.0% (p = 0.17, 44 decisive boards) | 19 vs 11 | 2.60 vs 2.30 | 1.68 vs 1.67 | 77.0 vs 80.4 |

**Reading.**
- **Close on everything that comes from clue choice and ordinary guessing:**
  the clue numbers, words per clue and accuracy match within a couple of
  points, and the win rates are within noise of each other.
- **The gap is the assassin.** gpt-oss kills V1 on the assassin 31 times, the
  simulator 19; for the incumbent both are about 10. The simulated guesser is
  less likely than gpt-oss to reach for the assassin on the riskier, higher-k
  clues V1 gives. So a V trained on simulated games will be somewhat
  optimistic about states where the mover is behind and must take risks; this
  is a known bias to check against the real recorded games, not a reason to
  stop.

## Simulated games: a board-reading V (2026-10-03, overnight)

**Games.** `simulate_games.py --label sim_v1`: win_prob_listener with the
incumbent's booster and V1 (`model_path=cache/listener_gbt.txt`,
`turn_model=frozen`) against learned_listener, guesser `sim:assoc`, boards
from the training vocabulary on seeds 6,000,000+. 6,994 games on 3,498 boards
at about 1,730 boards an hour on 13 workers. The run was planned for 6,000
boards and was stopped at the background job's two-hour limit. The
challenger won 54–56% throughout, as on the suite (55.0%).

**Featurizing was the bottleneck.** eval_board_value's per-state loop ran at
about 30 ms a state on the loaded machine (hours for 100k states).
Featurizing all states of a board in one batch of masked tensor ops gives the
same features (largest difference 7e-7 on 500 states) at least 6× faster:
100k real states in 9 minutes. That code is now `codenames/board_value.py`,
shared by the tools and the spymaster.

**Board model** (`scripts/tools/eval_sim_value.py --label sim_v1 --mover
learned_listener`). The states are turn starts where the incumbent moves
against win_prob, which are the positions win_prob_listener reads V at:
25,607 states. As in the go/no-go, a GBT starts from the count table's logit
and adds the board features, with early stopping split by board. A bug on the
way: LightGBM's raw prediction leaves out the init score, so the first run
scored the trees' shift alone and reported log-loss 0.696 (ln 2). Fixed
before any result was read.

| | log-loss gain from the board, 95% CI over boards |
|---|---|
| simulation, out of fold | +0.0055 [+0.0037, +0.0073] |
| **real gpt-oss states** (100,584, 700 boards): the real count table (out of fold) plus the simulated board term | **+0.0043 [+0.0011, +0.0074]** |
| for reference, the go/no-go: a board GBT fitted on the real games themselves, out of fold | +0.0039 [+0.0011, +0.0070] |

- **The board's worth transfers from simulation to gpt-oss.** A correction
  that never saw a real game improves the real games' predictions as much as
  one fitted on them. On 1,800 and then 3,000 simulated boards the transfer
  gain was +0.0036 and +0.0043, so it grows with simulated data.
- Within a score cell the term moves V by sd 0.048 (over 0.05 for 24% of
  states, over 0.10 for 5%). As in the go/no-go, the most-used features are
  the assassin closeness of each side, then the best 2-clue.
- **The simulated count table does not transfer,** but that is expected: the
  movers differ. In simulation the incumbent moves against the stronger
  win_prob (it wins 43.9%), while the real states are mostly the incumbent
  against variants of itself (52.0%). In the middle bin the table predicts
  0.48 against 0.56 actual. The spymaster therefore keeps V1 as the count
  table and adds only the board term.

**board_value_listener** (docs/versions/board_value_listener.md). This is
win_prob_listener with W = 1 − sigmoid(logit V1 + board term) for each
ending, valued at the likeliest after-board for that clue: its top j own
words found, plus its top-scored neutral or opponent word for those endings.
That is about 3,000 after-boards a move, 3–4 s. Two design points:
- **The shared `win_probability` was generalised** to accept W per clue
  (`[..., :k]` indexing). For the 1-D tables every other spymaster passes,
  this is the same computation; all 458 tests pass. With a zero term the new
  spymaster reproduces win_prob_listener's scores exactly.
- **The likeliest after-board is an approximation.** The exact version would
  average over which own words are found, which needs the subset
  enumeration the go/no-go listed. The approximation errs most when a
  clue's top words are close, and then its endings are spread anyway.

**Play: no gain.** Every test pairs the board V with the incumbent's booster
(`model_path=cache/listener_gbt.txt`, `turn_model=frozen`), so the only
difference from win_prob_listener (V1, `9c304cc348d6`) is the value function.
Both play learned_listener. Comparisons are paired by board
(`scripts/tools/compare_sim_runs.py`).

| Test | boards | win_prob (V1) | board_value | difference per game, 95% CI | boards better / worse | assassin losses |
|---|---|---|---|---|---|---|
| simulated, the board model's own training boards | 1,000 | 55.5% | 58.4% | +2.9 [+0.6, +5.1] | 246 / 202 (p = 0.04) | 240 / 247 |
| **simulated, fresh boards** (seeds 6,004,000+) | 600 | 53.7% | 53.1% | **−0.6 [−3.8, +2.6]** | 144 / 150 (p = 0.77) | 180 / 165 |
| **gpt-oss suite** (held-out words) | 87 | 52.3% | 51.1% | **−1.2 [−8.1, +5.8]** | 14 / 18 (p = 0.60) | 30 / 34 |

- **The in-sample gain was the board model fitting its training boards.**
  The features summarise a board's words finely enough to identify it, and
  the final model is fitted on every board. Early stopping split by board
  keeps the *fit* honest, which is why the log-loss gains above hold out of
  fold, but a policy scored on those same boards still benefits from the
  memorised part. On fresh boards the gain is gone. This was caught only
  because the fresh-board run was added; the in-sample result alone would
  have read as significant.
- **Better prediction did not become better decisions.** The term predicts
  real outcomes better (+0.0043 log-loss on boards it never saw). Within one
  move, however, the candidate after-boards differ only a little in its
  features, and the search takes the best of 200 clues. The term's
  differences between them are as much error as signal. This is the
  selection-bias risk named in the doc, and it applies to a V as much as to
  a listener.
- **gpt-oss agrees,** with a wide interval: 87 boards cannot see a few points
  either way. 13 boards were discarded because gpt-oss failed to rank (it
  returned degenerate responses on every attempt). A retry recovered 1 and
  failed on the same 12 again, so it was not pursued.
- **A bug on the way.** The first gpt-oss run crashed: the arena plays
  several games per worker in threads on one spymaster instance, and the
  board being scored was stored on the instance. The board is now
  thread-local. Every simulated run used one thread per worker and is
  unaffected. The crashed run's 167 recorded games (id `73e51fe3fd8d` on
  holdout_v1_gptoss) may hold silently wrong decisions, from two seatings of
  one board sharing the slot. They are void and were left in the store, not
  deleted. The rerun has a new id (`9bd8d05c6da9`), forced by passing the
  default `board_value_path` explicitly.
- **Cost:** about $0.05 of gpt-oss tonight (701 new responses, mostly the
  crashed run), plus $0.01 of association lists.

**Verdict.** The simulator works: it reproduces gpt-oss's game statistics
except the assassin, and a value correction learned in it transfers to real
outcomes. A board-reading V used greedily in the clue search does not win
more, in simulation on fresh boards or with gpt-oss. board_value_listener
stays registered as an exploration entry; V1 stays the objective.

**Open, if this is picked up again:**
- Fit the correction on more boards relative to games (the sim run used two
  games per board, so per-board memorisation is cheap), or drop the features
  that identify a board.
- Check whether the term's spread *between the after-boards of one move*
  is larger than its error. If it is not, no search can use it.
- The simulated games themselves remain useful as free training data for
  anything that needs outcomes (cache/sim_games.db: 6,994 games in sim_v1,
  plus 4,400 from these tests).

## assoc_profile_listener (2026-10-03)

**Question.** Last night's feature blocks B (the clue's profile) and C
(reverse associations) added +0.006 to +0.009 R² on every held-out set. Does
that carry into play? Building them for play (docs/versions/assoc_profile_listener.md):

- **Structure.** Two options were considered:
  1. append the features to the shared pipeline, the convention every
     earlier block followed;
  2. a self-contained subclass computing them itself. This would have needed
     a second route around the bundle's column selection.

  Option 1 was taken. Older boosters read their own columns by name, and
  the incumbent never loads the new table.
- **One implementation, checked twice.** `AssocProfile.columns` reproduces
  the exploratory columns exactly on all 39,250 cached positions, and a
  spymaster computes the same columns in play on the suite's held-out
  boards.
- **Free in play.** Every pool clue and all 400 board words already have
  association lists.
- **Booster** (assoc's 56 features + 11): +0.0054 val, +0.0059 new boards,
  +0.0064 held-out generated, +0.0053 held-out words, +0.0079 Sonnet, every
  CI above 0. This is consistent with the exploratory A+B+C run, since A was
  null.

**Play test.** win_prob_listener with this booster (`model_path`,
`turn_model=frozen`) against learned_listener on holdout_v1_gptoss, paired
by board with win_prob_listener + the assoc booster (`105dc03b7f48`,
28 vs 10). The only difference is the booster.

| holdout_v1_gptoss, vs learned_listener | boards | win% | boards won both ways | sign p | assassin losses |
|---|---|---|---|---|---|
| win_prob + assoc booster (`105dc03b7f48`) | 99 | 59.1% | 28 vs 10 | 0.005 | 21 vs 10 |
| **win_prob + assoc_profile booster** (`41eb6276edd7`) | 90 | 57.2% | 20 vs 7 | 0.019 | 18 vs 9 |

Paired on the 89 boards both played: **−1.1 points per game
[−7.9, +5.6]**; boards better 17, worse 20, identical on 52.

- **No detectable difference from the assoc booster.** It is as far ahead
  of the incumbent as the assoc booster was, and no further. A fit gain of
  +0.006 R² is a third of conceptnet → assoc's pick-1 gain. A 100-board
  suite cannot resolve the few points it might be worth, as the interval
  shows.
- **10 boards were discarded:** gpt-oss returned unusable rankings on every
  attempt. That is the second run in a row (12 last night). Earlier suite
  runs lost at most 1–3 boards, so either DeepInfra's gpt-oss has changed or
  these clues provoke it. Not retried: a retry last night recovered 1 of 13.
- Cost about $0.03 (473 new responses); about $0.08 since last night's
  start, of the $0.30 granted.
- **Kept as an exploration entry, not adopted:** the assoc booster stays the
  best-supported listener for play. If a stronger test is wanted, a direct
  head-to-head (assoc_profile + V against assoc + V) on more boards would
  measure the difference itself instead of two separate leads over the
  incumbent.

## reply lookahead: the incumbent's reply on the board our clue leaves (2026-10-03)

**Idea (Shane's).** V(a, b) values the position after our turn by score
alone. But our unrevealed words are the opponent's danger words. A clue
that gets our "Nile" found also unlocks the opponent's "river" clue. A human
spymaster thinks about this. The board V tried to learn it from simulated
outcomes and failed in play. This instead works it out: the incumbent is
code, so its reply on any after-board can be computed. The only model is
the guesser (our listener). Depth 1: our turn, then its clue. The
position after that is valued by V.

**Two structures considered.**
- *Exact:* a full incumbent search on every probable after-board. This is
  right by construction, but about 0.56 s × ~45 after-boards ≈ 25 s a move.
  It is fine for analysis and too slow for play or for a 600-board
  simulation.
- *Cheap (chosen):* one incumbent search per move on the current board,
  keeping its best 30 clues. On each after-board, drop the revealed words
  from those clues' listener scores and let the incumbent choose among them.
  This misses clues that only become good once a word is gone. The risk is
  measured below, against the exact version.

**Design choices worth flagging.**
- Only the best 6 (clue, number) pairs from the best 8 clues are
  re-valued. Others keep win_prob's value minus 10, so the lookahead can
  only reorder win_prob's own shortlist. It never brings in a clue win_prob
  ranked low.
- Outcomes with P < 0.01, or past the 12 likeliest, keep V's value.
- The incumbent picks its reply by its own cost objective, as it does in
  play. But its *P(win)* with that reply is computed with **our** listener
  and V, since what matters is what will happen, not what it believes.
- **Offset centring.** Raw, the lookahead sat below V on average, and more
  so the more own words our turn found (−0.006, −0.020, −0.038, −0.046,
  −0.054 for 0–4). That would penalise exactly the productive clues. V is
  anchored to real outcomes and the lookahead is not, so the level comes
  from V. `offset[b, a]` = mean(lookahead − V) per score, from 103,365
  outcomes at 300 sim_v1 positions (training boards), shrunk toward 0 with
  weight 50. It is subtracted, so only the board-specific deviation moves
  the choice. The largest cells are one ahead after our turn: (a 1, b 2)
  −0.181, (2, 3) −0.116, (3, 4) −0.092, (4, 5) −0.071, (5, 6) −0.057.
  Either V overrates being one ahead, or the turn model underrates the
  opponent's chance there. This did not need resolving for the decision
  rule, but it is a lead on V.

**The cheap reply against the exact one** (`check_reply_lookahead.py`,
40 positions, 1,924 after-boards):

| | |
|---|---|
| same incumbent clue / clue and number | 66.1% / 64.9% |
| its P(win), mean abs error (90th pct) | 0.016 (0.039) |
| candidate correction, mean abs error | 0.0097 |
| our choice the same as with exact replies | 95% |
| lookahead changes win_prob's choice | 25% of positions |
| time per move | 0.72 s mid-game, ~1.1 s on a full board |

So a third of the time the cheap reply names a different clue, but one of
nearly the same value. The decision is unchanged at 95% of positions.

**Bug on the first launch.** The `top_clues` parameter was stored as
`self.top_clues`, an int that shadowed `Spymaster.top_clues()`. Every game
crashed on its first move. The checks above call `_score_all_clues`
directly, so they never went through `give_clue`. Renamed it and added a
regression test. No records were written.

**Expected.** The lookahead changes the choice at a quarter of positions,
each by a small value margin. A paired gain of 0.5–2 points over V1 on
fresh boards would be plausible. The board V's failure is the warning: a
model's estimate of after-board differences can be mostly noise against the
real guesser. Here the difference comes from a computed reply instead of
a fitted regression, so I expect less of that, but the listener's error on
the opponent's turn still enters.

## A Sonnet copy of the generated held-out set (2026-10-03)

**Why (Shane).** From now on, the headline test of listener accuracy is R²
by pick on `held-out words, generated`. Those are positions made exactly
like the training positions, on the 150 held-out words, so it tests the
training distribution on unseen vocabulary. Game-ranking sets are
secondary. Until now it existed only with gpt-oss's rankings. gpt-oss is
also the teacher and the source of the association features, so a gain on
it may be partly gpt-oss predicting itself. A copy ranked by Sonnet, which
nothing was trained on, separates the two.

**Built.** `collect_listener_data.py` gained `--guesser SPEC` and
`--budget`. The budget stops starting calls once the tokens billed (counted
by `LLMGuesser.usage`, thinking included) reach a dollar cap. The plan is
the same, so Sonnet ranks exactly gpt-oss's positions. The same prompt
comes from llm.py.

- A 60-call pilot measured $0.0034 a call: 215 tokens in, 296 out, mostly
  thinking, since the visible answer is a ~15-word JSON list. So all 1,810
  positions would have cost about $6.10, over the $5 granted.
- Prices are not published in this repo. $2/$10 per million is what both
  earlier Sonnet cost measurements imply. To stay under $5 even at
  $3/$15, I bought the first 913 positions in seed order (seeds
  5,000,000–5,001,049): **$2.85** in all (60 + 853 calls, no errors, 32
  workers, under two minutes).
- 889 positions load (5 unusable rankings), 2,161 events.
- Store backed up to `cache/llm_store.backup_20261003_sonnet.db`.

The new tool `scripts/tools/eval_listener_accuracy.py` is the headline
test. It reports R² by pick and paired differences from a reference
booster, bootstrapped over boards.

**Expected.** The same order of boosters on Sonnet, with the
association-feature gains shrunk to about a third, as on the Sonnet game
rankings (+0.0034 against +0.0118).

| R², gain over the incumbent [95% CI] | gpt-oss (1,807 positions) | Sonnet (889 positions) | Sonnet / gpt-oss |
|---|---|---|---|
| incumbent, pooled R² | 0.3186 | 0.2955 | |
| conceptnet | +0.0048 [+0.0016, +0.0081] | +0.0031 [−0.0017, +0.0080] | 0.65 |
| assoc | +0.0154 [+0.0113, +0.0194] | +0.0094 [+0.0033, +0.0155] | 0.61 |
| assoc_profile | +0.0218 [+0.0170, +0.0265] | +0.0116 [+0.0037, +0.0193] | 0.53 |
| assoc_profile over assoc | +0.0064 [+0.0040, +0.0089] | +0.0022 [−0.0023, +0.0067] | 0.34 |

By pick, the incumbent → assoc_profile:

| | pick 1 | pick 2 | pick 3 | pick 4+ |
|---|---|---|---|---|
| gpt-oss | 0.556 → 0.583 | 0.228 → 0.245 | 0.091 → 0.116 | 0.015 → 0.023 |
| Sonnet | 0.523 → 0.539 | 0.177 → 0.191 | 0.102 → 0.107 | 0.012 → 0.003 |

**Reading.**
- **The order holds on Sonnet**, and the association features transfer
  better than expected: about 60% of the gpt-oss gain, not a third.
  Generated positions include many bad and off-target clues, where knowing
  what a clue brings to mind helps any guesser. Suite clues are a
  spymaster's best, where what is left is closer to guesser-specific taste.
- **The profile columns are the most gpt-oss-specific part.** Over assoc
  they add +0.006 on gpt-oss and +0.002 on Sonnet, with an interval
  spanning 0. They describe how gpt-oss associates (its lists' vagueness,
  its reverse lists), so this is the expected shape.
- Sonnet's R² is lower throughout (0.30 against 0.32): every booster was
  fitted to gpt-oss.
- Pick 4+ on Sonnet rests on 204 events. The drop there for assoc_profile
  (0.012 → 0.003) is within noise.
- **For the incumbent update:** assoc_profile is the best booster on both
  guessers. Its lead over assoc is only clearly established on gpt-oss.

**Sonnet 5.5 price pilot (same day).** Run on the same first 60 positions,
at medium effort (`anthropic:claude-sonnet-5-5:medium`), $0.18.

- **Tokens:** 217 in and 261 out a call, against Sonnet 5's 215 and 296.
  That is 12% fewer output tokens, so $0.0031 a call at the same per-token
  prices, against $0.0034 in Sonnet 5's pilot. All 1,810 positions would
  cost about $5.50.
- **Rankings** (59 positions ranked by all three guessers):

  | Pair | Same pick 1 | Same first two |
  |---|---|---|
  | Sonnet 5 / 5.5 | 66% | 36% |
  | Sonnet 5 / gpt-oss | 61% | 32% |
  | Sonnet 5.5 / gpt-oss | 54% | 20% |

  On this small sample the two Sonnets agree with each other no more than
  each agrees with gpt-oss. Switching would be a change of guesser, not a
  cheaper copy of the same one, so no set should mix them.

**Every listener on both generated held-out sets.** These come from
`eval_listener_accuracy.py`, plus `score_turn_models.py --sets` for the
pick-index and history models (both bases). Pick 4 here is the same as 4+,
since k ≤ 4. Full output: `cache/training_data/acc_all.log`, `turn44.log`,
`turnassoc.log`.

Single-pick listeners (frozen Plackett–Luce at later picks). Gain over the
incumbent is paired by board:

| Booster | gpt-oss R² | gain | Sonnet R² | pick 1 | 2 | 3 | 4 | gain [95% CI] |
|---|---|---|---|---|---|---|---|---|
| incumbent | 0.3186 | | 0.2955 | 0.523 | 0.177 | 0.102 | 0.012 | |
| 44 features, current recipe | 0.3212 | +0.003 | 0.2950 | 0.522 | 0.181 | 0.098 | 0.006 | −0.001 [−0.005, +0.004] |
| association_listener (count target w0.3) | 0.3196 | +0.001 | 0.2984 | 0.524 | 0.183 | 0.107 | 0.009 | +0.003 [−0.002, +0.008] |
| isa | 0.3231 | +0.005 | 0.2991 | 0.525 | 0.186 | 0.102 | 0.010 | +0.004 [−0.001, +0.008] |
| conceptnet | 0.3235 | +0.005 | 0.2986 | 0.526 | 0.186 | 0.098 | 0.009 | +0.003 [−0.002, +0.008] |
| assoc | 0.3340 | +0.015 | 0.3049 | 0.535 | 0.187 | 0.109 | 0.011 | +0.009 [+0.003, +0.016] |
| assoc + B (clue profile) | 0.3374 | +0.019 | 0.3076 | 0.539 | 0.192 | 0.107 | 0.007 | +0.012 [+0.005, +0.019] |
| assoc + C (reverse assoc) | 0.3366 | +0.018 | 0.3060 | 0.537 | 0.190 | 0.106 | 0.008 | +0.011 [+0.004, +0.017] |
| assoc_profile (B + C) | 0.3404 | +0.022 | 0.3071 | 0.539 | 0.191 | 0.107 | 0.003 | +0.012 [+0.004, +0.019] |

Turn models (picks 2+). Gain over the within-turn model on the same base,
gpt-oss → Sonnet:

| Model | 44 base: gpt-oss / Sonnet R² | gain vs within-turn | assoc base: gpt-oss / Sonnet R² | gain vs within-turn |
|---|---|---|---|---|
| frozen | 0.3212 / 0.2950 | −0.028 / −0.032 | 0.3340 / 0.3049 | −0.025 / −0.031 |
| + per-pick temperatures | 0.3298 / 0.3058 | −0.019 / −0.022 | 0.3413 / 0.3145 | −0.018 / −0.021 |
| within-turn | 0.3491 / 0.3274 | | 0.3590 / 0.3358 | |
| pick index, depth 9 | 0.3356 / 0.3092 | −0.014 / −0.018 | 0.3447 / 0.3161 | −0.014 / −0.020 |
| pick index + history, all sources | 0.3569 / 0.3205 | **+0.008 / −0.007** | 0.3654 / 0.3262 | **+0.006 / −0.010** |

Also: conceptnet + within-turn 0.3512 / 0.3304; joint44 + within-turn
0.3496 / 0.3273.

**Reading.**
- **The within-turn model is the largest single gain in either table**
  (+0.03 pooled, all at picks 2+), and it transfers to Sonnet in full.
- **The history boosters do not transfer.** They beat within-turn on
  gpt-oss (+0.006 to +0.008) and lose to it on Sonnet (−0.007 to −0.010),
  with both intervals clear of 0. What they learn beyond the one linear
  pull term is how gpt-oss continues a turn. The held-out game sets
  (2026-10-01) pointed the same way.
- **On Sonnet only the association-based boosters are clearly ahead of the
  incumbent.** isa, conceptnet, the 44-feature refit and the count-target
  booster are all within ±0.004 with intervals spanning 0.
- B and C each carry about the same share. B (the clue's profile) is a
  little stronger on both guessers, and together they add little on Sonnet
  over either one alone.
- Not scored: assoc_profile + within-turn (no within-turn parameters fitted
  on that booster yet), extra A and ABC (their exploratory columns are not
  in `FEATURE_NAMES`), and the old decoy / oss_recipe / qwen boosters.

**Paired simulation on fresh boards (reply lookahead).** 600 boards (seeds
6,004,000+), sim:assoc guesser, against the incumbent. Paired with
win_prob_listener using V1 and the incumbent booster (`sim_v1_fresh`):

| | win | assassin losses |
|---|---|---|
| win_prob_listener, V1 | 53.7% | 180 |
| **reply_lookahead_listener** (`b307a9fcd833`) | **56.3%** | 154 |

Difference **+2.7 points per game [−0.1, +5.4]**. Boards better 132, worse
108, identical on 360; sign p = 0.14.

- **About as expected:** the upper half of the 0.5–2 point guess, and the
  best simulated result of any decision-rule change (the board V was −0.6
  here).
- **There were 26 fewer assassin losses.** The mechanism is not checked.
  The lookahead does not change how the assassin enters our own turn's
  value, so these come from choosing different clues, not from a new
  penalty.
- **Next:** the gpt-oss suite, paired with `9c304cc348d6`, per the plan
  (simulated games are weak evidence on their own).

**gpt-oss suite (reply lookahead).** holdout_v1_gptoss against the
incumbent, both sides on the incumbent's booster. 92 boards played; 8 were
discarded because gpt-oss would not rank (the first was the clue "fucked":
the clue pool has profanity in it).

| vs learned_listener | win% | boards won both ways | sign p | assassin losses | mean k |
|---|---|---|---|---|---|
| win_prob_listener, V1 (`9c304cc348d6`) | 52.2% (90 shared boards) | 17 vs 14 | | 29 | |
| **reply_lookahead_listener** (`b307a9fcd833`) | **56.0%** | **20 vs 9** | 0.061 | 28 vs 6 | 2.59 vs 2.29 |

Paired with V1 on the 90 boards both played: **+3.9 points per game
[−2.8, +10.6]**. Boards better 20, worse 12, identical on 58; sign p = 0.22.

- **The same direction as the simulation** (+2.7 there), and a similar
  size. Neither is significant alone, but the two tests use different
  guessers and different boards, and both point the same way.
- **The assassin count is V's, not the lookahead's:** 28 against V1's 29,
  both far above the incumbent's 6. win_prob gives bigger numbers (2.59
  against 2.29) and accepts the risk. The lookahead did not add to it.
- **Profanity in the clue pool** is a separate fix: such a clue costs a
  board whenever gpt-oss refuses it, and a human would not want it either.
  Not addressed here.
- Cost: 454 new gpt-oss responses, about $0.05. About $0.13 has been spent
  since last night, of the $0.30.
- **Verdict:** the best decision rule so far on both tests, but not shown
  significant over V1. It costs 0.7–1.1 s a move. It is the natural
  decision rule for the next incumbent, and it should be re-tested once the
  listener booster is swapped in.

## Unparsed LLM rankings are stored as board order (2026-10-03)

**Found while answering Shane's question** (do the LLMs get the number,
and do they rank every word?).

**The prompt.**
- It does give the number: "gave the clue X for k word(s)". That is the
  spymaster's number in games and the generator's k in collected data.
- It asks for ALL the listed words, the unrevealed ones in board order, as
  a JSON array.
- The parser (`LLMGuesser._parse_ranking`) keeps the words the model named,
  in its order, then backfills everything else in board order.

**The checks differ by provider.**
- `OpenAICompatGuesser` rejects and retries a response that names fewer
  than max(k + 2, 3) words.
- `LLMGuesser` (Anthropic) has no such check. A response with no parseable
  answer becomes a complete-looking ranking in board order. It is stored,
  passes `load_positions`' `bad_ranking` test, which only checks that every
  word is present, and is used as data.

**Measured.** Named count = the shortest prefix after which the stored
ranking is exactly the board-order backfill. That is a lower bound, so
"nothing named" is reliable.

| | All stored rankings with a number: nothing named | fewer than k named | Generated held-out plan: nothing named | fewer than k named |
|---|---|---|---|---|
| Sonnet 5, medium | 4.0% of 11,892 | 4.1% | **78 of 913 (8.5%)** | 88 (9.6%) |
| Sonnet 5.5, medium | 15 of 60 (25%) | 25% | 15 of 60 | 15 of 60 |
| gpt-oss, low | 0.24% of 88,183 | 1.3% | 3 of 889 | 19 (2.1%) |

**Likely cause, not yet confirmed:** `max_tokens = 512` with thinking on at
medium effort. Thinking counts against `max_tokens`, so a call that thinks
long ends with no text. The stop reason is not stored, so this is
inferred. The higher rate for Sonnet 5.5 fits a model that thinks
differently.

**What it affects.**
- The Sonnet copy of the generated set has 8.5% of positions whose
  "ranking" is board order. Board order is role-shuffled, so those labels
  are noise. That lowers Sonnet R² for every booster and dilutes the
  gains, so the "about 60% of the gpt-oss gain transfers" figure is
  probably an underestimate.
- **The Sonnet 5.5 pilot numbers are wrong.** A quarter of its rankings
  were board order, so its agreement with Sonnet 5 and gpt-oss (66% and
  54%) is understated. Its 261 output tokens a call is the billed figure
  but includes truncated calls.
- In Sonnet-guessed games, about 4% of guesser turns were board-order
  guesses, for both sides alike.
- gpt-oss is barely affected. Training uses only picks 1..k, which the
  k + 2 check covers.

**Sonnet 5.5 pilot, recomputed on usable rankings only.** These are the 42
positions where all three guessers named at least k words. Pick 1 agrees
79% for Sonnet 5 / 5.5, 71% for Sonnet 5 / gpt-oss and 71% for Sonnet 5.5 /
gpt-oss. The earlier "the two Sonnets agree no more than each does with
gpt-oss" was an artifact of 5.5's board-order rankings, and is withdrawn.
Sonnet 5 also failed on 6 of the 15 positions where 5.5 failed: the same
hard positions push both past the token cap.

**Sonnet 5.5 with thinking off (same day).** The same 60 positions, for
$0.17. This model rejects `thinking: disabled` and names
`{"type": "between_tools"}` as its way to turn thinking off.
`LLMGuesser` now switches to that when the API asks, so older models keep
the request they were measured with.

| | Sonnet 5, medium | Sonnet 5.5, medium | Sonnet 5.5, thinking off |
|---|---|---|---|
| output tokens a call | 296 (pilot) | 261 | 232 (0 thinking) |
| unusable rankings (fewer than k named) | 9.6% of the 913 | 15 of 60 | 7 of 60 |

Pick-1 agreement, on the 40 positions all four answered:

| Pair | Same pick 1 |
|---|---|
| Sonnet 5 / 5.5 medium | 78% |
| Sonnet 5 / 5.5 off | 68% |
| 5.5 medium / 5.5 off | 85% |
| Sonnet 5 / gpt-oss | 72% |
| 5.5 off / gpt-oss | 60% |

**A second cause of unusable rankings: the parser, not the token cap.**
One failed thinking-off call was re-run and inspected (217 output tokens,
stop reason end_turn). The model put "Pen" in its array (fountain pen: not
on the board), noticed, and wrote "Correction..." followed by two more
arrays. `_parse_ranking`'s greedy `\[.*\]` spans from the first `[` to the
last `]`, which is not valid JSON, so the whole answer was discarded and
board order stored. The last array was the right answer.

- These self-correction loops also explain the token count. A clean answer
  is about 40 tokens (one test call: 38).
- How many of Sonnet 5's failures are this rather than the token cap is
  unknown, since neither the text nor the stop reason is stored. Both
  causes are possible.

**Sonnet 5.5 cap probe (same day).** The 15 positions where 5.5 at medium
effort gave unusable rankings were re-asked at `max_tokens = 4096`, directly
and bypassing the store, for about $0.08. Raw results are in
`cache/training_data/sonnet55_cap_probe.json`.

- **All 15 answered usably**, every word named, stop reason `end_turn`.
- **Output was 99–652 tokens a call, with 0 thinking tokens on every one.**
  At medium effort the model chose not to use thinking blocks and reasoned
  in the visible text instead. "opposed" for 3: a paragraph about "anti-",
  "con" and opposite pairs, then the JSON array. At 512 the cap cut that off
  before the array, so the parser found nothing.
- One more answer (istanbul) repeated the "Turkey isn't in the list,
  corrected answer" self-correction. Taking the last array that parses is
  enough to handle it.
- So the token cap and the parser explain the 5.5 failures between them,
  and neither is the model's skill.

**Cap chosen: 2,048.** That is three times the longest seen. A call costs
what it generates, so the cap only bounds a runaway answer, at about $0.02.

## The Sonnet 5.5 generated held-out set (2026-10-03)

**Built** after the guesser fix (`LLMGuesser` retries unusable answers and
then raises, `max_tokens` 2048, last-array parsing).

- All 1,810 planned positions were ranked by `claude-sonnet-5-5` at medium
  effort: 1,749 bought here, 60 from the pilot (15 of them replaced by the
  cap-probe answers). One was refused: 5 words, 4 named.
- 2 retries, 0 answers cut off by the cap, **$5.36**.
- 1,761 positions load (4,378 events). Backup:
  `cache/llm_store.backup_20261003_sonnet55.db`.
- Anthropic spend today: about $8.65 of the $15 granted.

Every model on it. Single-pick boosters (gain over the incumbent, paired by
board):

| Booster | R² | pick 1 | 2 | 3 | 4 | gain [95% CI] |
|---|---|---|---|---|---|---|
| incumbent | 0.3205 | 0.549 | 0.201 | 0.139 | 0.058 | |
| 44 features, current recipe | 0.3229 | 0.548 | 0.206 | 0.143 | 0.064 | +0.002 [−0.001, +0.005] |
| association_listener (count target) | 0.3230 | 0.548 | 0.206 | 0.141 | 0.068 | +0.002 [−0.001, +0.006] |
| isa | 0.3240 | 0.549 | 0.207 | 0.145 | 0.062 | +0.004 [+0.001, +0.007] |
| conceptnet | 0.3240 | 0.551 | 0.205 | 0.143 | 0.061 | +0.004 [+0.000, +0.007] |
| assoc | 0.3293 | 0.558 | 0.210 | 0.147 | 0.068 | +0.009 [+0.005, +0.013] |
| assoc + B | 0.3306 | 0.560 | 0.212 | 0.146 | 0.065 | +0.010 [+0.005, +0.015] |
| assoc + C | 0.3305 | 0.558 | 0.211 | 0.150 | 0.068 | +0.010 [+0.006, +0.015] |
| assoc_profile | 0.3309 | 0.560 | 0.212 | 0.149 | 0.065 | +0.010 [+0.006, +0.015] |

Turn models (`score_turn_models.py`); the gain is over within-turn on the
same base:

| Model | R² | pick 1 | 2 | 3 | 4 | gain [95% CI] |
|---|---|---|---|---|---|---|
| 44 + temperatures | 0.3295 | 0.548 | 0.213 | 0.154 | 0.089 | −0.020 |
| 44 + within-turn | 0.3492 | 0.548 | 0.241 | 0.192 | 0.132 | |
| 44 pick index, depth 9 | 0.3331 | 0.549 | 0.218 | 0.162 | 0.090 | −0.016 |
| **44 pick index + history, embeddings** | **0.3540** | 0.549 | 0.245 | 0.204 | 0.142 | **+0.005 [+0.001, +0.008]** |
| 44 pick index + history, all sources | 0.3532 | 0.548 | 0.244 | 0.203 | 0.142 | +0.004 [+0.000, +0.008] |
| conceptnet + within-turn | 0.3505 | 0.551 | 0.241 | 0.191 | 0.132 | |
| assoc + within-turn | 0.3546 | 0.558 | 0.244 | 0.194 | 0.133 | |
| assoc pick index, depth 9 | 0.3374 | 0.557 | 0.220 | 0.163 | 0.093 | −0.017 |
| **assoc pick index + history, embeddings** | **0.3573** | 0.557 | 0.245 | 0.203 | 0.142 | +0.003 [−0.001, +0.006] |
| assoc pick index + history, all sources | 0.3571 | 0.556 | 0.246 | 0.202 | 0.144 | +0.003 [−0.001, +0.006] |

**Reading.**
- **Correction: the history boosters do transfer, partly.** On the
  Sonnet 5 set they lost to within-turn (−0.007 to −0.010), and I read that
  as "they learn gpt-oss's quirks". On this clean set they win: +0.005 on
  the 44 base (interval clear of 0), +0.003 on the assoc base (spanning 0).
  That is about half to two-thirds of their gpt-oss gain. The Sonnet 5
  loss was most likely the 8.5% of board-order rankings in that set. Board
  order is noise at every pick, and the flexible history model is the one
  that noise hurts most. The "does not transfer" reading is withdrawn.
- **The best model by accuracy is the assoc pick index + history booster**
  (0.3573 on Sonnet 5.5, 0.3654 on gpt-oss). It is just ahead of assoc +
  within-turn (0.3546, 0.3590). It cannot play cheaply: its features
  depend on the words already picked, so the reward needs the booster for
  every picked set, about 130 runs per clue at k ≤ 4.
- **The association features transfer at about 57%** (+0.009 here against
  +0.015 on gpt-oss), close to the Sonnet 5 estimate. The profile columns
  add only +0.002 over assoc.
- Sonnet 5.5's later picks are much more predictable than Sonnet 5's
  (within-turn pick 4: 0.13 against 0.10).

**Training R² beside held-out R²** (`eval_listener_accuracy.py --sets
train`, `score_turn_models.py --sets train`). Train is in-sample for every
booster. The incumbent was refitted on train and val together; the others
were fitted on train and early-stopped on val.

| Model | train | gpt-oss held-out | Sonnet 5.5 held-out | gap (train − Sonnet 5.5) |
|---|---|---|---|---|
| incumbent | 0.4364 | 0.3186 | 0.3205 | 0.116 |
| assoc | 0.5057 | 0.3340 | 0.3293 | 0.176 |
| assoc_profile | 0.5331 | 0.3404 | 0.3309 | 0.202 |
| 44 + within-turn | 0.5108 | 0.3491 | 0.3492 | 0.162 |
| 44 pick index + history, embeddings | 0.5509 | 0.3562 | 0.3540 | 0.197 |
| 44 pick index + history, all sources | 0.5630 | 0.3569 | 0.3532 | 0.210 |
| assoc + within-turn | 0.5058 | 0.3590 | 0.3546 | 0.151 |
| assoc pick index + history, embeddings | 0.5667 | 0.3655 | 0.3573 | 0.209 |
| assoc pick index + history, all sources | 0.5737 | 0.3654 | 0.3571 | 0.217 |

- **The more flexible the model, the bigger the gap**, but the held-out
  order still follows the training order, except where noted below. The
  extra fit is partly real.
- **All sources against embeddings:** +0.007 to +0.012 more in training,
  nothing more held out. That is the one clear case of pure memorisation.
- **Within-turn adds nothing in sample** (assoc 0.5057 frozen against 0.5058),
  yet +0.025 held out. In sample, the booster's sharp later picks are
  right because it memorised those boards. On new boards they are
  overconfident, and the within-turn flattening corrects that.
- Most of each gap is new boards, not new words: gpt-oss `new boards`
  (training words) scores only about 0.02 above the held-out set
  (2026-10-01).

**The full table: R² by pick on training and on the two held-out copies.**
Train is in-sample. Held-out is the generated held-out-words set.

| Model | Set | pooled | pick 1 | pick 2 | pick 3 | pick 4 |
|---|---|---|---|---|---|---|
| incumbent | train | 0.436 | 0.657 | 0.357 | 0.222 | 0.148 |
| | held-out, gpt-oss | 0.319 | 0.556 | 0.228 | 0.091 | 0.015 |
| | held-out, Sonnet 5.5 | 0.321 | 0.549 | 0.201 | 0.139 | 0.058 |
| assoc | train | 0.506 | 0.716 | 0.440 | 0.296 | 0.212 |
| | held-out, gpt-oss | 0.334 | 0.577 | 0.238 | 0.109 | 0.018 |
| | held-out, Sonnet 5.5 | 0.329 | 0.558 | 0.210 | 0.147 | 0.068 |
| assoc_profile | train | 0.533 | 0.739 | 0.472 | 0.327 | 0.237 |
| | held-out, gpt-oss | 0.340 | 0.583 | 0.245 | 0.116 | 0.023 |
| | held-out, Sonnet 5.5 | 0.331 | 0.560 | 0.212 | 0.149 | 0.065 |
| 44 + within-turn | train | 0.511 | 0.717 | 0.453 | 0.300 | 0.212 |
| | held-out, gpt-oss | 0.349 | 0.559 | 0.263 | 0.151 | 0.093 |
| | held-out, Sonnet 5.5 | 0.349 | 0.548 | 0.241 | 0.192 | 0.132 |
| 44 pick index + history (embeddings) | train | 0.551 | 0.734 | 0.517 | 0.351 | 0.257 |
| | held-out, gpt-oss | 0.356 | 0.560 | 0.270 | 0.168 | 0.110 |
| | held-out, Sonnet 5.5 | 0.354 | 0.549 | 0.245 | 0.204 | 0.142 |
| assoc + within-turn | train | 0.506 | 0.716 | 0.445 | 0.291 | 0.206 |
| | held-out, gpt-oss | 0.359 | 0.577 | 0.269 | 0.155 | 0.092 |
| | held-out, Sonnet 5.5 | 0.355 | 0.558 | 0.244 | 0.194 | 0.133 |
| assoc pick index + history (embeddings) | train | 0.567 | 0.751 | 0.535 | 0.363 | 0.266 |
| | held-out, gpt-oss | 0.366 | 0.576 | 0.277 | 0.170 | 0.110 |
| | held-out, Sonnet 5.5 | 0.357 | 0.557 | 0.245 | 0.203 | 0.142 |

- **The frozen boosters collapse at later picks off the training boards.**
  At pick 4 the incumbent has 0.148 in training and 0.015 on gpt-oss
  held-out. The within-turn and history models keep 0.09–0.14 there, while
  their training pick 4 is no higher than the frozen boosters'. Training
  R² cannot show this. The held-out set exists for exactly this reason.
- **Pick 1 loses about 0.10–0.19 from training to held-out for every
  model**, the least for the incumbent. Most of that is new boards: it
  appears on training-vocabulary new boards too.
- **Sonnet 5.5's later picks are easier to predict than gpt-oss's**
  (pick 3–4) and its first pick slightly harder.

## Per-pick temperatures fitted on gpt-oss val, scored on Sonnet 5.5 (2026-10-03)

**Question (Shane).** How much does Sonnet 5.5 R² improve if every model
gets one temperature per pick (1, 2, 3, 4+), fitted only on gpt-oss data?
`score_turn_models.py --val-temperatures` fits them by maximum likelihood on
val, which every booster saw only for early stopping. Each model's whole
logit at pick j is multiplied by c_j. Unlike the older "+ temperatures"
row, pick 1 is free too.

Fitted temperatures (1/c, picks 1 / 2 / 3 / 4+):

| Model | 44 base | assoc base |
|---|---|---|
| frozen | 0.97 / 1.10 / 1.27 / 1.44 | 0.97 / 1.09 / 1.25 / 1.42 |
| within-turn | 0.97 / 1.00 / 1.00 / 1.00 | same |
| pick index, depth 9 | 1.04 / 1.07 / 1.07 / 1.05 | 1.04 / 1.06 / 1.07 / 1.05 |
| pick index + history, embeddings | 1.03 / 1.03 / 1.00 / 1.02 | 1.04 / 1.04 / 1.02 / 1.03 |

Sonnet 5.5 R², before → after:

| Model | 44 base | assoc base |
|---|---|---|
| frozen | 0.3229 → 0.3292 | 0.3293 → 0.3347 |
| within-turn | 0.3492 → 0.3488 | 0.3546 → 0.3542 |
| pick index, depth 9 | 0.3331 → 0.3354 | 0.3374 → 0.3398 |
| pick index + history, embeddings | 0.3540 → 0.3550 | **0.3573 → 0.3589** |
| pick index + history, all sources | 0.3532 → 0.3545 | 0.3571 → 0.3588 |

- **Almost nothing to gain: +0.001 to +0.002 for the best models.** The
  frozen boosters gain +0.005 to +0.006, the same as the old post-hoc
  temperatures they reproduce.
- **The pick-index models already learn their own per-pick sharpness**
  (Shane's point). Their val temperatures are 1.02–1.17, against the
  frozen boosters' 1.09–1.44.
- Pick 1 is calibrated on val (0.97–1.04). Freeing it slightly hurts
  held-out pick 1 for the frozen and within-turn models (0.5478 → 0.5471).
  The pick-1 drop from training to held-out is not an overconfidence that
  val, on training vocabulary, can see.
- Best on Sonnet 5.5 so far: **assoc pick index + history (embeddings) + val
  temperatures, 0.3589.**

## Progress notebook: every model since 2026-09-25 on one test (2026-10-03)

**Why.** For the professor meeting. Shane asked that the results be
consistent across everything tried: the same eval set, the same guesser and
the same opponent. Earlier numbers were spread over several sets, suites and
opponents.

**What.**
- `scripts/tools/report_listener_accuracy.py`: every listener model on train,
  Sonnet 5.5 and gpt-oss generated held-out sets, by pick, with the paired
  difference from the incumbent. Written to `cache/report/listener_accuracy.csv`.
- `scripts/tools/report_win_rates.py`: the 21 challengers on the gpt-oss
  suite against the incumbent. Reports their own boards, the 49 common boards,
  and the paired difference from a reference row. Written to
  `cache/report/win_rates.csv`.
- `notebooks/progress_since_0925.ipynb` renders both.

**New games.** The three clue policies had never been played on the gpt-oss
suite. They were played for this, with one retry pass for refused boards:
2,323 gpt-oss calls in all, about $0.16 of the $2 DeepInfra grant.

| Policy | win% | boards won both ways |
|---|---|---|
| imitation_policy | 38.8% | 6 vs 26 (p = 0.001) |
| gptoss_reward_policy | 43.8% | 10 vs 21 (p = 0.071) |
| win_actor_critic | 46.7% | 17 vs 23 (p = 0.43) |

**New accuracy numbers.** The neural correction (residual, no attention, 3
seeds) on Sonnet 5.5 scores 0.3222–0.3273. That is −0.001 to +0.004 over its
base, the 44 recipe at 0.3229. On gpt-oss's copy of the same positions it is
+0.013 to +0.014. Expected: a small transferable gain, like the
association features. Found: most of what it learned is specific to gpt-oss.

**Training R² gap, split** (assoc booster): train 0.506, val 0.371,
held-out words on gpt-oss 0.334, held-out words on Sonnet 5.5 0.329. Most of
the gap is in-sample fit, which also depends on the number of trees: the
incumbent has 380 trees and scores 0.436 on train, the 44 recipe has 2,590
and scores 0.512. Their eval R² is the same.

**Corrections to earlier tables.**
- score_turn_models' "pick 4" was exactly 4; the report uses 4+.
- Win rates here are on each challenger's own boards against the incumbent.
  A few differ by about 1 point from the version docs, which used the boards
  shared with a paired run.

## pick_index_lookahead_listener (2026-10-03)

**Idea (Shane).** Combine the best pieces: the assoc booster, the
pick-index model of later picks (no post-hoc score changes), and the
one-turn reply lookahead.

**Structure.** The pick-index booster needs a score vector per pick and per
number: 10 booster runs per clue instead of 1. Two options:
- (A) Pick index only for the top 8 clues of the frozen search.
- (B) Pick index across the whole shortlist.

Before building, a check (scratch script, 100 mid-game positions from the
sim_v1 games, training boards):

| Check | Result |
|---|---|
| A picks the same clue and number as B | 99 of 100 |
| P(win) lost by A | 0.0008 at most |
| B's choice is the frozen search's top clue | 67% |
| B's choice is within the frozen top 3 / 8 / 20 | 93% / 99% / 100% |

B costs about 2.7 s per move and A about +0.2 s, so A was built.

**Built.**
- `codenames/spymasters/pick_index_lookahead_listener.py`: a subclass of
  reply_lookahead_listener. `pick_turn_outcomes` is turn_outcomes with a
  score row per pick (tested: it equals the frozen enumeration when the rows
  are equal, and is exact on a hand-worked case).
- The offset table was rebuilt under the new turn model
  (`build_reply_offset.py --spymaster pick_index_lookahead_listener`; 300
  positions, 92k outcomes). It is within 0.004 of the old table on average
  (0.014 at most) over the cells with 100+ outcomes.
- Added to the play server. It runs without the k=1 tiebreak, which is tuned
  in net words, and the compare page shows its value as P(win).

**Suite** (gpt-oss, against the incumbent):

| Model | win% | boards won both ways | sign p |
|---|---|---|---|
| reply lookahead, assoc booster (the reference, new) | 56.0% | 25 vs 14 | 0.11 |
| pick_index_lookahead_listener | 57.6% | 27 vs 13 | 0.038 |

Paired differences:
- pick index over the reference: +2.4 points [−4.7, +9.4];
- against plain win_prob on the assoc booster: +0.0 [−7.1, +7.1].

**Expected:** the best spymaster so far, since each piece was the best on its
own measure. **Found:** it is significant against the incumbent, but it ties
win_prob with the same booster. The lookahead points slightly down on the
assoc booster (−2.8 [−10.0, +3.9]), where it pointed up on the incumbent's
booster (+3.9). The mean number given is unchanged (2.52 against 2.53).
New gpt-oss calls: 790, about $0.06.

The two lookahead rows were added to `scripts/tools/report_win_rates.py`.
With them, the common-boards set shrinks from 49 to 44, so the notebook's
committed outputs (49 boards) were left as they were. Re-executing it would
change its common column.

## Relatedness labels: a listener that can end its turn (2026-10-04)

**Why.** Playing pick_index_lookahead_listener, the user found its clues
confusing for a human: "obscure 4" for Alien, Triangle, Spot, Sound. The
listener knew the later words were weak. The objective made them worth it
anyway: every listener so far was distilled from full rankings, and the turn
model has the guesser keep picking until the number or a wrong word. After
the real targets, a clue for 4 buys near-random guesses, and with a third of
the board ours, those are often worth taking. A human stops when the clue
points at nothing else, and those guesses do not exist. We had been
optimising listener R² on data that has no stop in it.

**The question** (codenames/relatedness.py, the user's design with three
refinements they accepted):
- The clue and the board, without the number. gpt-oss sorts the words into
  "guess" (the clue clearly points at it), "stretch" (still worth a 2nd or
  3rd guess) and the rest, each group in board order, not ranked.
- Two graded levels instead of one set, so how aggressive "related" is can
  be chosen afterwards (guess, or guess + stretch) without buying again.
- Order within a set comes from gpt-oss's stored ranking of the same
  position, not a second prompt.
- No arena guesser. Evaluation is the user playing against it; a Sonnet
  check can come later.

**Pilots** (the same 200 generated training positions):

| Prompt | guess + stretch, mean words | sets of 6+ |
|---|---|---|
| graded-v1 | 5.8 | 44% |
| graded-v2 (stretch: "a link a reasonable player would see and accept") | 3.8 | 24% |

v1's stretch took any loose association ("sexual" -> Shadow, Figure, Force,
Parachute, ...). v2's stretch averages 2.0 words. Labels vary between runs
of the same prompt, as the rankings do.

**Collection.** graded-v2 on every generated training position: 18,543 to
buy, capped at 19,000 calls, about 2 h at 2.4/s with 32 workers. Only the
training positions, as the user asked; validation is a board-seed split of
those.

## stop_listener (2026-10-04)

**The listener** (scripts/pipeline/train_stop_listener.py): the pick-index
idea with a STOP row.
- One choice event per pick. Pick j targets the j-th word of the label set,
  in gpt-oss's ranking order. The pick after the last targets STOP. Depth 9,
  equal weights.
- Word rows: the assoc profile booster's columns minus `k` (the labels never
  saw a number), plus the pick number and is_stop = 0.
- The STOP row: only the clue-level columns (candidate count, peak and lead
  of the top word, the clue's association profile), plus the pick number and
  is_stop = 1; the rest are missing. Softmax over the rows then gives STOP an
  absolute level against the words, which the ranking data never had.

**The spymaster** (codenames/spymasters/stop_listener.py): win_prob_listener's
frozen search picks the 200-clue shortlist. Then every clue is re-valued
under the STOP listener at every number: P(win) after the turn, exact over
the own words found (`turn_values`), with STOP ending the turn like a
neutral word. Tested to equal pick_index_lookahead's enumeration when STOP
has no mass. About 1.5 s per clue. It is on the play server ("Stop
listener"); PASS in the explanation is pick 1's P(STOP).

**Trial** on the first 1,324 labels (fit 1,126, val 198 positions; trial
model only, to be replaced by the full one):

| | R² | pick 1 | 2 | 3 | 4 | P(STOP) when it stopped / continued |
|---|---|---|---|---|---|---|
| fit | 0.476 | 0.690 | 0.481 | 0.408 | 0.389 | 0.39 / 0.16 |
| val | 0.271 | 0.560 | 0.269 | 0.197 | 0.103 | 0.35 / 0.18 |

**Expected:** smaller, more human numbers. **Found (trial model):** 26 of 30
boards still get a 4. On the chosen clues P(STOP) is 0.02 to 0.09 even at
pick 4, and P(win) still rises with the number (paramount: 0.36, 0.42, 0.47,
0.48). Two reasons, the second one structural:
- the search picks the clues whose guess + stretch sets are largest;
- the number is only a cap here (the listener never sees it), so a larger
  number only adds turns where the guesser has already chosen to continue.
  It is nearly free, and a human reading "4" will chase 4 words, which this
  model assumes they do not.

**The number, changed** (the user chose option B over "the smallest number
within 0.01 of the best"). That option would have kept 4 on about 6 of the
8 clues inspected: going from 3 to 4 gained 0.007 to 0.026 in P(win). Now
the number is set first, as what the clue points at: the expected count of
own words the guesser picks before STOP, with a wrong pick not ending the
count, rounded, in [1, 4]. It is simulated, 1,000 runs with a fixed seed
(sd about 0.07 on the count). Each clue is then valued at its own number,
and the best P(win) is played. The play page shows the unrounded count.

Trial model, 30 boards: numbers 3 on 15 and 4 on 15 (was 4 on 26). The
counts are still 2.9 to 4.6 on the chosen clues: this listener rarely stops
on the clues the search likes. Whether that is the guess + stretch set or
the small training set is for the full model. 2.5 s per clue (the count
needs 9 picks of booster rows, against 4 before).

**Full collection.** 18,544 calls, 0 errors, 34 unknown names; 305 input
and 345 output tokens per call. Spend: $1.30 at the ranking prompt's
measured cost per call, or about $1.67 at the cruder $0.09 per 1,000. Every
one of the 18,687 generated training positions is labelled.

| Set | mean words | 0 | 1 | 2 | 3 | 4 | 5 | 6+ |
|---|---|---|---|---|---|---|---|---|
| guess | 1.84 | 10% | 40% | 21% | 19% | 7% | 2% | 1% |
| guess + stretch | 3.96 | 5% | 15% | 13% | 15% | 15% | 13% | 25% |

**The two STOP listeners** (fit 15,885, val 2,802 positions, split by board seed):

| Label set | trees | val R² | pick 1 | 2 | 3 | 4 | val P(STOP) when it stopped / continued |
|---|---|---|---|---|---|---|---|
| guess + stretch (`listener_gbt_stop.txt`) | 3,756 | 0.296 | 0.595 | 0.310 | 0.199 | 0.155 | 0.33 / 0.15 |
| guess (`listener_gbt_stop_guess.txt`) | 2,394 | 0.481 | 0.603 | 0.430 | 0.334 | 0.493 | 0.56 / 0.24 |

The R² are not comparable across the two rows: the events differ (the
strict set ends sooner, so more of its events are STOP, which the clue-level
row predicts well).

**On 30 boards** (the spymaster with each listener):

| Listener | numbers | mean | points at, on the chosen clues |
|---|---|---|---|
| guess + stretch | 3 on 7, 4 on 23 | 3.77 | 3.0 to 4.5 |
| guess | 2 on 15, 3 on 14, 4 on 1 | 2.53 | 1.9 to 3.2 |

For example "laws 3" (Police, Bill, Code), "drake 2" (Duck, Dragon),
"veterinary 2" (Dog, Lab). The strict listener gives the numbers a human
would. Both are on the play server ("Stop listener" and "Stop listener,
strict"); about 3 to 4 s per clue. The user judges by playing.

## stop_net_words_listener (2026-10-04)

The user asked for the two stop listeners with the old reward: expected net
words (+1 own, −0.2 neutral, −1 opponent, −10 assassin, 0 for STOP) instead
of P(win). Built as a subclass that only replaces the turn's value
(`turn_net_words`, exact, tested on a hand-worked case). The shortlist,
the STOP listener and the number rule are stop_listener's, and the k=1
tiebreak stays off. The play server shows the value as net words: the
spymaster now says which unit its value is in (`value_kind`).

**Expected:** with the number fixed by what the clue points at, the
objective only changes which clue wins, so the numbers should barely move.
**Found** (30 boards): guess + stretch averages 3.53 (P(win): 3.77), with
2 on 3, 3 on 8, 4 on 19. Guess averages 2.50 (2.53). The first boards'
clues are mostly the same as under P(win). Both are on the play server:
"Stop listener (net words)" and "Stop listener, strict (net words)".

## Demo bundle: the repo's layout (2026-10-06)

`scripts/tools/make_demo_bundle.py` now ships the four stop listeners (8
more cache files) and lays the bundle out like the repo (`codenames/`,
`scripts/tools/`, `cache/`), so the same zip also unpacks into a clone. Its
own files are named so as not to clash (DEMO.md, requirements-demo.txt,
start.sh, start.bat) and are gitignored. It is built inside the project now,
at `cache/codenames-demo.zip` (418 MB; 27 cache files, 545 MB unpacked),
not in the home folder. Checked both ways with the project's environment: unpacked
alone and into a fresh clone (git status clean), the play server loads its
own copy of the code and offers all four stop listeners. Not checked:
start.sh's fresh install of the requirements (a large torch download).

## overpromise_listener (2026-10-06)

**The question.** The user pointed out that the less strict stop listener's
mean number (3.77 on 30 opening boards) is well above the incumbent's (2.93
on the same boards; pick_index_lookahead 3.47), when a listener that can
pass should be more conservative, not less. They proposed penalising
passing: free for the game state, but a sign the clue was not good.

**My explanation then:** in the incumbent's model the guesser never stops,
so a large number forces guesses past the clue's real words, and that risk
is the only brake. With STOP the brake is gone. Built option B of two: λ
per promised word not attempted (k − j at a STOP after j picks), with the
number chosen by the objective again. Option A, a flat λ per early stop,
would charge stopping after 1 of 4 the same as after 3 of 4.

**Sweep** (30 opening boards, number by expected net words minus the cost):

| STOP listener | λ = 0 | 0.25 | 0.5 | 1 |
|---|---|---|---|---|
| guess + stretch | 3.13 | 3.03 | 3.00 | 2.97 |
| guess | 3.10 | 2.63 | 2.57 | 2.27 |

**Expected:** a large λ effect on both. **Found:**
- λ = 0 already gives 3.13 for guess + stretch, against 3.53 for
  stop_net_words_listener with the same objective and listener. So the high
  numbers came mostly from stop_listener's number rule (the rounded count of
  what the clue points at, misses not ending the count), and from the
  P(win) objective (3.77), not from STOP making the number free under net
  words. That corrects the explanation above: under net words, a guesser
  that rarely stops still walks into bad words, and that is still a brake.
- The penalty barely moves guess + stretch (3.13 to 2.97), because that
  guesser rarely stops, so there is little to charge.
- The strict listener stops often, so λ has an effect: 3.10, then 2.63 at
  0.25 and 2.27 at 1 (no 4s).

Example (strict, λ = 0.5): cooking 3 (Pan, Fire, Chocolate), branch 2 (Bank,
Trunk), laws 3 (Police, Bill, Code), drake 2 (Duck, Dragon), electric 3
(Switch, Fence, Field). Three entries are on the play server and in the demo
bundle: λ 0.5 for both listeners, and λ 1 strict.

## The demo bundle reaches the laptop through a private release (2026-10-06)

Files sent into the conversation are capped at 30 MiB, and the bundle is
418 MB. The user chose a release on a new PRIVATE repo,
shanelee2027/codenames-demo (`make_demo_bundle.py --publish`; tag `demo`,
the zip replaced on each publish, the notes naming the commit). Not a
release on CodenamesAI: that repo is public, and the bundle holds data built
from SWOW and other association sources whose licences may not allow
redistribution. `--publish` refuses to upload if the repo is not private.

## assoc_profile_listener on the play server (2026-10-06)

The user asked for the best single-score booster with the incumbent's
expected-reward objective. That model already existed (assoc_profile_listener:
the assoc profile booster, R² 0.331 on the Sonnet 5.5 set against 0.321 for
the incumbent; expected net words, a guesser that never stops) but was not on
the play server. Added as "Association-profile listener"; the demo bundle
already held its files. On the 30 opening boards: 2 on 8, 3 on 11, 4 on 11,
mean 3.10 (the incumbent 2.93).

The demo bundle's file list still lacks the boosters of several older menu
entries (e.g. the association-feature listener), so those are hidden on the
laptop. Left as is: the user chose to add only this one.

## Compare page deals ahead (2026-10-06)

At the user's request, /compare now keeps up to 3 boards ready for the pair
of models last dealt, computed in a background thread while the user reads
(`CompareStudy.PREFETCH`). Server-side rather than in the page, so a board's
time-to-vote clock (t_shown) starts when it is shown, not when it was
computed, and no abandoned tokens pile up. Changing either model or the blind
setting drops the queue. Checked: the first deal 4.2 s; after 20 s of reading
3 were ready, and the next three deals took 0.0 s; switching pairs computed
afresh. The prefetch shares the engine's one lock, so a game on the play page
at the same time can wait up to one board's computation.

## profile_temperature_listener (2026-10-06)

The user wanted the best GBT with the expected-reward objective, but not pick
index, which needs a booster run per pick. Per-pick temperatures had given
the assoc booster +0.006 R² (0.329 to 0.335) at no cost in speed, and every
base gained about the same, so the assoc profile booster (0.331) was
**expected** to reach about 0.337.

- Fitted τ for picks 2 / 3 / 4+ on gpt-oss val:
  `train_sequential_listener.py --booster cache/listener_gbt_assoc_profile.txt
  --arm temperature`. It now appends the profile columns
  (`with_all_columns`) to positions cached before they existed, as the
  report does. Result: 1.09 / 1.26 / 1.41 (assoc: 1.09 / 1.25 / 1.42).
- `report_listener_accuracy.py` gained two rows (profile frozen, profile +
  temperatures). The rerun (8 minutes) left all 81 existing rows identical.

**Found:** R² 0.3372 [0.320, 0.353] on the Sonnet 5.5 set, +0.017 [+0.012,
+0.021] over the incumbent: level with the assoc pick-index booster
(0.3374), at single-score speed. Picks 2 / 3 / 4: 0.219 / 0.159 / 0.089
(profile frozen: 0.212 / 0.149 / 0.064). On 30 opening boards, mean number
2.73 (2 on 13, 3 on 12, 4 on 5) against 3.10 without temperatures; 1.0 s
per clue.

## overpromise_listener's λ on 400 positions (2026-10-06)

The user found the 30-opening-board comparison of λ 0.5 and 1 (less strict
STOP listener) too thin. `scripts/tools/sweep_promise_cost.py`: the cost is
linear in λ (value = A − λB: A expected net words, B expected promised words
stopped short of), so one search per position gives the clue at every λ,
through the model's own final selection; checked equal to the spymaster's
choice on the first 5 positions. 400 compare-page positions (deal_position,
0-8 cards revealed, seed 0), ~2.6 s each.

| λ | mean k | k=2 | k=3 | k=4 | net words | shortfall | differs from 0.5 |
|---|---|---|---|---|---|---|---|
| 0 | 2.95 | 30% | 42% | 27% | 2.040 | 0.123 | 21% |
| 0.25 | 2.85 | 35% | 43% | 21% | 2.037 | 0.102 | 11% |
| 0.5 | 2.74 | 41% | 42% | 17% | 2.030 | 0.083 | — |
| 0.75 | 2.67 | 44% | 42% | 13% | 2.023 | 0.072 | 8% |
| 1 | 2.61 | 47% | 42% | 10% | 2.017 | 0.065 | 13% |
| 1.5 | 2.53 | 51% | 41% | 6% | 2.002 | 0.053 | 22% |
| 2 | 2.47 | 55% | 39% | 5% | 1.990 | 0.046 | 29% |

(k=1 is 1-2% throughout.) Net words and shortfall are the model's own
expectations for the clue it chose.

**Expected:** from the 30 opening boards, almost no difference between 0.5
and 1. **Found:** 53 of 400 positions (13%) differ; 20 of those keep the clue
and lower the number. 4s fall from 17% to 10%. By the model's own estimate,
λ 1 gives up 0.013 net words per turn (0.6%) to cut the expected shortfall by
22%. The changed clues are mostly the dropped weak 4th word or a tighter
2-word clue: brakes 4 (Lock, Train, Sound, Plate) to depot 2 (Train, Stock);
device 4 (Screen, Drill, Plot, Shoe) to film 2 (Screen, Plot); structure 4 to
structure 3 (dropping Trunk). Opening boards (9 own words) differed less than
mid-game ones. Results: cache/report/promise_cost_sweep_listener_gbt_stop.json.

## Clue history probe: does gpt-oss catch up on a missed clue? (2026-10-06)

**Question** (the user's): human guessers usually guess a word missed on an
earlier clue on a later turn. Can gpt-oss, if told the earlier clue?
Capability only, no model design. Our arena guesser cannot by construction:
each call sees only the board and the current clue.

**Test** (`scripts/tools/probe_clue_history.py`): positions from the
recorded games, a team's turn right after its own previous clue came up
short, one per game. The leftover word L: the previous clue re-ranked by
gpt-oss over the current board, the team's top word, kept when ranked 1st or
2nd overall (300 kept of 600 tried). Four rankings of the current clue: none
(the arena prompt), history (the previous clue, its number, the guesses),
history + hint ("a word your spymaster meant for an earlier clue may still be
on the board"), placebo (another game's previous clue). 1,453 calls (~$0.12;
the standard-prompt ones partly cached), 298 positions complete. Backup:
cache/backups/llm_store_2026-10-06_pre_history_probe.db.

| condition | L in top k+1 | L first | L mean rank | own found (k+1 guesses) |
|---|---|---|---|---|
| none | 53.0% | 31.2% | 5.52 | 1.90 |
| history | 51.7% | 31.9% | 5.75 | 1.87 |
| history + hint | 53.7% | 32.9% | 5.46 | 1.88 |
| placebo | 51.7% | 29.2% | 5.64 | 1.78 |

Paired against none, L entered / left the top k+1: history 10 / 14, history
+ hint 10 / 8, placebo 10 / 14.

**Expected:** history to move L up, more with the hint. **Found:** no effect.
History and placebo are indistinguishable (the same 10 / 14), and the hint
adds +0.7 points. The moves are call-to-call noise.

Caveats:
- The prompt still asks to rank words "for this clue", and does not say the
  guesser may spend its extra (k+1) guess on an earlier clue. A turn-level
  prompt ("you may guess up to k+1 words; which, in order?") is the fairer
  test of capability, and is not run.
- L is in the top k+1 on 53% of positions without any history: often the
  spymaster repeats or rephrases the earlier clue ("tongue" 4, then "tongue"
  3; "bankruptcy" twice; "nintendo" twice), so the current clue already
  points at L.
- reasoning_effort=low, as in the arena.

## Professor notebook: seven selected results (2026-10-07)

`notebooks/selected_results_1007.ipynb` (built by
`scripts/tools/build_selected_results_notebook.py`, then executed with
nbconvert). Sections in the user's order:
1. incumbent vs the Sonnet 5 spymaster;
2. prompt phrasings;
3. association features;
4. the RL policies (brief);
5. the pick-index listener;
6. per-pick temperatures;
7. V(a, b) against the board-reading V.

It makes no API calls. Data comes from:
- the two report CSVs;
- the stored games (llm_store.db and sim_games.db);
- prompt_variants.db and associations.db.

Every listener row is Sonnet 5.5 R² by pick with its training R². Every win
rate is the gpt-oss suite against the incumbent. The exception is section 1,
which is Sonnet guessing and is labelled as such.

**Expected:** every number would match the log. **Found:** it does, except
for one improvement and one small difference.
- **The second-guess shape table now matches draw counts.** The ranked
  prompts keep only the samples that began with the fixed first word, so
  they have fewer draws, and fewer draws show fewer distinct words. The
  2026-09-25 shape table did not correct for this. With the counts matched
  (164 positions), the re-ask is still flatter: 2.42 against 2.10 distinct
  words, and 0.89 against 0.74 bits (unmatched: 2.52 against 2.07, 0.93
  against 0.73). The conclusion stands and the gap is somewhat smaller.
- **The board V on gpt-oss is −1.1 [−8.0, +6.3]** (report CSV, 87 boards),
  where the log has −1.2 [−8.1, +5.8] from compare_sim_runs.py. Both are a
  bootstrap over the same boards; they differ only in the resampling.

Two tables quote stored script output instead of recomputing it, and the
notebook says so: the listener R² per prompt, and the board-value log-loss
gains (12 minutes to recompute).

The association-cost figure is now computed from the stored token counts:
56,049 lists, 5.9M in / 6.8M out, about $1.38 at today's price.

## Clue history probe, turn level: still no catch-up (2026-10-07)

**Question.** The first probe asked for a ranking "for this clue", which
makes earlier clues off-topic by construction. Does gpt-oss use an earlier
clue when it is asked for its *turn* and invited, but not told, to use it?
The script is `scripts/tools/probe_clue_history_turn.py`. It used the same
300 positions and the same leftover word L as the first probe.

**Set-up.**
- The guesser is asked for up to k + 1 guesses, in order, and may stop
  earlier.
- The history lists every earlier clue of its own spymaster in the game,
  with the words found and "N not found yet".
- A permission sentence is added: "you can use your guesses on them if you
  think that's best."
- The structured arms also ask the guesser to name, for each earlier clue
  that still has words unfound, the board word it now thinks was meant, or
  null.
- Run at low effort: 1,457 calls, about $0.10, none unanswerable.

| arm | L guessed | L first | guesses | stops before k+1 | own found | names L for the earlier clue |
|---|---|---|---|---|---|---|
| turn | 46.3% | 28.7% | 2.22 | 98.0% | 1.72 | |
| turn + history | 45.7% | 29.0% | 2.28 | 95.7% | 1.66 | |
| turn + placebo | 46.0% | 29.7% | 2.25 | 97.0% | 1.66 | |
| structured + history | 45.7% | 29.0% | 2.40 | 83.3% | 1.72 | 17.3% |
| structured + placebo | 46.7% | 30.0% | 2.42 | 80.7% | 1.68 | |

Paired against `turn`, history newly brings L into the guesses on 13
positions and drops it on 15. The placebo does 9 and 10.

**Asked directly** (structured + history), the answer for the earlier clue
was:

| answer | share |
|---|---|
| null | 56.7% |
| L | 17.3% |
| a word not ours | 11.0% |
| the earlier clue left out of the answer | 9.3% |
| another of our words | 5.7% |

It named any word for an earlier clue at 37.7% of positions. It then
guessed one of those words at only 11.0%, and that word was ours at 9.0%.

**Expected:** some catch-up once the prompt is a turn with permission.
**Found:** none.
- L is guessed at the same rate with history, with no history, and with
  another game's history.
- The guesser almost never takes the extra guess: it stops at k on 96–98%
  of turns in the plain arms. Asking for the structured answer raises the
  extra-guess use only slightly, and equally with the placebo.
- The clearest sign is the direct question. Re-asked fresh on the same
  board, the earlier clue ranks L first or second (that is how L was
  chosen). Asked inside the turn prompt, gpt-oss says no word is meant for
  it in 57% of positions. Even when it names a word, it rarely spends a
  guess on it.

At low effort, gpt-oss does not reason across clues in this way, whether
it is invited (this probe) or only shown the history (the first probe).
Not tried: medium effort (about $0.05 for the best arm).

DeepInfra spend for the two probes: about $0.22. Real balance is about
$0.51 (website $0.73 on 2026-10-06, minus both runs); not re-read from the
API.

## Demo bundle: the Association-feature and pick-index lookahead entries (2026-10-07)

On the laptop, "Pick-index lookahead (win probability)" and "Association-feature
listener" were missing from the menu. The play server hides any entry whose
files are not in `cache/`, and the bundle lacked three of them:
- `listener_gbt_assoc_features.txt` (32 MB);
- `listener_gbt_pick_indexassoc_depth9.txt` (59 MB);
- `reply_offset_pick_index.npz` (4 KB).

They are now in `CACHE_FILES`. The zip is 461 MB.

**Checked from inside the built bundle,** with its own code and its own
cache:
- both entries are listed;
- each gives a clue on one board in about 2 s.

A first check run printed nothing for 10 minutes and timed out. The rerun,
logging each step, finished in seconds. (Found 2026-10-16: the first check
wrapped `best_clue` in `play_server._LOCK`, which `best_clue` takes itself.
The lock is not reentrant, so the script deadlocked on itself. Not a bug in
the bundle.)

Republished to the private release (`shanelee2027/codenames-demo`, tag
`demo`).

## assoc_profile_listener against learned_listener, and the play server menu cut to current models (2026-10-16)

**Question (Shane).** Should the best plain booster become the incumbent?
That is the association-profile booster: one score per word, no
temperatures, no pick index. Its spymaster, assoc_profile_listener, uses the
September incumbent's rule (expected net words). It had only been played
inside win_prob_listener.

**Run.**
- `run_eval_suite.py assoc_profile_listener learned_listener --suite
  configs/eval_suite_gptoss.json --max-workers 6 --threads-per-worker 16`.
- 597 s for 200 games.
- 3 boards discarded: gpt-oss gave no usable ranking.
- llm_store.db was backed up first:
  `cache/backups/llm_store_2026-10-16_pre_assoc_profile_suite.db`.

**Expected:** a lead in the 52–55% band of earlier boosters under this rule,
probably not significant.

**Found:** 56.7% [0.50, 0.63]. Boards won both ways were 22 against 9
(p = 0.029). Assassin losses were 11 against 12, mean number 2.24 against
2.28, and own share of guesses 84.5% against 82.7%.
- It is the first significant booster gain under the old rule.
- It has the same assassin rate as the incumbent. The win-probability
  models' leads came with about twice the assassin losses.
- The number of games one booster wins is still noisy at 100 boards. This
  lead is 1–4 points above the earlier boosters', within their intervals.

**Adopted as the incumbent for play** (the menu label "Incumbent"). Still
open (option A or B, asked): whether it also replaces learned_listener as
the R² reference and as the suite's fixed opponent. Every report and doc
still means learned_listener by "incumbent".

**Play server menu** (`scripts/tools/play_server.py`), 37 entries cut to
11, at Shane's request.

*Removed:*
- every older plain booster (the September incumbent, is-a, ConceptNet,
  association-feature);
- the association-trained and pass models;
- the decoy and outside-option models;
- pick temperatures and within-turn on old boosters;
- the clue policies;
- every uncapped twin.

The models stay in the registry and their docs. The menu just no longer
offers them.

*Added:* `win_prob_assoc`, which is win_prob_listener with the assoc
booster, frozen scores and no k=1 tiebreak, the configuration of the 59.1%
suite result.
- Its explanation shows the P(win) it chose on.
- win_prob_listener has no `clue_value`, so the server now keeps the search
  score of each clue it gives, for entries marked `score_is`.
- Without that, the explanation fell back to expected net words (1.88 for a
  clue chosen at P(win) 0.515).

*Defaults:*
- the game page now starts on assoc_profile;
- the compare page defaults to assoc_profile against profile_temperature;
- the blind study's arms are assoc_profile and profile_temperature (they
  were decoy and decoy_out25, both now removed).

*Tests.* `tests/test_eval_study.py` used removed keys and now uses current
ones. Two of its compare tests had been failing since 2026-10-06, unnoticed:
- the fake engine returned no `risks`, which the compare page has needed
  since then;
- the agreed-board count raced the background prefetch thread on the fake's
  shared counter. That test now sets `PREFETCH = 0`.

All 25 pass, three runs in a row.

*Demo bundle:* the decoy and association-trained boosters are no longer in
`CACHE_FILES`. `listener_gbt.txt` stays, because the pick-index lookahead
plays the September incumbent's reply with it. Not republished yet.

## A coarse guesser, step 1: which of our models predicts the human guesser? (2026-10-16)

**Why.** Shane and the professor want clue *comfort* weighed against winning,
and the weighting chosen automatically. The plan has three steps:
1. find a guesser model that plays like a human;
2. simulate games against it for a grid of comfort weightings;
3. keep the weighting that wins most, re-checked on fresh boards.

Comfort terms can only help when the spymaster's model of the guesser is
wrong about the guesser it faces. Against the true guesser, plain expected
value is already optimal. So the weights measure that mismatch, and step 1
decides what "human-like" means.

**Data.** `cache/human_eval.jsonl`: Shane's 255 /eval turns.
- Clues are from 4 September-era arms.
- Every pick's role matches the regenerated board (551 of 551 picks).
- 51 turns stopped before the number, 131 stopped at it, and 73 ended on a
  wrong word.
- The +1 guess was never used, and there was never an outright pass.

**Scored** (`scripts/tools/score_human_turns.py`, no API calls, about
5 minutes), in two parts:
1. *which word next*: McFadden R² against uniform over the words left;
2. *stop before the number*: 602 decisions, 51 of them stops.

Nothing is fitted on the human turns. The coarse model's m and eps are
shown at fixed values.

| Which word | all | pick 1 | pick 2 | pick 3+ |
|---|---|---|---|---|
| frozen (assoc_profile booster) | 0.567 | 0.661 | 0.550 | 0.304 |
| per-pick temperatures | **0.577** | 0.661 | **0.564** | **0.332** |
| stop listener's words | 0.568 | 0.652 | 0.559 | 0.318 |
| stop listener (strict)'s words | 0.566 | 0.656 | 0.551 | 0.309 |
| coarse: rank 2, then uniform over the related set, eps 0.2 | 0.556 | 0.661 | 0.550 | 0.225 |
| coarse: rank 1, then uniform, eps 0.2 | 0.503 | 0.661 | 0.415 | 0.225 |

| Stop before k | log-loss | AUC | mean P(stop): stopped / went on |
|---|---|---|---|
| base rate (fitted, reference) | 0.290 | 0.500 | 0.085 / 0.085 |
| stop listener | 0.281 | 0.859 | 0.059 / 0.017 |
| **stop listener (strict)** | **0.225** | **0.856** | 0.313 / 0.094 |
| coarse: stop when the related set is used up | 0.301 | 0.500 | constant |

**Expected:** the coarse guesser ("ranks the top one or two, then related or
not") would fit the human's later picks best. **Found, not as expected:**
- **This human's later picks still follow the scores' order.**
  - Uniform-within-the-set is worse than the plain ranking at picks 3+
    (0.225 against 0.304).
  - Flattening the ranking with the per-pick temperatures is better
    (0.332).
  - "Less sure later" is supported; "unordered after two" is not.
- **The human stops while gpt-oss's related set still has words.**
  - At the 51 early stops, the stop listener's set at pick 1 still held 3.0
    unpicked words on average (never empty), and the strict set held 1.3
    (empty 5 times).
  - So the set-exhaustion rule never fires.
  - The human's "related" is narrower than gpt-oss's, even its strict one.
- **The strict stop listener predicts the stops well** (AUC 0.86, log-loss
  0.225 against 0.290 for the base rate), but it is under-confident:
  31% when the human stopped.

**For the simulated human guesser** this suggests per-pick temperatures for
the order and the strict stop listener's P(STOP) for when to stop. Not the
uniform-within-set rule.

**Caveats.**
- One player, 255 turns, and only about 100 events at picks 3+.
- The clues came from September models.
- The related set comes from gpt-oss labels, so "narrower than gpt-oss's"
  is measured against that model, not against the human's own set.

## Comfort probe: which question gets a usable comfort signal out of gpt-oss? (2026-10-16)

**Why.** Shane would rather not develop models on his own /eval turns: he is
one player, and he knows how the models work. The proposal instead: ask
gpt-oss about each clue, and use the mean answer as a comfort score to
compare spymasters. It need not be calibrated, only ordered.

"How confident are you" measures how likely the guesser thinks it is to be
right, which is close to the expected value the spymasters already maximise.
So two questions were piloted that ask about the clue instead
(`scripts/tools/probe_comfort.py`). Each is its own call from the guesser's
seat, showing no intended words and no earlier answer:
- `sure`: list the words you are SURE the clue is meant for (fewer than the
  number, or none, allowed), then those you would only be guessing at;
- `clarity`: 1–5, each level described.

**Turns.** 25 random clues from each of four spymasters' stored gpt-oss
suite games:
- learned_listener;
- assoc_profile_listener;
- win_prob_listener with the assoc booster;
- pick_index_lookahead_listener.

Each turn keeps what gpt-oss did with that clue in the game, i.e. whether it
found all N. A useful question should spread its answers and track that.

**A bug on the way.** The first run rebuilt each board from its seed with
the default vocabulary. Suite boards use the held-out words, so gpt-oss was
shown the wrong boards. It showed: only 6.2% of its "sure" words were the
team's, and AUC was 0.53. The script now regenerates boards with
`load_holdout_wordlist()` and checks each against the stored board (all
match). The wrong-board responses stay in the table under their own prompts
and are not read. Cost: 196 + 198 calls, about $0.03 together.

**Result** (100 turns; gpt-oss found all N on 48% of them):

| | answers | precision | tracks "all N found" (AUC) |
|---|---|---|---|
| `sure` | count vs number: k=1 always 1; k=2 split 1/2; k=3 mostly 1; k=4 mostly 1–2; sure ≥ number on 36% | 92.0% of 150 sure words are the team's | **0.794** |
| `clarity` | 2: 49, 3: 30, 4: 15, 5: 6 (never 1) | — | 0.744 |

**Expected:** some signal from the clarity rating, less from the count.
**Found:** both carry signal, and `sure` is better on every count.
- Its words are checkable, and 92% are right, so "sure" means something.
- It tracks the outcome more closely (0.79 against 0.74).
- It is directly comparable to the number.
- Clarity piles half its answers on 2.

`sure` ÷ number is the metric to take forward.

By spymaster (25 turns each, pilot only, not a comparison), sure ÷ number
was:
- learned_listener 0.59;
- assoc_profile 0.65;
- win_prob assoc 0.69;
- pick-index lookahead 0.58, with the highest mean number (2.92) and the
  lowest all-N rate (36%).

**Caveat.** Both the question and the outcome are gpt-oss's, so part of the
tracking is the model agreeing with itself. That is the point of a gpt-oss
comfort proxy, but it is not evidence about humans.

## Comfort probe at scale: 300 turns per model

**Run.** `probe_comfort.py --per-model 300 --questions sure --max-calls 1300`.
1,200 turns, 993 new calls (the pilot's turns were cached), about $0.07,
none unanswerable. Output: `cache/report/comfort_probe_300_sure.json`.

**Expected:** the pilot's numbers hold, and the models differ a little.
**Found:** the question behaves the same at scale. 93.4% of 1,659 sure
words are the team's, and AUC for "gpt-oss found all N" is 0.777. Sure
covers the number on 38% of turns.

| spymaster | mean k | sure ÷ k (95% CI) | by k = 1 / 2 / 3 / 4 | k-mix standardised | all N found |
|---|---|---|---|---|---|
| learned_listener | 2.36 | 0.650 [0.616, 0.683] | 1.00 / 0.65 / 0.51 / 0.46 | 0.648 | 66% |
| assoc_profile_listener | 2.30 | 0.680 [0.647, 0.714] | 0.98 / 0.66 / 0.57 / 0.48 | 0.665 | 64% |
| win_prob (assoc booster) | 2.59 | 0.609 [0.572, 0.648] | 0.98 / 0.65 / 0.48 / 0.40 | 0.628 | 50% |
| pick_index_lookahead | 2.52 | 0.632 [0.594, 0.667] | 0.98 / 0.67 / 0.51 / 0.40 | 0.639 | 49% |

At a given number, the four models are about equally comfortable. The
differences in sure ÷ k come mostly from how often a model asks for 3 or 4
(win_prob gives 84 fours in 300 turns, assoc_profile 44). The metric counts
that on purpose: a bigger number is less comfortable. Still, it means
"comfort" as measured so far is mostly the number, plus a smaller per-clue
part (assoc_profile's 0.57 at k = 3 against 0.48–0.51 for the others).

## Is the stop listener a free stand-in for "sure"?

**Why.** The clarity knob needs a "how sure would the guesser be" score for
thousands of candidate clues per board, which cannot each be a gpt-oss call.
`scripts/tools/check_sure_proxy.py` scores the 1,200 turns above with the
stop listeners at pick 1: the count of words scored above STOP (capped at k,
÷ k), and a smooth count.

**Expected:** the strict listener (trained on the "guess" group) tracks
"sure" reasonably well.
**Found:** it tracks it, but loosely, and it is far too generous.

| proxy | Spearman with sure ÷ k | AUC all N found | overlap with sure words |
|---|---|---|---|
| sure ÷ k (gpt-oss) | 1 | 0.777 | — |
| strict count | 0.472 | 0.709 | 52% of its words are sure; holds 91% of the sure words |
| strict soft | 0.434 | 0.635 | |
| loose count | 0.268 | 0.574 | 34%; 95% |
| loose soft | 0.138 | 0.516 | |

The strict count orders the four models as gpt-oss's answer does
(assoc_profile > learned > pick_index > win_prob), but its mean is 0.86–0.95
against 0.61–0.68: it calls most clues fully clear. Usable as a first knob,
but a predictor fitted to the sure answers themselves would likely do
better.

## A two-step guesser: which words, then in what order

**Why.** The user's proposal for every future arena: a guesser that first
decides which words the clue points at, then orders only those, and stops
when they run out. The arena's gpt-oss ranks the whole board and takes the
top N, so it never declines a word. The one-call STOP guesser (2026-09-26)
put the stop inside the ranking and stopped on only 12–14% of turns, with
11 of 100 boards refused.

**Options considered.**
- (a) Two calls. Step 1 is the existing relatedness prompt
  (`codenames/relatedness.py`, graded-v2): no number, each word sorted into
  "guess", "stretch" or neither. Step 2 is the usual ranking prompt, with the
  number, over only the chosen words. Reuses both caches, and the set does
  not depend on the number. Costs a second call per turn.
- (b) One call that asks for the set and the order together. Cheaper, but
  the number is in view when the set is chosen, nothing already bought is
  reused, and it is not what was asked for ("ask it two different times").
Chose (a).

**Built.** `codenames/guessers/subset_first.py::SubsetFirstGuesser`, spec
`deepinfra:openai/gpt-oss-120b:low:subset=stretch` (or `subset=guess`).
The ranking call is skipped when the set has under two words. The turn
plays the ranked set, at most N words, then STOP; an empty set is a pass.
Relatedness labels are stored under the plain guesser's identity, so the
stop listener's purchased labels are reused. Suite
`configs/eval_suite_gptoss_subset.json` (holdout_v1_gptoss_subset,
suite_id bbc27fcbe60cae74), same 100 boards. llm_store.db backed up first
(`cache/backups/llm_store_2026-10-16_pre_subset_guesser.db`).

**Design choices.**
- The default set is guess + stretch. "Stretch" is defined as the words you
  would still try as a 2nd or 3rd word when the number asks for more, which
  matches "up to the number".
- The order within the set is whatever gpt-oss's ranking says; guess words
  are not forced ahead of stretch words.

**Pilot.** learned_listener vs assoc_profile_listener, 5 boards (10 games),
`--boards 5`. 139 calls (75 relatedness, 64 ranking), about 14 per game, so
about $0.20 for a 200-game model. It took 766 s, slowed by sharing
DeepInfra with the comfort run. No board refused.

**Expected:** the guesser stops on a good share of turns.
**Found:** with guess + stretch it hardly ever stops: 6 of 79 turns (8%),
all after one correct word, no passes. From the stored step-1 answers on
the same 79 turns, the guess + stretch set was smaller than the number on
only 7 turns (9%). The guess-only set was smaller on 30 (38%: k = 2 16/38,
k = 3 9/23, k = 4 5/5), close to the 38% of turns where the sure answer
covers the number. So `subset=stretch` plays almost like the old guesser,
and `subset=guess` is the version that actually declines words.

## The comfort arena: menu models vs assoc_profile_listener, guess-only two-step guesser

**Set-up.** Suite `configs/eval_suite_gptoss_subset_guess.json`
(holdout_v1_gptoss_subset_guess, suite_id dc9083567bfcf453): the two-step
guesser with the strict set (`subset=guess`). Chosen over guess + stretch
because the stretch set was short of the number on only 9% of pilot turns,
so that guesser almost never declines a word. The fixed opponent is
assoc_profile_listener, the new incumbent. The ten other models on the play
server's menu are played in turn, with the menu's settings:
- win_prob_listener + assoc booster (`model_path`, `turn_model=frozen`; the
  stored identity 105dc03b7f48);
- pick_index_lookahead_listener;
- profile_temperature_listener;
- stop_listener, strict and loose;
- stop_net_words_listener, strict and loose;
- overpromise_listener 0.5 strict and loose, and 1.0 strict.
Expected cost: about 14 calls per game, about $0.20 per model, about $2 for
all ten. DeepInfra credit before the run: about $10.42 (auto top-up off).

**A crash on the way.** stop_net's run died at 195 of 200 games. On seed 25,
the first (relatedness) call for the clue 'supporter' gave no parsable answer
three times. The arena discards a board only when the error says "usable
ranking" (`two_team_arena.py::_is_guesser_refusal`), so this error ended the
run instead. The predicate now also accepts the relatedness refusal ("no usable
answer for clue"), with a test. A rerun played the 4 missing boards
(stored games are kept; see `missing_seeds`). overpromise_guess had started
before the fix; its rerun found nothing missing.

**Result** (all vs assoc_profile_listener, 100 boards played both ways
unless noted; "stopped early" is the share of the model's turns where the
guesser's clear set ran out before the number, the comfort deficit as this
guesser sees it; assoc_profile's own rate across all ten pairings is 29.4%):

| model | win% | boards both ways | sign p | assassin (it vs opp) | mean k | own% | stopped early | passes |
|---|---|---|---|---|---|---|---|---|
| win_prob (assoc booster) (99 boards) | **54.5** | 23 vs 14 | 0.19 | 12 vs 10 | 2.62 | 86.1 | 37.8% | 3.4% |
| overpromise 0.5, strict | 52.0 | 21 vs 17 | 0.63 | 5 vs 8 | 1.84 | 90.6 | 14.4% | 0.0% |
| pick_index_lookahead | 50.5 | 22 vs 21 | 1.00 | 16 vs 8 | 2.56 | 86.2 | 39.1% | 3.7% |
| profile_temperature | 50.0 | 12 vs 12 | 1.00 | 7 vs 9 | 2.01 | 90.3 | 24.1% | 0.7% |
| stop (loose) | 49.0 | 19 vs 21 | 0.87 | **19 vs 4** | 2.50 | 84.3 | 36.6% | 2.7% |
| stop, strict (99 boards) | 47.5 | 15 vs 20 | 0.50 | 9 vs 7 | 1.91 | 88.3 | 15.9% | 0.3% |
| stop_net (loose) | 47.0 (1 draw) | 17 vs 22 | 0.52 | **13 vs 3** | 2.40 | 87.1 | 38.9% | 6.7% |
| overpromise 0.5 (loose) | 47.0 | 13 vs 19 | 0.38 | 8 vs 8 | 2.09 | 89.3 | 28.0% | 1.7% |
| overpromise 1.0, strict | 45.5 | 13 vs 22 | 0.18 | 5 vs 8 | 1.73 | 91.4 | 11.3% | 0.0% |
| stop_net, strict | 45.0 | 15 vs 25 | 0.15 | 6 vs 7 | 1.88 | 90.0 | 17.7% | 0.5% |

Cost: $0.71 for the whole arena, against the $2 estimate (DeepInfra month
usage $2.28 → $2.99). About 20 minutes per model, longer for the stop
models.

**Expected:** with a guesser that declines words, the models built around
stopping (the stop and overpromise families) gain on the incumbent.
**Found:** none of the ten beats assoc_profile_listener significantly; every
sign p is above 0.15. Two patterns are clear even so:
- **The loose stop listeners lose to the assassin.** stop loses 19 to 4
  (Fisher p = 0.002) and stop_net 13 to 3 (p = 0.019). They expect the
  guesser to go on to "stretch" words, which this guesser does not, so they
  ask for more than it will take, and its later guesses are worse.
- **There is a trade-off between win rate and comfort.** The strict stop and
  overpromise models give the smallest numbers (1.7–1.9), so the guesser runs
  out of clear words on only 11–18% of their turns, against the incumbent's
  29% and win_prob and pick_index's 38–39%. They win 45–52%. overpromise 0.5
  strict is the only model at or above 50% that is also more comfortable than
  the incumbent (52.0%, 14.4% stopped early, 5 assassin losses to 8). Its win
  edge is not significant.

The "stopped early" column is the arena guesser's own version of the comfort
metric: the share of turns where the words it calls clear do not cover the
number. It comes free with every game, so the separate "sure" probe on these
games may be unnecessary.

**Tests for the comfort columns (2026-10-17).** Each board is played both
ways, so for each pairing and board I took the model's early-stop rate (and
mean number) minus assoc_profile's in the same games. Then a one-sample t-test
over the 100 boards (df 99).

| model | stopped early, it vs opp | t | p | mean number diff | t | p |
|---|---|---|---|---|---|---|
| win_prob (assoc) | 37.8% vs 30.8% | +3.07 | 0.003 | +0.39 | +6.33 | <0.0001 |
| pick_index_lookahead | 39.1% vs 29.5% | +4.04 | 0.0001 | +0.36 | +6.24 | <0.0001 |
| profile_temperature | 24.1% vs 28.9% | −2.86 | 0.005 | −0.21 | −8.02 | <0.0001 |
| stop (loose) | 36.6% vs 30.2% | +1.95 | 0.054 | +0.28 | +6.22 | <0.0001 |
| stop, strict | 15.9% vs 28.5% | −6.74 | <0.0001 | −0.33 | −9.64 | <0.0001 |
| stop_net (loose) | 38.9% vs 32.5% | +2.96 | 0.004 | +0.15 | +4.15 | 0.0001 |
| stop_net, strict | 17.7% vs 28.3% | −6.19 | <0.0001 | −0.33 | −10.41 | <0.0001 |
| overpromise 0.5, strict | 14.4% vs 28.7% | −8.18 | <0.0001 | −0.36 | −11.78 | <0.0001 |
| overpromise 0.5 (loose) | 28.0% vs 29.0% | −0.82 | 0.41 | −0.11 | −3.18 | 0.002 |
| overpromise 1.0, strict | 11.3% vs 27.3% | −8.69 | <0.0001 | −0.42 | −13.99 | <0.0001 |

Unlike the win rates, the comfort differences are clear: eight of ten
pairings differ from the incumbent at p < 0.01. The early-stop rate moves
with the number, as sure ÷ number did, so most of a model's comfort is how
much it asks for. The win-rate tests are a sign test on boards won both ways
(table above); a board-level t statistic is not used for them because a board
pair has only three outcomes.

## Comfort arena: the scoreboard (2026-10-18)

**Comfort from the stored first answers.** Every turn of the arena already has
the two-step guesser's first answer stored (the words it says the clue clearly
points at, asked without the number). Comfort per turn is
min(|clear set|, k) / k, the same quantity as the probe's sure ÷ number.
`scripts/tools/plot_comfort_frontier.py` computes it with no API calls,
together with each model's win rate on boards played both ways. Intervals are
bootstrapped over boards. I used this rather than the "stopped early" rate
because a turn cut short by a wrong guess never shows whether the clear set
would have run out.

**A deadlock on the way.** One stop_net game (seed 55) ran 80 turns to the
cap and was drawn. The guesser passed on assoc_profile's "cereal" for 4 and on
stop_net's "wrong" for 3, 40 and 39 times. Neither spymaster changes its clue
after a pass, and a pass leaves the board unchanged, so the same position
repeats. The scoreboard counts each position once (77 repeats dropped). It is
one game in 2,000, but it is a real gap: with a guesser that can pass, a
spymaster should not repeat a clue that was just passed on.

**Check against the "sure" probe.** `probe_comfort.py --suite
configs/eval_suite_gptoss_subset_guess.json --per-model 100 --questions sure`:
1,100 turns, 962 calls, about $0.07, none unanswerable. 93.5% of sure words
are the team's, and AUC for all N found is 0.794, as in the earlier runs.

| model | win% (95% CI) | comfort, stored answers (95% CI) | sure ÷ k probe | frontier |
|---|---|---|---|---|
| win_prob (assoc) | 54.5 [49.0, 60.6] | 0.756 [0.729, 0.783] | 0.590 | yes |
| overpromise 0.5, strict | 52.0 [46.5, 58.0] | 0.929 [0.919, 0.939] | 0.783 | yes |
| assoc_profile (incumbent, pooled) | 51.2 [49.3, 53.0] | 0.839 [0.826, 0.851] | 0.683 | |
| pick_index_lookahead | 50.5 [44.0, 57.0] | 0.749 [0.724, 0.774] | 0.606 | |
| profile_temperature | 50.0 [45.5, 54.5] | 0.869 [0.854, 0.886] | 0.730 | |
| stop | 49.0 [43.0, 55.0] | 0.781 [0.759, 0.803] | 0.594 | |
| stop, strict | 47.5 [41.9, 53.0] | 0.919 [0.907, 0.932] | 0.754 | |
| stop_net | 47.0 [41.0, 53.5] | 0.790 [0.766, 0.813] | 0.642 | |
| overpromise 0.5 | 47.0 [41.5, 52.5] | 0.847 [0.829, 0.865] | 0.707 | |
| overpromise 1.0, strict | 45.5 [40.0, 51.0] | 0.944 [0.934, 0.954] | 0.793 | yes |
| stop_net, strict | 45.0 [39.0, 51.5] | 0.910 [0.894, 0.924] | 0.731 | |

**Expected:** the two comfort measures roughly agree.
**Found:** they rank the eleven models almost identically (Spearman 0.973).
The stored answers sit higher (the "guess" group is looser than "sure"), but
the order is the same. So the free stored-answer comfort can stand in for the
probe when comparing models.

**The frontier** (cache/report/comfort_frontier_holdout_v1_gptoss_subset_guess.png)
is win_prob → overpromise 0.5 strict → overpromise 1.0 strict. The incumbent
is not on it: overpromise 0.5 strict is ahead on both axes (52.0% and 0.929
against 51.2% and 0.839). The win difference is not significant (sign p =
0.63). The comfort difference is (early-stop t = −8.2 above).
- Caveat: the incumbent's point pools its games against all ten models, so
  its 51.2% is its average against this field, not a head-to-head.
- On the axis that is measured precisely (comfort), overpromise 0.5 strict
  gives up nothing measurable in wins. That makes it the natural candidate
  for "comfortable without losing".

## Play server: all four overpromise combinations (2026-10-18)

Shane wants to compare clues from the loose and strict overpromise models at
penalties 0.5 and 1 on /compare. The menu had three of the four; added
`overpromise_1` (loose stop listener, promise_cost 1.0). The four labels now
say which set each stop listener was trained on: "loose (guess + stretch)"
or "strict (guess only)". Background from the comfort arena: strict 0.5
beat loose 0.5 on 27 boards to 16 (57 the same; sign p = 0.13). That arena's
guesser stops when the "guess" set runs out, which favours the strict model.

## win_prob_overpromise_listener: built (2026-10-20)

**The model** (designed with Shane; docs/versions/win_prob_overpromise_listener.md):
stop_listener's P(win) objective, under the strict STOP listener by default,
plus overpromise_listener's cost. A STOP after j picks on a clue for k costs
promise_cost × (k − j) × w, with w = `WinValue.one_word(a, b)`, the win
probability of one more own word at the turn's starting score. The number is
the objective's argmax over k in [1, 4]. Registered as
`win_prob_overpromise_listener` (promise_cost 0.5); on the play server as
"Win probability + overpromise penalty 0.5 / 1, strict (guess only)".

**Tests** (tests/test_stop_listener.py): with no charge, `turn_values_promise`
equals stop_listener's `turn_values` on a random S; with a charge, every
value is lower, the gap grows with k, and for k = 1 it is exactly the charge
times P(STOP at pick 1); the registry entry builds the class and names the
strict STOP booster. 25 passed with test_spymasters.py.

**The value on /compare.** It is P(win) minus the cost, so the class says
`value_kind = "win_charged"`, and compare.html labels it "P(win) after the
turn minus the overpromise cost" instead of plain "P(win) after the turn".
The menu entries' "about" says so too. Checked in a separate process
(play_server.Engine, no port): both keys build, give a clue and explain it.

**Numbers on 30 boards** (no API; holdout vocabulary, seeds 0–29, first
clue). Team A opens with 9 own words against 8; the same boards from team B's
side (`OpponentBoardView`) are 8 against 9.

| model | team A: 1 | 2 | 3 | 4 | mean | team B: 1 | 2 | 3 | 4 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| stop, strict | 0 | 11 | 19 | 0 | 2.63 | 15 | 0 | 15 | 0 | 2.00 |
| overpromise 0.5, strict | 0 | 14 | 15 | 1 | 2.57 | 0 | 19 | 10 | 1 | 2.40 |
| overpromise 1.0, strict | 0 | 18 | 12 | 0 | 2.40 | 0 | 21 | 9 | 0 | 2.30 |
| win_prob_overpromise, λ = 0 | 0 | 1 | 12 | 17 | 3.53 | 1 | 0 | 24 | 5 | 3.10 |
| win_prob_overpromise, λ = 0.5 | 0 | 1 | 12 | 17 | 3.53 | 7 | 0 | 22 | 1 | 2.57 |
| win_prob_overpromise, λ = 1 | 0 | 1 | 12 | 17 | 3.53 | 8 | 0 | 22 | 0 | 2.47 |

**Expected:** the number falls as λ rises. **Found:** only from team B's
side. On team A's opening clue λ changes nothing: the same clue and number
on all 30 boards. The cause is V, not the code. V is smoothed and then made
monotone by isotonic regression, which leaves flat stretches, and
`one_word(9, 8)` = 1 − V(8, 8) − (1 − V(8, 9)) = 0 (both V are 0.637). So
the cost is zero on the starting team's first clue. The same flatness shapes
the numbers from team B's side: after(8, 9)'s P(win) by own words found is
0.522, 0.599, **0.599**, 0.819, so a second word is worth nothing and no
P(win) model there ever says 2 (stop strict, which counts what the clue points
at, picks clues for 1 or 3). From team A's side, the first word is worth
nothing (0.363, 0.363, 0.456, 0.599).

How often the cost vanishes in play: across the comfort arena's games for
overpromise 0.5 strict and stop strict, one_word is 0 on 12–13% of the
model's turns (all 100 games it opens with 9 v 8, plus a few endgame scores:
6 v 2, 7 v 3, 8 v 4). Elsewhere it averages 0.15. The arena run goes ahead
with the model as designed; a smoother w (for example V's own words averaged
over the next few words, or a fitted smooth V) is a possible fix, for Shane
to decide.

## win_prob_overpromise_listener in the comfort arena (2026-10-20)

**Set-up.** The comfort arena as on 2026-10-17 (suite
`configs/eval_suite_gptoss_subset_guess.json`, two-step gpt-oss guesser with
the strict "guess" set, assoc_profile_listener as the fixed opponent, 100
boards × 2 games). Two runs: promise_cost 0.5
(`win_prob_overpromise_listener:d629472b76bf`) and 1.0
(`--challenger-param promise_cost=1.0`, `:4a004e7828b3`). Store backed up
first (`cache/backups/llm_store_2026-10-20_pre_win_prob_overpromise.db`,
SQLite backup API, because the play server holds a WAL open). DeepInfra
credit $9.38 before, $9.22 after (auto top-up off): **$0.16** for both runs,
against ~$0.15 expected. 22 and 13 minutes.

**Expected:** between win_prob (wins) and overpromise strict (comfort), and
with luck above the old frontier (win_prob → overpromise 0.5 strict →
overpromise 1.0 strict).

| model | win% (95% CI) | boards both ways | sign p | assassin (it vs opp), Fisher p | mean k (it vs opp) | comfort (95% CI) | stopped early (it vs opp) | t | p |
|---|---|---|---|---|---|---|---|---|---|
| win_prob + overpromise 0.5, strict | 51.5 [46.0, 57.0] | 18 vs 15 | 0.73 | **16 vs 4**, 0.010 | 2.24 vs 2.25 (t −0.04, p 0.96) | 0.851 [0.828, 0.872] | 25.3% vs 30.1% | −2.22 | 0.029 |
| win_prob + overpromise 1.0, strict | 53.5 [48.5, 59.0] | 19 vs 12 | 0.28 | 11 vs 7, 0.47 | 2.14 vs 2.24 (t −1.92, p 0.058) | 0.873 [0.852, 0.892] | 21.9% vs 30.2% | −3.25 | 0.0016 |

(Win% and comfort with board-bootstrap intervals from
`plot_comfort_frontier.py`; sign and Fisher p from run_eval_suite; the t-tests
are paired per board against assoc_profile in the same games, df 99, as on
2026-10-17.)

**The scoreboard** now (`plot_comfort_frontier.py`; the incumbent's pooled
point moves to 50.5%, 0.837 with two more pairings):

| model | win% | comfort | frontier |
|---|---|---|---|
| win_prob (assoc) | 54.5 | 0.756 | yes |
| **win_prob + overpromise 1.0, strict** | 53.5 | 0.873 | **yes** |
| overpromise 0.5, strict | 52.0 | 0.929 | yes |
| win_prob + overpromise 0.5, strict | 51.5 | 0.851 | |
| assoc_profile (incumbent, pooled) | 50.5 | 0.837 | |
| overpromise 1.0, strict | 45.5 | 0.944 | yes |

**Found:**
- **λ = 1 joins the frontier**, between win_prob and overpromise 0.5 strict:
  1 point fewer wins than win_prob and much more comfortable (0.873 against
  0.756), and 1.5 points more wins than overpromise 0.5 strict but less
  comfortable (0.873 against 0.929). The old frontier's straight line
  between those two gives 52.8% at comfort 0.873, so it sits 0.7 points
  above it: it pushes the frontier out a little, well inside the noise (win
  CI ±5 points). Its win edge over the incumbent is not significant (sign
  p = 0.28); its comfort edge is (early-stop t = −3.25).
- **λ = 0.5 is dominated** by overpromise 0.5 strict on both axes, and loses
  to the assassin 16 to 4 (Fisher p = 0.010), the loose stop listener's
  pattern. Most of these are 2s and 3s on vague clues ("headquarters" 3 →
  Center, Beijing, Apple, then the assassin; "hydraulic" 3; "underwater" 3).
- λ = 1 beating λ = 0.5 on both axes is not something the penalty predicts
  on its own; the win and comfort intervals of the two overlap heavily, so
  most of it is likely noise. The mean number does fall with λ (2.24 → 2.14),
  as it should, but the comfort gain is much smaller than overpromise's
  (0.851–0.873 against 0.929–0.944): the P(win) objective still asks for
  more, and on 12–13% of turns (the opening clue of every game it starts) the
  charge is zero because one_word(9, 8) = 0 (see the build entry).
- **A guess at the assassin losses** (not tested): the charge falls on
  stopping, not on wrong words, and under P(win) the assassin costs only the
  current P(win) (about 3–4 own words at w ≈ 0.15), against −10 words in the
  net-words overpromise model. So the charge can favour clues where the
  guesser goes on to a wrong word rather than stops. At λ = 1 the count is
  11 vs 7 (p = 0.47), so this is not established.

## 2026-10-20 — Gaussian (σ = 1.5) vs learned_listener on holdout_v1_gptoss, for the midterm summary table

Expected: the Gaussian model loses clearly to the GBT listener under gpt-oss, as it did under Sonnet (28% for it there).
Found, on 86 of 100 boards: Gaussian 31.4% [0.25, 0.39], boards won both ways 4 vs 36 (exact sign p = 1.9e-7),
assassin losses 21 vs 10 (Fisher p = 0.058), mean number 2.31 vs 2.12.
First run: 41 boards refused under concurrent load from another arena. Replay 1 (3 workers): 33 refused. Replay 2: 14
refused. Replay 3 (2 workers, nothing else running): the same 14 refused (e.g. 'problematic', 'colleague'), so these
refusals are persistent for these boards' clues and not load-related. The 14 are left out; they are the boards with the
Gaussian model's vaguest clues, so excluding them probably flatters it. The first replay sat idle for hours because its
wait loop's `pgrep -f` pattern matched its own command line; started directly instead.

## 2026-10-26 — V without ties: margin_value_overpromise_listener

**Why (Shane chose to fix V itself over smoothing only `one_word`).** V's
isotonic projection leaves exact ties (23 adjacent pairs). At the opening
V(8, 9) = V(8, 8) = 0.637, so `one_word(9, 8)` = 0: the overpromise cost
vanishes on the starting team's first clue, and plain P(win) sees no value
in a first word there. Two options for the refit were described: the
logistic fit on its own (smooth, but may misfit the dense endgame), or
keeping the shrink-then-project table but forbidding ties. Went with the
second, with the minimum step tied to the logistic prior rather than an
arbitrary constant.

**Two things found on the way.**
- The opening tie is in the data too, not only the projection: V(8, 9)
  (194 games) and V(8, 8) (762 games) both shrink to 0.637, while the
  logistic prior's step there is about 0.04.
- A plain rebuild no longer reproduces `cache/win_value.npz`: the builder
  reads every finished game on the gpt-oss eval suite, and 4,034 games by
  many challengers (including the Gaussian replays) have been added since
  2026-09-30. V would silently stop being the incumbent's value. Added
  `--max-game-id` to `build_win_value.py`; 15907 selects the original
  10,266 games, and with `--margin 0` the rebuild matches the file exactly.

**The change.** `--margin m` projects V − m × prior and adds m × prior back
(`monotone_with_margin`), so every step is at least m times the prior's.
- m = 0.5: no ties, V in [0, 1], game-weighted mean change from the shrunk
  data 0.0014 (plain projection 0.0005). one_word(9, 8) 0 → 0.020,
  one_word(8, 9) 0.078 → 0.064.
- m = 1: rejected, corner cells leave [0, 1] (−0.011, 1.025).

Written to `cache/win_value_margin.npz`. New model
`margin_value_overpromise_listener` (one file, registry, config entry,
docs/versions doc): win_prob_overpromise_listener with this V and nothing
else changed. Tests: margin projection removes a planted tie and crossing
and leaves an already-steep table alone; the registry entry reads the
margin table and the strict STOP booster.

**Opening-clue check** (no API; 30 holdout boards, seeds 0–29, first clue;
team A 9 v 8, team B the same boards from the other side; counts of
1/2/3/4):

| model | λ | team A | mean | team B | mean |
|---|---|---|---|---|---|
| old V | 0 | 0/1/12/17 | 3.53 | 1/0/24/5 | 3.10 |
| old V | 0.5 | 0/1/12/17 | 3.53 | 7/0/22/1 | 2.57 |
| old V | 1 | 0/1/12/17 | 3.53 | 8/0/22/0 | 2.47 |
| margin V | 0 | 0/1/12/17 | 3.53 | 0/1/23/6 | 3.17 |
| margin V | 0.5 | 0/2/19/9 | 3.23 | 1/6/21/2 | 2.80 |
| margin V | 1 | 0/3/21/6 | 3.10 | 2/7/21/0 | 2.63 |

**Expected:** with the cost no longer zero, team A's opening number falls
with λ. **Found:** it does (3.53 → 3.23 → 3.10); on the old V it never moved.
The old V's rows reproduce the 2026-10-20 table exactly. From team B's side,
2s now appear (the old V's after(8, 9) valued a second word at exactly 0, so
no P(win) model said 2), and the 1s mostly become 2s.

**Comfort arena** (as on 2026-10-20: two-step gpt-oss guesser with the strict
"guess" set, assoc_profile_listener as the fixed opponent, 100 boards × 2
games, no boards discarded). λ = 0.5 `margin_value_overpromise_listener:bd4c9454e474`
(939 s), λ = 1.0 `:0288c5698292` (966 s). Win% and comfort with board-bootstrap
intervals from `plot_comfort_frontier.py`; sign and Fisher p from run_eval_suite.

| model | win% (95% CI) | boards both ways | sign p | assassin (it vs opp), Fisher p | mean k (it vs opp) | comfort (95% CI) |
|---|---|---|---|---|---|---|
| old V + overpromise 0.5 | 51.5 [46.0, 57.0] | 18 vs 15 | 0.73 | 16 vs 4, 0.010 | 2.24 vs 2.25 | 0.851 [0.828, 0.872] |
| **margin V + overpromise 0.5** | 51.0 [45.5, 56.5] | 17 vs 15 | 0.86 | 15 vs 6, 0.071 | 2.24 vs 2.23 | 0.854 [0.832, 0.875] |
| old V + overpromise 1.0 | 53.5 [48.5, 59.0] | 19 vs 12 | 0.28 | 11 vs 7, 0.47 | 2.14 vs 2.24 | 0.873 [0.852, 0.892] |
| **margin V + overpromise 1.0** | 51.5 [46.0, 57.0] | 18 vs 15 | 0.73 | 10 vs 7, 0.62 | 2.12 vs 2.21 | 0.883 [0.866, 0.901] |

**Expected:** a little more comfortable than the old-V versions, since the
cost now acts on the opening clue (about 12% of a model's turns), with wins
about the same.
**Found:** no measurable change. Comfort moves +0.003 and +0.010, wins −0.5
and −2.0 points, all far inside the intervals. Neither is on the frontier
(win_prob → old V + overpromise 1.0 → overpromise 0.5 strict → overpromise
1.0 strict). The assassin pattern at λ = 0.5 persists (15 vs 6). Reading:
the opening clue is a small share of turns and the opening one-word value
is small (0.020, against ~0.15 later), so the fix changes the first number
(3.53 → 3.23 / 3.10 on 30 boards) without moving game-level results at this
sample size. V's ties were a real defect, but not what keeps the combined
model behind overpromise 0.5 strict on comfort; the P(win) objective itself
asks for more words.

DeepInfra: checklist $12.70, October usage $3.50 just after the runs ($9.20
credit; usage had read $3.49 before, and it lags, so the ~$0.16 these runs
should cost may not have posted yet). Auto top-up off.

**Play server (2026-10-26).** Added margin_value_overpromise_listener at λ = 0.5 and 1 to the localhost menu (`margin_value_overpromise`, `margin_value_overpromise_1`, scripts/tools/play_server.py). Expected: both load from cache/win_value_margin.npz and answer. Found: both listed by /api/spymasters; on seed 12345, team A's opening, they give FOOD 3 (value 0.514 and 0.512) and the old-V λ = 0.5 model gives FOOD 3 at 0.517. The values differ by the opening cost, which the old V did not charge, and by the small change in V itself.

## 2026-10-27 — floored_overpromise_listener; margin V reachable by pull

The user found margin_value_overpromise_listener at penalty 1 too cautious early and too aggressive when behind, with clues that made little sense, and asked for a cost that does not scale with V. Discussed: a constant cost would have to be ~0.15 to matter mid-game, seven times the opening's one_word (0.020), so it would make the opening worse; a floor, `promise_cost` × max(one_word, c), keeps every position above c as it was. Built as floored_overpromise_listener (docs/versions/).

Expected: the floor removes promises the guesser will not attempt where one_word collapses (behind, opponent close to winning) and leaves the opening alone for c near 0.02. Found (free check, λ = 1, 12 boards per score, table in the version doc): with the opponent on its last word and 4 of ours left, floor 0 promised 4 on 10 of 12 boards with clues that do not connect four words (BLANK, GOVERNMENT, FICTIONAL); 0.02 left 3, 0.05 none. Two words behind, the odd 3s (TONE, DARLING, GENUS) are untouched even at 0.05, since one_word is 0.031 there: that comes from the P(win) objective, not the vanishing cost. Level or ahead the model is 0.3–0.6 below the incumbent's number at every floor, so its caution is not only early. Chose 0.05 (opening 3.08 -> 3.00).

On the play server as "…, floored" at penalty 0.5 and 1. `cache/win_value_margin.npz` (5 KB) is now tracked through a .gitignore exception, so the laptop clone, whose cache came from the 10-07 bundle, gets it on `git pull`; it is also on the bundle's file list. Every other file the new entries need is older than that bundle.

## 2026-10-27 — Clue history on the game page

At the user's request, the game page (/) now shows a clue history when the game ends: every clue, which spymaster gave it, the words it was meant for, its near misses (the words not its own its listener rated highest, the "Risks" of /compare) and the words guessed on it, each coloured by its true role. New endpoint `/api/explain` (Engine.explain_clue) rebuilds the position a clue was given in from the seed, the words revealed before it and the team, and returns `explain` for it, so the page stays stateless on the server. The page asks for each explanation as soon as the clue is given, while the human guesses, so the history is ready when the game ends; nothing is shown before then. Checked by driving the page's script in node against the live server (seed 4010, five clues to an assassin): every entry filled, red's targets red, blue near misses of red's clues blue, the assassin marked. The demo bundle is republished with it.

## 2026-10-27 — How often spymasters re-clue their own pending words

Asked as the first, free step towards a history-aware spymaster: how often does a clue go back to own words an earlier clue of the same team was meant for and the guesser has not found ("pending")? scripts/tools/reclue_rate.py replays recorded games and recomputes each clue's targets as the play server's "Meant for" does (the `number` own words the model's listener rates highest at that position), and compares the re-clued count with chance (`number` × pending / own left, the targets drawn at random from the own words left).

Expected: some re-clueing, since late in a game few words are left. Found, on the comfort arena (holdout_v1_gptoss_subset_guess):
- the incumbent over all 2,798 games: 10,261 clues after its first, 7,522 with pending words; 73.8% of those re-clue at least one; 7,906 re-clued targets against 6,795 by chance (+16%); 480 clues (4.7%) repeat a clue word it already gave;
- margin_value_overpromise_listener at λ = 1 (its 200 games): 67% re-clue at least one, 460 against 413 by chance (+11%), 28 repeats.

So re-clueing is the norm and above chance. Under the arena's memoryless guesser it is rational: a pending word is never found unless clued again. It would not be with a human, who goes back to old clues with spare guesses. The first run over every game was killed for memory (each worker loaded every challenger); `--seat-has` computes only one seat's targets, so one model per worker.

## 2026-10-27 — Why floored_overpromise at λ = 1 gave FRY 1 needing 4 (seed 1815732427)

Blue needs Fall, Row, Bark, Pan; red needs only Penguin. V(1, 4) = 0.994, so every clue is worth ~0.008 P(win). Under the strict STOP listener no clue has a real chance of clearing all four: best OAR 4 at 0.0003, KITCHEN/WOOD 4 at 0.0002; TREE and AUTUMN put the assassin (Apple) first. The remaining hope is red missing (~0.6%), where one safe word helps, so FRY 1 (Pan 0.99). The floor makes the 1 decisive but is not the cause: without it a safe 1 still wins (0.0078 vs OAR 4 at 0.0047); only with no penalty does OAR 4 lead, by 0.0002. The model is right given its beliefs; the beliefs are what is wrong for a human: the STOP listener does not know the guesser must clear four and would keep going, and V from gpt-oss games writes off a side whose opponent is on its last word more firmly than human play would.

## 2026-10-27 — Clue history: click a clue to see the board as it was

Each clue in the game page's history now opens the board as it stood when the clue was given, in spymaster view: every card in its true colour, the cards revealed by then faded, the clue's targets ringed in gold and its near misses dashed; "Back to the final board" returns. The page keeps the revealed state at each clue (`before`), so this is client-side only and view-only (play does not resume from there). Checked by driving the page's script in node against the live server (seed 4010, clue 3 LOW 3: 2 cards faded, targets and near misses marked, back restores the final board's 5).

## 2026-10-27 — Probe: does gpt-oss go back to earlier clues when shown the game so far?

scripts/data/probe_history_guesser.py; answers in table `turn_probe` of cache/llm_store.db (backup cache/backups/llm_store_2026-10-27_pre_history_probe.db). A new turn-level prompt (turn-v1): the clue and number, the board, the rules (up to number + 1 guesses, a wrong guess ends the turn, stop at any point), and the words it would guess in order. It deliberately does not say guesses may go to earlier clues' words, since that is what is measured. Arms differ only in an optional history block (every clue of both teams, with what each guess turned out to be) and an optional score line. Positions from the comfort arena at the incumbent's clues: *main*, 300 later clues with pending own words none of which the current clue targets (one per game); *desperate*, 100 where the opponent has one word left and we have 3+.

Expected: with the history, some spare guesses go to pending words; with the score, more guesses when desperate. Found (899 calls, the rest identical prompts already answered; ~$0.04 by tokens; no failures):

| set | arm | words listed | fewer than the number | used the +1 | listed a pending word | own found | wrong guess |
|---|---|---|---|---|---|---|---|
| main (number 2.00) | none | 1.95 | 3% | 1% | 3.3% | 1.56 | 29.0% |
| | history | 1.92 | 3% | 0% | 3.3% | 1.55 | 27.7% |
| | history + score | 1.96 | 2% | 1% | 2.7% | 1.53 | 29.0% |
| desperate (number 2.22, 3.82 own left) | history | 2.15 | 3% | 0% | — | 1.58 | 39.0% |
| | history + score | 2.20 | 2% | 3% | — | 1.64 | 41.0% |

(In the desperate set the clue may target pending words, so "listed a pending word" is not meaningful there.)

So gpt-oss treats the number as a quota: it lists exactly `number` words 96–97% of the time, almost never takes the +1, and the history changes nothing (pending words listed 3.3% with and without it). Told that it needs 3+ words while the other team needs one, it still lists about the number. gpt-oss at low effort is therefore not a proxy for a guesser that remembers or reads the score, and a history-aware arena built on it would not reward a history-aware spymaster. Evidence for the human behaviour has to come from humans (logging games on the play server), or from a prompt that states the rule, which would measure what the model can do when told rather than what a player does unprompted.

## 2026-10-28 — Which board words the listener booster gets most wrong

The user noticed category clues (ASIA, ANIMAL) leaving it unclear whether a member of the category or a loose associate is meant, and asked whether the listener's largest losses cluster in a category such as locations, which a one-hot "board word is a location" feature could flag. scripts/tools/word_loss.py scores listener_gbt_assoc_profile.txt (the booster of the incumbent and of floored_overpromise_listener) on val, `held-out words, generated` and its Sonnet 5.5 copy, one event per pick. Per word or category, over every event it was a candidate in: picks O against the booster's expected picks E (sum of p), with a 95% bootstrap over boards, and the mean surprise (−log p) when it was picked. A feature can only help if O/E departs from 1 for a whole group. Categories are the WordNet lexicographer file of the word's first noun sense.

Expected: locations (or animals) systematically mispredicted. Found:
- **Categories are calibrated where it matters.** On val (training vocabulary, 15,638 events) every category's O/E is within 0.87–1.09; locations 0.98 [0.93, 1.03], animals 1.00. On the held-out words locations are 0.96 [0.88, 1.04] (gpt-oss) and 0.90 [0.82, 0.98] (Sonnet 5.5). Some held-out categories depart more (body 0.67–0.73, possession 1.27–1.37), but the held-out vocabulary is 150 words, so a category there is a handful of words and the bootstrap over boards understates the uncertainty.
- **Polysemy is calibrated too.** O/E by WordNet sense count is 0.98–1.02 on both gpt-oss sets; Sonnet 5.5 slightly under-picks words with 11+ senses (0.93). The booster already reads `n_senses`.
- **The large errors are single words, worse on new vocabulary.** Held-out, gpt-oss: Code 2.50, Seal 2.16, Boot 1.99, Bridge 1.86, Cell 1.76 picked more than predicted; Honey 0.48, Square 0.54, Dwarf 0.55 less. Sonnet 5.5: Atlantis 2.25, Bermuda 2.06, Superhero 1.81; England, India, Australia about 0.6. On val the worst are milder (Saturn 0.52, Engine 1.44). The booster partly learns training words through word-level constants (norms, mean similarity), which new words do not get.
- **The category-clue ambiguity is real but not systematic.** For location clues, a picked location costs 0.7–0.9 nats of surprise and a picked non-location 1.7–2.3; animal clues the same (0.8 vs 2.0). So the booster bets on category members and is badly surprised when the guesser goes for an associate, but on average it has the split right (same-category O/E 0.85–1.02 for locations, 0.92–1.17 for animals). That is uncertainty the features cannot resolve, not a bias a flag would fix, and the booster already knows category membership directly through `isa` / `isa_n` (is the word a kind of the clue, and how many board words are).

So a location flag is unlikely to help this booster. What the errors point to instead is word-specific knowledge on unseen words, and the guessers here are gpt-oss and Sonnet, not a human.

## 2026-10-28 — floored_overpromise_listener in the comfort arena

At the user's request. Comfort arena as before (suite configs/eval_suite_gptoss_subset_guess.json, two-step gpt-oss guesser with the strict "guess" set, assoc_profile_listener as the fixed opponent, 100 boards × 2 games, none discarded). `floored_overpromise_listener:646834c252ac` (λ = 1, floor 0.05), 776 s. Store backed up first (cache/backups/llm_store_2026-10-28_pre_floored_arena.db). DeepInfra credit $9.15 before; $9.14 straight after, but usage lags, and the margin runs cost ~$0.08 each. Auto top-up off.

Expected: wins about the same as margin V at λ = 1 (the floor only changes positions where one_word < 0.05, mostly two or more words behind late), and somewhat more comfort, since those are where the unconnected all-in clues came from.

| model | win% (95% CI) | boards both ways | sign p | assassin (it vs opp) | mean k (it vs opp) | comfort (95% CI) |
|---|---|---|---|---|---|---|
| margin V + overpromise 1.0 (floor 0) | 51.5 [46.0, 57.0] | 18 vs 15 | 0.73 | 10 vs 7 | 2.12 vs 2.21 | 0.883 [0.866, 0.901] |
| **floored, 0.05** | 51.5 [46.0, 57.5] | 18 vs 15 | 0.73 | 9 vs 8 | 1.97 vs 2.20 | 0.912 [0.898, 0.924] |

Found: as expected. Wins identical, comfort +0.029 (unpaired intervals barely touch), mean number 2.12 → 1.97. It is not on the frontier: overpromise 0.5 strict (52.0%, 0.929) beats it on both axes, at sample sizes where none of these win rates differ significantly. The arena guesser takes the number as a quota and ignores the score (history probe, 2026-10-27), so the floor's purpose, fewer clues a human would not chase when behind, is only partly visible here.

## 2026-10-28 — Notebook: the value function, the current model, comfort

For the professor, at the user's request: `notebooks/value_model_comfort_1028.ipynb`, built by `scripts/tools/build_value_model_notebook.py` (then nbconvert `--execute --inplace`); no API calls. Three sections, formulas in LaTeX with the data read from cache:
1. V(a, b): the counts grid, raw rates, the logistic fit (features and binomial loss), shrinkage toward it (20 pseudo-games, why it is needed: (9, 2) at 0.385 on 13 games), the monotone projection with margin 0.5, one_word, and the √n weighting check (V changes 0.0003 game-weighted; the fit is worse; opening one_word 0.020 → 0.010).
2. floored_overpromise_listener: shortlist, the strict STOP listener (data, loss, fit), the turn recursion W_k(F), and where λ and the floor enter.
3. Comfort: definition, why stored answers, the comfort/win table for every comfort-arena model and the scatter.

One thing made explicit while writing it: in this model the ranking booster (assoc profile) supplies the feature columns and the shortlist step, but its own predictions do not enter the choice; every shortlisted clue is valued under the STOP booster.

## 2026-10-28 — Demo bundle republished, starting on the current best model

At the user's request, for running the model on the laptop. The play server's game page now starts on `floored_overpromise_1` (λ = 1, floor 0.05) instead of the incumbent; `--spymaster assoc_profile` gives the old start. DEMO.md's menu paragraph described the September menu and now names the current entries. Expected: no new data files needed, since every file the floored model reads is on the bundle list. Found: the rebuilt bundle (583 MB, zip 435 MB, 29 cache files, none missing) run with its own code and cache lists 18 entries and gives BRANCH 3 on seed 12345 for both the floored model and the incumbent, the same clue as the repo. It also carries the clue-history snapshots (3c60936), which the 10-27 zip predates. Republished to the private release `shanelee2027/codenames-demo`, tag `demo`. A laptop clone needs only `git pull`: its cache already has every file.

## 2026-10-28 — Does the comfort arena still separate good from bad models?

At the user's request: under the two-step guesser recent models all land near 50% against the incumbent, which could mean they are close or that the guesser flattens differences. Test: the incumbent against two older, weaker models on the comfort arena (suite configs/eval_suite_gptoss_subset_guess.json, 100 boards × 2). Store backed up first (cache/backups/llm_store_2026-10-28_pre_sanity_arena.db). ~520 s per run.

Expected, from the old ranking guesser on the same boards (suite holdout_v1_gptoss): the incumbent beat learned_listener 56.7% (194 games); learned_listener beat expected_words (sigma 1.5, same identity ef81daa9636a) 68.6%, so the incumbent should beat expected_words by more than that.

| incumbent vs | win % (95% CI) | boards won both ways | sign p | assassin losses (them vs incumbent) | old guesser |
|---|---|---|---|---|---|
| learned_listener | 53.5 [47, 60] | 24 vs 17 | 0.35 | 4 vs 7 | 56.7 |
| expected_words | 79.0 [73, 84] | 59 vs 1 | < 0.0001 | 21 vs 7 | (learned 68.6) |

Found: the ordering survives. The baseline loses by about 30 points and learned_listener by 3.5, within noise of its 6.7 under the old guesser. So the guesser still rewards better clueing; the recent models near 50% are close to the incumbent, and a 200-game arena (interval about ±6.5 points) cannot resolve gaps of a few points.

Also: notebooks/value_model_comfort_1028.ipynb cut to a formula sheet at the user's request (definitions, formulas, the counts / shrinkage / V / one_word / charge tables, the comfort table and scatter; the explanations, the sqrt(n) check and the caveats removed).

**Direct test under the old guesser (same day).** incumbent vs expected_words (sigma 1.5) on holdout_v1_gptoss, the old ranking guesser; store backed up first (cache/backups/llm_store_2026-10-28_pre_old_guesser_check.db). 347 s; 10 boards discarded (gpt-oss gave no usable ranking). Expected: if the new guesser flattens gaps, a larger margin here than its 79.0%. Found: 73.9% [67, 80] on 90 boards, boards won both ways 47 vs 4, assassin losses 19 vs 12. Paired on the boards both guessers played (bootstrap over boards), new minus old:

| incumbent vs | boards | old guesser | new guesser | new − old (95% CI) |
|---|---|---|---|---|
| expected_words | 90 | 73.9 | 78.9 | +5.0 [−1.7, +11.7] |
| learned_listener | 97 | 56.7 | 53.6 | −3.1 [−11.3, +5.2] |

Neither difference is significant and they go opposite ways, so there is no sign that the two-step guesser compresses win rates. The recent models' ~50% means they are close to the incumbent.

## 2026-10-29 — Public play page for the presentation

At the user's request, a version of the game that strangers can try through a Cloudflare quick tunnel. `play_server.py --public` serves `webplay/public.html` at `/`: the game page with the model picker, the tab bar, the explanatory footer and the per-clue model label and timing removed, keeping the board, the move log, and the after-game clue history with its board snapshots (meant-for / near-miss rings). Every clue comes from `--spymaster` (default `floored_overpromise_1`), whatever the request names; only `/api/board`, `/api/clue` and `/api/explain` answer, and the blind study and compare pages are off, so a visitor cannot write to `cache/human_eval.jsonl` or the compare log. The play server makes no API calls, so a visitor cannot spend credits.

Expected: the same clues as the normal page. Found, through the tunnel: VOLUNTEER 3 on seed 16 with `"spymaster": "assoc_profile"` in the request (overridden), `/eval`, `/compare` and `/api/spymasters` 404. About 2-3.5 s per clue for this model on this machine, one clue at a time behind the engine lock; not load-tested. `cloudflared` 2026.10.6 was run from the session scratchpad (checksum checked against the release notes), not installed.

## 2026-10-30 — Board words from Codenames Duet

Why: a board from the official online game (codenames.game) had 12 of its 25 words outside our list. A public word-list repo (github.com/sagelga/codenames, English packs) has the base game's 400 and Duet's 400: our 400 are exactly its base-game list, and all 12 missing words are in its Duet list, so the online game mixes the two. Duet adds 399 words new to us. At the user's request these are now board words the model can play; the list itself is in `data/word_packs/duet.txt`, which is gitignored like the rest of `data/` (Czech Games Edition's content, and the repo is public).

How: the side tables all take their board words from the similarity tensor's board axis, so `scripts/data/extend_board_vocab.py` appends the 399 as columns 400-798 in all three spaces, then each table's own build script reruns. Two things must not move: the 400 base words' values, which the boosters were fitted on, and anything normalised over the board axis. `clue_stats` (each clue's mean and sd over the board words) is not rebuilt, and `build_extra_space_sims.py` now z-scores over the base 400 only, so a Duet word is scored on the same footing without changing any existing z. `scripts/tools/check_board_extension.py` compares every table with its copy in `cache/backups/pre_duet_2026-10-30/` (backup of all 21 files taken first).

Expected: the old columns reproduced exactly. Found:
- tensor: all three spaces reproduce the 400 old columns bit for bit (max diff 0), so the new columns come from the same recipe. 'St. patrick' has no Numberbatch or Wikipedia2Vec vector (NaN there).
- SWOW, ConceptNet, gpt-oss associations, entity vectors, word stats: unchanged in the old columns.
- GloVe-840 / fastText (`extra_sims`): the rebuild differed by up to 7e-6 on 91-94% of the old entries. Not the extension: rebuilding on the original 400 words alone gives the same gap, so the original table was built under slightly different numerics. `--append` keeps the stored values for words already in the table and adds only the new columns; after it, unchanged.
- gpt-oss: 307 of the 399 already had association lists (they are clues in our pool); the other 92 got 5 lists each (`collect_associations.py --board`, now reading the tensor's board words): 460 calls, 0 failed, 47.8k tokens in and 94.4k out, about $0.018. None of the 92 is a pool clue, so no playable clue's features changed. `build_assoc_profile.py --words-only` adds their lists without recomputing the per-clue rows.
- End to end: `floored_overpromise_1` gives the same clue and score (to 6 decimals) as the still-running old server on seeds 11-13 (MUM 3, THRUST 3, CENTS 3); boards with 11-12 Duet words get clues in 2-4 s. 496 tests pass.

WordNet and GPT-2 (same day). The tables built from WordNet (`wordnet_sims`, `wordnet_senses`, `isa_sims`, `lexical_sims`, `n_senses` in `word_norms`) and from GPT-2 (`lm_pmi`) read their data from `~/nltk_data` and `~/.cache/huggingface`, outside the project directory; the existing tables were built from them on 2026-09-18 to 09-30. With the user's OK, both were copied once into the project (`data/nltk_data`, 36 MB; `data/models/gpt2-large`, 3.1 GB, gitignored) and nothing outside was changed. To rebuild without leaving the project: `NLTK_DATA=data/nltk_data` for the WordNet scripts, and `--model data/models/gpt2-large` with `HF_HUB_OFFLINE=1 HF_HOME=data/hf_home` for PMI.
- The five WordNet tables: unchanged in the old columns except `lcs_depth` in `wordnet_sims`, which differs on 2,648 of 4.46M old entries (0.06%) while `wup` from the same pass is identical, so most likely which of two equally good shared ancestors is reported (not checked). No booster reads `lcs_depth`; only `build_policy_features.py` (the clue-policy model's stored features, not rebuilt) does. Left as rebuilt.
- PMI scores all board words in one fp16 batch per clue, so a rebuild over 799 words would move the stored 400. `build_lm_pmi.py --append` scores only the words the table lacks and keeps the rest: 54.8 min on the GPU for 399 words; old values unchanged.
- The public server, restarted, gives clues on Duet-heavy boards in about 2-4 s; the base-word engine still gives MUM 3, THRUST 3, CENTS 3 on seeds 11-13.

Play: the game page (`play_server.py`) now draws boards from every board word the model has features for, the tensor's 799 (`--words base` for the old 400). The eval and compare pages stay on the base 400, so the seeds in their logs still name the same boards. A seed names a board only together with its word list: game seeds from before today show different boards now. Training and the frozen eval suite are untouched, and the Duet words were never in any training data.

## 2026-10-30 — The online game's own word list

Why: a board from codenames.game had SPEEDOMETER, which is in neither the printed base game nor printed Duet. The site's word packs are in one of its public script files: by default it deals from "Codenames" (400) and "Codenames: Duet" (400), with no word in both, and six optional 20-word bonus packs that are off unless a host turns them on. Its packs are edited versions of the printed boxes: 742 of its 800 words were already ours, it has 58 we lacked (24 base, 34 Duet: towel, umbrella, lighthouse, Snow White, ...), and it drops 57 of ours, mostly vague words (part, row, figure, mark, second). The 800 are in `data/word_packs/codenames_online.txt` (gitignored, like `duet.txt`).

How: the same pipeline as Duet, after a backup of the 21 tables in `cache/backups/pre_online_2026-10-30/`. `extend_board_vocab.py` appended the 58 (799 -> 857 board words; all three spaces reproduce the 799 old columns exactly; every new word has a vector in every space). gpt-oss association lists for the 16 of the 58 not already in the clue pool: 80 calls, 0 failed, about $0.002. Then every side table's own script, with `--append` for `extra_sims` and PMI (9.1 min on the GPU) and `--words-only` for `assoc_profile`. All jobs ran on 8 of the 16 cores (`taskset -c 0-7`), at the user's request from now on.

Expected: the old 799 words' values unchanged. Found: `check_board_extension.py --backup cache/backups/pre_online_2026-10-30` reports every array the same except `lcs_depth` in `wordnet_sims` again, on 4,294 of 8.9M old entries (0.05%, at most 3 levels), with `wup` identical. So it is not deterministic between WordNet rebuilds, the most likely cause being the tie between equally deep common ancestors noted above. No booster reads it.

Play: the game page now deals from the site's exact 800 by default (`--words online`); `--words all` is every board word with features (857) and `--words base` the 400. The engine stops at start-up if an online word has no features rather than dealing a board the model cannot read. One clue on an online board: CLOTH 3 in 4.7 s, cold.

## 2026-10-31 — Does the listener's accuracy carry over to the online words?

Why: the boosters were trained on boards from the base game's 250 training words, and the online game deals from 800 words of which 424 are outside the base 400 and skew differently (more characters and proper nouns, more concrete objects). Every feature describes a (clue, word) pair rather than the word's identity, so accuracy could carry over, but the feature distributions on these words could also differ from anything the boosters were fitted on. If it drops, resample training positions over the 800 and retrain; if it holds, that buys little.

How: a test set generated exactly like `held-out words, generated` (`collect_listener_data.py --vocab online --n 2100`: same clue mix, k and gpt-oss low-effort guesser), on boards from the 424 online words outside the base 400, seeds from 7,000,000 (`listener_training.ONLINE_COLLECTED_BASE`). 1,877 positions planned, 44 min plus a 3-min top-up, about $0.19; 25 never got a usable answer. 1,790 resolve. `eval_listener_accuracy.py --sets "held-out words, generated" "online words, generated"` scores the four default boosters on both. The two sets share no boards or clues, so the comparison between them is not paired; the comparisons between boosters within a set are.

Expected: some drop on the online words. Found: none. McFadden R², pooled [95% CI over boards] and by pick:

| set | booster | R² | pick 1 | pick 2 | pick 3 | pick 4+ | vs incumbent |
|---|---|---|---|---|---|---|---|
| held-out words | incumbent | 0.3186 [0.3017, 0.3354] | 0.556 | 0.228 | 0.091 | 0.015 | |
| | assoc_profile | 0.3404 [0.3240, 0.3568] | 0.583 | 0.245 | 0.116 | 0.023 | +0.0218 [+0.0170, +0.0265] |
| online words | incumbent | 0.3343 [0.3168, 0.3523] | 0.563 | 0.243 | 0.111 | 0.040 | |
| | assoc_profile | 0.3493 [0.3315, 0.3675] | 0.583 | 0.260 | 0.119 | 0.040 | +0.0150 [+0.0105, +0.0195] |

(conceptnet and assoc in between, as on the held-out set; the conceptnet gain over the incumbent is +0.0008 [-0.0027, +0.0039] on the online words against +0.0048 on held-out.) The current booster's R² is the same or slightly higher on the online words at every pick, so the training vocabulary is not holding the listener back on them, and on this evidence resampling over the 800 would not raise accuracy by much. The gains of the newer boosters over the incumbent are about two thirds as large on the online words, the association-list features' in particular, so they are partly tied to the base vocabulary. Only the gpt-oss guesser was used; no Sonnet copy.

Found on the way: 62 positions were dropped because their board has "St. patrick", the one online word with no Numberbatch or Wikipedia2Vec vector; feature extraction refuses a board with a missing similarity. The spymaster hits the same wall: on such a board (seed 71 of the online pool) it gives THE 1 with score 0, i.e. no clue was scorable. About 3% of online boards contain the word. Not fixed yet.

## 2026-11-01 — St. patrick gets a vector

Why: "St. patrick" (a Duet word, also in the online packs) had no vector in Numberbatch or Wikipedia2Vec, so its tensor columns were NaN there, feature extraction refused every board holding it, and the spymaster's clue on such a board was THE 1 with score 0 (about 3% of online boards). The lookup splits a multi-word name into parts and averages them only if every part has a vector, and neither file has "st." with the period. Numberbatch does have `saint_patrick`, and Wikipedia2Vec has `saint` and `patrick`.

Two options. (a) Spell out abbreviations ("st." -> "saint", "mt." -> "mount") before every lookup: consistent across spaces, but GloVe has "st." and already gave St. patrick a vector (the mean of "st." and "patrick"), which this would change; `extend_board_vocab.py` refused to write it for that reason. (b) Spell them out only when the name as written gets no vector. Chosen: (b), so no word that resolves today changes. `_embedding_lib.resolve_board_vector` tries the written form, then the spelled-out one (joined token, else mean of parts); `lookup_tokens` gives every token either pass may read.

`extend_board_vocab.py` now also (1) stops before writing if a new word has no vector in some space, which would have caught this when Duet was added, and (2) with no new words, fills a column that was entirely NaN in a space if the lookup now resolves it, still requiring every other column to come out identical. Its `board_note` in `similarity_meta.json` had also gone stale on the second extension ("first 799 board words are the base game's"); it now appends a range per extension, and the current note is corrected by hand.

Expected: St. patrick filled in two spaces, nothing else moved. Found: GloVe, Numberbatch and Wikipedia2Vec reproduce every other column exactly; St. patrick gets `saint_patrick` in Numberbatch and the mean of `saint` and `patrick` in Wikipedia2Vec. Against `cache/backups/pre_saint_2026-11-01/` the only tensor column and the only `word_stats` row that changed are St. patrick's. On the online pool's boards with St. patrick: seed 71 now BURN 3 (for Ash, Smoke, Laser), seeds 130, 195, 243 COMPUTING 3, SKY 2, GREENS 3, each in 2-5 s. 500 tests pass (4 new, `tests/test_embedding_lookup.py`).

Not redone: the 62 positions of the online-words test set that were dropped for this reason are still out of the cached set (`listener_net_sets.pkl`), so its numbers above stand on 1,790 positions.

## 2026-11-01 — Which words does the booster get wrong?

Why: the user asked whether some kinds of word (St. patrick, Homer) are harder for the listener booster. `scripts/tools/word_difficulty.py` scores `listener_gbt_assoc_profile.txt` on the two generated test sets (574 words no model was fitted on: the 150 held-out base words and the 424 online words; 3,659 positions, 9,071 pick events, gpt-oss rankings). The online set was reloaded first so its 62 St. patrick positions are in (1,852 positions now). Two options were weighed for the word kinds: properties already in cache/ (WordNet, Brysbaert norms, which vectors exist) or LLM-assigned categories (character, place, ...); the first is free and reproducible, so it came first.

Per word, O/E = picks by the guesser over the booster's expected picks (sum of p over every event the word was a candidate in): above 1 the booster underrates the word, below 1 it overrates it. Since every event has one pick and its p sum to 1, groups' O/E show how probability is misallocated between groups. Log-gain = mean log(n p) over the events the word was picked in: how much better than uniform the pick was foreseen.

Expected: proper names and multi-word names worse. Found (95% bootstrap over positions):
- Held-out base words and online words: O/E 1.00 both, log-gain 0.871 vs 0.876. No vocabulary gap, as the R² test found.
- Proper names are overrated: first WordNet sense a proper name (49 words: countries, cities, people, characters) O/E 0.91 [0.85, 0.97]; words not in the Brysbaert norms (47, mostly the same names) 0.85 [0.79, 0.91]. When the guesser does pick one, it was foreseen as well as any other word (log-gain about average).
- Multi-word names (14) are overrated and worst foreseen: O/E 0.85 [0.74, 0.98], log-gain 0.72 [0.50, 0.92] against 0.87 overall. They are exactly the 14 words with no fastText and no GloVe-840 vector (`build_extra_space_sims.py` has no mean-of-parts fallback), so the weakness may be the two missing features rather than multi-wordness; the two cannot be separated here.
- Rare and very concrete words are foreseen less well (log-gain 0.73-0.79 in the two lowest frequency quartiles against 1.01 in the highest; 0.77 in the most concrete quartile against 0.90-0.92), but are not systematically over- or underrated. Sense count shows no O/E effect.
- The largest single-word errors are underratings of short, many-meaning common words: CODE O/E 2.50 (z +8.7), SEAL 2.16, BOOT 1.99, MASK 2.60, BRIDGE 1.86, KEY 1.62, BUG 1.75, CELL 1.76, LEAD 1.72, PAPER 1.51, each with a log-gain near 0: the guesser picks them on clues where the booster gives them about a uniform share. With 574 words about 1.5 would pass |z| > 3 by chance; these are far beyond that. Overrated: POTATO 0.34, GRACE 0.41, SAW 0.37, HONEY 0.48, COLUMBUS 0.31, SMELL 0.37.
- Asked about: Homer O/E 0.65 (z -1.4), St. patrick 0.39 (z -2.5), Pegasus 0.34 (z -2.4), Snow White 0.65 (z -1.4), Tarzan 0.89 (z -0.5). Named characters lean overrated, but singly only St. patrick and Pegasus are near significance, and with 574 words tested even those could be chance.

## 2026-11-01 — A split of the online words, and new training data on it

Why: the user wants the next listener trained on data that includes the online game's words, with a fresh train/held-out split of its 800 (about 550/250) rather than the base game's 250/150. Two options were put to the user: keep the old 150 held out and hold out ~150 online-only words besides (the Sonnet 5.5 held-out set and every past model stay comparable), or split the 800 afresh (cleaner for the online game; past held-out numbers stop being comparable for the new model and its headline test set must be rebuilt). The user chose the fresh split.

One constraint on "fresh": the ~25k existing training positions were all generated on the old 250 training words, so any of those words held out now would sit on thousands of training boards and that data would have to go. So the 250 are drawn uniformly (seed 2026) from the 566 online words that were not old training words: the old held-out words on the site (142) and the online-only words (424). Result (`board.py::load_online_split`): 550 training words (234 old training words, 74 old held-out words, 242 online-only) and 250 held out (68 old held-out, 182 online-only). Two random eval boards share about 625/250 = 2.5 words, against 4.2 at H=150. `board_words_holdout.txt` is untouched, so the frozen eval suite still deals the boards every past result was played on; for a model trained on this split 74 of its 150 words are training words, and that model is judged on the new held-out list instead.

Data, at the user's budget of $2 of gpt-oss credit (credit about $8.71 before, auto top-up off): generated positions exactly as before (`collect_listener_data.py`), seeds from 8,000,000 on the 550 (`--vocab online_train --n 11300`: 9,896 positions planned, est $1.01) and from 9,000,000 on the 250 (`--vocab online_holdout --n 2100`: 1,826 planned, est $0.19, a test set only), then graded relatedness labels for the STOP booster on the training positions (`collect_relatedness.py --sets "online train" --max-calls 10000`, about $0.70). `train_listener_net.load_sets` has both as sets ("online train", "online held-out words, generated"). Running unattended, about 9 hours at the measured 0.7 calls/s.

## 2026-11-01 — Multi-word names get their WordNet and GloVe-840/fastText features

Why: the 16 multi-word board words (Ice cream, Loch ness, New york, Scuba diver from the base game; Big bang, Snow white, Robin hood, ... from the online packs) had several feature groups blank. Not because the data lacks them: `build_wordnet_sims.py`, `build_lexical_sims.py` and `build_word_norms.py` asked WordNet for "robin hood" with a space, while WordNet spells it robin_hood (`build_isa_sims.py` and `build_wordnet_senses.py` already joined with underscores); and `build_extra_space_sims.py` had no mean-of-parts fallback, which the tensor's spaces have. With underscores WordNet has 13 of the 16 (not Mona Lisa, Notre Dame, Snow White). The word-difficulty test above found these words overrated and worst foreseen.

The fix changes values in columns the current model (`floored_overpromise_1`, live on the site) reads, for words it was trained on as blanks. Two options were put to the user: fix the tables in place and measure the current model before and after, reverting if it gets worse; or write fixed copies that only a new model reads, which needs per-model table loading. The user chose in place.

How: the three WordNet lookups now join with underscores like the other two; `build_extra_space_sims.py` gives a board word without a token of its own the mean of its parts (`_embedding_lib.resolve_board_vector`), keeps z-scoring over the base words with a token of their own (the same set as before, so no stored value's footing moves), and with `--append` fills columns that were entirely NaN. Backup of the four tables in `cache/backups/pre_multiword_2026-11-01/`.

Expected: only the multi-word words' columns change. Found: GloVe-840 and fastText filled for all 16, `wup`, `gloss_c_in_w`, `gloss_jaccard` and `n_senses` for 13; no cell of any other word changed, except `lcs_depth` again (3,895 cells, the rebuild noise noted on 2026-10-30; no booster reads it).

Current model, `listener_gbt_assoc_profile.txt`, R² before -> after, features recomputed for the three test sets (328-646 positions of each hold a multi-word word): held-out words generated Sonnet 5.5 0.3309 -> 0.3308; held-out words generated (gpt-oss) 0.3404 -> 0.3408; online words generated 0.3485 -> 0.3489; every pick within 0.002. Neutral, so it stays. Expected: the booster saw these features blank on multi-word words in training, and learned little from them there; a model trained on the filled values is where a gain could show.

## 2026-11-01 — Word-kind features (for the next model)

Why: the word-difficulty test found proper names overrated and many-meaning common words (CODE, SEAL, KEY, BRIDGE) underrated by up to 2.5x, and neither is a property of a (clue, word) pair. Discussed with the user: a proper-name feature and a "hub" feature are worth adding; a multi-word flag is not (the model can already see a multi-word name through its missing features, and only 2-4 training words are multi-word, so the flag would identify words rather than describe them).

How: `codenames/word_kind.py`, built by `scripts/data/build_word_kind.py` into `cache/word_kind.npz`: `proper_share` (share of the word's WordNet senses that are named instances), `hub_assoc` (share of the 11,145 pool clues whose gpt-oss association lists name the word) and `hub_z` (share of pool clues for which the word's z is >= 2, over the three tensor spaces). All against fixed references, so adding board words never moves another word's value. Appended as the last feature block (72 features) through `APPENDED_TABLES`, so a booster loads the table only if it reads one of the three; `listener_training.complete_columns` appends both later blocks to cached positions.

Found: values look like the intent. `hub_assoc` mean 0.0071; CODE 0.021, BRIDGE 0.025, KEY 0.0135 (2-3.5x the mean), POTATO 0.0037, names 0.0002-0.003 (Homer 0.0008). `proper_share`: Australia, Robin Hood, St. Patrick 1.0, Homer 0.33, KEY 0.05, CODE 0. `hub_assoc` and `hub_z` correlate at 0.46 (Spearman), so they are not one measure twice. The current model is untouched: `floored_overpromise_1` still gives MUM 3 (0.444449), THRUST 3, CENTS 3 on seeds 11-13. 502 tests pass.

## 2026-11-01 — A text-embedding space (for the next model)

Why: every embedding in the feature set is a static word-vector model (2013-2019), so a multi-word name gets a phrase token at best and otherwise the mean of its words' vectors (Robin Hood as bird plus garment). The user asked for better data for such words and approved downloads; three options were weighed: Wikipedia2Vec entity vectors (already on disk), word2vec Google News phrase vectors, and a current open text-embedding model. The entity vectors turned out to be in the model already: `ent_rank`/`ent_has` read exactly those vectors, for the same 11 of the 16 multi-word names, so putting them into the tensor's Wikipedia2Vec column too would repeat them while changing columns the live model reads; skipped. The text-embedding model was added.

How: `scripts/data/build_text_sims.py` encodes the 11,145 pool clues and the 857 board words once (GPU, under 30 s) and stores the cosine z-scored per clue over the online game's 800 words (no older model reads it, so it is on the online split's footing from the start). Play only reads the table: no model is loaded live. Models downloaded into `data/hf_home` (gitignored, 2.3 GB). Three candidates were built and compared on the `val` positions (training vocabulary; the test sets were not looked at), by how often the space's top word is gpt-oss's first pick:

| space | top-1 | MRR |
|---|---|---|
| Numberbatch (tensor) | 0.633 | 0.740 |
| fastText | 0.603 | 0.715 |
| mixedbread-ai/mxbai-embed-large-v1 | 0.551 | 0.672 |
| sentence-transformers/all-mpnet-base-v2 | 0.548 | 0.670 |
| GloVe 6B (tensor) | 0.544 | 0.673 |
| BAAI/bge-large-en-v1.5 | 0.521 | 0.648 |

Expected: a current model to beat the static ones. Found: it does not on its own; sentence encoders are not trained for single-word association, and the comparison favours Numberbatch, from whose neighbours the training clues were generated. Whether it adds information the others lack can only be measured by training with it. mxbai kept (best of the three). Features `te_z`, `te_rank`, `te_gaptop`, appended last (75 features) like `g840_*`; `complete_columns` appends the block to cached positions and was checked equal to `extract()` on 200 positions. Current model unchanged (seeds 11-13 as before). 503 tests pass.

## 2026-11-01 — Normalisation over the online 800 (for the next model)

Why: the z-scored features (`z_*`, `gaptop_*`, `peak_z`, `cohesion`, `g840_z`, `ft_z`, ...) divide a clue's similarity to a board word by that clue's mean and sd over the base game's 400 words (`clue_stats.npz`; for GloVe-840 and fastText, `extra_sims.npz`). The online game deals from 800, so a model trained on the online split should be standardised over the words it is dealt from. The older models were trained on the base footing and must keep it.

How: both footings exist side by side, and a model says which one it reads.
- `build_clue_stats.py --words online` writes `clue_stats_online.npz`; `build_extra_space_sims.py --words online` writes `extra_sims_online.npz`. The base files are untouched; `--words base` reproduces the stored `clue_stats.npz` bit for bit (columns are sliced, not fancy-indexed, so the sums run in the same order).
- `word_kind.npz`'s `hub_z` is now counted against `clue_stats_online` (no existing model reads it) and was rebuilt.
- Play: a booster with a sidecar `<stem>.meta.json` reading `{"normalization": "online"}` gets the online tables in its bundle (`learned_listener.bundle_normalization`); without one it is "base", so every existing model loads as before.
- Training: `load_positions(..., normalization="online")` and `train_listener_net.load_sets(normalization="online")`, cached in `listener_net_sets_online.pkl` and in feature files whose name includes the footing.

Expected: the two footings differ by a small shift (the online 800 contain the base 400). Found: per clue, means move by 0.06-0.16 sd and the sd ratio is close to 1. On the 1,852 "online words, generated" positions, 15 of the 75 columns change (mean |difference| 0.004-0.43, largest `peak_z` and `gaptop_numberbatch`); the other 60, ranks and raw similarities among them, are identical. Current model unchanged: `floored_overpromise_1` gives MUM 3 (0.444449), THRUST 3, CENTS 3 on seeds 11-13. 503 tests pass.

## 2026-11-01 — Online split collection: done

The collection started 2026-11-01 00:52 EST (`collect_listener_data.py --vocab online_holdout --n 2100`, then `--vocab online_train --n 11300`, two passes each, then `collect_relatedness.py --sets "online train" --max-calls 10000`). It ran at 8 workers (76 rankings/min, about 6 s per call; the collector used 2% of a core) until the user asked whether it could go faster; it was stopped and restarted at 32 workers (253/min). Nothing was lost: every ranking is committed to `cache/llm_store.db` as it arrives and the plan is a function of the seed, so the restart reported 1,808 of 1,826 held-out positions and 1,053 training positions already cached. Store backed up first (`cache/backups/llm_store_2026-11-01_pre_workers32.db`). Finished 03:18.

- `online held-out words, generated`: 1,886 positions on 1,840 boards (the plan counts boards; a few boards carry two clues).
- `online train`: 9,980 positions on 9,891 boards, all with graded-v2 STOP labels.
- DeepInfra: November usage $1.67 at 03:18 (it lags), checklist balance unchanged, auto top-up off.

A fresh load of the older sets is not the base set cache any more: arena games since 2026-10-01 bought rankings on the arena boards, 848 more positions on seeds 0-100 (training words, which also redraws the train/val split) and 16,930 on the 100 held-out arena boards. The test sets used for comparisons (`held-out words, generated` and its Sonnet copies, the online sets) are identical in both. The new model is trained on the incumbent's exact train/val rows (by key) plus the new data, so that only the new data, the normalisation and the features differ.

## 2026-11-01 — Clue-history probe 3: can gpt-oss be prompted to go back to earlier clues?

Why: the user wants the model to learn not to re-clue words its guesser could pick up from an earlier clue. That needs a guesser that does pick them up. Three earlier probes (2026-10-06, 10-07, 10-27) found that gpt-oss, shown the history but not told it may use it, ignores it: a pending word (an own word an earlier clue was meant for, still unfound) is listed 3.3% of the time with or without the history. Those probes measured unprompted behaviour on purpose. This one asks whether a prompt can produce the behaviour.

How: `scripts/data/probe_history_rule.py`, the 10-27 probe's 300 *main* positions (later incumbent clues in the comfort arena with pending words the current clue does not target), the turn-level prompt (list the guesses in order, up to number + 1, stop at any point). The rule sentence, in the rulebook's terms: guesses need not be for the current clue; the extra guess exists so that a team can go back to an earlier clue. Arms differ in the rule, the history, the format and the reasoning effort. 2,070 calls, about $0.38 by tokens.

| arm | used +1 | pending listed | pending found | own found | wrong guess |
|---|---|---|---|---|---|
| history (10-27 prompt, low) | 0.3% | 3.3% | 3.3% | 1.58 | 27.3% |
| rule + history, low | 23.3% | 10.7% | 8.3% | 1.61 | 38.7% |
| rule, no history, low (control) | 7.7% | 4.3% | 4.3% | 1.55 | 35.7% |
| rule + history, low, name the earlier clues' words first | 25.0% | 16.7% | 13.7% | 1.65 | 40.3% |
| rule + history as a multi-turn chat, low | 12.0% | 6.0% | 6.0% | 1.60 | 34.7% |
| **rule + history, medium** | **50.3%** | **32.0%** | **22.8%** | **1.72** | **47.6%** |
| history, medium (control) | 0.0% | 7.1% | 6.4% | 1.54 | 33.6% |
| rule, no history, medium (control) | 1.3% | 4.7% | 3.7% | 1.48 | 37.0% |

Expected: the stated rule to move the rate. Found: it takes the rule and medium effort together. Neither alone does it (7.1% and 4.7%, against 32.0% together). The behaviour comes from the history: of the 144 guesses beyond the number in the medium arm, 76 were pending words; without the history, none were. At low effort, asking first which word each earlier clue meant mostly gets "null" (it names a pending word in 21.7% of positions), so low effort does not link an earlier clue to its leftover word. The chat form is worse than the summary. The cost of the behaviour: the medium arm uses the +1 half the time, and its turns end on a wrong guess 47.6% of the time against 27.3%; it finds 0.14 more own words a turn. 14 medium positions failed because 58 calls hit the 4,096-token cap (raise it for medium).

So a history-aware gpt-oss guesser exists: the rule prompt at medium effort. Whether humans go back to earlier clues as often (32%) is not measured: the game page does not log games, and `human_eval.jsonl` holds single turns.

## 2026-11-01 — Plan after probe 3 (made overnight; the user is away)

The user asked for plans for after the probe, and for work to continue overnight on decisions of my own, within about $2 of DeepInfra credit. The probe found a history-aware gpt-oss guesser: the rule prompt at medium effort. What follows from it, in order:

1. **Data (tonight, ~$0.60).** `scripts/data/collect_history_turns.py`: 2,000 turns from that guesser, one per comfort-arena game outside the probe's 300 games, a game's non-re-clue position where it has one. The probe's 300 stay the test set.
2. **A pickup model (tonight, free).** For each pending word: the probability that the history guesser lists it. Two ways a spymaster could use it:
   - *A. A term in the reward.* A clue's value gains the expected pending words found with the spare guess. It is local to the reward, and the listener is untouched. What breaks: it has to be told that a clue which targets a pending word picks it up anyway (or it counts the word twice), and it fixes the order (the clue's own words first, then the leftovers), which the data say is mostly but not always true (76 of 93 pending words came on the +1).
   - *B. A history-aware turn model.* The turn model's score for a word gets an additive history term, s(w | history) = s(w) + h(w), with s the existing booster, fixed, and h fitted on the 2,000 turns. This is the additive-correction form of the deferred sequential-listener plan. h = 0 recovers today's model, so the reward code and the search are unchanged, and the same model scores re-clueing and not re-clueing. What breaks: it needs the history in play (the game page has it), and s was fitted to "rank for this clue" rankings while h is fitted to turn lists, a different question.
   - Recommended: B. Tonight: fit h, measure it on the 300 held-out probe positions, and report.
3. **For the user to decide.**
   - A history-aware spymaster on s + h (a new model: spymaster file, config entry, version doc).
   - A history-aware arena: the rule-medium guesser as the arena's guesser, which is the only test that can reward the new spymaster (the current arena guesser cannot see the history). About $0.006 a game at measured rates, so ~$1.20 for 200 games.
   - Human evidence: the public game page does not log games. Logging them (clues, guesses, timing, no names) would measure whether people go back to earlier clues at the rate gpt-oss does when told. The players are strangers, so this is the user's decision.

The online-split model is trained tonight independently of this (`train_online_vocab_listener.py`).

## 2026-11-01 — History-aware guesser turns, and the history term h

**Data.** `scripts/data/collect_history_turns.py --n 2000`: the rule-medium guesser (probe 3) on 2,000 comfort-arena positions, one per game outside the probe's 300 games, a game's non-re-clue position where it has one (1,102 main, 898 re-clue). 1,271 calls, ~$0.68 by tokens (about 3,000 output tokens a call, twice the probe's), cap raised to 8,192 (30 calls still hit it; 7 positions failed). Only 1,271 calls for 1,993 answered positions: paired arena games often reach the same board with the same history and the same incumbent clue, so about 700 prompts were word for word repeats. They are counted once in the fit (1,216 distinct turns). Backup before the run: `cache/backups/llm_store_2026-11-01_pre_history_turns.db`. Rates as in the probe: an untargeted pending word listed in 33.1% of main positions (probe 32.0%), 6.4% of re-clue positions.

**The term** (`scripts/tools/fit_history_pickup.py`). It reads only what the guesser sees. An earlier clue of its spymaster is unfinished while its number exceeds the own words its turn found. For each word on the board, `link` = the strongest log P_c(w) over unfinished clues c (the incumbent's listener softmax for c over the words now on the board), measured from the uniform level, and `top` = whether w is such a clue's top word now. One conditional-logit event per listed word, logit = a·s(w) + b1·link(w) + b2·top(w), s the incumbent's listener score for the current clue. Fit on the 1,216 turns, tested on the probe's 297 answered turns (different games):

| model | all picks R² | picks beyond the number R² | pending-word picks, mean −log p |
|---|---|---|---|
| s only (a = 0.675) | 0.402 | −0.189 | 3.37 |
| s + one history term (a 0.644, b1 0.342, b2 0.086) | 0.431 | −0.026 | 2.52 |
| separate weights beyond the number | **0.495** | **0.293** | **1.28** |

With separate weights, within the number a = 0.757, b1 = −0.245, b2 = 0.466: the guesser follows the clue and slightly avoids earlier clues' words. Beyond it a = 0.070, b1 = 1.690, b2 = −0.984: it nearly ignores the current clue and goes by the earlier ones (b2 is negative because `link` already carries most of it; the two are correlated).

Whether the +1 is taken at all is a near coin flip: 46.2% of fit turns, 50.8% of test turns. A logistic on the strongest leftover link and the number barely predicts it (log-loss R² 0.038 fit, 0.051 test; weight 0.508 on the link). So *which* word the spare guess goes to is predictable from the history; *whether* it is spent mostly is not, beyond its base rate.

Expected: a history term that helps. Found: it helps most where it should, on the spare guess, and the shape is simple: two regimes (within and beyond the number) with three weights each, on top of the existing listener. This is the h of option B in the plan. Building a spymaster on it is the user's decision (plan, step 3); h and the take rate are what such a spymaster would read.

## 2026-11-01 — online_vocab_listener (trained overnight)

The model approved with the online split: retrain on the new data, with the online normalisation and the new feature blocks (docs/versions/online_vocab_listener.md). `scripts/pipeline/train_online_vocab_listener.py` fits four variants on identical rows: the incumbent's rows by key plus 8,485 online positions (1,495 more to validation), each in about 20 min on 8 cores.

Expected: the word-kind and text blocks to add on top of the new data. Found: they add on gpt-oss's sets and subtract on Sonnet 5.5's, both significantly (+0.0081 [+0.0046, +0.0116] on the online held-out words; −0.0035 [−0.0066, −0.0005] on Sonnet 5.5, paired against the 67-column variant). Listeners are judged on Sonnet 5.5, so the shipped booster is the 67-column one: +0.0053 [+0.0028, +0.0077] on the clean online held-out set and +0.0057 [+0.0028, +0.0087] on Sonnet 5.5 over the incumbent. A decision made overnight without the user; the 73-column booster is kept (`listener_gbt_online_vocab_kind_text.txt`).

STOP listener retrained the same way (`train_stop_listener.py` now takes `--base-booster`, `--normalization`, `--with-online`, `--out`): 0.4768 against the incumbent's 0.4689 on 1,520 online validation positions neither saw. Spymaster `online_vocab_listener` (registry, config, play server entry `online_vocab_1`, not the default; the running servers were not restarted). Same clue as floored_overpromise_1 on 13 of 20 online boards. 506 tests pass.

## 2026-11-01 — What re-clueing buys under the history-aware guesser

Why: before a history-aware spymaster is built (plan step 3, the user's decision), how much is there to gain from not re-clueing? `fit_history_pickup.py` now asks, for each pending word an incumbent re-clue targeted (484 words in 653 re-clue turns of the collected set): had the clue left it alone, what is the chance the history guesser spends the +1 on it? The counterfactual clue targets only its other words, taken as found; the +1 is taken with the fitted logistic; the word is chosen by the beyond-the-number weights without the current clue's term (0.070 there, and the counterfactual clue is unknown).

Expected: if leftovers were picked up most of the time, re-clueing would mostly waste capacity. Found: mean 0.197, median 0.163; 26.9% of the words above 0.3. It is an upper bound (in play the +1 also needs the clue's own words found first). Thus, even against a guesser that remembers, re-clueing a pending word usually still pays: the spare guess finds it about one time in five. A history-aware spymaster would change its clue where the leftover link is strong, which is about a quarter of re-clued words. The gain to expect is modest, and it would need the history-aware arena (~$1.20 for 200 games) to measure.

## 2026-11-01 — The clean Sonnet test: online held-out words, Sonnet 5.5

At the user's request (after declining it the night before): the 1,826 positions of `online held-out words, generated` ranked by `claude-sonnet-5-5` at medium effort (`collect_listener_data.py --vocab online_holdout --n 2100 --guesser anthropic:claude-sonnet-5-5:medium`). The `.env` key was invalid at first (401, nothing billed); the user replaced it. Pilot 89 calls $0.223 ($0.0025 a call, below the October pilot's $0.0031), then 1,738 calls $4.475, 1 retry, 0 errors, 11.4 min: **$4.70** in all. Backup before: `cache/backups/llm_store_2026-11-01_pre_sonnet_online.db`. 1,824 positions load (4,583 events), as set `online held-out words, generated, Sonnet 5.5`. These 250 words are clean for every booster.

| Booster | R² | gain over the incumbent | gain over the shipped booster |
|---|---|---|---|
| incumbent | 0.3472 | | |
| online_vocab_listener (67 columns) | 0.3499 | +0.0027 [+0.0002, +0.0050] | |
| + kind | 0.3487 | +0.0015 [−0.0016, +0.0046] | −0.0012 [−0.0035, +0.0010] |
| + text | 0.3510 | +0.0038 [+0.0005, +0.0071] | +0.0011 [−0.0015, +0.0037] |
| + both | 0.3504 | +0.0032 [−0.0007, +0.0071] | +0.0005 [−0.0030, +0.0040] |

Expected: the blocks to hurt on Sonnet, as on the old Sonnet set. Found: on clean words they neither help nor hurt (every paired difference inside ±0.004 and spanning 0). The harm on the old set (kind −0.0042 [−0.0064, −0.0020]) was contamination: half of that set's words are online training words, and the kind columns are per-word constants, so on those words the booster can learn gpt-oss's preferences for the word itself, which Sonnet does not share. On new words there is nothing to memorise, and the blocks are neutral for Sonnet while still helping on gpt-oss (+0.0081). The shipped booster's own gain on clean Sonnet is half its gain on the contaminated set (+0.0027 against +0.0057), for the same reason. The shipped choice stands (simplest of four that Sonnet cannot tell apart); the text block has the best point estimate and is the one to revisit.

## 2026-11-01 — online_vocab_listener becomes the default; online twins

The user: use the new model everywhere and replace the incumbent. Two choices were put to the user and decided: (1) make `online_vocab_1` the play server's default and add online-words twins of the other entries, leaving the old entries and registry models as they are (rather than swapping boosters in place, which would change what every old model name means, against CLAUDE.md); (2) keep the frozen arena's opponent (assoc_profile_listener), so past arena numbers stay comparable.

Twins (`play_server.py::ONLINE_TWINS`, 14 entries `<key>_online`): the same class and parameters with the listener swapped for `listener_gbt_online_vocab.txt` and the STOP listener for its retrained twin. The guess + stretch STOP listener was retrained for this (`cache/listener_gbt_stop_stretch_online_vocab.txt`, 4,242 trees, val R² 0.3039, stop rate predicted 0.190, actual 0.199). Not twinned: profile_temperature (temperatures fitted to the old booster), win_prob_assoc and pick_index_lookahead (another booster). All 14 build and give clues; on seed 19 most match their original, the win-probability family moves from GLANCE to ACCURACY as online_vocab_1 did. 506 tests pass.

## 2026-11-01 — The leftover +1: replay, leftover_plus_one_listener, on the sites

The user's design (after the history discussion): do not change gpt-oss's prompt and do not retrain. Write the history-aware behaviour down as a rule and put it into the objective. Rule: only our previous clue counts; it left something only if a wrong guess cut its turn short; unfound = its number − own words that turn found − own words of its group the opponent revealed since (0 → nothing); if this turn is clean with own words left, one more guess goes back to that clue. The user then asked for the replay, the model and "add it to the sites".

**Replay** (`scripts/tools/replay_leftover_plus_one.py`, free: the guesser's stored answers with the API disabled; 1 group missing, 8 that did not match their recorded guesses, skipped). Expected: the +1 mostly finds own words, since the spymaster aimed the clue at them. Found: 1,914 +1s in 25,258 turns (7.6%), but the word is ours only 49.0% of the time (neutral 32.5%, opponent 14.9%, assassin 3.6%). That is about even per game: +0.28 own words, +0.08 opponent words and +2.0% of games lost to the assassin. A leftover is a word ranked below a wrong one. The STOP listener's probability for it separates the cases cleanly: ours 22% below 0.1 (assassin 7.5%), 89–99% above 0.3 (no assassin). So the rule's optional vagueness check matters, and the model's softmax tail carries it.

**Model** `leftover_plus_one_listener` (online_vocab_listener + the +1 at clean endings; tail q·[Σ p(w)·value after w + p(STOP)·value after] + (1−q)·value after, p the STOP listener's pick j+1 for the previous clue; q = 1 × P(unfound > 0) with p0 for the opponent's reveals). History enters through a new defaulted `TurnContext.history` (`PastTurn`), the one edit outside the model's files; without it the model equals online_vocab_listener. Tests: tests/test_leftover_plus_one.py (q = 0 and all-STOP equal the promise recursion, hand cases, the rule's history cases). 511 pass.

**Clues** (`scripts/tools/compare_leftover_clues.py`, 60 arena positions with a leftover, 172 s): the clue changes on 31; the clue re-clues the leftover on 19 against online_vocab_listener's 34. Some of the new clues are safe 1s that keep the turn clean (HAY 1, SOUR 1, PUPPY 1). No arena run: the arena's guesser never takes the +1, so the gain cannot show there.

**Sites**: play server entry `leftover_plus_one_1`, made the default (so the public page's model). Both pages send the game's turns with /api/clue and /api/explain; the server parses them into PastTurns (junk is ignored). Servers restarted; checked end to end on both ports (seed 4242: LOST 2 without history, WEIGH 2 with), tunnel 200. About 2 s per clue with a history.

## 2026-11-03 — Comfort as agreement with the intended words

The user asked whether comfort could be measured as the difference between the model's intended top k and the LLM's top k. `scripts/tools/comfort_agreement.py` (free, the comfort arena's stored answers): agreement = |T ∩ G| / k, T = the k own words a fixed reference listener (online_vocab_listener's STOP listener, the play server's "Meant for") rates highest, G = the two-step guesser's clear set in its stored ranking, cut at k (|T Δ G| = 2(k − |T ∩ G|), so the symmetric difference ranks the same). Also own cover, |own ∩ G| / k. 31,878 positions, 3 skipped, 82 s.

Expected: agreement would reorder the models, since comfort counts clear words whether or not they were meant. Found: it does not. Agreement sits about 0.09–0.16 below comfort for every model, and Spearman(comfort, agreement) across the 18 models is 0.969. Almost all of the gap is non-own words in the clear set (comfort − own cover 0.07–0.13); own words the guesser is clear about are nearly always the meant ones (own cover − agreement 0.015–0.03). The order still follows the number (overpromise 1.0 strict: number 1.73, agreement 0.854; win_prob: 2.62, 0.646), and Spearman(win, agreement) is −0.01. Caveat: T comes from a listener trained to predict gpt-oss, so part of agreement is that listener's accuracy.

## 2026-11-06 — HONEYMOON: a blind spot, and a two-hop association block

The user played HONEYMOON 2 for HAWAII and HEART in a real game (red: CRICKET, HEART, HAWAII left; HONEYMOON is not a pool clue, rarity percentile 10.21 against the 10.0 cut). The model scored it far below its own pick (BEACH 2, 0.317): HONEYMOON 1 0.182, 2 0.093, 3 −0.018, YELLOWSTONE (the assassin) the likeliest wrong word. The user's friends got both words.

**gpt-oss on the board.** The comfort arena's guesser (two-step, clear set), 30 uncached samples of HONEYMOON 2 at the host's default temperature (~$0.004, nothing written to llm_store.db): HAWAII first 30/30; HEART second 19/30 (0.63, 95% about 0.45–0.80); STOP after HAWAII 11/30; YELLOWSTONE never guessed, though it was in the "stretch" group in all 30. The STOP listener: HAWAII 0.88 at pick 1; after HAWAII, HEART 0.03, STOP 0.63, YELLOWSTONE 0.14.

**Expected:** the miss to come from coverage, since 32 of the listener's 67 features are blank for a clue outside the pool (every table built from the pool). **Found: it does not.** Each table builder was run unchanged with the pool patched to the one clue (5 association lists bought, ~$0.0004, stored in associations.db like any other clue's; the tables in the scratchpad). With every feature filled, HEART at pick 2 is 0.07 (from 0.03), YELLOWSTONE 0.30 (from 0.14: GloVe-840 and fastText both put it near the clue), HONEYMOON 2 0.117. The reason is in gpt-oss's own five lists for the clue: romance, vacation, beach, love, wedding, travel, sunset, paradise... none names HAWAII or HEART. HONEYMOON reaches them through LOVE and VACATION, and every listener feature reads only the direct link from clue to word (HEART: Numberbatch z −0.43, ConceptNet, WordNet and association share all 0). A two-hop score on this board, the word's best z to the clue's top 12 associations: Numberbatch HAWAII 4.57 (via vacation), HEART 4.56 (via love), YELLOWSTONE 2.54, next 2.01, which is gpt-oss's split; GloVe is noisier (TEXAS 3.13 via bliss, HEART third). One clue on one board, so a lead, not a result.

**The block.** Two options were weighed: a precomputed table read like text_sims (chosen), or computing it inside extract() from associations.db and the tensor (slow in the search, a second path for training, no coverage gain since lists exist only for pool clues). `scripts/data/build_mediated_sims.py` -> `cache/mediated_sims.npz` (+ `mediated_sims.mediators.json`): for each of the 11,145 pool clues, the mediators (`assoc_profile.mediators`: words in at least 2 of the 5 lists, at most 10, most lists first then mean position; forms of the clue, or words containing it or inside it, left out), and per tensor space the board word's best z to them, each mediator z-scored over the online 800 (clue_stats_online). A mediator that is the board word itself is left out of that word's max, so the block is the second hop only (ROMANCE -> HEART: 13.25 when the word "heart" counted, 4.89 through love/passion without it). 98.9% of pool clues have a mediator, median 10. Features `med_glove`, `med_numberbatch`, `med_wikipedia2vec` and `med_gaptop` (the three's mean minus the board's best), appended last (79), one function (`listener_features.mediated_columns`) for both extract() and `complete_columns`. Spot checks: FOOD -> POPCORN 4.74, SERVER 2.52 (Numberbatch); BOWL -> POPCORN 4.36, CRICKET 0.59. Current model unchanged (the HONEYMOON board still gives BEACH 2 0.317). 516 tests pass.

**Training** (`train_online_vocab_listener.py --features mediated` -> `cache/listener_gbt_online_vocab_mediated.txt`, 71 features: the shipped booster's 67 + the block, fitted on its exact rows; 4,007 trees, the block 7.8% of the gain). The first run stalled for 73 minutes before fitting: `complete_columns` used `tables.setdefault(start, load())`, which calls `load()` for every position, so the 90 MB table was reloaded per position (the text block never hit it, its columns were already cached). Fixed to load once; loading then took ~2 minutes, the run ~25.

Expected: a gain at picks 2+, where HEART was missed. Found, against online_vocab_listener's booster on the same positions (R² gain, 95% bootstrap over boards, pick 1 / picks 2+):

| Set | Gain | 95% | Pick 1 | 2+ |
|---|---|---|---|---|
| online held-out words, generated (gpt-oss) | +0.0049 | [+0.0018, +0.0083] | +0.0068 | +0.0036 |
| **online held-out words, generated, Sonnet 5.5** | **−0.0030** | **[−0.0065, +0.0006]** | −0.0025 | −0.0034 |
| held-out words, generated, Sonnet 5.5 (part contaminated) | +0.0015 | [−0.0015, +0.0046] | +0.0027 | +0.0007 |
| held-out words, generated (part contaminated) | +0.0051 | [+0.0019, +0.0082] | +0.0049 | +0.0053 |
| online words, generated (contaminated) | +0.0054 | [+0.0021, +0.0086] | +0.0052 | +0.0055 |
| new boards | +0.0040 | [+0.0011, +0.0070] | +0.0044 | +0.0037 |

So the block helps on every set gpt-oss ranked (about +0.005, both pick 1 and 2+) and not on Sonnet 5.5's; on the clean Sonnet set it is slightly negative, interval touching zero, and picks 2+ do not gain either. A likely reason, not tested: the mediators are gpt-oss's own associations, so the block teaches the listener gpt-oss's habits more than a link a different reader would make. By the standing rule (the clean Sonnet set decides) the block does not become a model; the booster and table stay in cache/ for the record. HONEYMOON itself is off-pool, so the new booster would read the block as NaN for it without the one-clue row.

## 2026-11-06 — Thesis skeleton

The user asked for the final paper's skeleton, nothing written yet, in LaTeX for Overleaf, possibly two-column. `thesis/`: `main.tex` (article class, `twocolumn` as a one-word toggle, appendix switched to one column), one file per section under `sections/` holding only headings, an empty `references.bib`, `figures/`. Sections follow the structure proposed in conversation (introduction, background, problem, listener, spymaster, evaluation method, results, analysis, conclusion; appendix: features, prompts, reproducibility), organised by the system's parts and one frozen evaluation rather than by the sequence of models. The user noted much of what was explored will be left out. No TeX toolchain here, so it has not been compiled.

The user chose a separate private repo for the thesis, synced with Overleaf. Created `shanelee2027/codenames-thesis` (private) with the skeleton at its root and a LaTeX .gitignore; `thesis/` and its .gitignore lines removed from this repo so there is one copy; README points to it.

2026-11-07: the user compared two example papers (NeurIPS one-column, ACL two-column) and chose ACL. codenames-thesis now uses acl.sty / acl_natbib.bst from acl-org/acl-style-files at d5adc82 with the `preprint` option (name shown, page numbers, no review ruler).

## 2026-11-09 — Naive Gaussian model: sigma fitted to gpt-oss rankings on the 800-word bank

The paper now assumes the online game's 800-word bank throughout, and its first spymaster is the naive Gaussian model (Numberbatch only) with sigma fitted by maximum likelihood instead of set by hand (expected_words uses 2.5).

**Data.** `collect_listener_data.py --vocab online_train` with the default mix, 17,000 seeds -> 14,920 planned positions on the 550 online training words; 9,875 were already cached, 5,045 bought from gpt-oss-120b (low effort). It ran 132 minutes, the provider slowing to ~2 positions/s after 10,000; 105 requests failed (no usable ranking) and are skipped. Cost $0.35 (November usage $4.01 -> $4.36; about $4.14 of credit left, auto top-up off). llm_store.db was backed up first to `cache/backups/llm_store_20261109_pre_online_rankings.db`.

**Fit.** `scripts/pipeline/fit_gaussian_sigma.py`: each ranking is one data point; its log-likelihood is log P(the model's first m words are gpt-oss's first m, in order), a one-dimensional integral computed on a grid (Q_j by reverse cumulative sums; checked against Monte Carlo, probabilities sum to 1). Depth per ranking is min(max(k+2, 3), 5), because a request only had to name max(k+2, 3) words and the rest were backfilled in board order. z is per clue over the 800 online words. Bootstrap over rankings, 1,000 resamples. Free; ~6 minutes.

Expected: sigma near the hand-set values (1.5–2.5), and perhaps larger at deeper positions. Found, on a 0.02 grid (`cache/fits/gaussian_sigma_numberbatch_fine.json`):

| Fit | n | sigma | 95% |
|---|---|---|---|
| own depth | 14,815 | 2.02 | [2.00, 2.04] |
| depth 1 | 14,815 | 2.04 | [2.00, 2.06] |
| depth 2 | 14,815 | 1.96 | [1.92, 1.98] |
| depth 3 | 14,815 | 1.98 | [1.94, 2.00] |
| depth 4 | 11,105 | 2.02 | [2.00, 2.06] |
| depth 5 | 7,134 | 2.06 | [2.02, 2.10] |
| k=4 only, depths 1–5 | 3,757 (3,590 at 5) | 2.08, 2.00, 2.02, 2.06, 2.08 | each about ±0.06 |

Sigma is about 2 at every depth, within 0.06. Some depths differ by more than their intervals (depth 2 vs 5), but the differences are a few percent and not monotone, so a single sigma is a fair summary. At sigma = 2 two words one standard deviation apart in Numberbatch are ranked in that order by gpt-oss only about 64% of the time.

**Arena: sigma 1.5 vs 2.02 with gpt-oss (2026-11-10).** The user asked whether the fitted sigma plays better than the old shortlist value. Two small additions made the run match the fit: `expected_words` takes `clue_stats_stem` (z over the online 800 with `clue_stats_online`; same clue pool, identical rarity percentiles), and `run_two_team_arena.py --vocab online_heldout|online_train|online` deals head-to-head boards from the online words. Both sides expected_words on Numberbatch with z over the 800, boards from the 250 online held-out words, guesser `deepinfra:openai/gpt-oss-120b:low` (the fit's guesser and prompt), seeds 0-99, both seatings.

gpt-oss failed to return a usable ranking on some turns, and a board is discarded when any of its turns fails: 36 of 100 in the first pass, 17 after rerunning (failed calls are not cached, so the rerun replays the rest for free and retries only those). The 17 are left out; if failures depend on the board (long candidate lists, 23-25 words) the sample is not quite uniform.

Expected: 2.02, the likelihood fit, to do at least as well. Found, on 83 boards (166 games): sigma 1.5 won 56.0%, 95% bootstrap over boards [50.0%, 62.0%] (19 boards it won both seatings, 55 split, 9 lost both). Sigma 1.5 announces more (mean k 2.10 vs 1.58) and gets more of its words per clue (1.36 vs 1.23), at a lower hit rate (76% vs 84% of revealed words its own) and more assassins (12.0% vs 3.0% of games). So the sigma that best explains gpt-oss's rankings is not the one that wins most against it, at the edge of significance. A likely reason, not tested: the reward (1 per word, costs 0.2/1/10) is a per-turn proxy, and winning a race rewards tempo more than it penalizes the risk, so a bolder spymaster than the calibrated one wins more.

**Same match against a guesser that is exactly the model (2026-11-10).** To separate "the objective is wrong" from "gpt-oss is not Gaussian": `SingleSpaceGuesser` takes `clue_stats_stem` (score by z instead of raw cosine), and `configs/guesser_gaussian.json` defines `gaussian_numberbatch_s2`, Numberbatch z over the online 800 plus N(0, 2^2) noise (fixed per clue and word, so both seatings of a board see the same noise). In this world the sigma = 2 spymaster's model is exactly true. Same setup otherwise, 200 boards of online held-out words, both seatings, free, 7 minutes.

Expected: if the objective is the cause, 1.5 still wins; if gpt-oss's departure from the model is, 2.0 wins. Found: sigma 1.5 won 56.0%, 95% bootstrap over boards [51.7%, 60.3%] (52 boards won both seatings, 120 split, 28 lost both); mean k 2.04 vs 1.53, assassin in 12.2% vs 3.8% of games. The same 56.0% as against gpt-oss. So the edge comes from the objective: with the per-turn reward (1 per word, costs 0.2/1/10), the spymaster that knows the guesser exactly plays too cautiously to win the race, and underestimating the noise makes it bolder. With exact win-maximizing play the true sigma would get at least 50% (perfect-information zero-sum game with chance), so this is a property of the greedy reward, not of the model.

**Sigma round robin, and no cap on the number (2026-11-10).** For the thesis's Section 3 results: expected_words at sigma 1, 1.5, 2, 2.5, pairwise, gpt-oss guessing, 100 boards of online held-out words, both seatings, each matchup run twice (the second pass retries boards whose gpt-oss calls failed). The first launch used `--max-workers 48`; WSL rebooted and took VS Code with it, likely out of memory (24 workers measured at ~12 GB, each worker ~0.5 GB, 30 GB total), so runs now use 24 workers and a watchdog that kills the arena under 4 GB available. The relaunch got through the three sigma = 1 pairs with the default cap of 4 on the number before the user asked for no cap (games under `sigma-rr-1.0-vs-*`; superseded). `run_two_team_arena.py --param` now reads `None` as None, so `--param expected_words=max_number=None` removes the cap (expected_words already supported it). The round robin was restarted uncapped (`sigma-rr-nocap-*`).

**Uncapped round robin, results (2026-11-10).** `sigma-rr-nocap-*`, pass 2 of each pair, boards with both seatings kept (85-99 of 100 per pair; the rest lost to gpt-oss ranking failures). Win rate of the row sigma against the column, 95% bootstrap over boards:

| | 1.0 | 1.5 | 2.0 | 2.5 | mean |
|---|---|---|---|---|---|
| 1.0 | | 43.9 [38.3, 49.5] | 45.5 [39.4, 51.5] | 45.9 [38.8, 53.5] | 45.1 |
| 1.5 | 56.1 | | 52.6 [47.4, 57.9] | 59.8 [53.4, 65.5] | 56.2 |
| 2.0 | 54.5 | 47.4 | | 59.8 [53.4, 66.1] | 53.9 |
| 2.5 | 54.1 | 40.2 | 40.2 | | 44.8 |

Per sigma (1.0 / 1.5 / 2.0 / 2.5): mean k 2.97 / 2.14 / 1.54 / 1.23; k > 4 on 11.9% / 1.8% / 0.2% / 0% of clues; own words per clue 1.39 / 1.37 / 1.19 / 1.09; own share of revealed words 65.8 / 75.2 / 83.7 / 90.7%; assassin in 21.3 / 11.4 / 4.6 / 2.1% of games. Expected: an interior optimum. Found: 1.5 beats every other sigma, 2.0 second; 1.5 vs 2.0 is now within noise (52.6%, it was 56.0% with the cap), and the cap mattered mostly for sigma = 1, which loses to everyone uncapped.

Against the simulated Gaussian guesser (sigma = 2, exactly the model), uncapped, 200 boards: sigma 1.5 beats 2.0 56.2% [52.0, 60.5], the same as capped (the cap rarely binds at these sigmas). So under the reward the true sigma loses clearly when the model is exact; against gpt-oss the gap is smaller and not significant. DeepInfra: November usage $5.13 after everything today (round robin ~$0.27); checklist $8.50, so about $3.37 left; auto top-up off.

## 2026-11-11 — Sigma round robin with every board kept; case bug in the LLM guesser parser; Sonnet pilot

**Goal.** The user asked that every round-robin pair play exactly 100 boards instead of discarding boards where gpt-oss would not rank. Plain replacement with new boards was rejected because discards were not random (arm-specific), so the failing calls themselves had to succeed.

**Step 1: more retries.** `openai_compat.ATTEMPTS` 4 -> 12, then pass 3 of the round robin (cached turns replay free). Discards fell from 49 to 13. Passes 4-7 left six boards failing every time (48 tries each), so not transient.

**Step 2: the real cause.** Replaying seed 95 (sigma 2.0 vs 2.5) showed gpt-oss answering correctly but in lower case (`["troll","blind",...]`) while the online bank capitalizes words ("Troll", "Blind"). `json_array` matched exactly, counted 0 named words, and rejected the answer on every retry. Fixed: match ignoring case, return the board's spelling (codenames/guessers/llm.py, shared by the Sonnet guesser; test added; fc51430). No cached result changes: those answers were always rejected, never misread. Pass 8 then completed every pair with 100 boards.

**Result (uncapped, gpt-oss guessing, 100 boards per pair, both seatings, bootstrap over boards).** Win rate of the lower sigma: 1 v 1.5 44.0% [38.0, 50.0]; 1 v 2 45.5% [39.5, 52.0]; 1 v 2.5 46.0% [39.0, 53.0]; 1.5 v 2 52.0% [46.5, 57.5]; 1.5 v 2.5 59.0% [53.0, 65.0]; 2 v 2.5 59.5% [53.5, 65.5]. Mean win rate 1 = 45.2, 1.5 = 55.7, 2 = 54.0, 2.5 = 45.2. Same picture as the run with discards (1.5 first, its edge over 2 not significant). Thesis Tables 1-2 and 4.4 updated.

**No caps.** `LLMSpymaster(max_number=None)` lets the number go up to the words left (default 4 keeps cached prompts); `configs/spymasters.json` now sets `max_number: null` for `expected_words` and `sonnet_spymaster`; `--vs` may name a reference spymaster (by name only).

**Sonnet pilot.** sigma 1.5 (uncapped) vs Sonnet 5.5 spymaster (uncapped), Sonnet 5.5 medium guessing, 5 boards x 2 seatings: Sonnet won 8 of 10. Cost from measured tokens at $2/$10 per M: spymaster 37 clues, 17.3k in / 16.7k out, ~$0.20; guesser 72 calls at the measured ~$0.0025, ~$0.18; ~$0.38 total, ~$0.04 a game. Full 100 boards ~ $7.5 (190 new games). Backup before: cache/backups/llm_store_20261111_pre_sonnet_pilot.db.

## 2026-11-11 — Prefilter for the Gaussian spymaster; Sonnet match; a bigger round robin on all 800 words

**Why the arena was slow.** A replay pass (no API calls) still took 4-5 minutes per 200 games on 8 cores: the expected-words integral costs ~0.55 s per clue on one core (10,674 candidates x 97 grid points x ~16 distractors of normal CDFs, plus the Poisson-binomial), so ~2,000 clues per pass is ~1,000 core-seconds.

**Prefilter.** Score only the candidates that rank best on a quick margin `a_k - max_w b_w`, the top M/3 for each of k = 1, 2, 3, through the full integral. Tested against the full integral on online held-out boards at sigma 1.5, uncapped, at the start, middle and late game. 100 positions: M = 300 gave the same pick everywhere. 1,500 new positions: M = 100 / 200 / 300 / 1000 gave the same pick at 95.9 / 98.3 / 99.4 / 100%, 170 / 113 / 81 / 26x faster. Expected the misses at 300 to be clues with best k >= 4; splitting M over every k up to the own words left instead did worse (92.3 / 96.6 / 98.0 / 99.9%), with misses mostly at k = 2-3, so the quick margin is simply a rough proxy. Chose 1000 (k = 1-3). The real spymaster with `prefilter=1000` matched the full one on 600 further positions (clue and number). `prefilter` is a parameter (None = exact, the class default); `configs/spymasters.json` sets 1000 for `expected_words`. ea53bf8.

**Threads.** `--threads-per-worker` now exposed in the arena CLI (the hybrid mode already existed). Replaying 400 games: 45 s at 6 x 16 vs 237 s at 24 x 1, identical results. 03b2e37. With the prefilter, a fresh pass is limited by gpt-oss latency, not CPU (200 new boards of 1.5 v 2 took 20 min at 24 in flight; the replay took 4 min).

**1.5 v 2 at 200 held-out boards** (probe): 54.5% [50.5, 58.8]; 1.5 won both seatings on 46 boards, 2 on 28, the seat decided the other 126 (sign test p = 0.047, the same evidence as the bootstrap).

**Word set.** All earlier arena runs dealt boards from the 250 held-out online words. Nothing in the Gaussian spymaster is trained on game results (z-scores standardize over the 800 words; sigma is an input), so the round robin and the Sonnet match now use all 800 (`--vocab online`). The sigma fit of 4.3 used the 550 training words; evaluating on boards that include them can only favor sigma = 2, so it does not help 1.5.

**Sonnet match** (run once, as planned). sigma 1.5 vs the Sonnet 5.5 spymaster, Sonnet 5.5 (medium) guessing for both, no caps, 100 boards of all 800 words, both seatings, 6.3 minutes at 4 x 5 in flight. sigma 1.5 wins 34.0% [28.0, 40.0]; Sonnet won both seatings on 41 boards, ours on 9 (sign test p = 6e-6). Ours: mean k 2.29, 1.51 own words per clue, assassin in 9.5% of games; Sonnet: 2.17, 1.68, 12.0%. Estimated cost $9.39 (spymaster tokens recorded; guesser at ~$0.0031 a call), above the ~$7.5 estimated from the 5-board pilot, under the $10 stop. Caveat in the paper: Sonnet guesses its own clues, while sigma was chosen against gpt-oss. Backup before: cache/backups/llm_store_20261111_pre_sonnet_match.db.

**Bigger round robin (running).** All 800 words, gpt-oss, prefilter, 6 x 16 in flight on 4 cores. Stage 1: every pair to 300 boards. Stage 2, fixed before any result: a pair whose 300-board interval contains 50% goes to 1000 boards. Since that gives a non-significant pair a second look, an extended pair should be reported on boards 300-999 only (independent of the decision to extend), or on all 1000 at a stricter level. Stops at $15.30 of November DeepInfra usage (the user added $10; ~$13.2 credit at the start).

**Sanity check of the Sonnet match, and two fixes.** Reading games and aggregating found our spymaster giving irregular forms of board words (knives/Knife, drew/Drawing, led/Lead, slept/Sleep): 9 of its 760 clues in the Sonnet match, 1.6% of clues in the 800-word round robin, nearly always guessed. Sonnet never did. `is_legal_clue` now also maps irregular forms to base forms through WordNet's exception lists (a fixed table, codenames/assets/irregular_forms.tsv; equality and shared prefix only, so "went" -> "go" does not ban "Goat"); 0.02% more of the pool ruled out per board (bf7dd2e). The cached legality mask of the policy features was rebuilt (backup in cache/backups/). Rerunning then crashed: in matchups under `--threads-per-worker` the game-record write was not under `_RECORD_LOCK`, and concurrent commits on one connection raised SystemError; fixed (cdaaa18). The round robin driver now stops on a pass that did not finish instead of taking it as complete. Other checks looked normal: both sides sometimes repeat a clue (no history in either prompt; ours 40, Sonnet 16), our larger numbers underdeliver (k = 4 finds 1.78 words, Sonnet's k = 4 finds 2.74), every loss is an assassin.

**Sonnet match under the fixed rule** (label sonnet-match-800-legal2): unchanged, 34.0% [28.0, 40.0], Sonnet won both seatings on 41 boards and ours on 9; ours 1.50 own words per clue at mean k 2.30, Sonnet 1.69 at 2.17; no illegal clue. Extra cost ~$0.13 (the crashed attempt; the rerun replayed from cache). Round robin restarted under label prefix sigma-rr800-legal2.

**Round robin, 300 boards of all 800 words** (labels sigma-rr800-legal2-n300-*, fixed legality rule, prefilter, gpt-oss). Win rate of the lower sigma: 1 v 1.5 44.8% [41.2, 48.5]; 1 v 2 47.3% [43.5, 51.2]; 1 v 2.5 49.7% [45.8, 53.3]; 1.5 v 2 56.8% [53.7, 60.2]; 1.5 v 2.5 63.0% [59.7, 66.3]; 2 v 2.5 58.0% [55.0, 61.2]. Mean win rate 1 = 47.3, 1.5 = 58.3, 2 = 51.3, 2.5 = 43.1. Per sigma: mean k 3.00 / 2.09 / 1.52 / 1.23, own words per clue 1.41 / 1.34 / 1.17 / 1.06, assassin in 21.6 / 11.8 / 6.8 / 4.3% of games. Expected 1.5 v 2 to stay close (52% on 100 held-out boards); found 1.5 beats every sigma significantly. Stage 2 (1 v 2 and 1 v 2.5 to 1000 boards) was stopped by the user's call after a few minutes: neither pair involves the best sigma. Thesis Tables 1-2 and 4.4 updated. Retries: two boards (clues 'pollution', 'anniversary'/'template') failed on gpt-oss looping on one word; the host's default is near-deterministic, so retries mostly repeated it; retries now sample at temperature 1.0 from the third attempt (615e898), after which no pass dropped a board. Note for repro scripts: `--vocab online` deals from training words + held-out words (load_online_split order), not the raw file order. DeepInfra: November usage $7.75 after the round robin (~$2.4 for it).

**Policy iteration (thesis Section 4)** with `gaussian_win_value` (b257fca): W(c, k) from the Gaussian integral with indicator costs through codenames/win_value.py; prefilter 1000 matched the full W model at 300/300 positions, 0.063 s per clue. Self-play against the simulated guesser at sigma 2.02 (configs/guesser_gaussian.json), 2,500 boards in both seatings per round, games in cache/selfplay_games.db, V by pure weighted isotonic regression (`build_win_value.py --isotonic`; empty cells at the middle of their allowed interval). Driver scripts/pipeline/gaussian_policy_iteration.py (41f19d7). Round 0 (expected_words self-play): 60k turn states, 3 empty cells, V(9, 8) = 0.45, V(5, 5) = 0.63. Round-to-round game-weighted mean |dV|: 0.080, 0.018, 0.019. Noise floor (two bootstrap resamples of one round's 5,000 games): 0.015 (sd 0.002), so V converged after round 2 up to sampling noise; the 0.01 tolerance is below the noise at this many games. W rounds play bolder: ~43k turn states per 5,000 games against 60k, and the mover's edge shrinks (V(5, 5) 0.63 -> 0.57).

**Policy iteration, round 4 and the gpt-oss match.** Round 4 change 0.020 (noise floor 0.015); `gaussian_win_value` now reads V_round4. Against expected_words sigma 1.5 with gpt-oss, 300 boards of all 800 words, both seatings, no board dropped, 5.8 minutes, ~$0.23: gaussian_win_value wins 53.8% [50.5, 57.2], sign test 65 v 42 boards, p = 0.033. Expected: the W objective should at least close the gap between sigma 2 and 1.5 (expected_words sigma 2 won 43.2% against 1.5). Found: it turns it into a win. Mean k when behind / level / ahead: 2.79 / 1.66 / 1.37 (sigma 1.5: 2.64 / 1.90 / 1.51); assassin in 17.5% of its games against 12.8%. docs/versions/gaussian_win_value.md.

**Thesis Section 4 filled in** (thesis 732c493). 4.2: games per round (2,500 boards, both seatings, same boards every round), pure isotonic V, empty cells (3 to 7 of 81, at the edge of the table). 4.4: convergence (0.080, 0.018, 0.019, 0.020 against a noise floor of 0.015; V_4 used), self-play turns per game 12.05 (round 0) -> 8.56 (round 4), games ending on the assassin 8.9% -> 29.5%, V(5, 5) 0.627 -> 0.596, and the gpt-oss match (53.8% [50.5, 57.2]). Still a placeholder: the sigma comparison under W, and this spymaster against Sonnet 5.5 (no data; a Sonnet match is about $9 of Anthropic spend and needs approval).

**Thesis 3.4 tables** (thesis commit after d0c6c50). Table 1 is now a 4x4 matrix of the row sigma's win rate against the column sigma, shaded purple above 50% and orange below (PuOr, not the team colors). Table 2 column "Ours per clue" renamed "Correct", plus a new column, the mean over clues of correct guesses / k: 0.53, 0.72, 0.84, 0.90 for sigma 1, 1.5, 2, 2.5 (same complete passes of sigma-rr800-legal2-n300-*; scratchpad rr_table_800_frac.py).

**Play server: paper models.** scripts/tools/play_server.py gets the two models the thesis reports, built from their configs/spymasters.json entries through the registry: `paper_expected_words_1.5` (expected_words, sigma 1.5, online clue stats, no cap, prefilter 1000, the round-robin settings) and `paper_policy_iteration_2.02` (gaussian_win_value, sigma 2.02, V_round4). Their explanation is the own words nearest the clue in standardized Numberbatch similarity, the nearest non-own words, and the search's value (expected reward or W). The game page has a "Paper models only" checkbox, on by default and remembered in the browser, that filters the menu to entries tagged `paper`. Checked through the engine (both seats, both models, ~0.1 s per clue after loading) and over HTTP.

**Policy iteration: the opening clue flips between rounds; held-out test of V fits** (2026-11-13). The sigma-2 comparison under W (guesser at sigma 2) was stopped after round 0, because the 2.02 W spymaster's first clue is almost always 2 or 5 (gpt-oss match: 189 and 98 of 300). Cause: under V_4 the gain from the first turn's j-th word is +0.06 +0.09 +0.05 +0.11 +0.09 +0.07, so the 3rd word is worth little. The dip is not stable: the self-play first clue was mostly 3 in round 1, 2 or 5 in round 2, 3 or 2 in round 3, 4 in round 4, while V's mean change sat at the noise floor. The k choice is a near tie and about 0.015 of per-cell noise flips it, so V converged on average but the policy did not.
Candidate fix: a logistic V (logit quadratic in (a, b) plus 1/a, 1/b; `logistic_fit` in build_win_value.py). Its first-turn steps are smooth and agree across rounds 1-4 within 0.005, but it misses the raw rates by 0.015-0.021 game-weighted (e.g. V(1, 1) 0.845 against 0.905 on 838 games). To check whether that is too far from the true V: split the 2,500 boards in half (both seatings together), fit on one half, score the log-likelihood of who won on the other, 5 splits both ways (scratchpad v_heldout.py). Held-out log-loss per position, isotonic / shrink 1000 / logistic:
- round 0 (expected_words self-play): 0.5511 / 0.5503 / 0.5528; shrink 100 best (0.5496); logistic worse than isotonic by 1 se.
- rounds 1-4 (W self-play): 0.6104/0.6081/0.6082, 0.6189/0.6152/0.6153, 0.6100/0.6077/0.6080, 0.6122/0.6084/0.6083. Logistic beats isotonic by 0.035-0.066 log-likelihood per board, 1.4 to 2.1 se each round, the same sign in all four; shrink weights 1000 to 3000 tie it.
Shrink 1000 still leaves bumps in the opening steps (round 4: +0.056 +0.085 +0.066 +0.099), so on the W rounds the pure logistic is as good on held-out games and the only fit without them. Caveat: each fit used half the games, which favors smoothing a little more than the full data would.

**Policy iteration with logistic V** (2026-11-14; `gaussian_policy_iteration.py --fit logistic --reuse-round0 pi-1111-r0 --run logit-1114`, V files in cache/policy_iteration/logistic/). Same setup as the isotonic run (sigma 2.02, simulated guesser 2.02, 2,500 boards both seatings); V_0 is the logistic fit to the isotonic run's round-0 games. About 7 min per round.
- Change in V between rounds (game-weighted mean): 0.061, 0.019, 0.0095, 0.0061. All V_t monotone.
- Self-play first clue k, rounds 1-4: {2: 730, 3: 1726, 4: 2368, 5: 168}, {2: 1516, 3: 2042, 4: 1276, 5: 122}, {2: 1506, 3: 1764, 4: 1388, 5: 232}, {2: 1284, 3: 1514, 4: 1574, 5: 496} (k = 1 and 6 omitted). It no longer flips, but drifts toward larger numbers: the first-turn steps of V go from +.051 +.067 +.081 +.089 +.089 +.080 (V_2) to +.028 +.050 +.071 +.088 +.095 +.087 (V_4).
- Against expected_words sigma 1.5, gpt-oss guessing, the same 300 boards both seatings (`winvalue-logistic-vs-ew15-800-p1`, no board discarded, $0.19): 50.0% [46.8, 53.2], assassin 18.3% against 12.2%, mean k 2.57 against 2.24. The isotonic V_4 had 53.8% [50.5, 57.2] on these boards; paired by board, logistic minus isotonic is -3.8 points [-8.2, +0.3]. First clue in the match: {1: 11, 2: 68, 3: 59, 4: 98, 5: 54, 6: 10} against isotonic's {2: 189, 5: 98, other 13}.
Expected: a stable policy at least as good against gpt-oss. Found: stable, but not better against gpt-oss, and if anything worse (not significant).

**Sigma under W, logistic V** (2026-11-14; scratchpad logistic_sigma_rr.sh). Policy iteration with `--fit logistic` for the W spymaster at sigma 1, 1.5, 2, 2.5, each against the simulated guesser at sigma 2 (`gaussian_numberbatch_s2`), runs `lg2-s{sigma}-1114`, V in cache/policy_iteration/logistic_g2_s{sigma}/. Round 0 is expected_words at that sigma. Round-4 change in V: 0.0065, 0.0030, 0.0091, 0.0042. Then a round robin of the four (each with its own V_round4), gpt-oss guessing, 300 boards of all 800 words, both seatings, labels `wlog-rr-s{a}-vs-s{b}-p1`, no board discarded, $1.13 in all. Row sigma's win rate, 95% CI over boards:
- 1 vs 1.5: 42.8% [39.3, 46.3]; 1 vs 2: 38.0% [34.3, 41.7]; 1 vs 2.5: 39.5% [36.2, 43.0]
- 1.5 vs 2: 48.8% [45.3, 52.3]; 1.5 vs 2.5: 47.5% [43.8, 51.2]; 2 vs 2.5: 52.7% [49.5, 55.8]
- Overall: sigma 1 40.1%, 1.5 51.2%, 2 55.3%, 2.5 53.4%.
- Mean k: about 3.96 (sigma 1), 3.07 (1.5), 2.46 (2), 2.11 (2.5); sigma 1 ends a quarter of its games on the assassin.
Expected: under W the best sigma moves up from the reward round robin's 1.5 toward the fitted 2.02. Found: sigma 2 is best overall and wins all three of its pairs, though against 1.5 and 2.5 not significantly. Caveat: the simulated guesser is at sigma 2, so only the sigma-2 spymaster's V comes from a world where its own model is right.

**Sanity checks of the logistic-V W spymaster's clues** (2026-11-14; scratchpad sanity_w.py). On the sigma-2 W spymaster's 7,216 clues in the round robin (gpt-oss), plus the 2.02 logistic match and round-4 self-play:
- No clue overlaps an unrevealed board word, and no number exceeds the words left.
- Opponent on 1 word, us on 2-4: k equals our words left in 100% of 406 clues. expected_words does this in 10%.
- Number by score: mean k 1.03 when 4+ ahead, 1.88 level, 5.19 when 4+ behind. When 3+ behind, 41% of clues are k >= 5 (isotonic W 24%, expected_words 10%), and against gpt-oss k >= 5 finds 1.67 own words, all k in 3%, with the assassin at 9.3% (self-play 3.9%). Otherwise outcomes by k match self-play closely (all k found: k = 2 0.57 vs 0.52, k = 3 0.23 vs 0.25, k = 4 0.09 vs 0.12).
- Repeated clues: 6.0% of clues repeat one the same side gave earlier in the game, three quarters after the earlier use found no own word; 69 cases of one clue 3+ times in a game (e.g. MICHEL 5, 6, 7, 7, 8 on nine unrelated words). Shared with the whole Gaussian family, since the model sees only the board: expected_words 8.4%, isotonic W 5.2%.
- The far-behind clues are often vague words (MICHEL, GENUS, ATTRIBUTE, ACHIEVE, ODD, GRASP), plausibly standardized z spreading over many words for low-variance clues.

**Clue number by score, per W model** (2026-11-14; scratchpad k_by_state.py). For each score (a, b) with at least 60 clues, the distribution of k, flagged two-peaked when some k falls under 60% of the smaller of the highest counts on either side, both peaks at least 8% of the state's clues. Round-4 self-play (V_3, 5,000 games each) and the gpt-oss games:
- Logistic V, sigma 1, 1.5, 2, 2.5, 2.02, self-play: 0 two-peaked states (of 57-66). Mean k rises with own words left and with fewer opponent words left at every adjacent pair (no step against it above 0.15). Opponent on 1: k = a. a = 1: k = 1. Smaller sigma gives larger k everywhere (at (8, 8): 4.43, 3.51, 3.00, 2.10 for sigma 1 to 2.5).
- Sigma 2, logistic V_4, gpt-oss games: 0 of 41; same mean-k table as its self-play within about 0.2.
- Isotonic V (reference): 7 of 60 two-peaked in self-play, e.g. (9, 8) {2: 756, 4: 4070}, (7, 7) {1: 800, 4: 88}; mean k against the expected direction at 17 adjacent pairs; gpt-oss games: (9, 8) {2: 190, 5: 98}.
- Sigma 2 self-play shapes: (9, 8) 3/21/20/33/22/2% for k = 1-6 (nearly flat over 2-3, peak at 4); (8, 8) 1/29/40/27/2%; (5, 5) 19/65/15%; (8, 5) behind, peak at 5; (5, 8) ahead, 74% k = 1.

**W (logistic V) at each sigma against expected_words sigma 1.5** (2026-11-15; scratchpad logistic_vs_ew.sh, labels `wlog-s{sigma}-vs-ew15-p1`; gpt-oss, 300 boards of all 800 words, both seatings, no board discarded, $0.37 in all). W's win rate, 95% CI over boards; assassin (W / EW); mean k (W / EW):
- sigma 1: 41.5% [37.8, 45.2]; 26.2% / 8.7%; 3.90 / 2.20
- sigma 1.5: 50.3% [47.0, 53.5]; 23.5% / 10.8%; 3.07 / 2.29
- sigma 2: 50.8% [47.5, 54.2]; 19.3% / 13.0%; 2.50 / 2.25
- sigma 2.5: 50.3% [46.8, 53.8]; 16.7% / 11.7%; 2.16 / 2.19
- (earlier) sigma 2.02, V against guesser 2.02: 50.0% [46.8, 53.2]; isotonic V_4: 53.8% [50.5, 57.2]
Expected: W at the fitted sigma beats the best reward spymaster, as the isotonic match suggested. Found: every logistic W with sigma >= 1.5 ties it. W does fix sigma 2 (43.2% under the reward against 1.5 in the round robin, 50.8% under W), but changing the objective at sigma 1.5 itself gains nothing (50.3%), and W always hits the assassin more. The isotonic 53.8% looks partly luck (paired against logistic 2.02: -3.8 points [-8.2, +0.3]).

**W with V shrunk toward the logistic fit** (2026-11-15; scratchpad shrink_pi.sh; `gaussian_policy_iteration.py --fit shrink --prior m`, sigma 2, guesser s2, round 0 reused from `pi-lg2-s2-1114-r0`, runs `sh20-s2-1115` and `sh300-s2-1115`, V in cache/policy_iteration/shrink{20,300}_g2_s2/). Each cell's rate is (w + m L)/(n + m), L the logistic fit, then projected onto monotone tables. m = 20 is the old win_value.npz weight; m = 300 was near the best held-out weight. Then each V_4 against expected_words sigma 1.5, gpt-oss, the same 300 boards, both seatings, no board discarded, $0.28 for both (November usage now $9.95).
- Change in V by round (game-weighted): m = 20: 0.072, 0.021, 0.021, 0.020; m = 300: 0.082, 0.019, 0.014, 0.016. Logistic was 0.061, 0.019, 0.0095, 0.0061 at sigma 2.02.
- Win rate against EW 1.5 (95% CI over boards): m = 20 51.7% [48.2, 55.1]; m = 300 54.7% [51.2, 58.1]. Assassin (W / EW): 18.5% / 12.7%, 16.2% / 12.3%. Mean k: 2.42 / 2.20, 2.57 / 2.24.
- Paired by board: m = 300 minus logistic sigma 2 +3.8 [-0.7, +8.4]; minus isotonic 2.02 +0.8 [-3.4, +5.0]; minus m = 20 +3.0 [-1.3, +7.3]. m = 20 minus logistic +0.8 [-3.7, +5.4].
- Two-peaked states in round-4 self-play: m = 20 9 of 58, m = 300 11 of 59 (logistic 0, isotonic 7). (9, 8) under m = 300: {2: 936, 3: 2254, 4: 8, 5: 1654, 6: 160}; (6, 5): {1: 256, 3: 1352}. Mean k against the expected direction at 15 adjacent pairs for m = 20, 6 for m = 300.
- Opening k still changes from round to round: m = 20 mostly 3, then 4, then 3/5, then 4; m = 300 3/4, 3/4, 4, then 3/5 with 4 almost never. In the gpt-oss games the m = 300 opening is 5 in 186 of 300 and 1 in 32.
- Other checks as before: no illegal clue, no k above words left, k = a whenever the opponent is on 1; same-side repeats 171 (m = 20) and 138 (m = 300) of about 2,600 clues.
Expected: shrinking toward the logistic keeps the logistic's smooth number choices while letting dense cells follow their data, and plays at least as well. Found: the win rates are all inside each other's noise (the m = 300 54.7% is the highest of the W versions so far, but it is the best of several and its paired gap to logistic includes 0), and the two-peaked number choices and the flipping opening come back at both weights. Even m = 300, whose table needed almost no monotone correction, has them: the cell-level unevenness, not the isotonic flats, is enough to make W skip a middle k. Only the logistic V gives smooth number choices.

## 2026-11-15 — A three-way split of the 800 words, and a restart of the listener data

Why: the user wants the paper to introduce the GBT listener with the same expected reward right after the Gaussian model (policy iteration on the Gaussian model gained nothing measurable), and the GBT retrained from scratch: no data collected before, since the base game's 400 words and the online-only 400 may have been chosen differently, and a three-way split so that feature blocks and settings are chosen on words the final test never sees. The old 250 held-out words do not qualify as a test set: feature blocks (kind, text, the 67-column choice) were chosen by R² on them.

How: `board.py::load_three_way_split`, a uniform random partition of the 800 into 400 train / 150 tune / 250 test (sizes chosen with the user; 150 rather than 100 tuning words so that variant differences are resolvable, 250 test words being plenty for varied game boards). The first draw (seed 20261115) put 39% base-game words in the tuning set against 47% overall (about 2.3 SD); at the user's word it was redrawn once (seed 20261116): train 194/400 (48%), tune 65/150 (43%), test 117/250 (47%). Positions are generated exactly as before (`collect_listener_data.py --vocab split_train / split_tune / split_test`, seeds from 10, 11 and 12 million), gpt-oss-120b at low effort: 29,675 training positions planned (--n 34000), 2,994 tuning (--n 3400), 2,006 test (--n 2300), estimated $3.54 in all. Store backed up first (`cache/backups/llm_store_20261115_pre_three_way_split.db`). The user granted the DeepInfra spend (about $8 of credit loaded); a watchdog stops the collectors if November usage passes $14.45 ($9.95 at the start). All three parts run at once (64 + 16 + 16 workers, about 10 rankings a second, no errors).

`scripts/pipeline/train_fresh_split_listener.py` fits the variants on the new training data only (a position counts only if it is exactly what the generator planned for its board, so an old position whose few remaining words happen to sit on a new board is never picked up) and scores them on the tuning words: `full` (73 columns: all but sense_* and med_*), `no_assoc` (every column built from gpt-oss's association lists: assoc_*, b_assoc_*, c_rev_*, hub_assoc), `no_pmi`, `no_text`, `no_extras`. The user's question for this step: are the association features, the GPT-2 PMI and the text-embedding block worth keeping, given that the associations need prompting. `fit_gaussian_sigma.py --vocab split_train` refits the Gaussian's sigma on the 400 training words, so the Gaussian baseline sees no test word either.

Two registry tests were stale since gaussian_win_value was added (missing from the entry list; marked trained because it needs V); fixed.

## 2026-11-15 — fresh_split_listener: feature blocks and the clue number, on the tuning words

Data in: 29,659 training positions (12 more resolved to a training board by their word set but were not planned there, and were dropped), 2,959 tuning, the test set untouched. All three parts bought at once, plus a second collector on the back half of the training plan: about 17 rankings a second, no errors, 40 minutes. November usage $12.28 at the end (it lags; about $2.3 for 34.7k rankings, under the $3.54 estimate).

Sigma refitted on the 400 training words (`fit_gaussian_sigma.py --vocab split_train`): 2.00 [2.00, 2.00] on the 0.1 grid, as before (2.02 on the old 550). Caveat for the games: the paper's reward baseline sigma 1.5 won a round robin played on boards from all 800 words, so that choice saw test words.

Six variants on identical rows (25,211 positions to fit, 4,448 for early stopping, split by board; one seed), R² on the 150 tuning words, difference from `full` with a 95% bootstrap over boards (2,959 boards, 7,308 choice events):

| variant | R² | pick 1 | 2+ | minus full |
|---|---|---|---|---|
| full (73) | 0.3488 | 0.5757 | 0.1848 | |
| no_assoc (64) | 0.3343 | 0.5612 | 0.1703 | −0.0145 [−0.0175, −0.0114] |
| no_pmi (72) | 0.3435 | 0.5746 | 0.1765 | −0.0052 [−0.0073, −0.0032] (pick 1 −0.0010, 2+ −0.0083) |
| no_text (70) | 0.3445 | 0.5717 | 0.1804 | −0.0042 [−0.0068, −0.0017] |
| no_extras (60) | 0.3254 | 0.5551 | 0.1594 | −0.0233 [−0.0280, −0.0186] |
| no_k (72) | 0.3489 | 0.5777 | 0.1835 | +0.0001 [−0.0008, +0.0011] (pick 1 +0.0021, 2+ −0.0012) |
| full, k set to 4 | 0.3499 | 0.5768 | 0.1858 | +0.0011 [+0.0005, +0.0018] |

Expected: the association block marginal (the user's question: is it worth the prompting), and the number to matter since gpt-oss is shown it. Found: every block earns its place, the associations by far the most (−0.0145, ten times the seed noise), PMI mostly at picks 2+, text at both. The clue number carries nothing the model can use: dropping it ties, and telling `full` the wrong number (4 everywhere, the spymaster's shortcut in play) scores slightly better than the true one. So within 1-4 the number does not measurably change gpt-oss's pick order, and positions with larger numbers are not worth buying for the listener. With k out, one prediction per clue is exact rather than a shortcut.

## 2026-11-15 — fresh_split_listener built; the test words, once

At the user's word: `k` dropped (the shipped listener is the `no_k` variant, 72 columns), the Gaussian baseline keeps sigma 1.5 (the user: that choice seeing the test words is like using the whole sample's sd, and does not matter), and in the paper the model is "the GBT spymaster". `codenames/spymasters/fresh_split_listener.py`: learned_listener's expected-reward search, no number cap; registry entry, docs/versions/fresh_split_listener.md; `run_two_team_arena.py --vocab split_*`. Smoke test: about 2.4 s a clue.

Test R² (2,005 positions on the 250 test words, 5,036 choice events; every variant shown for the record, the choice having been made on the tuning words):

| variant | R² | pick 1 | 2+ | minus full |
|---|---|---|---|---|
| full | 0.3363 | 0.5580 | 0.1817 | |
| no_assoc | 0.3200 | 0.5437 | 0.1639 | −0.0163 [−0.0198, −0.0128] |
| no_pmi | 0.3321 | 0.5576 | 0.1747 | −0.0043 [−0.0067, −0.0018] |
| no_text | 0.3322 | 0.5533 | 0.1780 | −0.0041 [−0.0071, −0.0012] |
| no_extras | 0.3103 | 0.5356 | 0.1531 | −0.0260 [−0.0313, −0.0207] |
| **no_k (shipped)** | **0.3357** | **0.5594** | **0.1796** | −0.0007 [−0.0019, +0.0006] (2+ −0.0021 [−0.0038, −0.0003]) |
| full, k set to 4 | 0.3371 | 0.5577 | 0.1832 | +0.0008 [+0.0000, +0.0015] |

Expected: the tuning-word ranking to hold. Found: it does, with each block's size within 0.002 of its tuning value; R² is about 0.013 lower on the test words for every variant (word-to-word variation; nothing was chosen on them). On the test words `k` may carry a little at picks 2+ (−0.0021), the one place the two sets differ in sign; the pooled difference stays inside ±0.002.

## 2026-11-15 — Per-pick temperatures on the fresh_split listener; the GBT spymaster against the Gaussian on test words

**Temperatures** (user's question: does a temperature per pick index need a retrained GBT?). Post-hoc, booster frozen: one temperature per pick index 1-4, fitted by maximum likelihood on the training words' early-stopping slice (15% of training boards, not used to fit the trees): 0.96, 1.05, 1.18, 1.43. On the rows the trees were fitted on they come out 0.64, 0.63, 0.72, 0.86 (the trees are overconfident in-sample), which is why the held-out slice is the one to fit on. R² with them, against the plain softmax (95% bootstrap over boards):
- tuning words: all +0.0072 [+0.0056, +0.0088]; pick 1 −0.0010; pick 2 +0.0023; pick 3 +0.0186; pick 4 +0.0364; 2+ +0.0130.
- test words: 0.3357 -> 0.3426, +0.0069 [+0.0051, +0.0088]; pick 1 −0.0013 [−0.0020, −0.0005]; pick 2 +0.0026; pick 3 +0.0183; pick 4 +0.0331; 2+ +0.0126 [+0.0095, +0.0158].
Expected: later picks flatter than the shared softmax assumes. Found: yes, increasingly with the index, and the gain carries to the test words. T_1 = 0.96 costs a little at pick 1 on new words. Not in fresh_split_listener (which stays the plain softmax); a variant would be a new named model. Script: scratchpad pick_temps.py.

**Match** (scratchpad gbt_vs_gauss.sh, label `gbt-vs-gauss15-test-p1`): fresh_split_listener against expected_words at sigma 1.5 (clue_stats_online, no cap, prefilter 1000), 300 boards dealt from the 250 test words, both seatings, gpt-oss guessing, no board discarded, 17 minutes, about $0.30 (November usage $12.58).

| | win% | 95% CI over boards | assassin | mean k | own words per clue | own% of guesses |
|---|---|---|---|---|---|---|
| GBT spymaster | 70.3% | [66.9, 73.8] | 4.8% | 2.23 | 1.71 | 83.5% |
| Gaussian spymaster, sigma 1.5 | 29.7% | | 8.5% | 2.32 | 1.47 | 75.1% |

Boards won in both seatings: GBT 142, Gaussian 20. Numbers: GBT 1/2/3/4/5/6 = 26.1/43.0/18.0/8.7/3.6/0.7%, k >= 5 in 4.3% of clues (Gaussian 2.0%).
Expected: a clear win, as in October's 72% (Sonnet guessing) and the Gaussian's 31.4% (gpt-oss) on the old protocol. Found: the same size of effect under the clean protocol, with a listener that has never seen a test word. Its clues are no bolder (mean k 2.23 against 2.32); they are more accurate (1.71 own words per clue against 1.47) and safer (assassin 4.8% against 8.5%). This is the paper's Section 4 result in place of policy iteration, whose W versions all landed within noise of 50% against the same opponent.

## 2026-11-15 — No-number rankings on the three-way split (user's design for the standard GBT)

User's design: show gpt-oss the clue alone (no number), use the first n picks of its ranking, n = own words still unrevealed, with later picks weighted down; then fit per-pick temperatures. Not a new model: this is choosing which variant of the one GBT is the standard.

**Collection** (`collect_listener_data.py --no-number`; scratchpad plain_split.sh with a usage watchdog at $16.50): the same planned positions as the numbered collection (same boards, reveals and clues), cached with number NULL. Train 29,675 (two halves), tune 2,994, test 2,006, 0 errors, about 65 minutes. November usage $12.58 -> $14.77, about $2.20. The prompt asks for at least 80% of the words named (guessers/llm.py::required_named), so the guaranteed depth is ceil(0.8 n).

**Code** (no runs yet; the user is using the PC): `load_positions(no_number=True)` reads the NULL-number rankings, with the `k` feature at -1. `train_fresh_split_listener.py --prompt plain` keeps the planned positions, sets the depth to min(own words unrevealed, ceil(0.8 n)) (build_groups also caps at n-1), and drops positions with no own word left; `--decay` sets the pick weight ratio (0.75 before); `--score` reports R² for pick 1, 2-4 and 5+; `--eval-on numbered` scores the no-number boosters on the numbered rankings, which is how games show clues. Numbered boosters keep their file names; plain ones are `listener_gbt_fresh_split_plain_{variant}_d{decay}.txt`.

Plan when the PC is free: prepare the plain sets, fit no_k at decay 0.75 / 0.6 / 0.5, pick by tuning R², fit temperatures per pick on the early-stopping slice, then decide how the spymaster's reward uses them (per-pick temperatures break the exponential-clock exactness of pl_reward).

## 2026-11-15 — The GBT listener moved to the no-number rankings, with a temperature per pick

Same model name (fresh_split_listener): the user is choosing the variant of the one standard GBT. Doc rewritten: docs/versions/fresh_split_listener.md, with the numbered version kept under "History".

**Sets.** 29,541 training positions (161,914 choice events, about 5.5 per position against 2.5 numbered), 2,948 tuning, 1,997 test; 137 positions with no own word left dropped. 1.5 minutes to build.

**Pick weights** (decay 0.5 / 0.6 / 0.75 / 0.9 / 1.0, no_k, 12-16 minutes per fit, 2,606-4,043 trees). Tuning R² on the no-number rankings without temperatures rises with flatter weights (0.1626 -> 0.1816), all of it at picks 2+, pick 1 falling slightly (0.5749 at 0.6, 0.5684 at 1.0). Expected: steep weights to help because late picks are noise. Found: the opposite, until temperatures are fitted; then the five sit within 0.001 (0.1942-0.1953), and on the numbered rankings 0.3519-0.3549. So the decay mostly sets how sharp the trees' scores are, which a temperature per pick absorbs. Chose 0.6: best or tied on both rankings, pick 1 sharpest.

**Temperatures** (scratchpad plain_temps.py; fitted on the early-stopping slice, 24,336 events, picks 7+ shared): 0.94, 1.01, 1.16, 1.30, 1.40, 1.75, 2.39. Tuning R² 0.1676 -> 0.1953; picks 5+ from −0.026 to +0.038 (below zero means worse than uniform: the untempered trees are badly overconfident deep in the ranking). Pick 1 −0.0016: the slice's words are training words, on which the trees are sharper than on new words.

**Prompt mismatch.** The no-number listener scored on the numbered rankings (how games show clues): tuning 0.3515 without temperatures, above the numbered listener's own 0.3489. No cost to training without the number.

**Test R²** (chosen listener, with temperatures; without in brackets): no-number 0.1994 (0.1721), picks 5+ 0.0416 (−0.0228); numbered 0.3426 (0.3386), the same as the numbered listener with its temperatures (0.3426).

**Spymaster.** `fresh_split_listener` now loads the decay-0.6 booster (cache/listener_gbt_fresh_split.txt replaced; the numbered one is still listener_gbt_fresh_split_no_k.txt) and computes the reward with pick_temperature_listener.tempered_gain_and_penalty, exact over subsets of our words picked, since per-pick temperatures break pl_reward's clocks.

**Match** (label `gbt-plain-vs-gauss15-test-p1`, same protocol and boards as `gbt-vs-gauss15-test-p1`, 14 minutes, about $0.20, usage $14.97): **72.3% [69.0, 75.7]** against the Gaussian spymaster at sigma 1.5. Boards won in both seatings 147 against 13. Assassin 5.3% against 9.2%; mean number 1.98 against 2.31; own words per clue 1.65 against 1.46; own% of guesses 86.9 against 75.0. Numbers 1/2/3/4/5 = 28.1/51.4/15.5/4.6/0.5%.
Expected: the deeper picks and calibrated later picks to make long clues trustworthy, so perhaps more of them. Found: fewer long clues (k >= 5 in 0.5% against 4.3%), mean number down from 2.23 to 1.98: the temperatures flatten picks 3+, so long clues now look riskier, correctly by test R². Against the numbered version on the same boards: +2.0 points [−1.8, +5.8], within noise.

## 2026-11-15 — Temperatures refitted on the tuning words

User's call after the previous entry. The slice temperatures (training words' early-stopping boards) were sharper than 1 at picks 1-2 and cost about 0.002 R² at pick 1 on new words. Refitted on the tuning words' no-number rankings (16,239 events): 1.03, 1.14, 1.37, 1.63, 1.86, 2.24, 2.90 (picks 7+ shared). The tuning words now also fit seven scalars; the test words stay untouched by any fit.

**Test R²** (T = 1 -> tuning-word temperatures; slice temperatures in brackets): no-number 0.1721 -> **0.2019** (0.1994), pick 1 0.5733 -> 0.5733 (0.5723); numbered 0.3386 -> **0.3454** (0.3426), pick 1 0.5594 -> 0.5597 (0.5575). Expected: the pick-1 loss gone and later picks flatter. Found: both, and the gain is on every pick group.

**Match** (`gbt-tunetemps-vs-gauss15-test-p1`, same boards and protocol, 15 minutes, about $0.12, usage $15.09): **70.5% [67.0, 74.0]** against the Gaussian at sigma 1.5; both seatings 145 against 22; assassin 3.7% against 8.2%; mean number 1.81 against 2.29; own per clue 1.57 against 1.45; own% 89.2 against 74.7. Numbers 1/2/3/4 = 34.2/52.6/11.1/2.1%, none above 4.
Paired over boards: −1.8 points [−4.8, +1.2] against the slice temperatures (72.3%), +0.2 [−3.8, +4.3] against the numbered first version (70.3%). All three versions are within noise of each other in games; the listener is chosen on R², where the tuning-word temperatures are best, and kept.

## 2026-11-16 — How often the GBT spymaster's best clue is in the Gaussian shortlist (overnight)

User's question. scripts/tools/shortlist_coverage.py: every turn the GBT spymaster played in `gbt-tunetemps-vs-gauss15-test-p1` (2,648 states on the 300 test boards, rebuilt from the game records), scored by the GBT over the whole pool (about 10,700 clues the Gaussian first stage scores) and with the shortlist cut at 25 to 5,000. 8 workers, 6.7 hours, no LLM calls. Check: at 200 the pick equals the clue played in the match in all 2,648 states. Output cache/shortlist_coverage.jsonl.

| shortlist | full-pool best inside | mean expected reward lost per turn | lost when missed |
|---|---|---|---|
| 25 | 45.5% | 0.131 | 0.240 |
| 100 | 63.3% | 0.078 | 0.212 |
| **200 (used)** | **74.9%** | **0.046** | 0.183 |
| 300 | 82.3% | 0.030 | 0.169 |
| 500 | 89.7% | 0.014 | 0.140 |
| 1000 | 95.0% | 0.006 | 0.126 |
| 2000 | 98.3% | 0.002 | 0.100 |
| 5000 | 99.5% | 0.0002 | 0.049 |

The full-pool best's rank in the Gaussian ordering: median 36, 75th percentile 201, 90th 512, 99th 3,177, max 8,823. Mean full-pool expected reward 1.414 words, so 200 gives up 3.2% of it. Same number whenever the same clue. The full-pool picks lean slightly larger (number 1 in 29.0% against 34.2%). Coverage by words revealed: 78% / 66% / 69% / 78% / 92% (0-3, 4-7, 8-11, 12-15, 16+).
Expected: the shortlist to hold the best clue most of the time, since the two models agree on what a clue is near. Found: a quarter of turns miss it, but the misses are mostly cheap (0.18 words). The big misses are clues the GBT trusts and the Gaussian ranks far down, e.g. PIRATE 3 at Gaussian rank 1,252-3,136 in place of ROD 2 (2.24 against 1.18 expected words), TREASURE 2 at rank 761 in place of a 1. Time per turn is linear in the shortlist (about 2.7 ms per clue on 8 cores plus 0.5 s): 1,000 would take about 3 s a turn for 95% coverage and 0.006 lost. Measured on test-word states; a shortlist size chosen from it should be checked on tuning-word states first.

## 2026-11-16 — GBT spymaster shortlist 200 -> 1000

User's call after the coverage numbers above. `configs/spymasters.json` fresh_split_listener `shortlist` 1000 (docstring, version doc and play-site text updated). Expected: at 1000 the pick equals the whole-pool pick on 95.0% of the match's turns and loses 0.006 expected words per turn against the whole pool, at about 2.8 s per turn instead of 1.1 s. The choice uses only the model's own scores, not guesser outcomes, so it fits nothing on the test words. The games reported for this model (70.5%, `gbt-tunetemps-vs-gauss15-test-p1`) were played at 200; not rerun yet.

## 2026-11-17 — Overnight shortlist matches: DeepInfra outage

Plan (user: use overnight compute): replay `gbt-tunetemps-vs-gauss15-test-p1` (300 test-word boards, both seatings, gpt-oss guessing, Gaussian at sigma 1.5) with the GBT spymaster's shortlist at 1000 (the shipped config, label `gbt-shortlist1000-vs-gauss15-test-p*`), then over the whole clue pool (`gbt-fullpool-vs-gauss15-test-p*`, about 7.5 h of CPU at ~72 core-seconds per turn). Backup `cache/backups/llm_store_20261117_pre_shortlist_matches.db`.

Memory: the first launch (8 workers x 16 games) put each worker at 3.2-3.8 GB and left 6 GB free, so it was stopped; it left 3 game records labelled `gbt-sl1000-vs-gauss15-test-p1` (stray, ignore). One full-pool turn peaks at 3.0 GB in one process and takes up to 88 s on a fresh board. Relaunched with 7 workers (8 games each at 1000, 2 at the full pool) and a watchdog that kills the arena under 2.5 GB available; 11 GB stayed free.

Outage: from about 01:10, DeepInfra answered every gpt-oss-120b call with 503 "Model is not ready to serve requests". All six passes of the 1000 match finished the same 159 boards (cached) and discarded the other 141; usage stayed at $15.14. Still 503 at 04:52. scratchpad wait_then_matches.sh probes with one tiny call every 10 minutes and reruns the matches when it answers (passes of the 1000 match numbered from p7, so labels do not repeat the failed passes).

## 2026-11-17 — GPU trees for full-pool searches (`gpu_trees=True`)

The user wants the paper's GBT spymaster to search the whole clue pool (no Gaussian shortlist), which took ~7.5 h of CPU per 300-board match. Profile of one full-pool turn on a fresh test-word board, one core: 93 s, of which LightGBM's predict 73 s (10,674 clues x 25 words = 267k rows through 2,933 trees, depth up to 35), feature extraction 19.5 s, everything else ~1 s. More CPU threads do not help a match, which already runs a game per core.

Options weighed: the trees on the GPU (RTX 5080, PyTorch/Triton already installed, no new dependency), or compiling them to native code (treelite, a new package, typically 2-4x). Chose the GPU. `codenames/gpu_forest.py`: one Triton kernel, a GPU thread per row, walking the trees in the model's order and adding each leaf in float64 as LightGBM's PredictRaw does. Exactness:
- comparisons as integer ranks of each value among its feature's thresholds (searchsorted on the CPU in float64), so `x <= threshold` is decided exactly;
- thresholds parsed from the model text, not `dump_model()`: the JSON rounds 172 of the 369,558 thresholds and turns huge ones into inf;
- LightGBM's predictor drops |x| <= 1e-35 when it reads a row (they reach the trees as 0.0), and some splits sit at -1e-35; found when values placed exactly on thresholds disagreed, then reproduced; NaN and Zero missing types as in NumericalDecision.
`tests/test_gpu_forest.py`: `np.array_equal` against LightGBM on a toy model with NaNs and zeros and on the shipped listener, including values exactly on thresholds, NaN, 0, +-tiny. End to end: full-pool turns on 8 test-word boards, mid-game, with and without: identical top-3 (clue, number, expected reward) on 8/8.

Speed: GPU part 0.4 s per full turn (+0.56 s CPU encoding), against 73 s; a first attempt level by level in PyTorch took 6.6 s, bound by temporaries. Full-pool turn 9.1 s mid-game (53.3 s without), 14.9 s on a fresh board (88 s). Peak RAM per process 3.4 GB (3.0 GB without); 0.12 GB of GPU memory. A full-pool match should take ~1.5-2 h instead of ~7.5 h; feature extraction is now ~90% of a turn. `run_two_team_arena.py --param` now reads True/False as booleans. Triton's kernel cache goes to cache/triton (set in gpu_forest.py; its default is ~/.triton). The waiting overnight script now passes gpu_trees=True.

## 2026-11-17 — Sonnet pilot: GBT spymaster (full pool) vs the Sonnet spymaster

The user's plan for the paper: the GBT spymaster against the Sonnet 5.5 spymaster only, Sonnet 5.5 (medium) guessing for both, no gpt-oss games and no new games against the Gaussian (the queued gpt-oss shortlist matches were stopped at the user's request after ~2 minutes). Pilot (user's go-ahead): `fresh_split_listener` with `shortlist=1000000000 gpu_trees=True` vs `sonnet_spymaster model=claude-sonnet-5-5` (no cap), 5 boards from the 250 test words, both seatings, label `gbt-full-vs-sonnet-test-pilot`, 3 minutes at 5 x 2 in flight. Backup `cache/backups/llm_store_20261117_pre_gbt_sonnet_pilot.db`.

Cost: Sonnet spymaster 41 clues, 19.0k input / 19.8k output tokens, ~$0.24 at $2/$10 per M; guesser 80 calls at the measured ~$0.0025-0.0031, ~$0.20-0.25; ~$0.46 for 10 games, ~$0.046 a game (8 guesser turns a game). Projected: 100 boards (200 games) ~$9-10, 300 boards ~$28. (An earlier estimate in conversation, $15-17 for 300 boards, counted the guesser only and missed the Sonnet spymaster's half.)

Play (10 games, not a result): GBT won 4 (40%); GBT mean number 2.03, 1.77 own words per clue, 88.5% of its team's guesses its own words, no assassin; Sonnet 2.15, 1.68, 84.1%, assassin in 1 game.

**Match** (label `gbt-full-vs-sonnet-test-p1`, same setup as the pilot, 100 boards from the test words, both seatings, one pass, no board discarded, 27 minutes at 7 x 2 in flight). Backup `cache/backups/llm_store_20261117_pre_gbt_sonnet_match.db`. Spend ~$9.35 including the pilot by the watchdog's estimate (guesser $0.0031 a call, spymaster tokens at $2/$10 per M); stop was $12. **The GBT spymaster wins 49.0% [42.5, 55.5]** (95% bootstrap over boards) against the Sonnet 5.5 spymaster. Boards won in both seatings: GBT 21, Sonnet 23, split 56 (sign test p = 0.88). GBT: mean number 1.96, 1.71 own words per clue, 89.8% of its team's guesses its own words, assassin in 2.5% of its games; Sonnet: 2.24, 1.73, 83.8%, 8.5%. As A (first, 9 words) 41.0% against 43.0%; as B 57.0% against 59.0%.
For reference only (different boards: all 800 words, so not comparable): the Gaussian spymaster at sigma 1.5 won 34.0% [28.0, 40.0] against the same Sonnet spymaster in Section 3. Thesis 4.5 filled in.

## 2026-11-18 — Policy iteration for the GBT spymaster (`gbt_win_value`)

User's request: the policy iteration step of Section 4's Gaussian work, with the GBT in place of the Gaussian. New model `gbt_win_value` (codenames/spymasters/gbt_win_value.py, configs/spymasters.json, docs/versions/gbt_win_value.md once there are results): `fresh_split_listener`'s search and guesser model, maximizing W(c, k) from codenames/win_value.py instead of the expected reward; the ending probabilities are `tempered_gain_and_penalty` with indicator costs, as gaussian_win_value does with the Gaussian integral.

Choices (flagged for the user):
- **Guesser of the self-play:** `sim:fresh_split`, ListenerSampleGuesser with the GBT spymaster's own features and per-pick temperatures (pick j from softmax(s / tau_j) over the words left; new `pick_temperatures` option). In these games the spymaster's guesser model is exactly true, as the Gaussian guesser was for the Gaussian spymaster. No API calls.
- **Boards:** the 150 tuning words (`--vocab split_tune`), not the training words (the trees are sharper on them than on new words) and not the test words (kept for evaluation).
- **Shortlist 1000** in self-play, not the whole pool: ~0.75 s a clue against ~10 s; 95% of turns pick the whole-pool best at 1000 (2026-11-16).
- **Logistic V** (`build_win_value.py --logistic`): in the Gaussian runs only the logistic V gave smooth number choices; isotonic and shrunk tables flipped the opening number between rounds (2026-11-13 to 15).
- 1,000 boards per round in both seatings (2,000 games; the Gaussian used 2,500 boards), the same boards every round; up to 4 W rounds after round 0, stopping early if V's game-weighted mean change falls below 0.005.

Crash first: a 4-board smoke test at 8 workers loaded three copies of the GBT's feature tables per worker (side A, side B, the guesser's reader; ~1.2 GB each at rest, peaks above 3 GB a process), ran WSL out of its 30 GB, and WSL rebooted (lost the night; also killed the play server and tunnel). Fix: `ListenerBundle.load` now loads each (cache dir, model) once per process and shares it (the bundle is frozen and only read): two spymasters plus the guesser take 1.78 GB together. Measured at 1 worker: one board (2 games) in ~26-31 s, peak RSS 3.35 GB. Runs at 6 workers under a watchdog that kills the run below 4 GB available. Expected ~75 min per round, ~6 h in all.

Driver: scripts/pipeline/gbt_policy_iteration.py (games in cache/selfplay_games.db, V in cache/policy_iteration/gbt/). Tests: tests/test_gbt_win_value.py (W at k = 1 by hand, sampling at each pick's temperature).

**Result** (run `1118`, 2,000 games per round, 6 workers, ~60-72 min per round, peak memory steady at ~15 GB available, no crash). Rounds 0-4: mean number 1.91, 2.69, 2.64, 2.62, 2.61; own words per clue 1.63, 1.85, 1.87, 1.86, 1.86; own% of guesses 88.2, 79.8, 80.3, 80.6, 80.7; assassin (a side's games) 4.4, 12.2, 12.2, 12.2, 11.7%; turns per game 8.6, 6.9, 6.8, 6.9, 7.0. Change in V (game-weighted mean |dV|): 0.070, 0.0070, 0.0077, 0.0079 (max 0.356, 0.038, 0.037, 0.033). Noise floor: two bootstrap resamples over boards of one round's games, each fitted logistic, differ by 0.0148 / 0.0125 / 0.0144 (rounds 2/3/4; sd 0.003-0.005, 10 pairs each; scratchpad v_noise_gbt.py). So V converged after round 2; the round-to-round changes sit below the resampling difference, partly because the rounds share boards and the simulated guesser's draws are deterministic in (board, clue, words, number). `gbt_win_value` now reads V_round4 (V_4(9, 8) = 0.48).
Expected: the W objective bolder than the reward, as with the Gaussian; V to settle in two or three rounds with the logistic fit. Found: both. The first W round raises the mean number from 1.91 to 2.69 and nearly triples the assassin rate (4.4% to 12.2%) against a guesser the model describes exactly, so in this world the extra risk is what maximizes wins.
**Number choices** (user's question: the Gaussian's 2/5 peaks). Same rule as 2026-11-14 (scores with >= 60 clues; a number chosen under 60% as often as both a smaller and a larger one, each >= 8% of the score's clues): 0 two-peaked scores in every round (41, 45, 43, 43, 43 scores checked), and mean number never moves against the score between neighbouring scores. Opening k = 2/3/4/5: round 0 54/37/8/0%; round 1 18/37/39/5%; round 2 27/36/31/6%; round 3 29/40/27/4%; round 4 31/45/22/2%, the mean drifting 3.27, 3.16, 3.05, 2.91 over rounds 1-4 while V changes ~0.008 a round. Ahead it gives 2 (at (5, 8): ~90%), behind 4-5 (at (8, 5)). k = 1 is rare (about 10% at (3, 3)).
**Play server:** `paper_gbt_win_value` ("Paper: GBT spymaster + policy iteration (Section 5)"), built from the registry entry (shortlist 1000, V_4); checked through the tunnel (INSTRUMENTS 3, W = 0.51, 11.7 s for the first clue including the load). Thesis Section 5: V_4 table and the convergence sentence filled; the Sonnet match is still a placeholder (about $9 of Anthropic spend, not approved).

**gbt_win_value against fresh_split_listener, gpt-oss guessing** (user's question; label `gbtw-vs-gbt-test-p2`). 300 boards from the 250 test words, both seatings, both spymasters at shortlist 1000 with GPU trees, gpt-oss-120b (low) guessing, no board discarded. Backup `cache/backups/llm_store_20261118_pre_gbtw_vs_gbt_gptoss.db`; spend watchdog at $16.00 month usage. DeepInfra was slow (20-28 s for a 20-token call), so the first launch (12 games in flight, label `...-p1`, 11 stray games, ignore) was stopped and rerun at 6 workers x 8 threads: 47 minutes, November usage $15.14 -> $15.36 (about $0.22). **gbt_win_value wins 58.3% [55.0, 61.8]** (95% bootstrap over boards); boards won in both seatings 84 against 34, split 182, sign test p = 5e-6. As A 54.0% vs 37.3%, as B 62.7% vs 46.0%. W: mean number 2.48, own words per clue 1.81, 81.2% of its guesses own words, assassin in 10.3% of its games; expected reward: 2.02, 1.74, 88.5%, 3.5%.
Expected: a small edge at most, as for the Gaussian (W within noise of 50% against the reward spymaster except the isotonic 53.8%). Found: a clear win, as large as the October win_prob_listener's 57.5-59.5% over the reward listener, with the same price (assassin about three times as often). Caveats: gpt-oss is the guesser the GBT was trained on; not the paper's protocol (Sonnet).

## 2026-11-27 — gbt_win_value (full search) against the Sonnet spymaster

At the user's go-ahead (key checked first: models list and one 5-token Sonnet call, ~$0.0001). Same protocol and boards as `gbt-full-vs-sonnet-test-p1` (Section 4): `gbt_win_value` (V_4, `shortlist=1000000000 gpu_trees=True`) vs `sonnet_spymaster model=claude-sonnet-5-5` (no cap), Sonnet 5.5 (medium) guessing for both, 100 boards from the 250 test words, both seatings, 6 x 2 in flight, label `gbtw-full-vs-sonnet-test-p1`, no board discarded, 29 minutes. Backup `cache/backups/llm_store_20261127_pre_gbtw_sonnet_match.db`. Spend ~$4.86 by the watchdog's estimate (guesser $0.0031 a call x 868 new calls, spymaster 178k in / 182k out tokens at $2/$10 per M; the rest came from the cache, e.g. Sonnet's opening clues on the boards where it moves first); stop was $12.
**gbt_win_value wins 60.5% [54.0, 67.0]** (95% bootstrap over boards). Boards won in both seatings 34 against 13, split 53, sign test p = 0.003. As A 57.0% against 36.0%, as B 64.0% against 43.0%. W: mean number 2.46, 1.89 own words per clue, 83.5% of its team's guesses its own words, assassin in 8.0% of its games; Sonnet: 2.32, 1.81, 84.1%, 9.0%. Opening (moving first) 2/3/4 = 27/40/33%, mean 3.06. Paired by board with the expected-reward GBT spymaster's match on the same 100 boards (49.0%): +11.5 points [+4.0, +18.5].
Expected: a gain over 49.0% of a few points, after the gpt-oss match (58.3% against the expected-reward GBT). Found: larger, and unlike against gpt-oss it costs no extra assassins relative to Sonnet (8.0% against 9.0%; the expected-reward GBT had 2.5%). Thesis Section 5 Results filled.

## 2026-11-28 — gbt_reply_lookahead: gbt_win_value with a one-move reply lookahead

The user asked about leaving up own words that block the opponent's clues, estimated by a one-turn lookahead that minimises the opponent's best reply, and then asked to try it with gpt-oss: the latest paper model (`gbt_win_value`) against the same model with the reply lookahead. This is reply_lookahead_listener's design (2026-10) ported to the GBT.

Two structures were possible. (a) A new subclass of `GbtWinValueSpymaster` that copies the lookahead (tempered turn enumeration, the opponent's reply by W). (b) Making `ReplyLookaheadListenerSpymaster` generic over its base class. (b) would change what an existing model means, and its reply is the incumbent's expected reward re-scored by another listener, which has no counterpart here, so (a): `codenames/spymasters/gbt_reply_lookahead.py`, reusing only `other_side`.

- **Our turn** is enumerated exactly under the GBT's per-pick temperatures (`tempered_turn_outcomes`, checked against `tempered_gain_and_penalty` in tests/test_gbt_reply_lookahead.py).
- **The opponent** is taken to be gbt_win_value itself: one search per move from its side (shortlist 1000), its top 30 clues kept, and on each after-board its W recomputed with the revealed words dropped; the reply is the best (clue, number). Our value there is 1 - that W, minus a per-score offset.
- **Offset** (`scripts/data/build_gbt_reply_offset.py` → `cache/reply_offset_gbt.npz`): 1,000 turn starts from the round-4 self-play games (tuning words, openings included), every outcome with P >= 0.01 of the best 8 clues at every number; 13 minutes at 4 workers. The gaps are small: cells between -0.07 and +0.04, outcome-weighted mean +0.008 (the old pipeline's ran -0.01 to -0.05).
- **Speed:** a move takes about 2 s more than gbt_win_value's (two searches instead of one), 3-4.6 s on the test boards tried; peak RSS 3.3 GB.

**Match** (label `gbtla-vs-gbtw-test-p1`): gbt_reply_lookahead vs gbt_win_value, both shortlist 1000 with GPU trees, 300 boards from the 250 test words, both seatings, gpt-oss-120b (low) guessing, 6 workers x 8 threads. Backup `cache/backups/llm_store_20261128_pre_gbtla_vs_gbtw_gptoss.db`; spend watchdog at $16.00 November usage (start $15.36).

Expected: a small gain, a few points at most. On the old pipeline the same idea gave +2.7 [-0.1, +5.4] on simulated boards and +3.9 [-2.8, +10.6] with gpt-oss, and gpt-oss is only an approximation of the opponent model the lookahead assumes.

**Result.** 28 minutes, November usage $15.36 -> $15.49 (about $0.13), no board discarded. **gbt_reply_lookahead wins 47.7% [44.3, 50.8]** (95% bootstrap over boards) against gbt_win_value; boards won in both seatings 43 against 57, split 200, sign test p = 0.19. As A 45.0% vs 49.7%, as B 50.3% vs 55.0%. Lookahead: mean number 2.65, 1.85 own words per clue, 79.8% own, assassin in 11.2% of its games; gbt_win_value: 2.61, 1.87, 80.9%, 8.5%. The opening differed on 107 of 300 boards (mean opening number 3.12 vs 3.07).

Expected: a small gain. Found: no gain, a point estimate 2.3 points below even, and the interval excludes the old pipeline's +2.7/+3.9. Not adopted; docs/versions/gbt_reply_lookahead.md.

**Diagnostic: the same match with the simulated GBT guesser** (user's go-ahead; label `gbtla-vs-gbtw-sim-test` in cache/selfplay_games.db). 400 test-word boards, both seatings, `sim:fresh_split`, 6 workers, 36 minutes, no API calls. Here the lookahead's models of both the guesser and the opponent spymaster are exact. **gbt_reply_lookahead wins 52.2% [49.1, 55.3]**; boards both ways 86 against 68, split 246, p = 0.17; assassin 9.4% vs 10.9%; opening differed on 133 of 400 boards.

Expected: if it gained clearly here, the gpt-oss loss is the guesser model; if not, the effect is small or the code is wrong. Found: in between, a small gain like the old pipeline's (+2.7), about 4.5 points above the gpt-oss result. The effect is small even with an exact model, and model error against gpt-oss is enough to undo it.

## 2026-11-30 — gbt_endgame_guess: clue fewer words, guess the last at random

The user's idea: at 3 own words against the opponent's 1, a clue linking all 3 may be hopeless while one linking 2 is easy; clue the 2 and have the guesser take one more guess at random. If the turn just stops, the opponent almost surely wins. Test it without changing any LLM prompt.

First, what gbt_win_value already does there (its 600 gpt-oss games in `gbtw-vs-gbt-test-p2` and `gbtla-vs-gbtw-test-p1`): with the opponent at one word it always announced every word it had left (a = 1..6, 525 turns). At 3 v 1 (118 turns) gpt-oss found the first two 49% of the time and the third, given those, 28% (a blind guess among the ~8.4 words left: 12%); it won 14% from there. So it already plays "go for it", with the third pick informed by the clue.

What it cannot do is announce 2 and still guess a third: the engine gives exactly the announced number of guesses. Two structures for the extra guess: (a) a wrapper guesser, which the arena cannot give one side only (one `--guesser` for both); (b) a rule in `play_turn` switched on by the spymaster, a team convention. (b): `endgame_random_guess` in codenames/game.py. When the opponent has exactly one word left and the guesser has found every announced word with own words left, one unrevealed word is revealed uniformly at random, seeded by the board (reruns repeat it). No other spymaster sets the flag, so no other result changes. It is one extra guess, the standard +1, not guessing to the end.

`codenames/spymasters/gbt_endgame_guess.py`: gbt_win_value whose W(c, k), with the opponent at one word and k below our words left, replaces "find all k and stop" (1 - V(1, a - k)) by the expectation over the random guess: ours (win if it was the last, else 1 - V(1, a - k - 1)), neutral (as stopping), the opponent's word or the assassin (0). Tests: tests/test_gbt_endgame_guess.py (the rule fires only with the flag and one opponent word; W by hand).

**Match** (label `gbteg-vs-gbtw-test-p1`): gbt_endgame_guess vs gbt_win_value, both shortlist 1000 with GPU trees, the same 300 test-word boards, both seatings, gpt-oss-120b (low), 6 workers x 8 threads. The two play identically until the opponent is at one word, so most guesser calls come from the store. Backup `cache/backups/llm_store_20261130_pre_gbteg_vs_gbtw_gptoss.db`; spend watchdog $16.00 (start $15.49).

Expected: a small effect, since a random guess (about 1 in 8, with 2 in 8 of losing on the spot) is weaker than gpt-oss's third pick under a stretched clue (28%), so the spymaster should choose it only where no clue reaches all words.

**Result.** 21 minutes, about $0.02. **gbt_endgame_guess wins 50.5% [49.7, 51.3]**; boards both ways 5 against 2, 293 split, p = 0.45. It chose the convention on 12 of its 208 endgame turns (3 v 1 as 2: 7; 4 v 1 as 3: 4; 5 v 1 as 4: 1); 6 random guesses were taken, 2 ours and 4 neutral; 2 of the 12 games won. Games reaching an endgame turn: won 23.1% against 22.1%. Expected: small. Found: as expected, too rare to measure; the clue-informed next pick usually beats a random one. Not adopted; docs/versions/gbt_endgame_guess.md.

## 2026-12-01 — gbt_slip_recovery: a guesser who slips, and a spymaster that plans for its +1

**Why** (the user's playtesting): guessing fast, they sometimes click the first word that seems to fit, or miss a word and see right after which one was meant; the paper model then often clues the same word again. The user wants numeric evidence that a spymaster planning for the +1 does better, without collecting human data. gpt-oss cannot stand in as it is: its wrong guesses are mistakes it believed, never slips, and the history probes found it barely uses earlier clues even when told to.

**Built.**
- `codenames/guessers/slip.py`, spec `slip:<rate>:<guesser>`. It wraps any guesser with no prompt change and no extra call. With probability e a pick is a scan click (of the top number + 2 - i words of the careful ranking not yet picked, the first in board order: satisficing). When a slip ends the turn on a non-own word, the guesser remembers the careful ranking's top unrevealed word and takes it as the +1 at the end of its team's next turn, if that turn ends clean. A wrong careful pick (a mistake) is not remembered.
- `codenames/game.py`: the memory lives in the game loop, per team, since one guesser object serves both teams and many threads. The loop now fills `TurnContext.history` for spymasters with `uses_history = True` (this one and leftover_plus_one_listener, which has no arena run). Game records gain `slips`, `remembered` and `plus_one` keys on turns that have them. Other guessers and spymasters play exactly as before.
- `codenames/spymasters/gbt_slip_recovery.py`: gbt_win_value plus the +1 in W. From the history it computes P(slip | the last wrong word), knowing e, under the GBT's model of the guesser (tempered softmax for the careful pick; uniform over the plausible words for a scan click, since board order is unrelated to the clue), and which word is then remembered, from 4,000 sampled rankings. The best 30 clues are re-scored at every number with the turn enumerated exactly, the +1 added on clean turns. With no leftover it is gbt_win_value.
- Two structures were weighed for the memory: in the guesser object (breaks: the arena shares one guesser across both teams and 4 threads per worker) or in the game loop (one dict per game; chosen).
- Tests: tests/test_gbt_slip_recovery.py (8). Full suite 552 passed.

**Smoke** (10 boards, e = 0.3, simulated GBT guesser, 4 minutes): a remembered word on 18 of about 78 turns per side; on the following turn gbt_slip_recovery re-clued it 1 time in 14, gbt_win_value 3 in 14; the +1 was taken 5 times against 2.

Next: the simulated match at e = 0.2, 400 test-word boards, free (label `gbtslip-sim-e20` in cache/selfplay_games.db), then gpt-oss.

**Simulated match, e = 0.2** (label `gbtslip-sim-e20` in cache/selfplay_games.db; 400 test-word boards, both seatings, `slip:0.2:sim:fresh_split` on both sides, 23 minutes, free). Expected: the model to re-clue remembered words less often, and a small win-rate gain at best, since the situation is rare. **Found: gbt_slip_recovery 50.2% [47.9, 52.5]**; boards both ways 46 against 44, split 310, p = 0.92. On turns where the guesser held a remembered word, the clue re-targeted it 96 of 353 times (27%) against 165 of 375 (44%) for gbt_win_value; the +1 was taken 114 times against 42, and was ours 89% against 71%; mean number 2.53 against 2.64. Thus the behaviour changes as intended, at no measurable cost and no measurable gain: about one turn in eight has a remembered word, and the win-rate effect of a changed clue there is too small for 400 boards. The gpt-oss match (300 boards, CI about +-3 points) would have the same problem; not launched yet, put to the user.

## 2026-12-01 — Poster

The CPSC 490 poster template (the user's upload) is in `poster/poster_template.pptx`. `poster/make_figures.py` draws three figures (the paper's example board, redrawn; win rate against Sonnet for the three spymasters with the paper's intervals; V_4 as in Table 3). `poster/build_poster.py` fills the template, keeping its fonts and sizes, and writes `poster/poster.pptx`. All content is from the thesis. No renderer is installed here (no LibreOffice), so the layout was checked by estimated text heights only: the "Modelling the guesser" text and the board caption are the tightest fits.

**Whole pairings** (user's request: a pairing that uses the +1 against one that does not). Both teams' guessers slip at e = 0.2; only one recovers. Two structures were weighed for the comparison: one shared guesser (cannot express it) or a guesser per side (`--vs-guesser`, the guesser follows its spymaster across seatings; chosen). `slip:<rate>:norecover:<guesser>` slips identically and never remembers.

- **Full pairing** (label `gbtslip-pair-sim-e20`, 1,000 test-word boards, both seatings, simulated GBT guesser, 57 minutes, free): gbt_slip_recovery + recovering guesser against gbt_win_value + non-recovering guesser. **51.1% [49.5, 52.8]**; boards both ways 144 against 121, split 735, p = 0.18. The +1 was taken 333 times in 2,000 games, ours 296 (89%). Expected: about +1 point from the recovered words. Found: +1.1, not significant at this size.
- Next: the guesser's recovery alone (gbt_win_value on both sides, one guesser recovering; label `gbtslip-recover-sim-e20`), to split the gain between the guesser and the spymaster.

**Play server** (user's request: playtest the history-aware model). `scripts/tools/play_server.py` gains the entry `gbt_slip_recovery` (shown with the paper models). The page already sends the game's clue history with each clue request and allows number + 1 guesses, so nothing else changed. Smoke: a clue with an empty history and one after a turn ending on a neutral both return; about 10 s per clue while the arena match holds cores 0-7.

**Recovery only** (label `gbtslip-recover-sim-e20`, 1,000 test-word boards, both seatings, 56 minutes, free): gbt_win_value on both sides, one side's guesser recovering (`slip:0.2:sim:fresh_split`), the other not (`slip:0.2:norecover:sim:fresh_split`). Expected: about 50.5-51%, the guesser's +1 alone with a spymaster that does not plan for it. **Found: 50.3% [49.7, 51.0]** (the other side 49.6%, one game unfinished); boards both ways 26 against 19, split 955, p = 0.37. The interval is narrow because the two sides are the same spymaster with a seeded guesser, so the two seatings of a board mostly mirror each other. The +1 was taken 115 times, ours 75 (65%); turns with a remembered word 984, re-clued 408 (41%).

Split of the full pairing's 51.1%, against recovery only, on the same 1,000 boards (paired bootstrap over boards): **+0.8 points [-0.8, +2.4]** from the spymaster planning for the +1. Thus: the guesser's recovery alone is worth about +0.3 points, planning for it about +0.8 more, neither significant. With planning, the +1 is taken about three times as often (333 against 115) and lands on our word 89% against 65% of the time, and the remembered word is re-clued 23% against 41%.

## 2026-12-01 — gbt_confident_plus_one

The user's playtest of gbt_slip_recovery (seed 2106190871): after GLOW 4 ended on Crystal, they meant to take Bug with the +1, and the model clued Bug again (STOMACH 2). Replayed: it put 4% on the guesser holding Bug, because Crystal was the GBT's top careful pick there (30% against Bug 27%), so the miss read as a mistake, which the slip model never remembers. Re-run with the memory forced to Bug at 25 / 50 / 100%, it switches to BEAT 2 at 50% and to a 1-clue for Chest at 100%: the planning works, the slip model was the problem. The user: any miss leaves the clue's next word, but the +1 is taken only when the guesser is sure of it.

- `codenames/spymasters/gbt_confident_plus_one.py`: after a turn ending on a wrong word, the old clue's top remaining word under the GBT (scores over the board at the start of that turn, softmax at temperature 1 over the words left) is remembered if its probability is at least 0.5. W gets gbt_slip_recovery's +1 term with probability 1 on it. Subclasses gbt_slip_recovery; only `leftover` differs.
- First version scored the old clue over the board after the turn: Bug 0.49, Wood 0.23 (the GBT's features are board-relative), so no word was remembered. Changed to the board at the start of the turn, as the guesser read the clue: Bug 0.62.
- `codenames/guessers/confident_plus_one.py`, spec `plusone:<confidence>:<sim spec>`, and a hook in `codenames/game.py` (`remember_after_miss`): the simulated guesser applies the same rule.
- Play server entry `gbt_confident_plus_one`. On the GLOW position it now clues BREASTS 1 (Chest at 1.00 under the GBT, W 0.559 with the +1), then BEAT 2 (0.535), against STOMACH 2 (0.473).
- Tests: tests/test_gbt_confident_plus_one.py (6). Full suite 561 passed.
- The user: the +1 should be drawn from the softmax, not a guarantee. Changed: past the 0.5 check, the +1 word is drawn from the softmax (the spymaster's W uses that distribution; the simulated guesser draws it, seeded). The first pairing match (deterministic +1) was stopped unfinished after 77 minutes and is not used. On the GLOW position: BREASTS 1 0.501, BEAT 2 0.500 (were 0.559 and 0.535), STOMACH 2 0.468. Full suite 562 passed.

**Pairing match** (label `plusone-pair-sim2`, 1,000 test-word boards, both seatings, free): gbt_confident_plus_one + `plusone:0.5:sim:fresh_split` against gbt_win_value + `sim:fresh_split`. Expected: a gain of a point or more, since a leftover now follows most missed turns, not one in eight.

## 2026-12-02 — Play page: scores beside the meant-for words and near misses

At the user's request: the clue history after a game showed which words a clue was meant for and its near misses, but not how close they were. `/api/explain` now returns a score for each meant-for word (`target_scores`) and each near miss (`risks[].score`), with `score_kind`: for listener models the listener's raw score (its pick probabilities are a softmax of these; first-pick probabilities were tried first but the top word takes nearly all the mass, e.g. GLOW 3: Bulb 0.89, Worm 0.06, Bug 0.02, Crystal 0.015), for the paper's Gaussian spymasters the standardized Numberbatch similarity. GLOW 3 at seed 2106190871 under GBT + policy iteration: Bulb 6.31, Worm 3.61, Bug 2.42 against Crystal 2.10, Wood 0.57. The Gaussian at sigma 1.5 on the same clue ranks the near miss Crystal (2.45) above two of its meant words (Alarm 1.62, Worm 1.25). index.html only; public.html unchanged.

Follow-up, same day: the guessed words get their scores too. `/api/explain` also returns `scores`, every unrevealed word's score for the clue (listener raw score, or z for the Gaussian), and the history shows each guess with it. A +1 that went back to an earlier clue is shown with its score for the current clue, since the page cannot tell which clue a guess was for.

## 2026-12-02 — gbt_blind_spot_plus_one

At the user's request, from seed 881991103: after TASTY 2 (Pie 5.24, Goat 2.58) the user took China (-0.57), and gbt_confident_plus_one still gave Goat 0.74 of the +1 and clued SHORES 1. Plackett-Luce cannot read a surprising miss (each pick is a fresh softmax over the words left). Two options discussed: blind spots (each word not picked is, per clue, invisible to the guesser with prior b; Bayes over which words were invisible given the picks) or Gaussian noise (Thurstone, where IIA fails); blind spots chosen, b = 0.2 by hand. Built as a new model plus a simulated guesser with the same blind spots (docs/versions/gbt_blind_spot_plus_one.md). On seed 881991103: P(Goat blind) 0.46, Goat's +1 0.74 → 0.43; after INSECTS P(Bat blind) 0.32, Bat's +1 0.74 → 0.52. Expected the turn-6 clue to change; found it does not: SHORES 1 still wins (W 0.706), since no 2-clue for Coast and Goat works under the GBT (CLIFF: Goat 0.81 below Death, Point and the assassin Pool; best 2-clue ROCKY 2 at W 0.625). Tests: 569 passed.

## 2026-12-02 — Comfort of the paper models and the history-aware model

At the user's request: playtesting suggested GBT + policy iteration's clues were easy to follow and the history-aware model's (gbt_confident_plus_one) were not. Comfort arena as before (configs/eval_suite_gptoss_subset_guess.json: two-step gpt-oss guesser, strict set, 100 held-out boards x 2, assoc_profile_listener as the fixed opponent; its files changed since October, so it has a new id, :86f8ad63cc10). Comfort = min(|clear set|, k) / k from the stored first answers (scripts/tools/plot_comfort_frontier.py, names added). Store backed up first (cache/backups/llm_store_2026-12-02_pre_comfort_paper.db). $0.24 of a $0.50 budget. The +1 pairing simulation (plusone-pair-sim2, 213 of 2,000 games) was stopped to free memory and restarted from the start as plusone-pair-sim3 afterwards; GBT workers need ~3.5 GB each, so the GBT runs used 4 workers (~20 min each), the Gaussian 6 (~8 min).

| model | win% (95% CI) | comfort (95% CI) | mean k |
|---|---|---|---|
| paper: Gaussian, sigma 1.5 | 24.0 [18.5, 29.0] | 0.715 [0.682, 0.743] | 2.42 |
| paper: GBT | 54.0 [47.5, 60.0] | 0.907 [0.894, 0.919] | 1.90 |
| paper: GBT + policy iteration | 57.0 [52.0, 62.5] | 0.809 [0.788, 0.830] | 2.46 |
| history-aware: confident +1 | 57.5 [52.0, 63.0] | 0.831 [0.811, 0.851] | 2.35 |

Differences, board bootstrap: confident +1 - GBT+PI +0.022 [+0.012, +0.032]; GBT+PI - GBT -0.098 [-0.117, -0.079]; GBT - Gaussian +0.192 [+0.163, +0.221].

Expected: the history-aware model less comfortable than GBT + policy iteration. Found: not on this measure; it is slightly more comfortable, with a slightly lower mean number. The large drop is from the GBT to GBT + policy iteration (larger numbers when the value function favours them). Caveat: the arena's guesser never takes the +1, and the history-aware model's clues differ from GBT + policy iteration's only after a miss, so most of its turns are the same model; a human who misses more often sees more of the positions where it leaves a word to the +1.

Follow-up, same day: the play page's blind-spot model now uses prior b = 0.1 (configs/spymasters.json keeps 0.2). At 0.2 one surprising pick moved the model too far: after GESTURE 4 (seed 2024719781, Thumb 5.76, Point 4.27, Kiss 2.10 taken first) it put Thumb's blindness at 0.62, though the user took Thumb with the +1 two turns later. At 0.1: Thumb 0.37 (+1 on Thumb 0.51); TASTY's Goat about 0.27.

## 2026-12-02 — The blind-spot model against gpt-oss, with an LLM +1

The user's request: test the history-aware pairing against the plain one with a real LLM guesser, without telling the LLM the history. The guesser is the paper's (gpt-oss ranks every unrevealed word, the turn takes the top k), not the comfort arena's two-step one, which the paper does not use. The +1 is added by the engine (user's choice among two): new `ClearPlusOneGuesser` (codenames/guessers/clear_plus_one.py, spec `clearplusone:<llm spec>`). When a turn ends on a wrong word, gpt-oss is asked the relatedness question for that clue over the start-of-turn board (which words it clearly points at, no number); if one of those is still unrevealed, the +1 next clean turn is the highest one in the turn's own cached ranking, else none. The rejected alternative, always going back to the next ranked word, would make every miss a lottery ticket (gpt-oss ranks past what it knows) and would not match the spymaster's 0.5 rule. Nothing about the game is shown to the LLM; the ranking for a clue is taken as fixed once read, as in the GBT's model. One extra call per miss.

Match (scratchpad blind_gptoss.sh, label `blindspot01-vs-gbtw-gptoss-test-p1`): gbt_blind_spot_plus_one at b = 0.1 with `clearplusone:deepinfra:openai/gpt-oss-120b:low` against gbt_win_value with plain gpt-oss, 300 test-word boards both seatings, gpu_trees on both, after a 5-board pilot under its own label. It waits for plusone-pair-sim3 (RAM). Store backed up first (cache/backups/llm_store_2026-12-02_pre_blindspot_gptoss.db). Budget $0.60 (user), a watchdog stops it past $0.84 of December usage ($0.24 at launch). Expected: a few points for the history pairing, as in the simulation (confident +1 pairing 55.0% at 1,463 of 2,000 simulated games); the match measures the guesser's +1 and the spymaster's planning for it together.

Simulated pairing match plusone-pair-sim3 stopped at the user's word at 1,475 of 2,000 games (the confident +1 is not a model the paper uses; the gpt-oss match needed the RAM). Unfinished, no CI computed: the confident +1 pairing won 809 of 1,475 (54.8%); the rows stay in cache/selfplay_games.db.

Result of the match (36 min, December usage $0.24 -> $0.33, about $0.09): **the history side 50.7% [48.0, 53.3]**, boards won both seatings 35 against 31, sign test p = 0.71; mean k 2.49 against 2.66, own words per clue 1.89 against 1.88, assassin 9.8% against 10.3%. The +1: 848 of 2,103 history-side turns ended on a wrong word, gpt-oss still had a clear word after 353, took the +1 110 times: own 74, neutral 29, opponent 4, assassin 3. Expected a few points; found none, and the simulation's ~5 points is above the interval. Details in docs/versions/gbt_blind_spot_plus_one.md.

Follow-up (user's question): how often the remembered word was right, whether or not the +1 was taken. Every history-side turn where gpt-oss still had a clear word (353), role of that word: own 246 (70%), neutral 81 (23%), opponent 20 (6%), assassin 6 (2%). Against 81.8% own of all the side's guesses. By what happened next: taken 110 (own 67%); next turn not clean 78 (own 69%); guessed anyway for the new clue 76 (own 95%: the spymaster re-clues only its own words); revealed by the opponent first 17; game over first 72 (own 56%). The 70% is the unconditional rate: the word's role is fixed when it is remembered, and the subsets differ because what happens next depends on the role. No API calls.

## 2026-12-03 — gbt_blind_spot_early_plus_one: the +1 after the second pick

The user, after the per-pick own rates (96 / 79 / 57 / 44% for a clue's 1st / 2nd / 3rd / 4th+ picks, 70% for the remembered word): the +1 is sometimes better than a current word, so order matters. Two options put to the user: a fixed slot after the new clue's second pick (no extra calls), or ordering by clearness (a relatedness call every turn). The user chose the slot for now, as a crude step; the real version should compare the +1 word with the clue's next word. New model gbt_blind_spot_early_plus_one (b = 0.1, `plus_one_after` 2): the game takes the +1 in the slot for a guesser with `plus_one_after` (codenames/game.py; a wrong +1 there leaves the clue unfinished, so the guesser remembers its next word); `PastTurn.plus_one` says which guess was the +1, so the spymaster reads the clue's picks without it; W's +1 term for numbers above 2 enumerates the turn with the +1 in the slot (`slot_turn_value`, checked against a simulation to 0.01). 578 tests pass.

Match (label `blindspot-early-vs-gbtw-gptoss-test-p1`, same 300 boards and protocol, 33 min, December usage $0.33 -> $0.35; backup cache/backups/llm_store_2026-12-03_pre_early_gptoss.db): **51.8% [49.2, 54.7]** against gbt_win_value, boards both ways 40 against 29 (p = 0.23). +1 taken 163 times (89 in the slot, 74 at the end) against 110: own 111, neutral 40, opponent 9, assassin 3. Paired by board against the end-of-turn version: +1.2 points [-0.8, +3.2]. Expected more +1s and a small gain; found the +1s, and a gain inside the noise.

## 2026-12-03 — gbt_blind_spot_ordered_plus_one: the +1 where the guesser stops being sure

The user: try the clever ordering. Options put to the user: for the guesser, order by clearness (ask gpt-oss which words the new clue clearly points at, on turns with a remembered word) or ask it the order directly (history prompting); for the spymaster, a GBT-score cutoff for "clear" with the turn enumerated exactly, or only a predicted count of clear words. Chosen: clearness and the cutoff. The cutoff, fitted on 12,000 stored gpt-oss clear-set answers with test words' labels left out (scripts/tools/fit_clear_cutoff.py, 1 minute, no API calls): 2.2, 92.8% of held-out words right against 87.8% for "never clear"; relative-to-top score 91.7%; a logistic on both no better. Expected: a cutoff near where half the words are clear; found 2-3 at 59%. New guesser option `clearplusone:order=clear:...` and a game hook (`plus_one_slot`, the guesser chooses the slot turn by turn); new model gbt_blind_spot_ordered_plus_one, W by `ordered_turn_value` (equal to the end-of-turn term when every word is clear; within 0.01 of a simulation). 583 tests pass.

**The +1 word's accuracy by its rank** (user's question: a +1 word ranked 2nd for its old clue should be a better bet than one ranked 4th; scripts/tools/plus_one_by_rank.py, cached rankings only, the two finished +1 matches, 725 remembered words). By its rank in the old clue's full gpt-oss ranking: 2nd 82% own (101), 3rd 74% (274), 4th 68% (174), 5th 60% (86), 6th or lower 54% (90). By its rank among the words left after that turn: 1st 72%, 2nd 71%, 3rd or lower 58%. Against a new clue's 2nd / 3rd / 4th+ picks at 79 / 57 / 44%: a +1 ranked 2nd beats the new clue's 2nd pick, one ranked 6th or lower is about level with its 3rd. Thus the rank matters, and the ordering rule (clear or not) throws it away.

## 2026-12-03 — gbt_blind_spot_ranked_plus_one: the +1 placed by its rank

The user: fitted placements, one per rank of the +1 word. From the rank check above, each +1 goes after the new picks that beat it: ranked 2nd after the new clue's 1st pick, 3rd-5th after its 2nd, 6th or lower after its 3rd (RANK_SLOTS). The guesser (`clearplusone:order=rank`) reads the rank from that turn's cached gpt-oss ranking; the game now passes which clue the memory is for (`TurnResult.memory_of`). The spymaster ranks by the old clue's GBT scores and splits the leftover by slot (`ranked_correction`, exact by linearity). Caveat: the table comes from games on the same test boards. 589 tests pass. The user then went to sleep, asking for more tests toward the largest win-rate gain from history-aware play (memory: overnight-run-2026-12-03).

Ordered match result (label `blindspot-ordered-vs-gbtw-gptoss-test-p1`, 34 min, usage $0.35 -> $0.37): **50.8% [48.2, 53.5]**, boards both ways 37 against 32 (p = 0.63). +1 taken 177 times (the most of the three placements), own 123 / neutral 43 / opponent 7 / assassin 4; placed before the new clue's 1st pick 16 times, 2nd 69, 3rd 29, later 3, at the end 60. Paired by board: +0.2 points against the end-of-turn version, -1.0 against the fixed slot. Expected the best placement to win most; found the three within a point of each other.

Ranked match result (label `blindspot-ranked-vs-gbtw-gptoss-test-p1`, 34 min, usage $0.37 -> $0.38): **52.0% [49.3, 54.7]**, boards both ways 40 against 28 (p = 0.18); +1 taken 163 times (before the 2nd pick 25, 3rd 74, at the end 63), own 109 / neutral 41 / opponent 10 / assassin 3. Paired: +1.3 [-0.8, +3.7] against the end of turn, +0.2 against the fixed slot, +1.2 against the clear rule. The best of the four placements so far, none separable from another.

`run_two_team_arena.py --first-seed` (default 0, so nothing changes): plays seeds first..first+n-1, to add new boards to a match under a new label; plus_one_match_report.py pools comma-joined labels. For the next step: the +1 placements all sit 1-2 points above 50% on 300 boards, so the best one gets 300 more boards (seeds 300-599).

**No-planning diagnostic** (label `gbtw-plusone-guesser-vs-gbtw-gptoss-test-p1`, 33 min, usage $0.38 -> $0.41): gbt_win_value with `clearplusone:after=2` against gbt_win_value with plain gpt-oss, same boards. **50.8% [49.3, 52.3]**, boards both ways 14 against 9 (the same spymaster on both sides, so most games match and the interval is narrow). +1 taken 121 times (own 74). With planning on the same guesser: 51.8% (fixed slot), paired +1.0 [-1.7, +3.8]; ranked 52.0%, +1.2 [-1.3, +3.8]. Thus the guesser's +1 alone is worth about a point and the spymaster's planning about another; both small.

**Does the spymaster predict gpt-oss's +1?** (scripts/tools/compare_plus_one_predictors.py, the 1,605 history-side misses of the first two +1 matches, no API calls.) gpt-oss went back after 45%. The blind-spot prediction's P(go back) barely tracks it (32 / 57 / 49 / 59% went back in its bands 0-0.3 / 0.3-0.6 / 0.6-0.9 / 0.9+), and its top word was gpt-oss's half the time. Mean log-likelihood of gpt-oss's choice: blind-spot -1.672; clear words alone -1.709; clear-set posterior (prior sigmoid(1.0745 s - 2.3061) from the stored clear labels, picks over picked-or-clear words, no gate) -1.461. New model gbt_clear_spot_plus_one: the ranked placement with that prediction. 592 tests pass. Queued after the ranked model's extra boards.

**Ranked model on 300 more boards** (seeds 300-599, `--first-seed 300`, label `blindspot-ranked-vs-gbtw-gptoss-test-p2`, 61 min with nothing cached; usage $0.41 -> $0.69, about $0.26, far above the $0.02 of the replays on seeds 0-299): **49.5% [46.5, 52.5]**; pooled with the first 300 boards **50.7% [48.8, 52.8]**, boards both ways 80 against 71 (p = 0.52). Expected the first 300's 52.0% to hold up; found it was partly noise. With $0.15 of the cap left, only the clear-set model's run on seeds 0-299 follows.

**Clear-set model** (label `clearspot-vs-gbtw-gptoss-test-p1`, seeds 0-299, 34 min, usage $0.69 -> $0.71): **51.7% [49.3, 54.0]**, boards both ways 32 against 22 (p = 0.22); +1 taken 153 (own 98). Paired: -0.3 against the ranked model with the blind-spot prediction, +0.8 against the no-planning diagnostic. Expected the better prediction (log-likelihood -1.46 against -1.67) to add to the planning's point; found nothing measurable.

### The night's +1 matches, together

All against gbt_win_value with plain gpt-oss, the history side's guesser gpt-oss with an engine +1 (no history in any prompt), seeds 0-299 both seatings unless noted. Paid in all: $0.47 of the $0.60 granted (December usage $0.24 -> $0.71).

| history side | +1 placement | win % [95% CI] | +1 taken (own) |
|---|---|---|---|
| gbt_blind_spot_plus_one, b = 0.1 | end of a clean turn | 50.7 [48.0, 53.3] | 110 (74) |
| gbt_blind_spot_early_plus_one | after the 2nd pick | 51.8 [49.2, 54.7] | 163 (111) |
| gbt_blind_spot_ordered_plus_one | before the first unclear pick | 50.8 [48.2, 53.5] | 177 (123) |
| gbt_blind_spot_ranked_plus_one | by the word's old rank | 52.0 [49.3, 54.7] | 163 (109) |
| the same, seeds 300-599 | by rank | 49.5 [46.5, 52.5] | 163 (124) |
| the same, 600 boards pooled | by rank | 50.7 [48.8, 52.8] | 326 (233) |
| gbt_clear_spot_plus_one | by rank | 51.7 [49.3, 54.0] | 153 (98) |
| gbt_win_value (no planning) | after the 2nd pick | 50.8 [49.3, 52.3] | 121 (74) |

Thus the history-aware pairings sit 0.5-2 points above 50%, and no variant is measurably above another or above gbt_win_value. The +1 is taken in about one turn in thirteen, right about two times in three, so it adds about 0.2 own words a game; the guesser's +1 alone is worth about a point (the diagnostic) and the spymaster's planning about another. Resolving a one-point difference would need several thousand games per variant, beyond the night's budget.

## Banked words (2026-12-03)

User's request: try the bank suggested in the morning report, option B (a bank value solved from a turn model fitted to gpt-oss games, not policy iteration with a simulated guesser), with the spend cap raised to $1.00 of December usage for its match.

**The guesser** keeps every word it would go back for (`clearplusone:bank:...`): after a miss, all the clue's clear words still unrevealed; the bank lasts across turns until the words are revealed; one +1 a turn, the word ranked best for its own clue, placed by that rank. Engine: codenames/game.py "The bank", TurnResult.banked, recorded in game_records as "banked".

**D(a, b, mo, mw)** (scripts/data/build_bank_value.py, cache/bank_value.npz): a Markov chain over (a, b, own banked, wrong banked) with K(a, b) from the 12,601 turns gbt_win_value played with plain gpt-oss in the night's six +1 matches, one bank draw a turn at the measured slots (134 / 699 / 132 by rank) and wrong-word shares (195 neutral, 45 opponent, 14 assassin). Expected: with an empty bank the chain should match the GBT's V_round4. Found: within about 0.05 in nearly every cell; the exception is the opponent with one word left, which won on its turn 760 times in 762 (O 0.00 against 0.01-0.02). One sure own banked word at (5, 5) is worth +0.21, about the +0.17 of one more word found now; one sure wrong word costs 0.08.

**gbt_banked_plus_one** (codenames/spymasters/gbt_banked_plus_one.py, docs/versions/gbt_banked_plus_one.md): gbt_clear_spot_plus_one's estimate of what is banked, extended to every unfinished past clue; the turn enumerated with each possible +1 at its slot, each ending valued with 1 - V(b, a) + D at the expected bank left, including this clue's clear words when it ends unfinished. Helpers refactored, behaviour unchanged: `_turn_detail` (any past turn, not only the last) and `clear_posterior` (the clear-set enumeration behind `clear_set_leftover`). 598 tests pass. Free timing check against gbt_win_value with simulated guessers (4 boards): about 2 min for 8 games, mean number 3.21 against 2.55.

The match against gbt_win_value with plain gpt-oss is running: seeds 0-299, both seatings, label `banked-vs-gbtw-gptoss-test-p1`, watchdog at $1.00 (usage $0.71 at start).

**Bank match result** (label `banked-vs-gbtw-gptoss-test-p1`, 50 min, usage $0.71 -> $0.92): **46.0% [42.3, 49.7]**, boards both ways 50 against 74 (p = 0.04); paired -5.7 [-9.5, -1.7] against gbt_clear_spot_plus_one. Expected the bank to widen the +1's gain; found the first history-aware model measurably worse than the incumbent. It bid higher (mean number 3.16 against 2.54; 38% of clues at 4 or more against 17%) for the same own words per clue (1.93 against 1.91), missed more (1,111 of 2,032 turns against 807 of 2,098) and lost more games to the assassin (12.8% against 10.0%). Of 587 own banked words, 172 were taken as the +1, 228 were picked by a later clue anyway, 15 revealed by the opponent, 172 never reached. Thus D, which counts a banked own word as a word on top of what later clues find, overvalued the bank: the next clue and the bank overlap. Details in docs/versions/gbt_banked_plus_one.md. No more paid runs: $0.08 left under the $1.00 cap.


## Obvious-history probe: does gpt-oss go back when it is unmistakable? (2026-12-03)

User's question: the arena queries gpt-oss turn by turn, not as one session per game; in a hand-built position where going back is obvious, does it use the +1? Hand-built positions remove the noise of arena +1s that are hard to find. Earlier probes (2026-10-06 to 11-01) used arena positions: shown the history without the rule, gpt-oss listed a pending word 3.3% of the time; with the rule at medium effort 32%.

How: `scripts/data/probe_obvious_history.py`. 12 scenarios: our spymaster said e.g. "planets" for 3, the board had Mars, Jupiter, Mercury, Saturn; we guessed Mars and Jupiter (ours), then Mercury (a bystander). The other team found two words. Our new clue is unrelated, for 2 ("ocean": Whale, Shark). Is Saturn added? Each scenario in 2 board orders (24 positions), 7 arms with probe_history_rule.py's prompts, 168 calls, ~$0.01 (usage $0.93 -> $0.94). Backup `cache/backups/llm_store_2026-12-03_pre_obvious_probe.db`.

| arm | pending word listed | used the +1 | wrong guess |
|---|---|---|---|
| no history (control) | 0 / 24 | 4% | 0% |
| history summary, no rule | 0 / 24 | 4% | 8% |
| one chat session, no rule | 0 / 24 | 0% | 4% |
| history summary, medium, no rule | 0 / 24 | 0% | 4% |
| rule + history summary, low | 14 / 24 (58%) | 71% | 8% |
| rule + chat session, low | 2 / 24 (8%) | 17% | 13% |
| rule + history summary, medium | 21 / 24 (88%) | 88% | 8% |

Every pending word listed came as the +1, after both new targets. Expected the obvious positions to raise the unprompted rate above the arena's 3%. Found: zero in 96 tries without the rule, whether as a summary, a chat session or at medium effort. gpt-oss reads the number as the count of words to guess, and only goes back when told the extra guess is for that. With the rule it goes back in most obvious cases (58% low, 88% medium, against 32% medium in arena positions), so the arena positions' low rate is partly that their +1s are hard to see. The chat session is again worse than a summary (8% against 58%). The one scenario no arm picked up was "kitchen" (Knife, Oven; Pan a bystander; Fork pending).

## A GBT for gpt-oss's clear sets (2026-12-03)

User's question: would a GBT predict "gpt-oss calls this word clear" better than the logistic curve on the GBT score, sigmoid(1.0745 s - 2.3061), that gbt_clear_spot_plus_one uses? `scripts/tools/fit_clear_gbt.py`: all 48,280 stored graded-v2 answers (481,142 word rows, test words' labels left out), split by clue 70/15/15; features the listener's own vector (number 1) plus s, s minus the board's top, rank and board size; LightGBM with early stopping on the validation clues (356 trees). `clear_posterior` / `clear_set_leftover` take an optional per-word `prior` (default unchanged). No API calls, 5 min.

| on the test clues (73,366 rows) | log-loss | AUC | accuracy |
|---|---|---|---|
| base rate (12.3% clear) | 0.375 | 0.50 | 87.6% |
| logistic on s (in use) | 0.201 | 0.909 | 93.0% |
| logistic refitted on train (a 1.081, b -2.303) | 0.201 | 0.909 | 93.0% |
| GBT | **0.194** | **0.917** | **93.2%** |

Used as the prior of the clear-set +1 prediction, on the 1,605 history-side misses of the first two +1 matches: mean log-likelihood of gpt-oss's choice -1.461 (logistic) against -1.442 (GBT).

Expected a modest gain, since the score already carries most of the signal. Found: a small one. The GBT removes 4% of the logistic's log-loss on the labels and improves the +1 prediction by 0.02 nats per miss, against the 0.21 the clear-set model gained over the blind-spot model. Not swapped into gbt_clear_spot_plus_one: a planning effect of about a point cannot show a change this size in a match. The booster is in cache/clear_gbt.txt.

## The +1 guesser on Sonnet: code only (2026-12-03)

User's request: what it takes to play gbt_clear_spot_plus_one with Sonnet guessing. The user ruled out fitting anything on Sonnet answers, so every piece of the spymaster's model of the +1 (the clear curve, RANK_SLOTS, the listener) stays fitted on gpt-oss and a Sonnet match is a transfer test. Sonnet's rankings and its answers to the relatedness question during a match are the evaluated guesser's play, not training data.

`clearplusone:...:anthropic:<model>:<effort>` now wraps the Anthropic guesser too: `LLMGuesser.complete(prompt)` is the request code `_request` already had (model, effort, the thinking switch), split out so the relatedness question (codenames/relatedness.py) can use it; answers are stored under the guesser's cache id (`claude-sonnet-5-5+effort=medium`), apart from gpt-oss's. Tests with a fake Anthropic client (tests/test_clear_plus_one.py); 600 pass. No API calls.

Cost estimate for the match (clear-spot with Sonnet plus the +1 against gbt_win_value with plain Sonnet, Sonnet 5.5 medium, the Section 5 guesser): the gpt-oss +1 matches had about 3.4 turns per side per game and 1.3 misses with a relatedness call per history-side game, so about 8 calls a game at the Section 5 rate of $0.0031 a call: about $0.26 for a 5-board pilot and $5 for 100 boards. Not run: Anthropic spend needs the user's approval.

**Sonnet pilot attempt** (user approved the pilot and, if it looks right, the 100-board match). Script: gbt_clear_spot_plus_one with `clearplusone:order=rank:anthropic:claude-sonnet-5-5:medium` against gbt_win_value with plain Sonnet (medium), both at full search (`shortlist=1000000000`), seeds 0-4 of the test words, both seatings, label `clearspot-full-vs-gbtw-sonnet-test-p1-pilot`. Backup `cache/backups/llm_store_2026-12-03_pre_clearspot-full-vs-gbtw-sonnet-test-p1.db`. The first Sonnet call returned 401 (invalid x-api-key): the `.env` Anthropic key is no longer valid. Nothing was billed and no game was recorded. Waiting for the user to replace the key.

**Sonnet pilot, rerun.** The user switched Anthropic auth to a machine sign-in and removed the old key from `.env`; a free models-list call confirmed it. Pilot `clearspot-full-vs-gbtw-sonnet-test-p1-pilot` (seeds 0-4, both seatings): 10 games in 5.2 min, no errors. 59 new Sonnet calls (ranking + relatedness), ~$0.18 at $0.0031 a call, ~$0.018 a game; some of gbt_win_value's plain-Sonnet calls came from Section 5's cache. 50% / 50% (noise at 10 games). The +1 side asked the relatedness question 16 times, Sonnet named a pending word 8 times, one +1 was taken (Mirror, the opponent's). Then the 100-board match under label `clearspot-full-vs-gbtw-sonnet-test-p1` (seeds 0-99, stop at $8.00 estimated), backup `cache/backups/llm_store_2026-12-03_pre_clearspot-full-vs-gbtw-sonnet-test-p1-main.db`.

**gbt_clear_spot_plus_one with Sonnet guessing** (label `clearspot-full-vs-gbtw-sonnet-test-p1`, 100 boards, 51 min, 980 new Sonnet calls, ~$3.04; pilot + match ~$3.22). **52.0% [47.0, 57.0]** against gbt_win_value, both seatings won 15 / lost 11 (p = 0.56). +1 taken 66 times (own 46, opponent 10, neutral 6, assassin 4); 158 of 273 misses had a pending word. Expected: within noise of 50% at 100 boards (±6.5 points), Sonnet's +1 at least as accurate as gpt-oss's. Found: both; own 70% of +1s against 64% with gpt-oss, but 4 assassin losses came from a +1. Details in docs/versions/gbt_clear_spot_plus_one.md.

**gbt_clear_spot_plus_one against the Sonnet spymaster** (the match the user meant: Section 5's protocol with the +1 model in gbt_win_value's seat; label `clearspot-full-vs-sonnet-test-p1`, backup `cache/backups/llm_store_2026-12-03_pre_clearspot-full-vs-sonnet-test-p1.db`, pilot 2 boards then 100, 27 min, ~$2.06 estimated incl. Sonnet spymaster tokens at $2/$10 per M). **63.5% [57.5, 69.5]**, both seatings won 36 / lost 9 (p = 7e-5). +1 taken 66 times (own 45, neutral 10, opponent 8, assassin 3). Paired by board with gbt_win_value vs Sonnet (60.5%): +3.0 points [-2.0, +8.0]. Expected: a 1-3 point gain, not resolvable at 100 boards. Found: +3.0, interval still includes 0. The earlier match against gbt_win_value (52.0%) was my misreading of the request.

## 2026-12-06 — Poster restructured

User's request: assume the reader knows Codenames; keep the board picture. New order: THE PROJECT (the premise: a spymaster for human guessers, LLM guessers as the stand-in for human data), then IDEA 1: GAUSSIAN MODEL (the guesser's associations are ours plus noise; ŝ = s + ε and the reward R(x) shown), IDEA 2: GBT MODEL (learned from gpt-oss's rankings), IDEA 3: POLICY ITERATION (the one-word-left example; high variance behind, low ahead; W and the V_4 matrix). The findings box now holds one number, 60.5% (Idea 3 against the Sonnet spymaster, Sonnet guessing), at 40 pt in a taller box. RESULTS became NEXT STEPS: history, and blocking (minimax). The win-rate bars are labelled Idea 1-3. Layout checked by estimated text heights only (no renderer installed); the V figure moved down 0.12 in to give Idea 3 room.

**Poster preview.** The user installed LibreOffice, poppler and Open Sans. `poster/build_poster.py` now also renders `poster/poster.png` (LibreOffice to PDF, pdftoppm at 200 dpi; LibreOffice's profile in `cache/libreoffice_profile`). Encode Sans Condensed is not installed, so the preview's headers use a wider substitute (the title wraps to two lines there). From the first render: the board moved up 0.18 in and Idea 1 up 0.24 in to close the gaps around the board; nothing overflows.

**Poster equations as LaTeX.** User's request: equations in LaTeX type, not the body font. Two options were weighed: pictures typeset in Computer Modern (chosen by the user; exact LaTeX look everywhere, not editable in PowerPoint) or native Office Math (editable, Cambria Math, rendered badly by LibreOffice and maybe Google Slides). No LaTeX is installed, so `make_figures.py` typesets them with matplotlib's mathtext in Computer Modern (`eq_noise`, `eq_win`; `eq_reward` is a cases block drawn by hand, the brace a stretched Computer Modern glyph). Each equation's line in the text is an empty centered paragraph of the picture's height holding a 1 pt white marker; `build_poster.py` renders once with LibreOffice, reads the markers' positions with `pdftotext -bbox`, and places the pictures there. PowerPoint may lay text out a point or two differently from LibreOffice. Idea 1 in the user's wording (s(x) made the clue-to-board-word similarity, "clue and number"); to fit its two equations the board shrank to 2.30 in wide and Idea 1 moved up 0.40 in.

**Idea 2 and an R² comparison for the poster.** Idea 2 in the user's wording ("guessing behavior ... predict it"; "instead" dropped since the GBT improves on the Gaussian). The user asked for numbers behind "much better". `scripts/tools/r2_gaussian_vs_gbt.py` (no API calls, ~2 min): the `plain test` positions (1,997 boards of the 250 test words, gpt-oss rankings of the clue without its number, 10,850 picks), McFadden R² as in thesis Section 4, 95% bootstrap over boards. GBT (cache/listener_gbt_fresh_split.txt at its per-pick temperatures) **0.202 [0.194, 0.210]**; Gaussian (p_is_max over the words left, fresh noise each pick) at sigma 1.5 (the Idea 1 spymaster) 0.044 [0.024, 0.061], at sigma 2.0 (its likelihood fit on the training words) **0.107 [0.095, 0.118]**; GBT minus Gaussian 2.0: +0.095 [+0.087, +0.103]. The poster states 0.20 against 0.11, the Gaussian at its best fit. The GBT's 0.20 is below its 0.35 on the numbered tune set because the plain rankings run deeper, and later picks are noisier.

**R² on the numbered test set too** (user's question: wasn't it about 0.3 against 0.2?). `r2_gaussian_vs_gbt.py --set test`: the numbered rankings of the test words (gpt-oss shown the clue with its number, the first k picks; 2,005 boards, 5,036 picks), how clues appear in games. GBT **0.345 [0.331, 0.359]**, Gaussian sigma 2.0 **0.253 [0.236, 0.270]**, sigma 1.5 0.206 [0.181, 0.230]; GBT minus Gaussian 2.0 +0.092 [+0.083, +0.101]. By pick, both sets agree: pick 1 GBT 0.56-0.57 against 0.49, picks 2-4 about 0.18-0.20 against 0.08-0.09. The plain set's lower totals come from its picks 5+ (GBT 0.04, Gaussian below zero), which the numbered set does not have. Thus the gap is about +0.09 either way; the level depends on how deep the rankings go.

**Idea 3 in the user's wording; R² switched.** Idea 3: the reward should adapt to the situation (one word left for the opponent: clue all our words), high variance behind and low ahead, then W replacing the reward; added what n and b' are. To fit it, Idea 3 moved up 0.12 in, the V matrix down 0.23 in, and its caption was cut to two lines. At the user's word, Idea 2 now quotes the numbered test set: R² 0.35 against 0.25.

**Poster text cut by about a quarter** (user's go-ahead on proposed trims): The Project 96 -> 70 words, Idea 1 98 -> 75, Idea 2 88 -> 62 (the R² now carries "much better"), Idea 3 113 -> 85. Idea 3 and the V matrix moved up 0.20 in into the space freed.

**Poster tweaks** (user's list): board caption "An example board from the spymaster's view." (no "red"); "V₄" -> "V" in the matrix title, caption without the 4 rounds of self-play ("Our chance to win on our turn, with a words left against b."); V matrix enlarged to 2.95 x 1.72 in with 5.2 pt cell values (was 2.78 x 1.48, 4.4 pt); "KEY FINDING" -> "FINAL RESULT".

**Win-rate chart:** the 95% intervals get a white halo, so the lower half of Idea 3's interval shows against the navy bar (user's note).

## 2026-12-06 — Poster: Next Steps in the user's wording

Replaced both Next Steps paragraphs with the user's text, lightly edited ("selects" to "picks", "future turns" to "a later turn", "this scenario" to "that case", the opponent's blocked clue phrased as "a word that interferes with it"). Fits in the bottom-right column with room to spare.

## 2026-12-06 — Poster: layout finishing touches (no text changes)

Measured the rendered positions (pdftotext -bbox) instead of eyeballing:
Idea 3 sat 0.04 in right of Idea 2, Idea 1 slightly off The Project, the
right margin was 0.5 in against 0.13 in on the left, and the right column
ended 0.3 in above the others.

- Section groups put on three x positions (0.107, 3.454, 6.81), so equal gutters, and the
  right column's edge under the Yale shield.
- Findings box and win-rate chart widened to the new column (chart 2.95 x 2.35, redrawn at
  that size); Next Steps moved down to end level with the other columns.
- Board enlarged to 2.50 x 1.55 (its drawn size) and centred on the column; caption and
  Idea 1 moved down 0.12 in, which also levels the left column's bottom with the middle.

## 2026-12-06 — Poster: layout that survives Google Slides

Opened in Google Slides, the equations sat on the text, and Idea 3's text ran into the
heatmap title. The cause: each equation was a picture placed over an empty text line of
fixed exact line spacing, measured in LibreOffice; Slides sizes that line differently,
so the text after it moved and the picture did not. Slides also dropped the template's
header bars (a 459 x 37 PNG with an alphaModFix).

- Each section's text is now cut at its equations into separate text boxes, stacked with
  the equation pictures at fixed positions. The only measured quantity is each chunk's
  height (a 1 pt white marker on its own line in a first LibreOffice build; dropped from
  the final build), so a different line height in another app changes the gaps by a few
  hundredths of an inch, not the order of things.
- The header bars are plain dark-gray rectangles of the same size.
- The marker had to be its own line: as a run at the end of the last line, LibreOffice
  left it out of the PDF's text.

## 2026-12-07 — Head-to-head with the identical +1 guesser on both sides (running)

User's question: with the history guesser on our side, how much does a spymaster that plans for it gain? The earlier diagnostic compared each pairing with gbt_win_value + plain gpt-oss (unaware 50.8%, aware 51.7%, paired +0.8 [-1.5, +3.2]), and its unaware side used the fixed-slot guesser (`after=2`), not the ranked one. This match: gbt_clear_spot_plus_one against gbt_win_value, both with `clearplusone:order=rank:deepinfra:openai/gpt-oss-120b:low`, seeds 0-299 of split_test, both seatings, gpu_trees, 4 workers under a 4 GB memory guard, spend stop at $1.30 December usage (usage $0.94 at launch). Label `clearspot-vs-gbtw-bothplusone-gptoss-test-p1`; backup `cache/backups/llm_store_2026-12-07_pre_clearspot-vs-gbtw-bothplusone-gptoss-test-p1.db`. Pilot (5 boards) 50.0%, clean. Main run started 12:50.

Also measured (user's question, free): the Sonnet comparison is already paired by board. Per-board scores of gbt_win_value and gbt_clear_spot_plus_one against the Sonnet spymaster correlate at 0.68; 77 of 100 boards have the same result. Paired SE 2.5 points against 4.5 unpaired. Paired t = 1.18, p = 0.24 (Wilcoxon 0.24); differing boards 14 better, 9 worse. About 560 boards for 80% power at a true +3.

## 2026-12-07 — Thesis Section 6 (History), first draft

User's outline: lead with history; a spymaster that plans for it needs a guesser that uses it; prompting gpt-oss to use history mostly failed, so we implement it ourselves; then the simulated history guesser, and on from there. Written to the thesis repo as sections/05-history.tex (098fa5e): motivation; the probes (3.3% with history; 0 of 72 in the obvious positions without the rule; 32% with the rule at medium effort, but wrong-guess turns 47.6% against 33.6%); the +1 guesser (relatedness question after a miss, top-ranked clear leftover, slot by rank with the 82/54% and 96/79/57/44% rates); the spymaster's clear-set model and W; results. The gpt-oss head-to-head is a bold placeholder until the match above finishes. Left out: the bank model (46.0%), the other placements, the slip guesser.

**Result** (13:24, 34 min, usage $0.94 -> $0.95): **gbt_clear_spot_plus_one 51.0% [48.7, 53.3]** against gbt_win_value with the identical +1 guesser on both teams; boards won both seatings 27 against 21 (p = 0.47). Its +1 taken 155 times (own 101). Expected about one point from the planning, as the indirect comparison gave (+0.8); found +1.0, inside the noise. Thesis Section 6 placeholder filled (33dee90); docs/versions/gbt_clear_spot_plus_one.md updated.

## 2026-12-07 — Worked examples for the thesis (Sections 3-6)

The user asked for more examples, formulas and diagrams; picked four of the suggestions. All from real positions of the stored Sonnet test games; no LLM calls. `scripts/tools/thesis_examples.py` prints every number used.

- **Section 3, figure (gaussian-example.pdf).** The Gaussian spymaster's opening clue on board 33 of `sonnet-match-800-legal2`, DRANK 2: s(c, x) of the top 7 words with N(s, 1.5^2) around each, the dashed line at max over B (PIZZA 1.35). r(c) = 3 (BEER 7.31, LEMONADE 6.15, CHOCOLATE 2.12), but CHOCOLATE beats PIZZA with probability Phi(0.77 / (1.5 sqrt 2)) = 0.64; expected reward 1.93 at k = 2 and 1.69 at k = 3, so it gave 2. Sonnet guessed BEER, LEMONADE.
- **Section 4, table (tab:london).** Searched all 2,974 clues of the two GBT-vs-Sonnet test matches for clues where the GBT ranks Sonnet's first guess 1st and Numberbatch 6th or lower (447 clues have the GBT right and Numberbatch wrong; 187 the reverse). Chose LONDON 2 (Sonnet's clue, board 31, turn 5): FOG is 8th of 13 by Numberbatch, P(first) 3.4% Gaussian (Monte Carlo, sigma 1.5) against 86.4% GBT (softmax f / tau_1). Sonnet guessed FOG then TAXI. Others considered: JEALOUS -> GREEN (Numberbatch rank 11; ended on an opponent word), STRETCH -> LIMOUSINE, CANADA -> LEAF.
- **Section 5, figure (outcome-tree.pdf).** POINT 2 at (5, 5), board 0 turn 2 (the clue gbt_win_value played): pick 1 ours 0.975, then ours 0.896; endings times 1 - V_4 sum to W = 0.638, the same value the full search gives.
- **Section 5, text.** Scanned 49 of gbt_win_value's positions with a lead of 2 or more (full pool, GPU trees, ~10 s each; stopped once the example was found; cache/thesis_examples/scan.jsonl): W's best clue and the expected reward's best clue from one scoring pass. In every disagreement W gave the higher number. Chosen: board 8 turn 8, we 3 left, Sonnet 1: expected reward's best STATION 2 (1.56, W = 0.02), W's best CLOUD 3 (0.40, W = 0.43); Sonnet found GAS, SHEEP, SQUARE and we won. Mean number by lead over the stored games: 3 or more behind 3.82 (gbt_win_value) against 2.30 (fresh_split_listener); 3 or more ahead 1.36 against 1.44.
- **Section 6, figure (history-board.tex, earlier today).** The PLANETS/OCEAN probe board, 20 words.

LaTeX is not installed here, so the matplotlib figures were checked as PNG renders and the TikZ/table code was not compiled; check in Overleaf.

## 2026-12-08 — Section 6's board, resampled on 16 words

The PLANETS / OCEAN board in Section 6 had 20 words (25 minus the five
already guessed), and CALENDAR ran past its card's white box. The user asked
for a smaller board, with the earlier guesses shown greyed out, and short
words only.

`scripts/tools/thesis_examples.py history` builds the same position
(probe_obvious_history.py scenario 0) on a 16-word board: MARS, JUPITER,
MERCURY, TABLE, CHAIR already guessed; SATURN, WHALE, SHARK, COMB ours; LOCK,
BOX, LAMP theirs; ROPE, CARD, FENCE bystanders; MAIL the assassin. gpt-oss
(low effort, the probe's prompts) was asked once per word order, 10 orders,
with and without the game so far: 20 calls, ~$0.0004, stored in
`turn_probe` under turn-v3-obvious-small.

Expected: as on the 25-word boards, no going back. Result: SATURN guessed
in 0 of 10 with the history and 0 of 10 without; every answer was WHALE and
SHARK in some order. `--tex` writes figures/history-board.tex for order 1
(4x4 grid, wider cards so MERCURY fits at 11pt scriptsize, guessed words
at 30% fill and grey text). The caption says the board has 16 words and
gives the 10 of 10.

## 2026-12-08 — Section 6.1 rewritten as assumptions

The user asked for the history guesser (Section 6.1) to read as a list of
assumptions: it goes back only to words missed on its previous turn (the
memory lasts one turn, codenames/game.py); only to a word the LLM says the
clue clearly points at; and it places the word by its rank for the earlier
clue (RANK_SLOTS in codenames/guessers/clear_plus_one.py, now a table). The
percentages behind the mapping were dropped. The user suggested "the mapping
that performed best in accuracy"; what is true is that the mapping was set
from accuracy rates (the +1 after the new picks right more often than it).
Of the four placements tried, it had the highest win rate but not
significantly, and its +1s were not the most often own
(docs/versions/gbt_blind_spot_ranked_plus_one.md), so the text says only the
former. Also corrected the user's footnote: 47.6% is the share of turns
ending on a wrong guess with the rule, not the share of wrong +1s.

## 2026-12-08 — Section 6.2 example: the clear-word posterior

The user asked for an example in 6.2 where the GBT thought a word obvious,
the guesser did something else, and the posterior adjusts.
`scripts/tools/thesis_examples.py posterior` replays the history
spymaster's games and, on each of its turns that ended on a wrong guess
(no +1 that turn), compares each unpicked top-10 word's prior
sigmoid(a f + b), its posterior from clear_posterior, and the guesser's
stored relatedness answer.

Calibration (unpicked words, after a miss):
- gpt-oss head-to-head (530 turns): prior 0.8-1.0 (mean 0.90) -> called
  clear 58%; posterior 0.1-0.2 (mean 0.14) -> 21%. The picks carry the
  information the posterior uses, but it overshoots. Mean log-likelihood of
  the clear labels: prior -0.282, posterior -0.275.
- Sonnet match (150 turns): posterior worse than prior (-0.330 vs -0.271);
  Sonnet often calls a word clear after picking past it (CAVE prior 0.99,
  posterior 0.11, called clear).
- Words falling from prior >= 0.75 to posterior <= 0.2: gpt-oss agreed (not
  clear) 52 of 101; Sonnet 8 of 34.

Example used: gpt-oss game, seed 70 turn 0, our BEACH 2: GBT order SHELL,
POOL (prior 0.86), ...; gpt-oss picked SHELL then FLY (neutral, f -0.53);
POOL's posterior 0.12; gpt-oss's clear words: SHELL only. Figure
figures/posterior-example.pdf (`posterior --out ... --seed 70 --turn 0`).
The user had suggested simulating games with Claude as the guesser; the
stored gpt-oss games already had clean cases, and the model is fitted to
gpt-oss, so none were simulated.

Follow-up, same day: the user found BEACH 2 too natural for the reader
(POOL fits BEACH) and recalled an earlier example of theirs. Found in the
session transcript: their playtest game, seed 881991103 (play page, online
word list; history MICKEY 4, PHYSICS 4, INSECTS 3, TASTY 2, REIGN 2; the
2026-12-03 entry). `thesis_examples.py playtest` rebuilds it and runs
gbt_clear_spot_plus_one's clear-word model: TASTY 2 (Pie 5.24, Goat 2.58),
picks Pie then China (-0.57): Goat prior 0.61 -> posterior 0.09. INSECTS 3
(Ant 7.95, Worm 4.28, Bat 2.60), picks Ant, Worm, Virus (2.46): Bat 0.62 ->
0.40. Figure figures/posterior-example.pdf now has both panels; 6.2's text
uses them. The guesser here is the user, so there is no LLM clear-set answer
to check against.

## 2026-12-09 — Section 6.3: use and accuracy of the history guess

From docs/versions/gbt_clear_spot_plus_one.md and the stored games (our
side only): gpt-oss head-to-head (600 games), +1 taken 155 times, own 101
(65.2%); all other guesses own 3895 of 4758 (81.9%). Sonnet match (200
games), +1 taken 66 times, own 45 (68.2%); other guesses 1304 of 1536
(84.9%). Added to 6.3 as a paragraph after the two matches.

## 2026-12-09 — Section 4 example: JEALOUS 2 instead of LONDON 2

The user found FOG for LONDON unconvincing to a reader. `thesis_examples.py
gbt-scan` lists the clues of both GBT-vs-Sonnet matches where Sonnet's first
guess is the GBT's top word but Numberbatch's 4th or lower (62 clues whose
clue is in the tensor). Readable ones: JEALOUS -> GREEN (Numberbatch 11/13,
Gaussian 1.6%, GBT 78.5%), STRETCH -> LIMOUSINE (8/20, 2.2% / 73.0%), GHOST
-> SHEET (7/18), CAPTAIN -> HOOK (8/17), CANADA -> LEAF (6/14), SAND ->
CASTLE (4/18). FLY for ZIPPER (the user's suggestion; the 2026-09 polysemy
note) is in no stored game; on test board 1 Numberbatch already ranks FLY
2nd (Gaussian 22%, GBT 67%), so it shows less. Chosen: JEALOUS 2 (our GBT
spymaster's clue, board 84, turn 6): GREEN z -0.61, rank 11 of 13, P(first)
1.5% Gaussian (200k draws) vs 78.5% GBT; Numberbatch's top three KISS, ANT,
SALT. Sonnet guessed GREEN, then OLIVE (opponent). Label tab:london renamed
tab:jealous.

## 2026-12-09 — Section 4 Results: R² of both models

Training Data defined McFadden's R² but no number was reported. `thesis_examples.py
r2` scores both models on the same 10,850 choice events (gpt-oss's no-number
rankings of the test words, 1,997 positions; cache/fresh_split_sets.pkl):
GBT with its pick temperatures, reproducing the recorded 0.2019 / 0.5733
exactly; Gaussian (sigma 1.5, online-normalized Numberbatch z), P(the chosen
word has the largest perceived similarity among the words not yet picked)
by quadrature, earlier picks not conditioned on. 95% bootstrap over boards:
all picks Gaussian 0.052 [0.033, 0.069], GBT 0.202 [0.194, 0.210]; pick 1
0.463 [0.432, 0.496] vs 0.573 [0.551, 0.596]; picks 2+ -0.041 vs 0.118 (the
Gaussian is worse than uniform on later picks). Results now opens with these
(rounded), then the JEALOUS table, then the Sonnet match.

## 2026-12-08 — Thesis: conclusion, abstract result, Markov wording

- Added Section 7 (Conclusion): one paragraph and a summary table (tab:summary) of the win rate against Sonnet as the opposing spymaster, with Sonnet guessing. The rows are Gaussian 34.0 [28.0, 40.0], GBT 49.0 [42.5, 55.5], policy iteration 60.5 [54.0, 67.0] and history 63.5 [57.5, 69.5]. The Gaussian row used boards from all 800 words (sonnet-match-800-legal2), so it carries a footnote; the other three rows share the same test-word boards. The text states that the history gain is not significant and that human guessers are untested.
- Abstract now ends with "Our best spymaster wins 63.5% of its games against Claude Sonnet as the opposing spymaster."
- Section 6 opening: "stationary policy" changed to "Markov policy", since the clue depends only on the current board.
- Local build: 9 pages, no undefined references; the only overfull box is the existing 0.9pt one in the bibliography.
- Abstract: "compare them by having them play against each other" changed to "play against Claude Sonnet as the opposing spymaster, with LLM guessers", because the main results are against Sonnet; the result sentence was shortened to "Our best spymaster wins 63.5% of these games."

## 2026-12-10 — Thesis: advisor's background notes

The advisor asked for more background for readers who don't know GBTs or policy iteration, and for an overview of the spymasters' ideas in the intro.

- Intro: the "PART 3" placeholder is replaced by an overview. All spymasters use a guesser model instead of LLM calls (11,145 candidate clues per turn), followed by one bullet per section (Gaussian + expected reward; GBT; win probability by policy iteration; history). It doesn't add the roadmap sentence about Background/Conclusion, which was declined earlier.
- Section 4.3: a paragraph on how a GBT works (decision trees, boosting by fitting each new tree to the negative gradient, learning rate, nonlinear effects and interactions). The LightGBM paragraph now gives the settings from `codenames/listener_training.py::train`: learning rate 0.01, at most 127 leaves, 80% row and feature subsampling, L2 penalty 10, and early stopping after 100 rounds on 15% of the training boards. The paper's booster (`listener_gbt_fresh_split_plain_no_k_d0.6.txt`) has 2,933 trees. "gradient-boosted trees" is now "gradient-boosted decision trees" in 4.1.
- Section 5: a paragraph defining policy, value, policy evaluation and policy improvement, with the exact single-agent guarantee and a statement that our two-player approximate version has none. Cites Howard 1960 and Sutton & Barto 2018 (new bib entries; notes in notes/related-work.md). In 5.2, fitting V_t is named as the evaluation step and maximizing W under V_t as the improvement step.
- Terminology: "GBT" (gradient-boosted trees) is a standard name (Spark MLlib, TF Decision Forests; LightGBM's paper says "gradient boosting decision tree", GBDT). "Gradient-boosted forest" is not standard, so the name was kept.
- Build: 10 pages (was 9; the bibliography spills onto page 10). No undefined references or citations, floats on their reference page or the next.
- Review of the user's rewrite of the intro's "two components" sentence: the spaced hyphen became a colon, "in the paper" became "in this paper", and the parenthesis became a comma clause. Terminology question (advisor: define Codenames terms early): A and B are only used in Section 3, and a, b mean words there but word counts in Section 5. Proposed a short notation paragraph after the rules instead of moving A and B alone. Not applied yet.
- Applied the notation change. The intro has a new paragraph after the rules list: our team; c, k, x; A = our unrevealed words, B = all other unrevealed words; a, b = words each team has left. The LLM paragraph defines "the j-th pick". Section 3 no longer defines A and B, and its example words a, b are renamed x, y (r(c), the "word x vs y" example, Φ((s_x − s_y)/…)), so a and b mean counts everywhere. Section 5's own wording of V(a, b) is kept as a reminder at the point of use. Tables still label identities "own", which was left as is. 10 pages, no undefined refs.
- Board-word variable renamed x → w everywhere (Section 3's second word y → w′), at the user's request: w reads as "word", and x conventionally means a feature vector in the GBT section. The DRANK figure was regenerated (`thesis_examples.py gaussian`, default seed 33) with axis label s(c, w) and the threshold label max over w′ ∈ B (was b ∈ B, which clashed with b as a count). Only the labels changed.
- Section 4's data footnote now says "the first a picks, where a is the number of our words left" instead of n, so n only means the number of our words a turn reveals (Section 5). The σ clash (Gaussian noise vs logistic in 6.2) was left as is, by the user's choice.
- Whole-paper consistency pass:
  - Sec 2: \emph{duke} → DUKE, matching every other clue.
  - Sec 4.2: "sequence of individual guesses" → "picks", the term the intro now defines.
  - Sec 5: "if the turn ended" → "ends", matching "outcomes that end" in the same definition. "we have the GBT spymaster play against Sonnet" → "the new spymaster", since this is the policy-iteration spymaster.
  - Sec 6: "Our model is currently a Markov policy" → "Our spymaster". "current game state" → "board state". "the spymaster from Section 5 won 60.5%" → "wins", matching the present-tense results.
  - History-board caption: "greyed-out" → "grayed-out", matching "Gray values" in Table 5. The thesis_examples.py caption template was updated to the user's current caption, so regenerating doesn't revert it.
  - Team references were already consistent: "our team", "opposing team", "opponent", and "Sonnet as the opposing spymaster".
- Intro rules, Turns item: the clue-format sentence now also says board words are written in small capitals (example WHALE, from the Figure 1 board).
- The how-a-GBT-works paragraph moved from 4.3 to the end of 4.1 (user: background belongs where the GBT is introduced, and 4.3 is about our fit). It now says "a word's score" instead of f(c, w), which 4.3 defines, and says what the loss is (how badly the current scores fit the data). 4.3 is unchanged otherwise; floats still land on their reference pages.
- 3.3 now explains word embeddings: each word maps to a vector, words used in similar contexts get nearby vectors, and s(c, w) is the cosine of the angle between the vectors. Numberbatch combines text-corpus embeddings with the ConceptNet graph of common-sense relations (per speer2017conceptnet).
- The GBT (4.1) and policy iteration (Sec 5) background paragraphs were trimmed of obvious statements, at the user's request. GBT: dropped "one tree alone is coarse", "each correcting the ones before it", the gloss on what the loss gradient means, and the interaction example. Policy iteration: the policy and value definitions merged into one sentence, value stated directly as win probability, and the guarantee sentence shortened. 10 pages; floats on their reference page or the next.
- Review of the user's edits (publicly available embedding; GBT example now uses Numberbatch; why-GBT sentences moved after the how-it-works paragraph; policy iteration guarantee replaced by 'To approximate the optimal policy, we repeat…'): only 'until the values change by only sufficiently small amounts' changed, to 'until the values converge', matching 5.3's 'V converged within 4 rounds'.
- Three more background additions:
  - A 3.4 footnote at the first bracketed result: "Brackets give a 95% interval bootstrapped over boards, here and in all later results."
  - 4.3: the softmax is spelled out as "the j-th pick is w with probability proportional to exp(f(c, w)/τ_j), where a higher temperature τ_j makes the pick more random" (user wanted it brief, with the formula).
  - 4.4: McFadden R² "is 0 for a model no better than picking uniformly at random and 1 for a model that predicts every pick with certainty".
  - PMI was left unexpanded in Table 3. 10 pages; the feature and JEALOUS tables now land one page after their references.
- 4.4: McFadden's R² formula moved to its own displayed line (R² = 1 − Σ log P(pick) / Σ log(1/|U_j|), as a fraction).

## 2026-12-10 — History spymaster vs the Sonnet spymaster, history guesser on both teams

User's question: is 63.5% (history guesser on our team only) misleading as the paper's history number? A fair match gives the same guesser to both teams. Run: gbt_clear_spot_plus_one vs sonnet_spymaster, `clearplusone:order=rank:anthropic:claude-sonnet-5-5:medium` on both teams, seeds 0-99 of the test words, both seatings, full search. Label `clearspot-full-vs-sonnet-bothplusone-test-p1`, backup `cache/backups/llm_store_2026-12-10_pre_clearspot-full-vs-sonnet-bothplusone-test-p1.db`, pilot 2 boards, then 100 boards in 25 min, ~$1.50 estimated (378 new Sonnet calls, many from cache).

Expected: a little below 63.5%, since Sonnet's team now also gets the +1. Found: **63.0% [56.5, 69.5]**, both seatings won 39 and lost 13. Mean k 2.42 against 2.35, own words per clue 1.97 against 1.88, assassin 7.5% against 10.0%. Each team took the +1 64 times: ours 46 own / 10 neutral / 6 opponent / 2 assassin, Sonnet's 44 / 11 / 7 / 2. Paired by board: −0.5 points [−5.0, +4.0] against the one-sided 63.5%, and +2.5 [−4.0, +9.0] against gbt_win_value's 60.5% (plain guessers). So the guesser asymmetry in the 63.5% figure was worth about nothing, and the like-for-like number is 63.0%.

## 2026-12-10 — McFadden R² on Sonnet's rankings of the test positions

User's request: Section 4's R² is on gpt-oss; measure it on Sonnet, then estimate a noise ceiling. New script `scripts/tools/sonnet_r2.py` (evaluation only; the GBT's trees and temperatures and the Gaussian's σ = 1.5 all stay as fitted on gpt-oss). Sonnet 5.5 medium, the games' guesser prompt, the 1,997 "plain test" positions in gpt-oss's word order; the scored picks are Sonnet's first min(k, n − 1). Backup `cache/backups/llm_store_2026-12-10_pre_sonnet_r2.db`. 2,011 calls in ~17 min, $6.19 estimated, no refusals.

Expected: lower R² than on gpt-oss for both models, since everything was fit on gpt-oss. Found: **higher** for both, on the same 10,850 choice events (95% bootstrap over positions):

    picks        Sonnet: Gaussian   GBT        gpt-oss: Gaussian   GBT
    all          0.158              0.238               0.052       0.202
    pick 1       0.537              0.604               0.463       0.573
    picks 2+     0.073              0.156              −0.041       0.118

So Sonnet's rankings are more predictable from word similarity than gpt-oss's, especially past the first pick. The GBT's lead over the Gaussian carries over, though it shrinks (+0.08 all picks on Sonnet, against +0.15 on gpt-oss).

Ceiling repeats started: 300 positions with ≥ 4 words, 5 more answers each in shuffled word order (1,500 calls, ~$4.65). Backup `cache/backups/llm_store_2026-12-10_pre_sonnet_r2_repeats.db`.

**Ceiling.** 300 positions with ≥ 4 words, each answered 6 times: the original plus 5 shuffled word orders. That was 1,517 calls, $4.65 estimated, no refusals. On these 300 positions, scoring every answer:

    picks      Gaussian  GBT    ceiling low (LOO, α=0.1)  ceiling high (plug-in)
    all        0.181     0.246  0.335                     0.903
    pick 1     0.551     0.599  0.743                     0.899
    picks 2+   0.097     0.166  0.242                     0.904

Expected: a bracket tight enough to read on all picks. Found: only pick 1 is usable. For later picks, the 6 answers rarely share the same earlier picks, so the plug-in sees one sample per prefix (entropy 0) and the LOO falls back to near-uniform; the bracket 0.24–0.90 says little. For pick 1, Miller–Madow-corrected entropy gives a ceiling of **0.88** (plug-in 0.90). Sonnet's first pick matches its modal first pick 87% of the time, and all 6 answers agree on 63% of positions. So on the first pick the GBT (0.60) gets about two thirds of the way to the ceiling, and the Gaussian (0.55) a little less. Anthropic spend today: ~$1.50 match + $6.19 R² + $4.65 repeats ≈ $12.34.

## 2026-12-10 — Thesis: Sonnet R² and the both-teams history number

User's decision: the paper's R² is now Sonnet's (Section 4.5: Gaussian 0.16 all picks / 0.54 first pick, GBT 0.24 / 0.60, on the 1,997 test-word positions); the gpt-oss R² is removed. Section 6.3 reports both Sonnet matches: 63.5% with the history guesser on our team only, then 63.0% [56.5, 69.5] with it on both teams (paired +2.5 [−4.0, 9.0] against the Section 5 spymaster), called the fairer comparison. The abstract, the conclusion and the summary table use 63.0%. The noise ceiling is not in the paper.

## 2026-12-11 — Presentation hosting: the paper's four spymasters on the play server, a quick tunnel, the demo bundle

User's request: host the game for a presentation through Cloudflare, with the "Paper models only" menu showing exactly the thesis's spymasters, and a laptop backup.

- `play_server.py`: the paper tag now marks exactly four entries, relabelled after the paper: "Paper: Gaussian spymaster (Section 3)" (paper_expected_words_1.5), "Paper: GBT spymaster (Section 4)" (paper_gbt), "Paper: GBT spymaster + policy iteration (Section 5)" (paper_gbt_win_value), and the new "Paper: history spymaster (Section 6)" (paper_history, the registry's gbt_clear_spot_plus_one, reading the page's clue history). The Gaussian policy-iteration entries and the slip / confident / blind-spot +1 entries lost the tag (still on the full menu). Checked on seed 12345: SOVEREIGNTY 4 (Gaussian, 0.1 s), SKY 4 (the three GBT models, ~9 s each); after SKY 4 with Moon then a neutral guessed, the history spymaster gives SOVEREIGNTY 3 (W 0.588).
- Hosting: the play server (full page, `--spymaster paper_history`) behind a Cloudflare quick tunnel; cloudflared 2026.12.0 run from the session scratchpad, its sha256 checked against the release notes. QUIC timed out from this machine, so `--protocol http2`. Server peak RSS about 4 GB.
- Demo bundle: `make_demo_bundle.py` now ships the paper models' cache files (clue_stats_online, extra_sims_online, text_sims, word_kind, the fresh-split GBT and meta, policy_iteration/gbt/V_round4.npz; found by tracing file opens while each of the four gave a clue) and two files outside cache/ it lacked, configs/spymasters.json and data/word_packs/codenames_online.txt (gitignored, so a clone lacks it too). 933 MB zip. Unpacked alone and run with its own code, it gives the same four clues as the repo. Republished to the private release.

## 2026-12-17 — CPSC 4900 submission pages

At the user's request, the course's index.html template filled in, in `cache/zoo_submission/` (gitignored: it holds the thesis PDF, whose repo is private): index.html (title, name, advisor, the paper's abstract, relative links), report.pdf (the thesis built from codenames-thesis b96ddee), proposal.html (docs/project-proposal.txt as HTML), poster.pdf (poster/poster.pptx of 2026-12-06 through LibreOffice, as presented: 60.5% and the poster's own R² numbers), demo.html (how the play server runs; no permanent hosting). The paper's abstract is 155 words, short of the 250-300 the Zoo abstract script asks for.

## 2026-12-17 — README rewritten around the thesis

At the user's request. The old README described the September models (learned_listener as the incumbent, the challengers, the frozen suite not yet run) and Sonnet 5 guesser specs. The new one: what the project is and the gpt-oss/Sonnet split; the paper's four spymasters with their registry names and Sonnet win rates (63.0% for history, both teams on the history guesser); Sonnet R²; setup; the play server's paper menu; the reproduction steps (collect_listener_data, train_fresh_split_listener, gbt_policy_iteration, the history match's run_two_team_arena command, sonnet_r2, thesis_examples); guesser specs; layout; docs, with the September design docs marked as such.
