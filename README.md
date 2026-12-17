# CodenamesAI

Spymaster agents for Codenames, built to give clues that human guessers can
follow. This is the code for my senior thesis (Yale CPSC 4900, advised by
Manolis Zampetakis), *Codenames Spymaster Agents for Human Guessers*.

In Codenames, the **spymaster** sees which board words belong to which team
and gives a one-word clue plus a number. The **guesser** sees only the words
and tries to pick their team's. Earlier Codenames agents usually build a
spymaster and a guesser together, and the two then share assumptions, such as
the same word embedding, that a human guesser does not. Here the guesser is an
LLM, standing in for a human, and only the spymaster is optimized. The
spymaster never asks an LLM for a clue: it searches 11,145 candidate clue words
with its own model of the guesser.

To keep the spymasters from overfitting to the guesser they are evaluated
with, everything is trained and tuned on one LLM, **gpt-oss-120b**, and
evaluated with another, **Claude Sonnet 5.5**. No model component is fit on
Sonnet's answers.

## The four spymasters

Each adds one idea to the one before it. All four are entries in
[`configs/spymasters.json`](configs/spymasters.json).

| Spymaster | Registry name | Idea | Win rate against Sonnet |
|---|---|---|---|
| Gaussian | `expected_words` (σ = 1.5) | The guesser's similarity between the clue and each word is the ConceptNet Numberbatch similarity plus Gaussian noise. Chooses the clue and number with the highest expected reward (+1 per own word, −0.2 neutral, −1 opponent, −10 assassin), computed exactly. | 34.0% [28.0, 40.0]* |
| GBT | `fresh_split_listener` | Replaces the single similarity with gradient-boosted decision trees over 72 features of the clue and each word (several embeddings, free associations, word frequency), trained on gpt-oss's rankings. A softmax with a temperature per pick turns the scores into pick probabilities. Same reward. | 49.0% [42.5, 55.5] |
| Policy iteration | `gbt_win_value` | Chooses the clue and number with the highest probability of winning instead of a fixed reward. The value V(a, b) of having a words left against b comes from policy iteration in self-play. | 60.5% [54.0, 67.0] |
| History | `gbt_clear_spot_plus_one` | Plans for a guesser that uses its extra guess to go back to a word from our previous clue after a turn ended on a wrong guess, so it can leave that word to the extra guess. | 63.0% [56.5, 69.5] |

Each win rate is against Claude Sonnet 5.5 as the opposing spymaster, with
Sonnet guessing for both teams, over 100 boards each played twice (once per
seating), with a 95% interval bootstrapped over boards. In the history row
both teams use the history guesser. *The Gaussian spymaster's boards are
drawn from all 800 words of the online game. The others share 100 boards
drawn from 250 test words that no model was trained or tuned on.

How well each model predicts Sonnet's rankings on the test words, by
McFadden's R² ([`scripts/tools/sonnet_r2.py`](scripts/tools/sonnet_r2.py)):
the Gaussian model scores 0.16 over all picks and 0.54 on the first pick,
the GBT 0.24 and 0.60.

## Setup

Python 3.11+. Everything that plays or trains runs on the CPU; a GPU is
optional (it speeds up evaluating the trees in a full-vocabulary search).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"      # scripts import `codenames` through this install
pytest
```

API keys (`ANTHROPIC_API_KEY` for Sonnet, `DEEPINFRA_API_KEY` for gpt-oss) go
in a gitignored `.env` at the repo root, copied from
[`.env.example`](.env.example). Every LLM response is stored in
`cache/llm_store.db`, so a rerun reads it instead of paying again.

Generated data lives in `cache/` and raw data in `data/`, both gitignored.
They are rebuilt by the scripts below, and some come from word-association
datasets whose licences may not allow redistribution.

## Playing against them

```bash
python scripts/tools/play_server.py --spymaster paper_history
```

This serves a game at http://127.0.0.1:8000. Each game deals a fresh board,
and every clue is computed on the spot. With "Paper models only" ticked, the
menu lists the four spymasters above. After a game, the page lists every clue
with the words it was meant for. The Gaussian spymaster takes well under a
second a clue, the others about 9 s, and the server needs about 5 GB of RAM.

## Reproducing the results

The steps in order. Each script's docstring has the details, and scripts
that spend money say so and take `--dry-run`.

1. **Features.** [`scripts/data/`](scripts/data/) builds the similarity
   tensor `[clues × board words × embedding spaces]` and the other feature
   tables. [`scripts/README.md`](scripts/README.md) lists each script.
2. **Training data.** gpt-oss ranks the unrevealed words for random board
   states and clues, without the clue's number:
   ```bash
   python scripts/data/collect_listener_data.py --vocab split_train --n 34000 --no-number
   ```
3. **The GBT.**
   ```bash
   python scripts/pipeline/train_fresh_split_listener.py --prompt plain --variant no_k --decay 0.6
   ```
4. **Policy iteration.** Self-play on the tuning words with a simulated
   guesser that samples from the GBT, so it costs no API calls:
   ```bash
   python scripts/pipeline/gbt_policy_iteration.py
   ```
5. **Matches.** Head to head against the Sonnet spymaster, every board played
   in both seatings. For example, the history row:
   ```bash
   G=clearplusone:order=rank:anthropic:claude-sonnet-5-5:medium
   python scripts/pipeline/run_two_team_arena.py --n-boards 100 \
       --spymaster gbt_clear_spot_plus_one --vs sonnet_spymaster \
       --param-a gpu_trees=True --param-a shortlist=1000000000 --param-b model=claude-sonnet-5-5 \
       --vocab split_test --guesser $G --vs-guesser $G \
       --record-games cache/llm_store.db --run-label my-run
   ```
6. **Accuracy, figures and tables.**
   [`scripts/tools/sonnet_r2.py`](scripts/tools/sonnet_r2.py) computes the
   R² on Sonnet's rankings, and
   [`scripts/tools/thesis_examples.py`](scripts/tools/thesis_examples.py)
   builds the paper's examples and figures.

## Guessers

A guesser is named by a spec string
([`codenames/guessers/registry.py`](codenames/guessers/registry.py)):

| Spec | Guesser |
|---|---|
| `anthropic:claude-sonnet-5-5:medium` | the evaluation guesser |
| `deepinfra:openai/gpt-oss-120b:low` | the training guesser, and the cheap one for tuning |
| `clearplusone:order=rank:<spec>` | an LLM guesser that, after a turn ending on a wrong guess, uses its extra guess on a word the previous clue clearly pointed at |
| `sim:fresh_split` | a simulated guesser that samples from the GBT (policy iteration) |

## Layout

```
codenames/     the library: board, similarity, guessers, spymasters,
               listener features and training, game, arenas
configs/       the spymaster registry, the synthetic guesser pool, the frozen eval suite
scripts/
  data/        feature tables and LLM data collection
  pipeline/    training, policy iteration, matches
  tools/       analysis, the play server, paper figures
tests/         pytest suite
docs/          model docs, the working log, early design notes
notebooks/     result notebooks shown along the way
poster/        the poster and its figure scripts
```

## Documentation

- [`docs/versions/`](docs/versions/): one document per model, with what
  changed and its results. The four above are
  [`expected_words`](docs/versions/expected_words.md),
  [`fresh_split_listener`](docs/versions/fresh_split_listener.md),
  [`gbt_win_value`](docs/versions/gbt_win_value.md) and
  [`gbt_clear_spot_plus_one`](docs/versions/gbt_clear_spot_plus_one.md).
  The rest are models tried along the way.
- [`docs/log.md`](docs/log.md): the working log, entry by entry, with what
  was expected and what happened.
- [`docs/design-decisions.md`](docs/design-decisions.md),
  [`docs/iteration-architecture.md`](docs/iteration-architecture.md) and
  [`docs/worklog.md`](docs/worklog.md): design notes and results from
  September, before the models above.
