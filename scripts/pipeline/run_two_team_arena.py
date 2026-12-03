"""Run real two-team games (codenames/game.py::play_two_team_game) across
many seeded boards, in either of two modes.

**Self-play** -- the same spymaster+guesser pair on both sides:

    python scripts/pipeline/run_two_team_arena.py --n-boards 300 --spymaster centroid --guesser noisy_glove

**Head-to-head** -- two different spymasters, one per side:

    python scripts/pipeline/run_two_team_arena.py --n-boards 50 \\
        --spymaster centroid --vs expected_words \\
        --guesser anthropic:claude-sonnet-5:medium \\
        --record-games cache/llm_store.db --max-workers 48

--vs plays every board twice with the sides swapped, because team A holds
9 words and moves first while team B holds 8 -- a one-sided run would
confound spymaster strength with that advantage. It reports per-spymaster
rather than pooled, since pooling two different models' clue numbers into
one average says nothing about either.

**--max-workers is not bounded by cores.** With an LLM guesser each turn
is network latency, not computation, so the useful worker count is how
many games you want in flight at once. Turns inside one game are strictly
sequential (the board changes between them), so wall-clock is roughly
(games / workers) * (turns per game) * per-call latency. Oversubscribing
well past os.cpu_count() is the intended use.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from codenames.guessers.registry import DEFAULT_POOL_CONFIG
from codenames.spymasters.registry import load_spymasters, spymaster_names
from codenames.two_team_arena import run_two_team_matchup, run_two_team_self_play

# Selected by role from configs/spymasters.json rather than by name, so a
# new entry needs no edit here.
BASE_SPYMASTER_NAMES = spymaster_names("baseline", "exploration")
# --vs may also name a reference opponent (the Sonnet spymaster). Every game it
# plays costs money, so it is never picked by role, only ever typed by name here.
VS_SPYMASTER_NAMES = BASE_SPYMASTER_NAMES + spymaster_names("reference")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-boards", type=int, default=20, help="number of fixed seeded boards to play (seeds 0..n-1)")
    parser.add_argument("--first-seed", type=int, default=0,
                        help="play seeds first..first+n-1 instead, e.g. to add new boards to a match under a new label")
    parser.add_argument("--guesser-pool-config", type=Path, default=DEFAULT_POOL_CONFIG,
                        help="where synthetic guesser names are looked up")
    parser.add_argument(
        "--guesser",
        required=True,
        help="the guesser on both sides: a spec such as anthropic:claude-sonnet-5:medium or "
        "deepinfra:openai/gpt-oss-120b, a synthetic pool name, or (self-play only) 'mixed' -- each game "
        "draws a guesser uniformly from the pool. See codenames/guessers/registry.py::build_guesser.",
    )
    parser.add_argument("--vs-guesser", default=None,
                        help="head-to-head only: a different guesser for the --vs side, to compare whole "
                        "spymaster + guesser pairings (default: --guesser on both sides)")
    parser.add_argument("--spymaster", choices=BASE_SPYMASTER_NAMES, required=True, help="the spymaster to play (team A's, with --vs)")
    parser.add_argument(
        "--vs",
        choices=VS_SPYMASTER_NAMES,
        default=None,
        help="head-to-head against this spymaster instead of self-play. Every board is played twice "
        "with the sides swapped, so first-move advantage falls on both equally.",
    )
    parser.add_argument(
        "--param", action="append", default=[], metavar="NAME=KEY=VALUE",
        help="override one constructor param on a spymaster, e.g. --param expected_words=sigma=1.5. "
             "Values parse as float, then int, then string. The override is recorded in the default "
             "--run-label so two settings of the same model cannot collide in the game store.",
    )
    parser.add_argument(
        "--param-a", action="append", default=[], metavar="KEY=VALUE",
        help="override a constructor param on TEAM A's spymaster only (the --spymaster one). "
             "Needed because --param is keyed by spymaster NAME, so it cannot express a model "
             "playing itself at two settings -- e.g. expected_words at sigma=1.5 against "
             "expected_words at sigma=2.5, which is the whole point of a sigma sweep.",
    )
    parser.add_argument(
        "--param-b", action="append", default=[], metavar="KEY=VALUE",
        help="same as --param-a, for TEAM B's spymaster (the --vs one). Requires --vs.",
    )
    parser.add_argument("--max-turns", type=int, default=None, help="override codenames.game.DEFAULT_MAX_TURNS (per team)")
    parser.add_argument(
        "--vocab", choices=["base", "online_heldout", "online_train", "online", "split_train", "split_tune",
                            "split_test"], default="base",
        help="words the boards are dealt from (--vs only): the base game's 400 (default), or the online "
             "game's 800 / its 250 held-out / its 550 training words (codenames/board.py::load_online_split), "
             "or one part of the three-way split, 400 / 150 / 250 (board.py::load_three_way_split).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="games in flight at once. NOT bounded by cores -- with an LLM guesser these are "
        "network-bound, so values well past os.cpu_count() are the point. Default: os.cpu_count().",
    )
    parser.add_argument(
        "--threads-per-worker", type=int, default=1,
        help="(--vs only) games each worker process keeps in flight, as threads; games in flight = "
        "max-workers x this. Threads share one process's memory, so this raises the number of guesser "
        "calls waiting at once without the ~1 GB a process costs (codenames/two_team_arena.py).",
    )
    parser.add_argument(
        "--record-games",
        type=Path,
        default=None,
        help="persist every game's board + turn sequence to this SQLite file (codenames/llm_store.py), "
        "so a run can be inspected later without replaying it -- see scripts/tools/dump_game_records.py. "
        "Most useful when --guesser costs real money per turn (e.g. 'llm').",
    )
    parser.add_argument("--run-label", default=None, help="label stored alongside --record-games' rows (default: '<spymaster>+<guesser>')")
    args = parser.parse_args()

    # Same name on both sides is only degenerate when the two sides also end
    # up with the same PARAMS. A model against itself at two settings --
    # expected_words at sigma=1.5 vs sigma=2.5 -- is the most sensitive form
    # of a sigma sweep, and is exactly what --param-a/--param-b are for.
    if args.vs == args.spymaster and not (args.param_a or args.param_b):
        parser.error(
            "--vs names the same spymaster as --spymaster with no side-scoped params, "
            "which is just self-play with extra steps -- use self-play mode. To sweep a "
            "parameter, differentiate the sides: --param-a sigma=1.5 --param-b sigma=2.5. "
            "Passing both sides the SAME value is allowed and is a null control (expect 50%)."
        )

    def _coerce(v):
        if v == "None":  # e.g. max_number=None: no cap on the clue number
            return None
        if v in ("True", "False"):  # e.g. gpu_trees=True; a bare string "False" would be truthy
            return v == "True"
        for cast in (int, float):
            try:
                return cast(v) if cast is not float or "." in v or "e" in v.lower() else int(v)
            except ValueError:
                continue
        return v

    overrides: dict[str, dict] = {}
    for spec in args.param:
        name, _, rest = spec.partition("=")
        key, _, value = rest.partition("=")
        if not (name and key and value):
            parser.error(f"--param must be NAME=KEY=VALUE, got {spec!r}")
        overrides.setdefault(name, {})[key] = _coerce(value)

    entries = load_spymasters()
    for name in overrides:
        if name not in entries:
            parser.error(f"--param names unknown spymaster {name!r}")

    def _side_overrides(specs, flag):
        out: dict = {}
        for spec in specs:
            key, _, value = spec.partition("=")
            if not (key and value):
                parser.error(f"{flag} must be KEY=VALUE, got {spec!r}")
            out[key] = _coerce(value)
        return out

    if args.param_b and args.vs is None:
        parser.error("--param-b requires --vs (there is no team B in self-play)")
    side_a = _side_overrides(args.param_a, "--param-a")
    side_b = _side_overrides(args.param_b, "--param-b")

    # Side-scoped overrides win over name-scoped ones: --param sets a default
    # for a model wherever it appears, --param-a/--param-b say "this side".
    def spec_for(name, side=None):
        cls, kwargs = entries[name].spec
        return cls, {**kwargs, **overrides.get(name, {}), **(side or {})}

    def label_for(name, side=None):
        ov = {**overrides.get(name, {}), **(side or {})}
        return name + ("" if not ov else "[" + ",".join(f"{k}={v}" for k, v in sorted(ov.items())) + "]")

    spymaster_cls, spymaster_kwargs = spec_for(args.spymaster, side_a)
    label_a = label_for(args.spymaster, side_a)
    label_b = label_for(args.vs, side_b) if args.vs else None
    # run_two_team_matchup keys its per-side stats by name, so two identical
    # labels would collapse into one accumulator and silently pool both sides
    # into a meaningless row. Identical sides are a *useful* run -- a model
    # against itself must land at 50%, which is the cheapest harness check
    # there is -- so disambiguate rather than refuse.
    if label_b is not None and label_a == label_b:
        label_a, label_b = f"{label_a}#A", f"{label_b}#B"
        print(f"note: both sides are identical; labelled {label_a} / {label_b}. "
              f"This is a null control -- expect ~50% and no A/B gap beyond the side advantage.")
    spymaster_label = label_a

    kwargs = {}
    if args.max_turns is not None:
        kwargs["max_turns"] = args.max_turns
    matchup_label = f"{label_a}-vs-{label_b}" if args.vs else spymaster_label
    run_label = args.run_label if args.run_label is not None else f"{matchup_label}+{args.guesser}"
    if args.record_games is not None:
        kwargs["game_record_db"] = args.record_games
        kwargs["run_label"] = run_label

    seeds = list(range(args.first_seed, args.first_seed + args.n_boards))
    if args.vocab != "base":
        if args.vs is None:
            parser.error("--vocab is only wired for head-to-head (--vs) runs")
        if args.vocab.startswith("split_"):
            from codenames.board import load_three_way_split
            kwargs["vocabulary"] = load_three_way_split()[args.vocab.removeprefix("split_")]
        else:
            from codenames.board import load_online_split
            train_words, heldout_words = load_online_split()
            kwargs["vocabulary"] = {"online_heldout": heldout_words, "online_train": train_words,
                                    "online": train_words + heldout_words}[args.vocab]
    start = time.time()

    if args.vs is not None:
        result = run_two_team_matchup(
            spec_for(args.spymaster, side_a),
            spec_for(args.vs, side_b),
            (label_a, label_b),
            args.guesser if args.vs_guesser is None else (args.guesser, args.vs_guesser),
            seeds,
            guesser_pool_config=args.guesser_pool_config,
            max_workers=args.max_workers,
            threads_per_worker=args.threads_per_worker,
            progress=True,
            **kwargs,
        )
        elapsed = time.time() - start
        print(
            f"\n{result.n_games} games ({result.n_boards} boards x 2 side assignments), "
            f"{label_a} vs {label_b}, guesser {args.guesser}"
            + (f" (vs side: {args.vs_guesser})" if args.vs_guesser else "") + f", in {elapsed:.1f}s"
        )
        if result.timeouts:
            print(f"({result.timeouts} ended in timeout, counted as a win for neither)")
        print()
        header = (
            f"{'spymaster':16s} {'win%':>7s} {'as A':>7s} {'as B':>7s} {'assassin%':>10s} "
            f"{'clues':>6s} {'mean k':>7s} {'own/clue':>9s} {'own%':>7s}"
        )
        print(header)
        print("-" * len(header))
        for name in (label_a, label_b):
            st = result.sides[name]
            as_a = st.wins_as_first / st.games_as_first if st.games_as_first else 0.0
            games_as_b = st.games - st.games_as_first
            as_b = (st.wins - st.wins_as_first) / games_as_b if games_as_b else 0.0
            print(
                f"{name:16s} {100 * st.win_rate:6.1f}% {100 * as_a:6.1f}% {100 * as_b:6.1f}% "
                f"{100 * st.assassin_rate:9.1f}% {st.clues:6d} {st.mean_clue_number:7.2f} "
                f"{st.mean_correct_per_clue:9.2f} {100 * st.own_rate:6.1f}%"
            )
        print()
        print("'as A' is win rate when moving first with 9 words; 'as B' when moving second with 8.")
        print("A large A-vs-B gap means the side advantage dominates the spymaster difference.")
        if args.record_games is not None:
            print(f"\ngames recorded to {args.record_games} under labels '{run_label}|A=...'")
            print(f"  python scripts/tools/dump_game_records.py {args.record_games} --label '{run_label}|A={label_a},B={label_b}'")
        return

    result = run_two_team_self_play(
        spymaster_cls,
        spymaster_kwargs,
        args.guesser_pool_config,
        args.guesser,
        seeds,
        max_workers=args.max_workers,
        **kwargs,
    )
    elapsed = time.time() - start

    print(f"{result.n_games} two-team games ({spymaster_label} + {args.guesser} on both sides) in {elapsed:.1f}s\n")
    print(f"{'assassin-hit rate':22s} {100 * result.assassin_rate:6.1f}%")
    print(f"{'half-turns (all)':22s} {result.mean_half_turns_all:6.2f}")
    turns_clean = f"{result.mean_half_turns_clean_finish:.2f}" if result.mean_half_turns_clean_finish is not None else "--"
    print(f"{'half-turns (clean finish)':22s} {turns_clean:>6s}")
    print(f"{'mean clue number':22s} {result.mean_clue_number:6.2f}")
    print(f"{'mean correct per clue':22s} {result.mean_correct_per_clue:6.2f}")
    print()
    print("per-guess role breakdown (of every word actually guessed, pooled across both teams):")
    print(
        f"  own {100 * result.guess_own_rate:5.1f}%   opponent {100 * result.guess_opponent_rate:5.1f}%   "
        f"neutral {100 * result.guess_neutral_rate:5.1f}%   assassin {100 * result.guess_assassin_rate:5.1f}%"
    )


if __name__ == "__main__":
    main()
