"""Pack a self-contained folder that plays the real model on any laptop.

The point is a demo that survives being moved: `cache/` is gitignored, so a
fresh clone has the code and none of the artifacts, and rebuilding them means
re-downloading several embedding sets. This copies exactly what the play
server reads and nothing else -- notably NOT `cache/llm_store.db`, which is
78 MB of paid LLM responses needed for training and evaluation but not for
playing a game.

No GPU anywhere: the listener is LightGBM and numpy. Measured on the
development machine, a GBT turn costs about 9 s and the server peaks at about
4 GB once the paper models are loaded, so it needs ~5 GB of free RAM.

**The bundle mirrors the repo's layout** (`codenames/`, `scripts/tools/`,
`cache/`), so the same zip works two ways: unpacked on its own, or unpacked
into a clone of the repo, where its code lands on the same paths and its
`cache/` fills the gitignored one. Its own files have names the repo does not
use (DEMO.md, requirements-demo.txt, start.sh, start.bat), and .gitignore
lists them, so a clone stays clean. In a clone newer than the bundle, extract
only `cache/`, or the bundle's older code would overwrite the clone's.

**Getting it to the laptop.** `--publish` uploads the zip to the release
`demo` of the PRIVATE repo shanelee2027/codenames-demo, replacing the last
one; download it from that page while logged in to GitHub. Never to a public
place: the bundle holds data built from SWOW and other association sources
whose licences may not allow redistribution, and CodenamesAI itself is public.

Usage:
    python scripts/tools/make_demo_bundle.py              # -> cache/codenames-demo/ and cache/codenames-demo.zip
    python scripts/tools/make_demo_bundle.py --publish    # and upload it to the private release
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RELEASE_REPO, RELEASE_TAG = "shanelee2027/codenames-demo", "demo"

# Everything the play path loads. Anything absent is skipped with a warning
# rather than failing: several of these are optional feature blocks, and a
# bundle missing one still plays (slightly worse) rather than not at all.
CACHE_FILES = [
    "similarity_tensor.npy", "similarity_meta.json", "clue_vocab.json",
    "board_vocab.json", "clue_stats.npz", "clue_stats_meta.json",
    # listener_gbt.txt is the September incumbent's booster: no menu entry
    # uses it as its listener, but the pick-index lookahead plays its reply.
    "listener_gbt.txt", "word_stats.npz", "acronym_mask.npz",
    "swow.npz", "entity_sims.npz", "lm_pmi.npz", "extra_sims.npz",
    "word_norms.npz", "wordnet_sims.npz", "lexical_sims.npz",
    # Optional: the stop listeners (stop_listener, stop_net_words_listener;
    # both label sets), with the assoc profile booster their search runs on.
    "listener_gbt_assoc_profile.txt", "listener_gbt_stop.txt", "listener_gbt_stop_guess.txt",
    "assoc_profile.npz", "assoc_sims.npz", "isa_sims.npz", "conceptnet_sims.npz", "win_value.npz",
    # Optional: the V table without ties (margin_value_ and floored_overpromise_listener).
    "win_value_margin.npz",
    # Optional: profile_temperature_listener's fitted temperatures.
    "sequential_listener_assoc_profile_temperature.json",
    # Optional: the assoc booster (Association-feature listener) and, with it,
    # pick_index_lookahead_listener's pick-index booster and reply offsets.
    "listener_gbt_assoc_features.txt", "listener_gbt_pick_indexassoc_depth9.txt", "reply_offset_pick_index.npz",
    # The thesis's four spymasters (the "Paper models only" menu): the
    # online-words clue stats, the GBT and its feature tables, and V_4.
    "clue_stats_online.npz", "clue_stats_online_meta.json", "extra_sims_online.npz", "text_sims.npz",
    "word_kind.npz", "listener_gbt_fresh_split.txt", "listener_gbt_fresh_split.meta.json",
    "policy_iteration/gbt/V_round4.npz",
]

# Files outside cache/ that the play path reads and a bundle unpacked on its
# own would lack: the registry's config, and the online game's word list
# (data/ is gitignored, so a clone lacks it too).
EXTRA_FILES = ["configs/spymasters.json", "data/word_packs/codenames_online.txt"]

REQUIREMENTS = """\
# The play path only. The full project also needs gensim, matplotlib,
# anthropic and openai, none of which are imported to play a game.
numpy
scipy
lightgbm
wordfreq
# One call: torch.special.ndtr in codenames/spymasters/expected_words.py.
# scipy.special.ndtr would do the same job and is already required above, but
# swapping it changes float32 results in the last decimal, which would make
# this bundle disagree with every recorded result. Kept deliberately.
torch
"""

START_SH = """\
#!/usr/bin/env bash
# One command: make a venv if needed, install, serve, open a browser.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "Creating virtual environment (one-off, a few minutes -- torch is large)..."
  python3 -m venv .venv
  ./.venv/bin/pip install --quiet --upgrade pip
  ./.venv/bin/pip install --quiet -r requirements-demo.txt
fi

echo "Starting. The first clue takes a second or two while the model loads."
exec ./.venv/bin/python scripts/tools/play_server.py "$@"
"""

START_BAT = """\
@echo off
REM One command on Windows: make a venv if needed, install, serve.
cd /d "%~dp0"

if not exist .venv (
  echo Creating virtual environment ^(one-off, a few minutes -- torch is large^)...
  python -m venv .venv
  .venv\\Scripts\\pip install --quiet --upgrade pip
  .venv\\Scripts\\pip install --quiet -r requirements-demo.txt
)

echo Starting. The first clue takes a second or two while the model loads.
.venv\\Scripts\\python scripts\\tools\\play_server.py %*
"""

README = """\
# Codenames spymaster — playable demo

The real model, running locally. Boards are generated fresh each game, and
every clue is computed on the spot: nothing here is precomputed or canned.

## Run it

    ./start.sh            # macOS / Linux
    start.bat             # Windows

## Or inside a clone of the repo

The bundle has the repo's layout. Unpack it into the clone's root: its
`cache/` fills the clone's (gitignored) `cache/`, its code lands on the same
paths, and its own files (this one, requirements-demo.txt, start.sh,
start.bat) are gitignored, so `git status` stays clean. Then run `./start.sh`,
or `python scripts/tools/play_server.py` from an environment that has the
project installed (`pip install -e .`).

If the clone is newer than the bundle, take only the data, so the bundle's
older code does not overwrite it:

    unzip codenames-demo.zip 'cache/*' 'data/*' -d path/to/CodenamesAI

First run builds a virtual environment and installs dependencies, which takes
a few minutes (torch is a large download). After that it starts in seconds and
opens http://127.0.0.1:8000 automatically.

Options: `--port 9000` to move it, `--no-open` to skip the browser, `--no-k1`
to disable the k=1 similarity tiebreak.

## Choosing the spymaster

The game page has a menu of every model whose files are in `cache/`. With
"Paper models only" ticked (the default) it lists the thesis's four:
the Gaussian spymaster (Section 3), the GBT spymaster (Section 4), the GBT
spymaster + policy iteration (Section 5) and the history spymaster
(Section 6). The Gaussian takes well under a second a clue, the GBT ones
about 9 s. Untick it for the older models. The choice applies from the next
clue, so you can switch mid-game and compare. Start on one with
`./start.sh --spymaster paper_history` (or paper_expected_words_1.5,
paper_gbt, paper_gbt_win_value).

## The blind study

Open http://127.0.0.1:8000/eval. You are Blue's guesser; each clue comes from
one of two spymasters chosen at random, and the page is never told which. Guess
as you would in a real game, and press **Stop** when you no longer see a
connection — that is the behaviour being measured. Every turn is appended to
`cache/human_eval.jsonl`; send that file back, or read it here with

    ./.venv/bin/python scripts/tools/analyze_human_eval.py

Choose what is compared with `./start.sh --eval-arms incumbent,decoy_out25`.

## Comparing two spymasters

Open http://127.0.0.1:8000/compare. Pick two models and deal: it finds a
position where their clues differ and shows both, with the words each clue is
meant for marked on the board. Vote which is better (keys 1-4, N to deal).
Votes are appended to `cache/compare_votes.jsonl`; send that file back.

## What it needs

- Python 3.11 or newer
- About 5 GB of free RAM (with the paper models loaded the server peaks at about 4 GB)
- About 1.5 GB of disk once dependencies are installed
- **No GPU.** The listener is LightGBM and numpy; the GPU path is a no-op.

## How it works

Two models run per clue. A closed-form Gaussian scores all 11,145 legal clues
and shortlists 200; a gradient-boosted tree trained on ~9,000 LLM guesser
rankings rescores those, and an exponential-race calculation turns each
ranking into the expected reward of announcing that clue for k words. The clue
played is the argmax over both the word and the number.

The tree never sees which words belong to which team. It predicts only how a
guesser would rank the board, and the team split is applied afterwards in the
reward — a listener that knew the roles would look excellent and be worthless
as a model of a guesser.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "cache" / "codenames-demo",
                    help="the folder; a .zip of it is written beside it")
    ap.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "cache")
    ap.add_argument("--model", type=Path, default=None,
                    help="booster to ship as listener_gbt.txt (default: the deployed one)")
    ap.add_argument("--publish", action="store_true",
                    help=f"upload the zip to the release {RELEASE_TAG!r} of the private repo {RELEASE_REPO}")
    args = ap.parse_args()

    out = args.out.expanduser().resolve()
    (out / "cache").mkdir(parents=True, exist_ok=True)

    shutil.copytree(PROJECT_ROOT / "codenames", out / "codenames",
                    dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    tools = out / "scripts" / "tools"
    tools.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "scripts" / "tools" / "play_server.py", tools / "play_server.py")
    shutil.copy2(PROJECT_ROOT / "scripts" / "tools" / "analyze_human_eval.py", tools / "analyze_human_eval.py")
    shutil.copytree(PROJECT_ROOT / "scripts" / "tools" / "webplay", tools / "webplay", dirs_exist_ok=True)
    for name in EXTRA_FILES:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / name, out / name)

    total, missing = 0, []
    for name in CACHE_FILES:
        src = args.cache_dir / name
        if name == "listener_gbt.txt" and args.model is not None:
            src = args.model
        if not src.exists():
            missing.append(name)
            continue
        (out / "cache" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out / "cache" / name)
        total += src.stat().st_size

    (out / "requirements-demo.txt").write_text(REQUIREMENTS)
    (out / "DEMO.md").write_text(README)
    (out / "start.sh").write_text(START_SH)
    (out / "start.sh").chmod(0o755)
    (out / "start.bat").write_text(START_BAT)

    print(f"bundle -> {out}")
    print(f"  cache: {total / 1e6:.0f} MB across {len(CACHE_FILES) - len(missing)} files")
    if missing:
        print(f"  MISSING (bundle still runs, with those features off): {missing}")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"  total: {size / 1e6:.0f} MB")
    z = shutil.make_archive(str(out), "zip", root_dir=out)
    print(f"  zip -> {z} ({Path(z).stat().st_size / 1e6:.0f} MB)")
    print(f"\nCopy the zip to the laptop and unpack it, on its own or into a clone (DEMO.md), then ./start.sh")
    if args.publish:
        publish(Path(z))


def publish(zip_path: Path) -> None:
    """Upload to the private release, replacing the previous zip. Refuses a
    repo that is not private."""
    gh = lambda *a: subprocess.run(["gh", *a], check=True, capture_output=True, text=True).stdout  # noqa: E731
    if json.loads(gh("repo", "view", RELEASE_REPO, "--json", "visibility"))["visibility"] != "PRIVATE":
        raise SystemExit(f"{RELEASE_REPO} is not private; not uploading")
    commit = subprocess.run(["git", "-C", str(PROJECT_ROOT), "log", "-1", "--format=%h %cd %s", "--date=short"],
                            check=True, capture_output=True, text=True).stdout.strip()
    notes = f"Built from CodenamesAI {commit}. Unzip, then ./start.sh (or start.bat); DEMO.md inside."
    if subprocess.run(["gh", "release", "view", RELEASE_TAG, "-R", RELEASE_REPO], capture_output=True).returncode:
        gh("release", "create", RELEASE_TAG, "-R", RELEASE_REPO, "--title", "Demo bundle", "--notes", notes)
    else:
        gh("release", "edit", RELEASE_TAG, "-R", RELEASE_REPO, "--notes", notes)
    print(f"uploading {zip_path.stat().st_size / 1e6:.0f} MB ...", flush=True)
    gh("release", "upload", RELEASE_TAG, str(zip_path), "-R", RELEASE_REPO, "--clobber")
    print(f"published -> https://github.com/{RELEASE_REPO}/releases/tag/{RELEASE_TAG}")


if __name__ == "__main__":
    main()
