"""The reply lookahead's offset from V at each score, for gbt_reply_lookahead
to subtract (docs/versions/gbt_reply_lookahead.md). The same table as
scripts/data/build_reply_offset.py builds for reply_lookahead_listener.

**Why.** The lookahead values an after-board at 1 - the opponent's best W
there. V is measured from game outcomes at each score; the lookahead is a
model's estimate with no such anchor (and a max over the opponent's clues,
which is biased up). On average the two differ, and used raw that gap would
favour or penalise clues by how many words they find, for no reason specific
to the board. So the spymaster keeps V's level at each score and takes from
the lookahead only how this after-board differs from its average there:

    value(after-board) = (1 - opponent's best W) - offset[b, a]

where a is our words left and b the opponent's after our turn, and offset is
the mean of (lookahead - V) over many after-boards at that score, shrunk
toward 0 with the weight of 50 outcomes.

**Data.** Turn starts from the last round of GBT policy iteration
(`gbtpi-1118-r4` in cache/selfplay_games.db: gbt_win_value self-play on the
150 tuning words, never the test words): one per game, a random turn of a
random side, openings included. At each, every probable outcome
(P >= 0.01) of the search's best 8 clues at every number.

    python scripts/data/build_gbt_reply_offset.py --positions 400 --workers 4
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

OUT = PROJECT_ROOT / "cache" / "reply_offset_gbt.npz"
LABEL = "gbtpi-1118-r4"
SHRINK = 50.0
_SM = None
_SIMS = None


def positions(n: int, rng) -> list[tuple[dict, str, list[str]]]:
    """(board json, mover team, revealed words) for n turn starts, one per game."""
    conn = sqlite3.connect(f"file:{PROJECT_ROOT / 'cache' / 'selfplay_games.db'}?mode=ro", uri=True)
    rows = conn.execute("SELECT board, turns FROM game_records WHERE label LIKE ?", (LABEL + "|%",)).fetchall()
    conn.close()
    out = []
    for i in rng.permutation(len(rows))[:n]:
        board, turns = rows[i]
        team = "AB"[rng.integers(2)]
        revealed: list[str] = []
        starts = []
        for t in json.loads(turns):
            if t["team"] == team:
                starts.append(list(revealed))
            revealed += [w for w, _ in t["guesses"]]
        if starts:
            out.append((json.loads(board), team, starts[rng.integers(len(starts))]))
    return out


def _init(value_path: str) -> None:
    global _SM, _SIMS
    from codenames.similarity import SimilarityTensor
    from codenames.spymasters.gbt_reply_lookahead import GbtReplyLookaheadSpymaster

    _SIMS = SimilarityTensor.load()
    _SM = GbtReplyLookaheadSpymaster(shortlist=1000, sigma=1.5, max_rarity=10.0, gpu_trees=True,
                                     value_path=value_path, reply_offset_path="")


def one(pos) -> list[tuple[int, int, float]]:
    """(b after, a after, lookahead - V) for every probable outcome at one position."""
    from codenames.board import Board, Card, OpponentBoardView, clue_number_cap
    from codenames.game import Role
    from codenames.spymasters.gbt_reply_lookahead import board_words
    from codenames.spymasters.gbt_win_value import GbtWinValueSpymaster

    cards, team, revealed = pos
    board = Board(cards=tuple(Card(w, Role(r)) for r, ws in cards.items() for w in ws), seed=0)
    for w in revealed:
        board.reveal(w)
    view = board if team == "A" else OpponentBoardView(board)
    sm, sims = _SM, _SIMS
    words, n_own, roles = board_words(view)
    K = clue_number_cap(n_own, sm.max_number)
    _, sc, _ = GbtWinValueSpymaster._score_all_clues(sm, view, sims)
    fin = np.flatnonzero(np.isfinite(sc))
    top = fin[np.argsort(-sc[fin])[: sm.n_top_clues]]
    keep, S = sm._scores([sims.clue_words[i] for i in top], words, K, sims)
    opp = sm._opponent(view, sims)
    if not keep or opp is None:
        return []
    cache: dict = {}
    return [(b, a, gap) for t in range(len(keep)) for k in range(1, K + 1)
            for _, b, a, gap in sm._outcome_gaps(S[t], k, words, n_own, roles, opp, cache)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4, help="~3.3 GB of RAM each")
    ap.add_argument("--value-path", default=str(PROJECT_ROOT / "cache" / "policy_iteration" / "gbt" / "V_round4.npz"))
    args = ap.parse_args()

    pos = positions(args.positions, np.random.default_rng(1))
    size = np.load(args.value_path)["V"].shape[0]
    total, count = np.zeros((size, size)), np.zeros((size, size))
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.value_path,)) as ex:
        for n, rows in enumerate(ex.map(one, pos, chunksize=4)):
            for b, a, gap in rows:
                total[b, a] += gap
                count[b, a] += 1
            if (n + 1) % 50 == 0:
                print(f"  {n + 1} positions", flush=True)
    offset = total / (count + SHRINK)
    np.savez(OUT, offset=offset, count=count)
    print(f"{len(pos)} positions, {int(count.sum())} outcomes -> {OUT}")
    print("offset[b, a] (rows b = opponent's words left after our turn, columns a = ours), cells with 100+ outcomes:")
    for bb in range(1, size):
        cells = [f"{offset[bb, a]:+.3f}" if count[bb, a] >= 100 else "   .  " for a in range(1, size)]
        print(f"  b={bb}: " + " ".join(cells))
    print(f"outcome-weighted mean gap {total.sum() / count.sum():+.4f}")


if __name__ == "__main__":
    main()
