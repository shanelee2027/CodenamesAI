"""Report on a +1 match against gbt_win_value with gpt-oss (docs/versions/
gbt_blind_spot_plus_one.md and its successors). No API calls.

    python scripts/tools/plus_one_match_report.py <label>[,<label>...] [<label to pair with> ...]

Labels joined by commas are pooled (the same match on more boards).

<label> is a run label in cache/llm_store.db's game_records; the history side
is the seat that is not the plain opponent, gbt_win_value[gpu_trees=True]. Prints the history side's win rate with a 95%
bootstrap interval over boards, the sign test on boards won in both
seatings, how often the +1 was remembered, taken, where in the turn and
what it hit, and for each further label the paired difference by board.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

DB = Path(__file__).resolve().parents[2] / "cache" / "llm_store.db"


def load(con, label: str):
    """{seed: [win for the history side, ...]}, Counter of +1 facts."""
    per: dict[int, list[float]] = defaultdict(list)
    st: Counter = Counter()
    rows = [r for part in label.split(",") for r in con.execute(
        "select label, seed, board, turns, winner from game_records where label like ?", (part + "|%",))]
    for lab, seed, bj, tj, win in rows:
        H = "A" if lab.split("|", 1)[1].startswith("A=" + HISTORY[label] + ",") else "B"
        per[seed].append(float(win == H))
        b = json.loads(bj)
        flip = {"own": "opponent", "opponent": "own"}
        role = {w: (r if H == "A" else flip.get(r, r)) for r, ws in b.items() for w in ws}
        for t in json.loads(tj):
            if t["team"] != H:
                continue
            st["turns"] += 1
            g = t["guesses"]
            if g and g[-1][1] in ("neutral", "opponent") and not (t.get("plus_one") == g[-1][0]):
                st["misses"] += 1
            if t.get("remembered"):
                st["remembered"] += 1
            if t.get("plus_one"):
                words = [w for w, _ in g]
                i = words.index(t["plus_one"])
                st["plus_one"] += 1
                st["at the end" if i == len(words) - 1 and i >= t["number"] else f"before pick {i + 1}"] += 1
                st["+1 " + role[t["plus_one"]]] += 1
    return per, st


HISTORY: dict[str, str] = {}      # label -> the history side's spymaster name in it


def main() -> None:
    con = sqlite3.connect(DB, timeout=60)
    labels = sys.argv[1:]
    for lab in labels:
        row = con.execute("select label from game_records where label like ? limit 1",
                          (lab.split(",")[0] + "|%",)).fetchone()
        if row is None:
            sys.exit(f"no games under {lab!r}")
        # The two seats; the history side is the one that is not the plain opponent.
        a, b = row[0].split("|", 1)[1].removeprefix("A=").split(",B=")
        HISTORY[lab] = a if a != "gbt_win_value[gpu_trees=True]" else b
    data = {lab: load(con, lab) for lab in labels}
    rng = np.random.default_rng(0)
    per, st = data[labels[0]]
    w = np.array([np.mean(v) for v in per.values()])
    boot = [w[rng.integers(0, len(w), len(w))].mean() for _ in range(5000)]
    both = sum(1 for v in per.values() if sum(v) == 2)
    none = sum(1 for v in per.values() if sum(v) == 0)
    n = both + none
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(both, none) + 1)) / 2 ** n) if n else 1.0
    print(f"{labels[0]}: {sum(map(len, per.values()))} games, {len(per)} boards; history side {HISTORY[labels[0]]}")
    print(f"  win {w.mean():.1%} [{np.percentile(boot, 2.5):.1%}, {np.percentile(boot, 97.5):.1%}]; "
          f"boards won both {both}, lost both {none}, sign test p = {p:.2f}")
    print(f"  turns {st['turns']}, misses {st['misses']}, remembered {st['remembered']}, +1 taken {st['plus_one']}")
    print("  where: " + ", ".join(f"{k} {v}" for k, v in sorted(st.items()) if k.startswith(("at the", "before"))))
    print("  hit: " + ", ".join(f"{k[3:]} {v}" for k, v in sorted(st.items()) if k.startswith("+1 ")))
    for other in labels[1:]:
        po = data[other][0]
        seeds = sorted(set(per) & set(po))
        d = np.array([np.mean(per[s]) - np.mean(po[s]) for s in seeds])
        bd = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        print(f"  minus {other} ({len(seeds)} boards): {d.mean():+.1%} "
              f"[{np.percentile(bd, 2.5):+.1%}, {np.percentile(bd, 97.5):+.1%}]")


if __name__ == "__main__":
    main()
