"""How often the remembered +1 word is right, by its rank in the old clue's
gpt-oss ranking. Cached rankings only: no API calls.

    python scripts/tools/plus_one_by_rank.py <run label prefix> [...]
"""
import json, sqlite3, sys
from collections import defaultdict
from codenames.board import Board, load_three_way_split
from codenames.guessers.registry import build_guesser

vocab = load_three_way_split()["test"]
g = build_guesser("deepinfra:openai/gpt-oss-120b:low")
con = sqlite3.connect("cache/llm_store.db", timeout=60)
labels = sys.argv[1:]
by_rank = defaultdict(lambda: [0, 0]); by_left = defaultdict(lambda: [0, 0]); missing = 0
for prefix in labels:
    for lab, seed, bj, tj in con.execute("select label, seed, board, turns from game_records where label like ?", (prefix + "|%",)):
        H = "A" if "A=gbt_blind" in lab else "B"
        b = json.loads(bj); flip = {"own": "opponent", "opponent": "own"}
        role = {w: (r if H == "A" else flip.get(r, r)) for r, ws in b.items() for w in ws}
        words = Board.generate(seed=seed, vocabulary=vocab).words
        revealed = set()
        for t in json.loads(tj):
            start = [w for w in words if w not in revealed]
            if t["team"] == H and t.get("remembered"):
                rk = g._disk_cache.get(g.cache_model_id, t["clue"], tuple(start), int(t["number"]))
                w = t["remembered"]
                if rk is None or w not in rk:
                    missing += 1
                else:
                    guessed = {x for x, _ in t["guesses"]}
                    r = rk.index(w) + 1
                    rl = [x for x in rk if x not in guessed].index(w) + 1
                    for d, key in ((by_rank, min(r, 6)), (by_left, min(rl, 3))):
                        d[key][0] += 1; d[key][1] += role[w] == "own"
            revealed |= {x for x, _ in t["guesses"]}
print("missing rankings", missing)
print("by rank in the old clue's full ranking (6 = 6th or lower):")
for k in sorted(by_rank): n, o = by_rank[k]; print(f"  {k}: {o}/{n} own = {o/n:.0%}")
print("by rank among the words left after the turn (3 = 3rd or lower):")
for k in sorted(by_left): n, o = by_left[k]; print(f"  {k}: {o}/{n} own = {o/n:.0%}")
