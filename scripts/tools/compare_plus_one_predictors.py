"""How well does each +1 prediction match what gpt-oss actually did after a
miss? On every history-side miss of the given matches (label prefixes,
comma-joined), three predictions of the next +1: "bs" the blind-spot
leftover (gbt_blind_spot_plus_one, b = 0.1); "cl" clear words alone, P(go
back) = 1 - prod(1 - c(s_w)), P(w) = c(s_w) prod over higher-scored leftover
words (1 - c), c = sigmoid(a s + b); "cp" the clear-set posterior
(gbt_clear_spot_plus_one). Prints calibration and agreement. No API calls.

    python scripts/tools/compare_plus_one_predictors.py <labels> <out.json> 1.0745 -2.3061
"""
import json, sqlite3, sys
import numpy as np
from codenames.spymasters.gbt_clear_spot_plus_one import clear_set_leftover
from codenames.board import Board, OpponentBoardView, load_three_way_split
from codenames.similarity import SimilarityTensor
from codenames.spymasters.base import PastTurn
from codenames.spymasters.registry import load_spymasters

A, B = float(sys.argv[3]), float(sys.argv[4])
vocab = load_three_way_split()["test"]
sims = SimilarityTensor.load()
sm = load_spymasters()["gbt_blind_spot_early_plus_one"].build()
con = sqlite3.connect("cache/llm_store.db", timeout=60)
out = []
for prefix in sys.argv[1].split(","):
  for lab, seed, tj in con.execute("select label, seed, turns from game_records where label like ?", (prefix + "|%",)):
    H = "A" if "A=gbt_blind" in lab else "B"
    board = Board.generate(seed=seed, vocabulary=vocab)
    view = board if H == "A" else OpponentBoardView(board)
    done = []
    for t in json.loads(tj):
        for w, _ in t["guesses"]:
            board.reveal(w)
        done.append(t)
        g = t["guesses"]
        if t["team"] != H or not g or g[-1][1] not in ("neutral", "opponent"):
            continue
        hist = tuple(PastTurn(ours=u["team"] == H, clue=u["clue"], number=u["number"],
                              guesses=tuple(w for w, _ in u["guesses"]), plus_one=u.get("plus_one")) for u in done)
        lt = sm._last_turn(view, hist, sims)
        if lt is None:
            continue
        start, s, picked, left, guesses = lt
        lo_bs = sm.leftover_detail(view, hist, sims)
        pi_cp = clear_set_leftover(s, start, picked, sm.pick_temperatures, left, A, B)
        pi_bs = lo_bs[0] if lo_bs else {}
        order = sorted(left, key=lambda j: -s[j])
        c = 1 / (1 + np.exp(-(A * s[order] + B)))
        none = np.concatenate([[1.0], np.cumprod(1 - c)])
        pi_cl = {start[j]: float(c[r] * none[r]) for r, j in enumerate(order)}
        out.append({"rem": t.get("remembered"), "cl": pi_cl, "bs": pi_bs, "cp": pi_cp})
json.dump(out, open(sys.argv[2], "w"))
rem = np.array([x["rem"] is not None for x in out])
for name in ("bs", "cl", "cp"):
    go = np.array([sum(x[name].values()) for x in out])
    ll = -np.mean(np.where(rem, np.log(np.clip(go, 1e-3, 1)), np.log(np.clip(1 - go, 1e-3, 1))))
    print(f"{name}: n {len(out)} remembered {rem.mean():.3f} mean P(go) {go.mean():.3f}  log loss(go back) {ll:.3f}")
    for lo, hi in [(0, .3), (.3, .6), (.6, .9), (.9, 1.01)]:
        m = (go >= lo) & (go < hi)
        if m.any(): print(f"   P(go) [{lo},{hi}): n {m.sum():4d}  went back {rem[m].mean():.2f}")
    both = [x for x in out if x["rem"] and x[name]]
    print(f"   top word = gpt-oss's {np.mean([max(x[name], key=x[name].get) == x['rem'] for x in both]):.3f};"
          f" mean P(its word | went back) {np.mean([x[name].get(x['rem'], 0) for x in both]):.3f}")
