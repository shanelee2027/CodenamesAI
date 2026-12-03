"""Fit a GBT-score rule for 'gpt-oss calls this word clear for the clue', on
stored relatedness answers (graded-v2 'guess' sets), test words' labels left
out. No API calls.

    python scripts/tools/fit_clear_cutoff.py <out.npy>

Writes one row per word: (GBT score, score minus the board's top score,
rank, clear or not, position id). The cutoff in
docs/versions/gbt_blind_spot_ordered_plus_one.md is the score that
classifies the even positions best, checked on the odd ones.
"""
import json, sqlite3, sys
import numpy as np
from codenames.board import load_three_way_split
from codenames.similarity import SimilarityTensor
from codenames.spymasters.registry import load_spymasters
from codenames.spymasters.gbt_slip_recovery import gbt_scores

split = load_three_way_split()
test = set(split["test"])
con = sqlite3.connect("cache/llm_store.db", timeout=60)
rows = con.execute("select clue, candidates, guess from relatedness where prompt_version='graded-v2' "
                   "and model='deepinfra/openai/gpt-oss-120b+effort=low'").fetchall()
sims = SimilarityTensor.load()
sm = load_spymasters()["gbt_blind_spot_plus_one"].build()
rng = np.random.default_rng(0)
rng.shuffle(rows)
out = []
npos = 0
for clue, cj, gj in rows:
    cands, guess = json.loads(cj), set(json.loads(gj))
    if clue not in sims.clue_index or len(cands) < 4:
        continue
    keep, S = gbt_scores(sm, [clue], cands, 1, sims)
    if not keep:
        continue
    s = S[0]
    order = np.argsort(-s)
    for r, i in enumerate(order):
        if cands[i] not in test:          # no label about a test word
            out.append((s[i], s[i] - s.max(), r, cands[i] in guess, npos))
    npos += 1
    if npos >= 12000:
        break
np.save(sys.argv[1], np.array(out, dtype=float))
print(len(out), "word rows,", npos, "positions")
