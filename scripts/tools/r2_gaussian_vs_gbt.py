"""McFadden R² of the Gaussian model (Idea 1) and the thesis's GBT (Idea 2)
on the same held-out positions, for the poster. No API calls.

    python scripts/tools/r2_gaussian_vs_gbt.py
    python scripts/tools/r2_gaussian_vs_gbt.py --set test     # the numbered rankings (first k picks)

**Positions.** The `plain test` set of train_fresh_split_listener.py: boards
of the 250 test words, a clue without its number, gpt-oss-120b's ranking; the
first n picks are used, n = own words still unrevealed (as in training). No
model saw these words.

**Models**, each giving pick j a distribution over the words not yet picked:
- GBT: cache/listener_gbt_fresh_split.txt, softmax of its scores at pick j's
  temperature (fresh_split_listener.PICK_TEMPERATURES), as the spymaster uses it.
- Gaussian: perceived similarity z + N(0, sigma²), z the clue's standardized
  Numberbatch similarity (the Gaussian spymaster's own z); the pick is the
  word with the largest perceived similarity among those left (p_is_max).
  This treats each pick's noise as fresh, a slight simplification of the
  exact model, where one draw orders the whole turn. Reported at sigma 1.5
  (the Idea 1 spymaster) and 2.0 (the maximum-likelihood fit on the training
  words, fit_gaussian_sigma.py), so the Gaussian is shown at its best.

**R²** = 1 - sum log P(pick) / sum log(1 / words left) (thesis Section 4),
with a 95% bootstrap over boards; the GBT's gain over each Gaussian is paired
on the same events.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "pipeline"))

SIGMAS = (1.5, 2.0)


def main() -> None:
    import argparse

    import lightgbm as lgb

    import train_fresh_split_listener as F
    from codenames.listener_features import booster_columns, p_is_max
    from codenames.similarity import SimilarityTensor
    from codenames.spymasters.fresh_split_listener import MODEL, PICK_TEMPERATURES
    from codenames.spymasters.registry import load_spymasters

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("plain test", "test"), default="plain test",
                    help="plain: the clue alone, n picks; test: the clue with its number, k picks")
    args = ap.parse_args()
    prompt = "plain" if args.set == "plain test" else "numbered"
    positions = F.load_sets(("test",), prompt)["test"]
    sims = SimilarityTensor.load()
    gauss = load_spymasters()["expected_words"].build()
    booster = lgb.Booster(model_file=str(ROOT / "cache" / MODEL))
    cols = booster_columns(booster)

    ll = {"GBT": []} | {f"Gaussian sigma {s:g}": [] for s in SIGMAS}
    null, board, pick = [], [], []
    skipped = 0
    for p in positions:
        if p["clue"].lower() not in sims.clue_index:
            skipped += 1
            continue
        ci = sims.clue_index[p["clue"].lower()]
        z = gauss.clue_stats.z_for_board(sims, p["words"], gauss.space)[ci]
        s = booster.predict(p["x"][:, cols], raw_score=True)
        taken: list[int] = []
        for j in range(min(p["k"], p["n"] - 1)):
            keep = [r for r in range(p["n"]) if r not in taken]
            t = keep.index(p["targets"][j])
            tau = PICK_TEMPERATURES[min(j, len(PICK_TEMPERATURES) - 1)]
            u = s[keep] / tau
            ll["GBT"].append(u[t] - u.max() - np.log(np.exp(u - u.max()).sum()))
            for sg in SIGMAS:
                q = p_is_max(z[keep], sg)
                ll[f"Gaussian sigma {sg:g}"].append(np.log(max(q[t] / q.sum(), 1e-12)))
            null.append(-np.log(len(keep)))
            board.append(p["seed"])
            pick.append(j + 1)
            taken.append(p["targets"][j])

    null = np.array(null)
    _, bid = np.unique(board, return_inverse=True)
    nb = bid.max() + 1
    rng = np.random.default_rng(0)
    counts = np.stack([np.bincount(d, minlength=nb) for d in rng.integers(0, nb, (2000, nb))])
    tot_null = counts @ np.bincount(bid, null, minlength=nb)
    print(f"{len(positions) - skipped} positions ({skipped} clues not in the tensor), {len(null)} picks, {nb} boards")
    for name, v in ll.items():
        v = np.array(v)
        boot = 1 - (counts @ np.bincount(bid, v, minlength=nb)) / tot_null
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  {name:18s} R² {1 - v.sum() / null.sum():.3f} [{lo:.3f}, {hi:.3f}]")
    pick = np.array(pick)
    for lab, m in (("pick 1", pick == 1), ("picks 2-4", (pick >= 2) & (pick <= 4)), ("picks 5+", pick >= 5)):
        if m.any():
            print(f"  {lab:9s} ({m.sum()} picks): " + "  ".join(
                f"{name} {1 - np.array(v)[m].sum() / null[m].sum():.3f}" for name, v in ll.items()))
    g = np.array(ll["GBT"])
    for sg in SIGMAS:
        v = np.array(ll[f"Gaussian sigma {sg:g}"])
        boot = (counts @ np.bincount(bid, g - v, minlength=nb)) / -tot_null
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  GBT minus Gaussian sigma {sg:g}: {(g - v).sum() / -null.sum():+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
