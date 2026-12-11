"""McFadden's R^2 of the Gaussian model and the GBT on Sonnet's rankings of the
test positions, and an estimate of the best R^2 any model could reach given
how much Sonnet's own answers vary (the noise ceiling).

Evaluation only: nothing here is fitted on Sonnet. The GBT keeps its trees and
its pick temperatures (fitted on gpt-oss), the Gaussian keeps sigma = 1.5.

**Positions.** The "plain test" set of cache/fresh_split_sets.pkl, the same
1,997 positions Section 4 scores gpt-oss on (thesis_examples.py r2). Sonnet is
asked with the paper's Sonnet guesser (anthropic:claude-sonnet-5-5:medium,
the same prompt as in the games), the words in the order gpt-oss saw them.
The picks scored are Sonnet's first min(k, n - 1), k = our words left, as for
gpt-oss.

**Repeats.** For the ceiling, a random subset of positions with at least 4
words is asked again `--reps` times, each time with the words in a different
shuffled order. A shuffled order is a different prompt, so each repeat is its
own cache row and the run is resumable like the first one. Sonnet samples
(thinking on, default temperature), so repeats differ even without the
shuffle; the shuffle adds sensitivity to word order, which a guesser's answer
should not have either.

**Ceiling.** The best model predicts Sonnet's own pick distribution, so its
expected log-likelihood is minus that distribution's entropy. With 1 + reps
answers per position the entropy can only be bracketed:
- optimistic: the plug-in entropy of the empirical distribution of each pick
  given the picks before it (too low with few samples, so the ceiling is too
  high);
- pessimistic: each answer scored by a leave-one-out model built from the
  other answers to the same position (counts given the same earlier picks,
  plus alpha on every word still left, alpha chosen to maximize the total).
The true ceiling lies between them.

**Credit.** The first API error that is not a refusal (for example the
account running out of credit) stops the run. Every answer already received
is in the cache, so rerunning continues where it stopped.

    python scripts/tools/sonnet_r2.py collect               # 1,997 positions, one answer each
    python scripts/tools/sonnet_r2.py repeats --n 300 --reps 5
    python scripts/tools/sonnet_r2.py score [--ceiling]
"""

from __future__ import annotations

import argparse
import pickle
import sys
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SPEC = "anthropic:claude-sonnet-5-5:medium"
PART = "plain test"
SIGMA = 1.5


def positions() -> list[dict]:
    return pickle.loads((ROOT / "cache" / "fresh_split_sets.pkl").read_bytes())[PART]


def guesser():
    from codenames.guessers.registry import build_guesser
    return build_guesser(SPEC)


def is_refusal(exc: Exception) -> bool:
    return isinstance(exc, RuntimeError) and "usable ranking" in str(exc)


def order_of(p: dict, rep: int) -> list[str]:
    """The word order shown on answer `rep`: 0 is gpt-oss's order; each repeat
    is a seeded shuffle that differs from the original and from every earlier
    repeat."""
    base = list(p["key"][1])
    seen = [tuple(base)]
    rng = np.random.default_rng([p["seed"], zlib.crc32(p["clue"].encode())])
    out = base
    for r in range(1, rep + 1):
        while True:
            cand = tuple(str(w) for w in rng.permutation(base))
            if cand not in seen:
                break
        seen.append(cand)
        out = list(cand)
    return out


def ask(jobs: list[tuple[dict, int]], workers: int) -> None:
    g = guesser()
    cached = sum(1 for p, r in jobs
                 if g._disk_cache.get(g.cache_model_id, p["clue"], tuple(order_of(p, r)), None) is not None)
    print(f"{len(jobs)} answers wanted, {cached} cached, {len(jobs) - cached} to ask", flush=True)
    stop = threading.Event()
    done, refused = [0], [0]
    lock = threading.Lock()

    def one(p, r):
        if stop.is_set():
            return
        try:
            g.rank_candidates(p["clue"], order_of(p, r), None, number=None)
        except Exception as exc:                       # noqa: BLE001
            if is_refusal(exc):
                with lock:
                    refused[0] += 1
                return
            if not stop.is_set():
                print(f"STOPPING on {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            stop.set()
            return
        with lock:
            done[0] += 1
            if done[0] % 100 == 0:
                print(f"  {done[0]} answered ({g.usage['calls']} new calls)", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(one, p, r) for p, r in jobs]):
            f.result()
    print(f"answered {done[0]}, refused {refused[0]}, new calls {g.usage['calls']}, "
          f"tokens in {g.usage['input_tokens']} out {g.usage['output_tokens']}"
          + ("  -- STOPPED EARLY, rerun to continue" if stop.is_set() else ""), flush=True)


def repeat_subset(ps: list[dict], n: int) -> list[dict]:
    ok = [p for p in ps if p["n"] >= 4]
    idx = np.random.default_rng(0).choice(len(ok), size=min(n, len(ok)), replace=False)
    return [ok[i] for i in sorted(idx)]


def picks_of(g, p: dict, rep: int) -> list[int] | None:
    """Sonnet's scored picks for answer `rep`, as indices into p["words"]."""
    ranking = g._disk_cache.get(g.cache_model_id, p["clue"], tuple(order_of(p, rep)), None)
    if ranking is None:
        return None
    m = min(p["k"], p["n"] - 1)
    return [p["words"].index(w) for w in ranking[:m]]


def model_logps(p: dict, picks: list[int], booster, cols, sims, stats, t):
    """log P of each pick under the Gaussian (quadrature) and the GBT, as
    thesis_examples.py r2 computes them, plus log(1/|U_j|)."""
    from scipy.stats import norm
    from codenames.spymasters.fresh_split_listener import PICK_TEMPERATURES

    ci = sims.clue_index[p["clue"].lower()]
    si, nb = stats.space_index("numberbatch"), sims.spaces.index("numberbatch")
    raw = np.array([float(sims.tensor[ci, sims.board_index[w.lower()], nb]) for w in p["words"]])
    z = (raw - stats.mean[ci, si]) / stats.std[ci, si]
    f = booster.predict(p["x"][:, cols], raw_score=True)
    dt = t[1] - t[0]
    out, taken = [], []
    for j, gi in enumerate(picks):
        keep = [r for r in range(p["n"]) if r not in taken]
        tau = PICK_TEMPERATURES[min(j, len(PICK_TEMPERATURES) - 1)]
        fk = f[keep] / tau
        lp_gbt = fk[keep.index(gi)] - (fk.max() + np.log(np.exp(fk - fk.max()).sum()))
        cdf = norm.cdf((t[:, None] - z[keep][None, :]) / SIGMA)
        pdf = norm.pdf((t - z[gi]) / SIGMA) / SIGMA
        others = np.prod(np.delete(cdf, keep.index(gi), axis=1), axis=1)
        lp_g = np.log(max(float((pdf * others).sum() * dt), 1e-12))
        out.append((j + 1, lp_g, lp_gbt, -np.log(len(keep))))
        taken.append(gi)
    return out


def boot_r2(rows: np.ndarray, groups: np.ndarray, cols: list[int], masks: dict, n_boot: int = 2000) -> None:
    _, bid = np.unique(groups, return_inverse=True)
    nb = bid.max() + 1
    counts = np.stack([np.bincount(d, minlength=nb) for d in np.random.default_rng(0).integers(0, nb, (n_boot, nb))])
    lu = rows[:, -1]
    for name, m in masks.items():
        den = counts @ np.bincount(bid, np.where(m, lu, 0.0), minlength=nb)
        parts = []
        for label, c in cols:
            lp = rows[:, c]
            est = 1 - lp[m].sum() / lu[m].sum()
            lo, hi = np.percentile(1 - (counts @ np.bincount(bid, np.where(m, lp, 0.0), minlength=nb)) / den,
                                   [2.5, 97.5])
            parts.append(f"{label} {est:.3f} [{lo:.3f}, {hi:.3f}]")
        print(f"  {name:10s} ({int(m.sum())} events): " + "; ".join(parts))


def score(ceiling: bool, reps: int, n_sub: int) -> None:
    import lightgbm as lgb
    from codenames.clue_stats import ClueStats
    from codenames.listener_features import booster_columns
    from codenames.similarity import SimilarityTensor

    g = guesser()
    ps = [p for p in positions()]
    booster = lgb.Booster(model_file=str(ROOT / "cache" / "listener_gbt_fresh_split.txt"))
    cols = booster_columns(booster)
    sims = SimilarityTensor.load()
    stats = ClueStats.load(stem="clue_stats_online")
    t = np.linspace(-8, 16, 400)
    rows, groups, missing = [], [], 0
    for p in ps:
        if p["clue"].lower() not in sims.clue_index:
            continue
        picks = picks_of(g, p, 0)
        if picks is None:
            missing += 1
            continue
        for r in model_logps(p, picks, booster, cols, sims, stats, t):
            rows.append(r)
            groups.append(p["seed"])
    a, gr = np.array(rows), np.array(groups)
    print(f"Sonnet, {PART}: {len(set(groups))} positions answered, {missing} not yet; {len(a)} choice events")
    boot_r2(a, gr, [("Gaussian", 1), ("GBT", 2)],
            {"all picks": np.ones(len(a), bool), "pick 1": a[:, 0] == 1, "picks 2+": a[:, 0] >= 2})
    if ceiling:
        ceiling_report(g, repeat_subset(ps, n_sub), reps, booster, cols, sims, stats, t)


def ceiling_report(g, sub, reps, booster, cols, sims, stats, t) -> None:
    from collections import Counter

    per_pos = []
    for p in sub:
        answers = [picks_of(g, p, r) for r in range(reps + 1)]
        if any(a is None for a in answers) or p["clue"].lower() not in sims.clue_index:
            continue
        per_pos.append((p, answers))
    print(f"\nceiling on {len(per_pos)} of {len(sub)} subset positions with all {reps + 1} answers")
    if not per_pos:
        return
    # Model R^2 on the same subset and the same events (every answer scored).
    rows, groups = [], []
    for p, answers in per_pos:
        for ans in answers:
            for r in model_logps(p, ans, booster, cols, sims, stats, t):
                rows.append(r)
                groups.append(p["seed"])
    a, gr = np.array(rows), np.array(groups)

    def entropy_rows(alpha: float | None):
        """Per-event log P under the plug-in (alpha None) or leave-one-out
        smoothed empirical model, in the same order as `rows`."""
        out = []
        for p, answers in per_pos:
            for i, ans in enumerate(answers):
                others = answers if alpha is None else answers[:i] + answers[i + 1:]
                for j, w in enumerate(ans):
                    prefix = tuple(ans[:j])
                    nxt = Counter(o[j] for o in others if tuple(o[:j]) == prefix)
                    tot, left = sum(nxt.values()), p["n"] - j
                    if alpha is None:
                        out.append(np.log(nxt[w] / tot))
                    else:
                        out.append(np.log((nxt[w] + alpha) / (tot + alpha * left)))
        return np.array(out)

    opt = entropy_rows(None)
    alphas = [0.01, 0.03, 0.1, 0.3, 1.0]
    best = max(alphas, key=lambda al: entropy_rows(al).sum())
    pes = entropy_rows(best)
    full = np.column_stack([a[:, 0], a[:, 1], a[:, 2], pes, opt, a[:, 3]])
    print(f"(pessimistic bound: leave-one-out, alpha {best})")
    boot_r2(full, gr, [("Gaussian", 1), ("GBT", 2), ("ceiling low", 3), ("ceiling high", 4)],
            {"all picks": np.ones(len(full), bool), "pick 1": full[:, 0] == 1, "picks 2+": full[:, 0] >= 2})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--limit", type=int, default=None)
    c.add_argument("--workers", type=int, default=12)
    r = sub.add_parser("repeats")
    r.add_argument("--n", type=int, default=300)
    r.add_argument("--reps", type=int, default=5)
    r.add_argument("--workers", type=int, default=12)
    s = sub.add_parser("score")
    s.add_argument("--ceiling", action="store_true")
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    ps = positions()
    if args.cmd == "collect":
        ps = ps[: args.limit] if args.limit else ps
        ask([(p, 0) for p in ps], args.workers)
    elif args.cmd == "repeats":
        subset = repeat_subset(ps, args.n)
        ask([(p, rr) for p in subset for rr in range(1, args.reps + 1)], args.workers)
    else:
        score(args.ceiling, args.reps, args.n)


if __name__ == "__main__":
    main()
