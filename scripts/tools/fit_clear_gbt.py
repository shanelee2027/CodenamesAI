"""A GBT for "gpt-oss calls this word clear for the clue", against the
logistic curve on the GBT score that gbt_clear_spot_plus_one uses
(sigmoid(1.0745 s - 2.3061)). No API calls.

    python scripts/tools/fit_clear_gbt.py

**Data.** The stored relatedness answers (graded-v2, gpt-oss-120b low): a
clue without its number, a board, and the words gpt-oss says the clue
clearly points at ("guess"). One row per board word, labels about test words
left out, as in fit_clear_cutoff.py. Split by clue (a hash of the clue word):
70% train, 15% validation (early stopping), 15% test, so no clue is in two
parts.

**Features.** The listener's own feature vector for the word (as the
incumbent's booster sees it, number 1, since the question has no number),
plus the booster's score s, s minus the board's top score, the word's rank
by s, and the number of candidates.

**Measured.**
1. On the test clues: log-loss, AUC and accuracy of the logistic curve
   (refitted on the training clues) and of the GBT.
2. The +1 prediction (gbt_clear_spot_plus_one's clear-set posterior) with
   each prior, on every history-side miss of the first two +1 matches
   (blindspot01-..., blindspot-early-...; test-word boards, so none of their
   words is in the training labels): the mean log-likelihood of what gpt-oss
   did (no +1, or which word). The logistic prior gave -1.46 there.

Writes cache/clear_gbt.txt (the booster) and cache/clear_rows.npz (the
feature rows, reused on a rerun).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import lightgbm as lgb
import numpy as np

from codenames.board import Board, OpponentBoardView, load_three_way_split
from codenames.similarity import SimilarityTensor
from codenames.spymasters.base import PastTurn
from codenames.spymasters.gbt_clear_spot_plus_one import clear_set_leftover
from codenames.spymasters.registry import load_spymasters

ROOT = Path(__file__).resolve().parents[2]
ROWS = ROOT / "cache" / "clear_rows.npz"
MODEL = ROOT / "cache" / "clear_gbt.txt"
MATCHES = ["blindspot01-vs-gbtw-gptoss-test-p1", "blindspot-early-vs-gbtw-gptoss-test-p1"]
A0, B0 = 1.0745, -2.3061


def part(clue: str) -> int:
    """0 train, 1 validation, 2 test, by the clue word."""
    h = int(hashlib.md5(clue.encode()).hexdigest(), 16) % 20
    return 0 if h < 14 else 1 if h < 17 else 2


def features(sm, clue: str, cands: list[str], sims) -> tuple[np.ndarray, np.ndarray] | None:
    """(feature rows, GBT scores s) for every candidate."""
    f = sm._listener_features(clue, cands, 1, sims)
    if f is None:
        return None
    f = np.asarray(f, dtype=np.float64)
    s = np.asarray(sm.bundle.booster.predict(f, raw_score=True), dtype=np.float64)
    rank = np.argsort(np.argsort(-s)).astype(float)
    extra = np.column_stack([s, s - s.max(), rank, np.full(len(s), float(len(s)))])
    return np.hstack([f, extra]), s


def build_rows(sm, sims) -> dict:
    test_words = set(load_three_way_split()["test"])
    con = sqlite3.connect(ROOT / "cache" / "llm_store.db", timeout=60)
    rows = con.execute("select clue, candidates, guess from relatedness where prompt_version='graded-v2' "
                       "and model='deepinfra/openai/gpt-oss-120b+effort=low'").fetchall()
    X, y, s_all, parts = [], [], [], []
    for n, (clue, cj, gj) in enumerate(rows):
        cands, guess = json.loads(cj), set(json.loads(gj))
        if clue not in sims.clue_index or len(cands) < 4:
            continue
        got = features(sm, clue, cands, sims)
        if got is None:
            continue
        f, s = got
        keep = [i for i, w in enumerate(cands) if w not in test_words]
        X.append(f[keep])
        y.append(np.array([cands[i] in guess for i in keep], dtype=float))
        s_all.append(s[keep])
        parts.append(np.full(len(keep), part(clue)))
        if n % 5000 == 0:
            print(f"  {n}/{len(rows)} positions", flush=True)
    d = {"X": np.vstack(X), "y": np.concatenate(y), "s": np.concatenate(s_all), "part": np.concatenate(parts)}
    np.savez_compressed(ROWS, **d)
    return d


def metrics(p: np.ndarray, y: np.ndarray) -> str:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    pos = y == 1
    auc = (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())
    return f"log-loss {ll:.4f}  AUC {auc:.4f}  accuracy {np.mean((p >= 0.5) == y):.4f}"


def plus_one_loglik(sm, sims, booster, a: float, b: float) -> None:
    vocab = load_three_way_split()["test"]
    con = sqlite3.connect(ROOT / "cache" / "llm_store.db", timeout=60)
    ll = {"logistic": [], "gbt": []}
    for prefix in MATCHES:
        for lab, seed, tj in con.execute("select label, seed, turns from game_records where label like ?",
                                         (prefix + "|%",)):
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
                                      guesses=tuple(w for w, _ in u["guesses"]), plus_one=u.get("plus_one"))
                             for u in done)
                lt = sm._last_turn(view, hist, sims)
                if lt is None:
                    continue
                start, s, picked, left, _ = lt
                got = features(sm, t["clue"], start, sims)
                if got is None:
                    continue
                prior = booster.predict(got[0])
                rem = t.get("remembered")
                for name, pr in (("logistic", None), ("gbt", prior)):
                    pi = clear_set_leftover(s, start, picked, sm.pick_temperatures, left, a, b, prior=pr)
                    p = pi.get(rem, 0.0) if rem else 1.0 - sum(pi.values())
                    ll[name].append(np.log(max(p, 1e-3)))
    for name, v in ll.items():
        print(f"  {name:8s} n {len(v)}  mean log-likelihood of gpt-oss's choice {np.mean(v):.3f}")


def main() -> None:
    sims = SimilarityTensor.load()
    sm = load_spymasters()["gbt_clear_spot_plus_one"].build()
    d = dict(np.load(ROWS)) if ROWS.exists() else build_rows(sm, sims)
    X, y, s, prt = d["X"], d["y"], d["s"], d["part"]
    print(f"{len(y)} rows; clear {y.mean():.3f}; train / val / test rows "
          + " / ".join(str(int((prt == k).sum())) for k in range(3)))
    tr, va, te = prt == 0, prt == 1, prt == 2

    # The logistic curve on s, refitted on the training clues (Newton steps).
    w = np.array([A0, B0])
    Z = np.column_stack([s[tr], np.ones(tr.sum())])
    for _ in range(25):
        p = 1 / (1 + np.exp(-Z @ w))
        w -= np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2), Z.T @ (p - y[tr]))
    a, b = float(w[0]), float(w[1])
    print(f"logistic refit on train: a {a:.4f} b {b:.4f} (in use: {A0}, {B0})")

    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 100,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "num_threads": 8, "verbose": -1, "seed": 0}
    booster = lgb.train(params, lgb.Dataset(X[tr], y[tr]), 3000, valid_sets=[lgb.Dataset(X[va], y[va])],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    booster.save_model(str(MODEL))
    print(f"GBT: {booster.best_iteration} trees")

    print("test clues:")
    print("  logistic (in use)  " + metrics(1 / (1 + np.exp(-(A0 * s[te] + B0))), y[te]))
    print("  logistic (refit)   " + metrics(1 / (1 + np.exp(-(a * s[te] + b))), y[te]))
    print("  GBT                " + metrics(booster.predict(X[te], num_iteration=booster.best_iteration), y[te]))
    print("  base rate          " + metrics(np.full(te.sum(), y[tr].mean()), y[te]))

    print("+1 prediction on the first two +1 matches' misses:")
    plus_one_loglik(sm, sims, booster, A0, B0)


if __name__ == "__main__":
    main()
