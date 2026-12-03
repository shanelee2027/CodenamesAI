"""What a bank of remembered words is worth: D(a, b, mo, mw), the gain in
our win probability, with the opponent to move, from holding mo own and mw
wrong banked words (docs/versions/gbt_banked_plus_one.md). No API calls.

    python scripts/data/build_bank_value.py [--out cache/bank_value.npz]

**The turn model.** From the recorded games of gbt_win_value with plain
gpt-oss (the incumbent's seat in the +1 matches against gpt-oss), each turn
from score (a own, b opponent words left, the guessing team's view) gives
x, the own words its clue found, and how it ended: clean (all guesses
taken, or stopped), win, neutral, the opponent's word, the assassin. K(a, b)
is the distribution of (x, end), each cell shrunk toward the pooled cells
with the same a with the weight of `--prior` turns. Both teams play this
model; the opponent has no bank.

**The bank.** On our turn with a non-empty bank the guesser takes one
banked word as the +1, after the clue's s-th pick (s = 1, 2, 3 with the
shares of remembered words ranked 2nd, 3rd-5th, 6th+ in the ranked +1
matches: 134, 699, 132), or at the end of a clean turn with fewer picks.
It is own with probability mo / (mo + mw); a wrong one is neutral,
the opponent's or the assassin in the shares the matches' wrong +1s hit
(195, 45, 14). Own: one word further, the clue's picks go on as K says.
Wrong: the turn ends after min(x, s) own picks. A turn whose clue misses
before pick s takes no +1 and keeps the bank. Future clues add nothing to
the bank here: D is the worth of the bank held now.

V (us to move) and O (opponent to move) are solved by value iteration over
(a, b, mo, mw), mo <= min(a, 4), mw <= 3. D = O(.., mo, mw) - O(.., 0, 0).
Printed: O(a, b, 0, 0) against 1 - V_round4[b, a] (the GBT's, cache/policy_iteration/gbt/), the table it stands
beside in W, and D at a few cells.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "cache" / "llm_store.db"
INCUMBENT = "gbt_win_value[gpu_trees=True]"
LABELS = ["blindspot01-vs-gbtw-gptoss-test-p1", "blindspot-early-vs-gbtw-gptoss-test-p1",
          "blindspot-ordered-vs-gbtw-gptoss-test-p1", "blindspot-ranked-vs-gbtw-gptoss-test-p1",
          "blindspot-ranked-vs-gbtw-gptoss-test-p2", "clearspot-vs-gbtw-gptoss-test-p1"]
ENDS = ["clean", "win", "neutral", "opponent", "assassin"]
SLOT_W = {1: 134, 2: 699, 3: 132}
WRONG_W = {"neutral": 195, "opponent": 45, "assassin": 14}
A, MO, MW = 10, 4, 3


def turn_counts(con) -> np.ndarray:
    """C[a, b, x, end]: the incumbent's turns from score (a, b)."""
    C = np.zeros((A, A, A, len(ENDS)))
    for label in LABELS:
        for lab, tj in con.execute("select label, turns from game_records where label like ?", (label + "|%",)):
            a_seat, b_seat = lab.split("|", 1)[1].removeprefix("A=").split(",B=")
            inc = "A" if a_seat == INCUMBENT else "B"
            left = {"A": 9, "B": 8}
            for t in json.loads(tj):
                team, other = t["team"], "B" if t["team"] == "A" else "A"
                g = t["guesses"]
                x = sum(r == "own" for _, r in g)
                if team == inc and not t.get("plus_one") and g:
                    reason = t["ended_reason"]
                    end = ("win" if reason == "own_words_complete" else reason if reason in ENDS
                           else "clean")
                    C[left[team], left[other], x, ENDS.index(end)] += 1
                left[team] -= x
                left[other] -= sum(r == "opponent" for _, r in g)
    return C


def kernel(C: np.ndarray, prior: float) -> np.ndarray:
    """K[a, b, x, end], each (a, b) shrunk toward the pooled cells of its a."""
    K = np.zeros_like(C)
    for a in range(1, A):
        pooled = C[a].sum(axis=0)
        pooled = pooled / pooled.sum()
        for b in range(1, A):
            K[a, b] = (C[a, b] + prior * pooled) / (C[a, b].sum() + prior)
    return K


def solve(K: np.ndarray, iters: int = 400) -> tuple[np.ndarray, np.ndarray]:
    V = np.full((A, A, MO + 1, MW + 1), 0.5)
    O = np.full_like(V, 0.5)
    sw = np.array([SLOT_W[s] for s in (1, 2, 3)], float)
    sw /= sw.sum()
    ww = {k: v / sum(WRONG_W.values()) for k, v in WRONG_W.items()}

    def o(a, b, mo, mw):
        if a <= 0:
            return 1.0
        if b <= 0:
            return 0.0
        return O[a, b, min(mo, a, MO), mw]

    def after(a, b, x, end, mo, mw):
        """Opponent to move after our clue found x and ended `end` (no +1)."""
        a2 = a - x
        if end == "win" or a2 <= 0:
            return 1.0
        if end == "assassin":
            return 0.0
        if end == "opponent":
            return o(a2, b - 1, mo, mw)
        return o(a2, b, mo, mw)

    for _ in range(iters):
        V2 = np.zeros_like(V)
        for a in range(1, A):
            for b in range(1, A):
                for mo in range(min(a, MO) + 1):
                    for mw in range(MW + 1):
                        tot = 0.0
                        for x in range(a + 1):
                            for e, end in enumerate(ENDS):
                                p = K[a, b, x, e]
                                if p == 0.0:
                                    continue
                                if mo + mw == 0:
                                    tot += p * after(a, b, x, end, 0, 0)
                                    continue
                                po = mo / (mo + mw)
                                for s, q in zip((1, 2, 3), sw):
                                    reached = x >= s or end == "clean"
                                    if end == "win" and x < s:
                                        reached = False
                                    if not reached:
                                        tot += p * q * after(a, b, x, end, mo, mw)
                                        continue
                                    # own +1: one word further, the clue goes on
                                    v_own = 1.0 if a - x - 1 <= 0 else after(a - 1, b, x, end, mo - 1, mw) if mo else 0.0
                                    # wrong +1: the turn ends after min(x, s) own picks
                                    a2 = a - min(x, s)
                                    v_wrong = (ww["neutral"] * o(a2, b, mo, mw - 1)
                                               + ww["opponent"] * o(a2, b - 1, mo, mw - 1)) if mw else 0.0
                                    tot += p * q * (po * v_own + (1 - po) * v_wrong)
                        V2[a, b, mo, mw] = tot
        O2 = np.zeros_like(O)
        for a in range(1, A):
            for b in range(1, A):
                for mo in range(min(a, MO) + 1):
                    for mw in range(MW + 1):
                        tot = 0.0
                        for y in range(b + 1):
                            for e, end in enumerate(ENDS):
                                p = K[b, a, y, e]
                                if p == 0.0:
                                    continue
                                b2 = b - y
                                if end == "win" or b2 <= 0:
                                    continue                   # they win
                                if end == "assassin":
                                    tot += p
                                elif end == "opponent":       # they hit one of ours
                                    tot += p * (1.0 if a - 1 <= 0 else V2[a - 1, b2, min(mo, a - 1), mw])
                                else:
                                    tot += p * V2[a, b2, mo, mw]
                        O2[a, b, mo, mw] = tot
        change = max(np.abs(V2 - V).max(), np.abs(O2 - O).max())
        V, O = V2, O2
        if change < 1e-7:
            break
    return V, O


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "cache" / "bank_value.npz"))
    ap.add_argument("--prior", type=float, default=20.0)
    args = ap.parse_args()
    C = turn_counts(sqlite3.connect(DB, timeout=60))
    print(f"{int(C.sum())} turns of the incumbent")
    K = kernel(C, args.prior)
    V, O = solve(K)
    D = O - O[:, :, :1, :1]
    for a in range(1, A):
        for mo in range(min(a, MO) + 1, MO + 1):
            D[a, :, mo, :] = D[a, :, min(a, MO), :]
    Vr = np.load(ROOT / "cache" / "policy_iteration" / "gbt" / "V_round4.npz")["V"]
    print("O(a, b, 0, 0) vs 1 - V_round4[b, a] (rows a, cols b):")
    for a in range(1, A):
        print(f"  a={a}: " + " ".join(f"{O[a, b, 0, 0]:.2f}/{1 - Vr[b, a]:.2f}" for b in range(1, A)))
    print("O at the start, (9, 8):", round(float(O[9, 8, 0, 0]), 3), " V(9, 8):", round(float(V[9, 8, 0, 0]), 3))
    for a, b in ((7, 6), (5, 5), (3, 3), (2, 4)):
        print(f"D({a},{b}, mo, mw=0..3):", "; ".join(
            f"mo={mo}: " + " ".join(f"{D[a, b, mo, mw]:+.3f}" for mw in range(MW + 1)) for mo in range(MO + 1)))
    np.savez(args.out, D=D, V=V, O=O, counts=C)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
