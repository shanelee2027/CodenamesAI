"""Worked examples for the thesis, from real positions of the Sonnet test games.

Each subcommand prints the numbers it uses, so every value in the paper's
example figures and tables can be traced to this script.

- `gaussian`: Section 3's figure (figures/gaussian-example.pdf in the thesis
  repo). The Gaussian spymaster's (sigma 1.5) opening clue on board 33 of its
  Sonnet match (`sonnet-match-800-legal2`, it moves first), DRANK 2: each
  word's standardized Numberbatch similarity, with the N(s, sigma^2) the
  model puts around it, and the expected reward of each number.
- `gbt`: Section 4's table. JEALOUS 2, given by our GBT spymaster
  (fresh_split_listener, team A) on board 84 of `gbt-full-vs-sonnet-test-p1`
  (turn 6), Sonnet guessing: per word, the Numberbatch z and its rank, the
  Gaussian model's probability of being picked first (sigma 1.5, Monte
  Carlo), and the GBT's (softmax of f / tau_1). (Was LONDON 2, board 31 of
  the gbtw match, turn 5: `--seed 31 --turn 5 --seating A=gbt_win_value
  --label gbtw-full-vs-sonnet-test-p1`.)
- `gbt-scan`: candidates for that table: every clue of both GBT-vs-Sonnet
  matches whose first guess is the GBT's top word but Numberbatch's 4th or
  lower.
- `tree`: Section 5's figure. For one position and one clue, the probability
  of each way the turn can end under the GBT (with its per-pick
  temperatures) and the win probability after it from V_4, which sum to
  W(c, k).
- `lead`: Section 5's text. Mean number by score in the two GBT spymasters'
  Sonnet matches.
- `scan`: Section 5's example. On gbt_win_value's turns in its Sonnet match,
  where one side leads by 2 or more, the clue maximizing W and the clue
  maximizing the expected reward, from one scoring pass (full pool, GPU
  trees, ~10 s a position).

    python scripts/tools/thesis_examples.py gaussian --out PATH.pdf
    python scripts/tools/thesis_examples.py gbt
    python scripts/tools/thesis_examples.py tree --seed 0 --turn 2 --clue point --number 2 [--seating A=sonnet_spymaster]
    python scripts/tools/thesis_examples.py lead
    python scripts/tools/thesis_examples.py scan --out cache/thesis_examples_scan.jsonl --limit 120
    python scripts/tools/thesis_examples.py history --orders 10 [--tex PATH --order 0]

- `history`: Section 6's board. The PLANETS / OCEAN position of
  scripts/data/probe_obvious_history.py (scenario 0), on a 16-word board
  of short words instead of 25. gpt-oss (low effort) is asked with and
  without the game so far (the probe's `history` and `nohist` prompts), once
  per word order; `--tex` writes the TikZ board for one order, with the five
  words already guessed greyed out. Answers are stored in `turn_probe`
  (prompt_version turn-v3-obvious-small), so a rerun costs nothing.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "cache" / "llm_store.db"
GAUSS_LABEL = "sonnet-match-800-legal2"
GBT_LABEL = "gbt-full-vs-sonnet-test-p1"
GBTW_LABEL = "gbtw-full-vs-sonnet-test-p1"
V_PATH = ROOT / "cache" / "policy_iteration" / "gbt" / "V_round4.npz"
SIGMA = 1.5
# The board figure's colors (figures/example-board.tex): we are red.
COLOR = {"own": "#CC3E34", "opponent": "#2E68BA", "neutral": "#C9AE78", "assassin": "#262626"}


def games(label: str):
    db = sqlite3.connect(f"file:{STORE}?mode=ro", uri=True)
    return db.execute("select seed, label, board, turns from game_records where label like ? order by seed, label",
                      (label + "|%",)).fetchall()


def seat(label: str, name: str) -> str:
    """The team ("A" or "B") that spymaster `name` played in this game."""
    return "A" if label.split("|")[1].startswith("A=" + name) else "B"


def test_position(seed: int, label_like: str, turn: int):
    """(board view of the team to move, that turn's record) at the start of
    `turn` of the game on `seed` under `label_like`."""
    from codenames.board import Board, OpponentBoardView, Role, load_three_way_split

    (row,) = [r for r in games(label_like.split("|")[0]) if r[0] == seed and label_like in r[1]]
    board = Board.generate(seed, vocabulary=load_three_way_split()["test"])
    assert sorted(board.words_by_role(Role.OWN)) == sorted(json.loads(row[2])["own"])
    turns = json.loads(row[3])
    for t in turns[:turn]:
        for w, _ in t["guesses"]:
            board.reveal(w)
    t = turns[turn]
    return (board if t["team"] == "A" else OpponentBoardView(board)), t


# --- Section 3 -------------------------------------------------------------

def gaussian(out: Path, seed: int = 33) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from codenames.clue_stats import ClueStats
    from codenames.game import role_costs
    from codenames.board import Role
    from codenames.similarity import SimilarityTensor
    from codenames.spymasters.expected_words import gain_and_penalty

    (row,) = [r for r in games(GAUSS_LABEL) if r[0] == seed and seat(r[1], "expected_words") == "A"]
    board = json.loads(row[2])
    turn = json.loads(row[3])[0]
    role = {w: r for r, ws in board.items() for w in ws}
    words = list(role)
    sims = SimilarityTensor.load()
    stats = ClueStats.load(stem="clue_stats_online")
    si = stats.space_index("numberbatch")
    ci = sims.clue_index[turn["clue"].lower()]
    raw = np.array([float(sims.tensor[ci, sims.board_index[w.lower()], sims.spaces.index("numberbatch")])
                    for w in words])
    z = (raw - stats.mean[ci, si]) / stats.std[ci, si]
    order = list(np.argsort(-z))

    own = np.sort(np.array([z[i] for i in range(len(words)) if role[words[i]] == "own"]))[::-1]
    bad_i = [i for i in range(len(words)) if role[words[i]] != "own"]
    rc = role_costs(None, None, None)
    costs = np.array([rc[Role[role[words[i]].upper()]] for i in bad_i])
    gain, pen = gain_and_penalty(own[None, :], z[bad_i][None, :], costs, SIGMA, max_number=None)
    top_b = max(z[i] for i in bad_i)
    r = sum(1 for x in own if x > top_b)
    print(f"seed {seed}: {turn['clue']} {turn['number']}, guesses {turn['guesses']}; r(c) = {r}")
    for i in order[:8]:
        print(f"  {words[i]:12s} {role[words[i]]:9s} z = {z[i]:5.2f}")
    for k in range(1, 6):
        print(f"  k={k}: expected words {gain[0, k - 1]:.3f}, penalty {pen[0, k - 1]:.3f}, "
              f"reward {gain[0, k - 1] - pen[0, k - 1]:.3f}")
    a, b = sorted(own)[-3], top_b
    from math import erf, sqrt
    print(f"  P(3rd own above top other word) = Phi(({a:.2f} - {b:.2f}) / (sigma sqrt 2)) = "
          f"{0.5 * (1 + erf((a - b) / (SIGMA * sqrt(2)) / sqrt(2))):.3f}")

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5, "xtick.major.size": 2.5,
                         "axes.edgecolor": "#555555"})
    shown = order[:7]
    rest = order[7:]
    fig, ax = plt.subplots(figsize=(3.1, 2.35))
    grid = np.linspace(-3.5, 12.5, 700)
    gap = 1.0
    for row_i, i in enumerate(shown):
        y0 = -row_i * gap
        dens = np.exp(-0.5 * ((grid - z[i]) / SIGMA) ** 2)
        c = COLOR[role[words[i]]]
        ax.fill_between(grid, y0, y0 + 0.82 * dens, color=c, alpha=0.22, lw=0, zorder=1)
        ax.plot(grid, y0 + 0.82 * dens, color=c, lw=0.6, zorder=2)
        ax.plot([grid[0], grid[-1]], [y0, y0], color="#BBBBBB", lw=0.4, zorder=0)
        ax.plot([z[i]], [y0], "o", ms=3.6, color=c, mec="white", mew=0.5, zorder=3)
    y_rest = -len(shown) * gap
    ax.plot([grid[0], grid[-1]], [y_rest, y_rest], color="#BBBBBB", lw=0.4, zorder=0)
    for i in rest:
        ax.plot([z[i]], [y_rest], "o", ms=2.6, color=COLOR[role[words[i]]], mec="white", mew=0.4, zorder=3,
                alpha=0.9)
    ax.axvline(top_b, color="#333333", lw=0.6, ls=(0, (3, 2)), zorder=4)
    ax.text(top_b + 0.15, 0.62, r"$\max_{w' \in B}\, s(c, w')$", fontsize=7, va="bottom", ha="left")
    ax.set_yticks([-k * gap for k in range(len(shown))] + [y_rest])
    ax.set_yticklabels([words[i].upper() for i in shown] + [f"{len(rest)} others"], fontsize=6.5)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(-3.0, 12.0)
    ax.set_ylim(y_rest - 0.5, 1.05)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(r"$s(c, w)$ for $c = $ DRANK", fontsize=7.5, labelpad=2)
    ax.tick_params(axis="x", labelsize=6.5)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=3.6, color=COLOR[k], mec="white", mew=0.5, label=lab)
               for k, lab in (("own", "ours"), ("opponent", "opponent"), ("neutral", "neutral"),
                              ("assassin", "assassin"))]
    ax.legend(handles=handles, loc="lower right", fontsize=6, frameon=False, handletextpad=0.2,
              borderaxespad=0.2, labelspacing=0.25)
    fig.tight_layout(pad=0.2)
    fig.savefig(out)
    print("wrote", out)


# --- Section 4 -------------------------------------------------------------

def gbt(seed: int = 84, turn: int = 6, seating: str = "A=fresh_split_listener", label: str = GBT_LABEL) -> None:
    from codenames.clue_stats import ClueStats
    from codenames.similarity import SimilarityTensor
    from codenames.spymasters.fresh_split_listener import PICK_TEMPERATURES, FreshSplitListenerSpymaster

    view, t = test_position(seed, f"{label}|{seating}", turn)
    sm = FreshSplitListenerSpymaster(shortlist=1000, sigma=SIGMA, max_rarity=10.0)
    sims = SimilarityTensor.load()
    stats = ClueStats.load(stem="clue_stats_online")
    si = stats.space_index("numberbatch")
    L = sm.listen(view, t["clue"], sims)
    words, roles, f = L["words"], [r.name.lower() for r in L["roles"]], np.asarray(L["scores"])
    ci = sims.clue_index[t["clue"].lower()]
    raw = np.array([float(sims.tensor[ci, sims.board_index[w.lower()], sims.spaces.index("numberbatch")])
                    for w in words])
    z = (raw - stats.mean[ci, si]) / stats.std[ci, si]
    p_gbt = np.exp(f / PICK_TEMPERATURES[0])
    p_gbt /= p_gbt.sum()
    rng = np.random.default_rng(0)
    draws = 200_000
    p_gauss = np.bincount(np.argmax(z[None, :] + rng.normal(0, SIGMA, (draws, len(z))), 1),
                          minlength=len(z)) / draws
    rank_z = {w: k + 1 for k, w in enumerate(np.array(words)[np.argsort(-z)])}
    rank_f = {w: k + 1 for k, w in enumerate(np.array(words)[np.argsort(-f)])}
    print(f"seed {seed} turn {turn}: {t['clue']} {t['number']} (team {t['team']}), "
          f"guesses {t['guesses']}, {len(words)} words left")
    for i in np.argsort(-np.maximum(p_gbt, p_gauss)):
        print(f"  {words[i]:12s} {roles[i]:9s} z={z[i]:6.3f} (rank {rank_z[words[i]]:2d}) "
              f"P_gauss={p_gauss[i]:.5f}  f={f[i]:5.3f} (rank {rank_f[words[i]]:2d}) P_gbt={p_gbt[i]:.5f}")
    top = sorted(set(np.argsort(-z)[:4]) | {int(np.argmax(f))})      # the table's rows
    rest = [i for i in range(len(words)) if i not in top]
    print(f"  the other {len(rest)} words: P_gauss={p_gauss[rest].sum():.5f} P_gbt={p_gbt[rest].sum():.5f}")


def gbt_scan(min_rank: int, limit: int) -> None:
    """Every clue of the two GBT-vs-Sonnet test matches (either team's) where
    Sonnet's first guess is the GBT's top word but Numberbatch ranks it
    `min_rank` or lower: clue, first guess, its Numberbatch rank, and each
    model's P(first). For choosing Section 4's example by eye."""
    from codenames.board import Board, OpponentBoardView, load_three_way_split
    from codenames.clue_stats import ClueStats
    from codenames.similarity import SimilarityTensor
    from codenames.spymasters.fresh_split_listener import PICK_TEMPERATURES, FreshSplitListenerSpymaster

    sm = FreshSplitListenerSpymaster(shortlist=1000, sigma=SIGMA, max_rarity=10.0)
    sims = SimilarityTensor.load()
    stats = ClueStats.load(stem="clue_stats_online")
    si = stats.space_index("numberbatch")
    test = load_three_way_split()["test"]
    rng = np.random.default_rng(0)
    out = []
    for label in (GBT_LABEL, GBTW_LABEL):
        for seed, lab, _, turns_json in games(label):
            board = Board.generate(seed, vocabulary=test)
            for i, t in enumerate(json.loads(turns_json)):
                if t["clue"] and t["guesses"] and t["clue"].lower() in sims.clue_index:
                    view = board if t["team"] == "A" else OpponentBoardView(board)
                    L = sm.listen(view, t["clue"], sims)
                    if L is not None and L.get("words"):
                        words, f = L["words"], np.asarray(L["scores"])
                        first = t["guesses"][0][0]
                        if first in words and int(np.argmax(f)) == words.index(first):
                            ci = sims.clue_index[t["clue"].lower()]
                            raw = np.array([float(sims.tensor[ci, sims.board_index[w.lower()],
                                                              sims.spaces.index("numberbatch")]) for w in words])
                            z = (raw - stats.mean[ci, si]) / stats.std[ci, si]
                            j = words.index(first)
                            rank = int((z > z[j]).sum()) + 1
                            if rank >= min_rank:
                                pg = np.bincount(np.argmax(z[None, :] + rng.normal(0, SIGMA, (20000, len(z))), 1),
                                                 minlength=len(z))[j] / 20000
                                pf = np.exp(f / PICK_TEMPERATURES[0])
                                pf = pf[j] / pf.sum()
                                zi = list(np.array(words)[np.argsort(-z)][:3])
                                out.append((pf / max(pg, 1e-4), t["clue"], t["number"], first,
                                            view.role_of(first).name.lower(), rank, len(words), pg, pf, zi,
                                            [g for g, _ in t["guesses"]], seed, i, lab.split("|")[1][:30]))
                for w, _ in t["guesses"]:
                    board.reveal(w)
    out.sort(key=lambda r: -r[0])
    print(f"{len(out)} clues")
    for r in out[:limit]:
        print(f"{r[1].upper():12s} {r[2]}  first {r[3]:11s} ({r[4]:8s}) nb rank {r[5]:2d}/{r[6]:2d}  "
              f"P gauss {r[7]:.3f} gbt {r[8]:.3f}  nb top {r[9]}  guesses {r[10]}  seed {r[11]} turn {r[12]} {r[13]}")


def r2(part: str = "plain test", draws_grid: int = 400) -> None:
    """Section 4's accuracy: McFadden's R^2 of the Gaussian model (sigma 1.5,
    Numberbatch z with the online normalization) and of the GBT (with its
    pick temperatures) on the same choice events: gpt-oss's rankings of the
    test words (cache/fresh_split_sets.pkl, as train_fresh_split_listener.py
    scores them). Each choice is the chosen word against the words not yet
    picked; for the Gaussian, P(x has the largest perceived similarity among
    them), by quadrature (earlier picks are not conditioned on, as in (1))."""
    import pickle

    import lightgbm as lgb
    from scipy.stats import norm
    from codenames.clue_stats import ClueStats
    from codenames.listener_features import booster_columns
    from codenames.similarity import SimilarityTensor
    from codenames.spymasters.fresh_split_listener import PICK_TEMPERATURES

    positions = pickle.loads((ROOT / "cache" / "fresh_split_sets.pkl").read_bytes())[part]
    booster = lgb.Booster(model_file=str(ROOT / "cache" / "listener_gbt_fresh_split.txt"))
    cols = booster_columns(booster)
    sims = SimilarityTensor.load()
    stats = ClueStats.load(stem="clue_stats_online")
    si, nb = stats.space_index("numberbatch"), sims.spaces.index("numberbatch")
    t = np.linspace(-8, 16, draws_grid)
    dt = t[1] - t[0]
    rows = []                                   # (pick, log P gauss, log P gbt, log uniform, seed)
    skipped = 0
    for p in positions:
        clue = p["clue"].lower()
        if clue not in sims.clue_index:
            skipped += 1
            continue
        ci = sims.clue_index[clue]
        raw = np.array([float(sims.tensor[ci, sims.board_index[w.lower()], nb]) for w in p["words"]])
        z = (raw - stats.mean[ci, si]) / stats.std[ci, si]
        f = booster.predict(p["x"][:, cols], raw_score=True)
        taken: list[int] = []
        for j in range(min(p["k"], p["n"] - 1)):
            keep = [r for r in range(p["n"]) if r not in taken]
            g = p["targets"][j]
            tau = PICK_TEMPERATURES[min(j, len(PICK_TEMPERATURES) - 1)]
            fk = f[keep] / tau
            lp_gbt = fk[keep.index(g)] - (fk.max() + np.log(np.exp(fk - fk.max()).sum()))
            zk = z[keep]
            cdf = norm.cdf((t[:, None] - zk[None, :]) / SIGMA)
            pdf = norm.pdf((t - z[g]) / SIGMA) / SIGMA
            others = np.prod(np.delete(cdf, keep.index(g), axis=1), axis=1)
            lp_g = np.log(max(float((pdf * others).sum() * dt), 1e-12))
            rows.append((j + 1, lp_g, lp_gbt, -np.log(len(keep)), p["seed"]))
            taken.append(g)
    a = np.array(rows)
    pick, lg, lf, lu, seed = a.T
    _, bid = np.unique(seed, return_inverse=True)
    n_b = bid.max() + 1
    rng = np.random.default_rng(0)
    counts = np.stack([np.bincount(d, minlength=n_b) for d in rng.integers(0, n_b, (2000, n_b))])
    print(f"{part}: {len(positions) - skipped} positions ({skipped} clues not in the tensor), {len(a)} choice events, "
          f"{n_b} boards")
    for name, m in (("all picks", np.ones(len(a), bool)), ("pick 1", pick == 1), ("picks 2+", pick >= 2)):
        den = counts @ np.bincount(bid, np.where(m, lu, 0.0), minlength=n_b)
        out = []
        for model, lp in (("Gaussian", lg), ("GBT", lf)):
            est = 1 - lp[m].sum() / lu[m].sum()
            boot = 1 - (counts @ np.bincount(bid, np.where(m, lp, 0.0), minlength=n_b)) / den
            lo, hi = np.percentile(boot, [2.5, 97.5])
            out.append(f"{model} {est:.4f} [{lo:.4f}, {hi:.4f}]")
        print(f"  {name:10s} ({int(m.sum())} events): " + "; ".join(out))


# --- Section 5 -------------------------------------------------------------

def tree(seed: int, turn: int, clue: str, number: int, seating: str, out: Path | None = None) -> None:
    from codenames.board import Role
    from codenames.similarity import SimilarityTensor
    from codenames.spymasters.fresh_split_listener import PICK_TEMPERATURES, FreshSplitListenerSpymaster
    from codenames.spymasters.pick_temperature_listener import tempered_gain_and_penalty
    from codenames.win_value import WinValue

    view, t = test_position(seed, f"{GBTW_LABEL}|{seating}", turn)
    sm = FreshSplitListenerSpymaster(shortlist=1000, sigma=SIGMA, max_rarity=10.0)
    sims = SimilarityTensor.load()
    L = sm.listen(view, clue, sims)
    roles = L["roles"]
    s = np.asarray(L["scores"])
    own = np.array([r == Role.OWN for r in roles])
    s_own, s_bad = s[own][None, :], s[~own][None, :]
    bad_roles = [r for r in roles if r != Role.OWN]
    a, b = int(own.sum()), sum(r == Role.OPPONENT for r in roles)

    def ends(role: Role) -> np.ndarray:
        ind = np.array([float(r == role) for r in bad_roles])
        _, pen = tempered_gain_and_penalty(s_own, s_bad, ind, number, PICK_TEMPERATURES)
        return np.diff(np.concatenate([[0.0], pen[0].astype(float)]))   # P(j own words, then this role)

    gain, _ = tempered_gain_and_penalty(s_own, s_bad, np.zeros(len(bad_roles)), number, PICK_TEMPERATURES)
    reach = np.concatenate([[1.0], np.diff(np.concatenate([[0.0], gain[0].astype(float)]))])  # P(>= j own)
    e_opp, e_ass = ends(Role.OPPONENT), ends(Role.ASSASSIN)
    e_neu = reach[:-1] - reach[1:] - e_opp - e_ass
    w = WinValue(V_PATH).after(a, b)
    print(f"seed {seed} turn {turn}: we have a={a}, they have b={b}; clue {clue} {number} "
          f"(played: {t['clue']} {t['number']}, guesses {t['guesses']})")
    total = 0.0
    for j in range(number):
        for name, p, val in (("neutral", e_neu[j], w["neutral"][j]), ("opponent", e_opp[j], w["opponent"][j]),
                             ("assassin", e_ass[j], 0.0)):
            print(f"  {j} own, then {name:8s}: P = {p:.3f}, win after = {val:.3f}")
            total += p * val
    print(f"  {number} own, stop      : P = {reach[number]:.3f}, win after = {w['stop'][number]:.3f}")
    total += reach[number] * w["stop"][number]
    print(f"  W = {total:.4f}")
    # Who the first pick is, by identity and by word, for the branch labels.
    p1 = np.exp((s - s.max()) / PICK_TEMPERATURES[0])
    p1 /= p1.sum()
    for i in np.argsort(-p1)[:6]:
        print(f"  first pick {L['words'][i]:12s} {roles[i].name.lower():9s} {p1[i]:.3f}")
    if out is not None:
        if number != 2:
            raise SystemExit("the drawing is laid out for number 2")
        draw_tree(out, clue, a, b, reach, e_neu, e_opp, e_ass, w, total)


def draw_tree(out: Path, clue: str, a: int, b: int, reach, e_neu, e_opp, e_ass, w, total: float) -> None:
    """The ways a number-2 turn can end, as a tree: pick 1, then pick 2 after
    an own word. Edges carry the conditional probability of the branch,
    leaves the win probability after that ending (1 - V(b', a - n), 0 on
    the assassin)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5})
    fig, ax = plt.subplots(figsize=(3.1, 2.05))
    ax.set_xlim(-0.15, 3.35)
    ax.set_ylim(-0.75, 7.0)
    ax.axis("off")
    # Leaves top to bottom: own-own, own-neutral, own-opponent, own-assassin, neutral, opponent, assassin.
    first = [("own", reach[1]), ("neutral", e_neu[0]), ("opponent", e_opp[0]), ("assassin", e_ass[0])]
    second = [("own", reach[2]), ("neutral", e_neu[1]), ("opponent", e_opp[1]), ("assassin", e_ass[1])]
    label = {"own": "ours", "neutral": "neutral", "opponent": "opponent", "assassin": "assassin"}

    def value(n: int, role: str) -> float:
        return 0.0 if role == "assassin" else (w["stop"][n] if role == "stop" else w[role][n])

    x0, x1, x2, xv = 0.0, 0.95, 1.85, 2.55
    leaf_y = [6, 5, 4, 3, 2, 1, 0]
    y_own = np.mean(leaf_y[:4])
    y_root = np.mean([y_own, *leaf_y[4:]])

    def node(x, y, role, text):
        ax.plot([x], [y], "o", ms=4.2, color=COLOR[role] if role in COLOR else "#555555", mec="white", mew=0.5,
                zorder=3)
        ax.text(x + 0.07, y + 0.18, text, fontsize=7, ha="left", va="bottom")

    def edge(xa, ya, xb, yb, p):
        ax.plot([xa, xb], [ya, yb], color="#999999", lw=0.6, zorder=1)
        ax.text(xb - 0.07, yb - 0.16, f"{p:.3f}", fontsize=6.5, ha="right", va="top", color="#444444")

    ax.plot([x0], [y_root], "s", ms=4.2, color="#555555", zorder=3)
    ax.text(x0, y_root + 0.35, f"{clue.upper()} 2", fontsize=7.5, ha="left", va="bottom")
    # pick 1
    ys1 = [y_own, *leaf_y[4:]]
    for (role, p), y in zip(first, ys1):
        edge(x0, y_root, x1, y, p)
        node(x1, y, role, label[role])
    # pick 2, after an own word
    p_own = reach[1]
    for (role, p), y in zip(second, leaf_y[:4]):
        edge(x1, y_own, x2, y, p / p_own)
        node(x2, y, role, label[role])
    # leaves: the win probability after each ending
    leaves = [(2, "stop", leaf_y[0], x2), (1, "neutral", leaf_y[1], x2), (1, "opponent", leaf_y[2], x2),
              (1, "assassin", leaf_y[3], x2), (0, "neutral", leaf_y[4], x1), (0, "opponent", leaf_y[5], x1),
              (0, "assassin", leaf_y[6], x1)]
    for n, role, y, x in leaves:
        ax.plot([x + 0.06, xv - 0.05], [y, y], color="#CCCCCC", lw=0.5, ls=(0, (1, 1.5)), zorder=0)
        if role == "assassin":
            txt = r"$0$"
        else:
            bb = b - 1 if role == "opponent" else b
            txt = rf"$1 - V({bb}, {a - n}) = {value(n, role):.2f}$"
        ax.text(xv, y, txt, fontsize=7, ha="left", va="center")
    ax.text(x1, 6.85, "pick 1", fontsize=6.5, ha="center", color="#666666")
    ax.text(x2, 6.85, "pick 2", fontsize=6.5, ha="center", color="#666666")
    ax.text(xv, 6.85, "win probability after", fontsize=6.5, ha="left", color="#666666")
    ax.text(xv, -0.65, rf"$W = {total:.3f}$", fontsize=7.5, ha="left", va="center")
    fig.tight_layout(pad=0.1)
    fig.savefig(out)
    print("wrote", out)


def lead() -> None:
    for label, name in ((GBT_LABEL, "fresh_split_listener"), (GBTW_LABEL, "gbt_win_value")):
        numbers = defaultdict(list)
        for _, lab, bjson, tjson in games(label):
            me = seat(lab, name)
            other = "B" if me == "A" else "A"
            b = json.loads(bjson)
            left = {"A": len(b["own"]), "B": len(b["opponent"])}
            for t in json.loads(tjson):
                if t["team"] == me:
                    d = left[me] - left[other]          # > 0: we have more left, so we are behind
                    key = ("behind 3+" if d >= 3 else "behind 1-2" if d >= 1 else "even" if d == 0
                           else "ahead 1-2" if d >= -2 else "ahead 3+")
                    numbers[key].append(t["number"])
                o = "B" if t["team"] == "A" else "A"
                for _, r in t["guesses"]:
                    if r == "own":
                        left[t["team"]] -= 1
                    elif r == "opponent":
                        left[o] -= 1
        print(name)
        for key in ("behind 3+", "behind 1-2", "even", "ahead 1-2", "ahead 3+"):
            v = numbers[key]
            print(f"  {key:10s} clues {len(v):4d}  mean number {np.mean(v):.2f}")


def scan(out: Path, limit: int) -> None:
    from codenames.board import Board, OpponentBoardView, Role, load_three_way_split
    from codenames.similarity import SimilarityTensor
    from codenames.spymasters.gbt_win_value import GbtWinValueSpymaster

    class Both(GbtWinValueSpymaster):
        """gbt_win_value that also keeps the expected reward of every clue it scores."""

        def _clue_values(self, s_own, s_bad, roles, costs, max_k, s_out, words=None):
            W, unit = super()._clue_values(s_own, s_bad, roles, costs, max_k, s_out, words=words)
            g, p = self._gain_and_penalty(np.asarray(s_own, float), np.asarray(s_bad, float), costs, max_k,
                                          s_out, words=words)
            self._W, self._ER = np.asarray(W, float), np.asarray(g - p, float)
            return W, unit

    sm = Both(shortlist=10**9, sigma=SIGMA, max_rarity=10.0, gpu_trees=True, value_path=V_PATH)
    sims = SimilarityTensor.load()
    features = sm._listener_features

    def recording(clue, *a, **k):          # the rows of _W/_ER, in order
        f = features(clue, *a, **k)
        if f is not None:
            sm._order.append(clue)
        return f

    sm._listener_features = recording
    test = load_three_way_split()["test"]
    n = 0
    with open(out, "w") as fh:
        for seed, label, bjson, tjson in games(GBTW_LABEL):
            me = seat(label, "gbt_win_value")
            board = Board.generate(seed, vocabulary=test)
            assert sorted(board.words_by_role(Role.OWN)) == sorted(json.loads(bjson)["own"])
            for ti, t in enumerate(json.loads(tjson)):
                view = board if me == "A" else OpponentBoardView(board)
                a, b = view.remaining(Role.OWN), view.remaining(Role.OPPONENT)
                if t["team"] == me and n < limit and abs(a - b) >= 2:
                    sm._order = []
                    t0 = time.time()
                    best_n, scores, margin = sm._score_all_clues(view, sims)
                    keep = np.array([sims.clue_index[c.lower()] for c in sm._order])
                    er_scores = np.full_like(scores, -np.inf)
                    er_n = best_n.copy()
                    er_scores[keep] = sm._ER.max(1)
                    er_n[keep] = sm._ER.argmax(1) + 1
                    w_top = sm._first_stage._pick_top_clues(sims, view, best_n, scores, margin, 3)
                    er_top = sm._first_stage._pick_top_clues(sims, view, er_n, er_scores, margin, 3)

                    def vals(clue, k):
                        r = sm._order.index(clue)
                        return float(sm._W[r, k - 1]), float(sm._ER[r, k - 1])

                    fh.write(json.dumps({"seed": seed, "label": label, "turn": ti, "a": a, "b": b,
                                         "played": [t["clue"], t["number"]],
                                         "W_top": [(c, k, *vals(c, k)) for c, k, _ in w_top],
                                         "ER_top": [(c, k, *vals(c, k)) for c, k, _ in er_top],
                                         "secs": round(time.time() - t0, 1)}) + "\n")
                    fh.flush()
                    n += 1
                for w, _ in t["guesses"]:
                    board.reveal(w)


# --- Section 6 -------------------------------------------------------------

HISTORY_LABEL = "clearspot-full-vs-sonnet-test-p1"


def posterior(label: str, min_prior: float, max_post: float, show: int, only_right: bool = False,
              fig: tuple | None = None) -> None:
    """On the history spymaster's turns that ended on a wrong guess, each
    unpicked word's prior chance of being called clear, sigmoid(a f + b),
    and its posterior given the picks (clear_posterior), next to what the
    guesser actually called clear (the stored relatedness answer). Prints
    the words whose chance fell from >= min_prior to <= max_post."""
    from codenames.board import Board, OpponentBoardView, Role, load_three_way_split
    from codenames.similarity import SimilarityTensor
    from codenames.spymasters.gbt_clear_spot_plus_one import CLEAR_A, CLEAR_B, clear_posterior
    from codenames.spymasters.gbt_slip_recovery import gbt_scores
    from codenames.spymasters.registry import spymaster_spec

    name = "gbt_clear_spot_plus_one"
    cls, kw = spymaster_spec(name)
    sm = cls(**kw)
    sims = SimilarityTensor.load()
    db = sqlite3.connect(f"file:{STORE}?mode=ro", uri=True)
    answers = defaultdict(list)
    model = "claude-sonnet-5-5+effort=medium" if "sonnet" in label else "deepinfra/openai/gpt-oss-120b+effort=low"
    for clue, cands, guess in db.execute("select clue, candidates, guess from relatedness where model = ?", (model,)):
        answers[clue].append((frozenset(json.loads(cands)), set(json.loads(guess))))
    test = load_three_way_split()["test"]
    n_turns = n_drop = n_drop_right = 0
    calib = []
    for seed, lab, _, turns_json in games(label):
        us = seat(lab, name)
        board = Board.generate(seed, vocabulary=test)
        view = board if us == "A" else OpponentBoardView(board)
        turns = json.loads(turns_json)
        missed_before = False
        for i, t in enumerate(turns):
            start = [w for w in board.words if not board.is_revealed(w)]
            if t["team"] == us:
                g = t["guesses"]
                ended_wrong = bool(g) and view.role_of(g[-1][0]) in (Role.NEUTRAL, Role.OPPONENT)
                if ended_wrong and not missed_before and t["clue"]:
                    keep, S = gbt_scores(sm, [t["clue"]], start, int(t["number"]), sims)
                    said = [c for c in answers.get(t["clue"], []) if c[0] == frozenset(start)]
                    if keep and said:
                        n_turns += 1
                        f = S[0]
                        picked = [start.index(w) for w, _ in g]
                        prior = 1 / (1 + np.exp(-(CLEAR_A * f + CLEAR_B)))
                        w, sets = clear_posterior(f, picked, sm.pick_temperatures)
                        post = np.zeros(len(start))
                        for wt, cs in zip(w, sets):
                            for j in cs:
                                post[j] += wt
                        clear = said[0][1]
                        order = np.argsort(-f)
                        if fig is not None and (seed, i) == fig[1:]:
                            draw_posterior(fig[0], t, view, start, f, prior, post, [w for w, _ in g], clear)
                        for j in order[:10]:
                            if j not in picked and start[j] in [x for x in start if not board.is_revealed(x)]:
                                calib.append((prior[j], post[j], start[j] in clear))
                        for j in order:
                            if j in picked or prior[j] < min_prior or post[j] > max_post:
                                continue
                            n_drop += 1
                            n_drop_right += start[j] not in clear
                            if show and (not only_right or start[j] not in clear):
                                show -= 1
                                print(f"\nseed {seed} turn {i}: {t['clue'].upper()} {t['number']}, picks "
                                      + ", ".join(f"{w} ({view.role_of(w).name.lower()})" for w, _ in g)
                                      + f"; guesser called clear: {sorted(clear)}")
                                for r, jj in enumerate(order[:8]):
                                    mark = "picked" if jj in picked else ""
                                    print(f"  {r + 1}. {start[jj]:12s} {view.role_of(start[jj]).name.lower():9s} "
                                          f"f {f[jj]:5.2f}  prior {prior[jj]:.2f}  post {post[jj]:.2f}  "
                                          f"{'clear' if start[jj] in clear else '':5s} {mark}")
            missed_before = (t["team"] == us and bool(t["guesses"])
                             and view.role_of(t["guesses"][-1][0]) in (Role.NEUTRAL, Role.OPPONENT)) if t["team"] == us else missed_before
            for wd, _ in t["guesses"]:
                board.reveal(wd)
    c = np.array(calib, dtype=float)
    edges = [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0001]
    for col, nm in ((0, "prior"), (1, "posterior")):
        print(f"{nm}: " + "  ".join(
            f"[{lo:.1f},{hi:.1f}) n={int(m.sum())} mean {c[m, col].mean():.2f} clear {c[m, 2].mean():.2f}"
            for lo, hi in zip(edges, edges[1:]) if (m := (c[:, col] >= lo) & (c[:, col] < hi)).any()))
    ll = lambda q: np.mean(c[:, 2] * np.log(np.clip(q, 1e-6, 1)) + (1 - c[:, 2]) * np.log(np.clip(1 - q, 1e-6, 1)))
    print(f"mean log-likelihood of the clear labels: prior {ll(c[:, 0]):.3f}, posterior {ll(c[:, 1]):.3f}")
    print(f"\n{n_turns} turns; {n_drop} words fell from prior >= {min_prior} to posterior <= {max_post}, "
          f"{n_drop_right} of them not called clear by the guesser")


# The user's playtest game (play page, seed 881991103, online word list):
# (team, clue, number, guesses), the user guessing for both teams.
PLAYTEST_SEED = 881991103
PLAYTEST = [("A", "mickey", 4, ["Mouse", "Hollywood", "Goldilocks", "Rat"]),
            ("B", "physics", 4, ["Laser", "Black hole", "Speedometer", "Helicopter"]),
            ("A", "insects", 3, ["Ant", "Worm", "Virus"]),
            ("B", "tasty", 2, ["Pie", "China"]),
            ("A", "reign", 2, ["Boss", "Mexico"])]


def playtest_turn(turn: int):
    """The clear-word prior and posterior after one turn of the user's
    playtest game (gbt_clear_spot_plus_one's model; no LLM answer exists)."""
    from codenames.board import Board, OpponentBoardView
    from codenames.similarity import SimilarityTensor
    from codenames.spymasters.gbt_clear_spot_plus_one import CLEAR_A, CLEAR_B, clear_posterior
    from codenames.spymasters.gbt_slip_recovery import gbt_scores
    from codenames.spymasters.registry import spymaster_spec

    sims = SimilarityTensor.load()
    spelled = {w.lower(): w for w in sims.board_words}
    online = [spelled[w.strip().lower()]                 # the play page's list (play_server.ONLINE_WORDS)
              for w in (ROOT / "data" / "word_packs" / "codenames_online.txt").read_text().splitlines() if w.strip()]
    board = Board.generate(seed=PLAYTEST_SEED, vocabulary=online)
    for _, _, _, g in PLAYTEST[:turn]:
        for w in g:
            board.reveal(w)
    team, clue, number, picks = PLAYTEST[turn]
    view = board if team == "A" else OpponentBoardView(board)
    start = [w for w in board.words if not board.is_revealed(w)]
    cls, kw = spymaster_spec("gbt_clear_spot_plus_one")
    sm = cls(**kw)
    _, S = gbt_scores(sm, [clue], start, number, sims)
    f = S[0]
    prior = 1 / (1 + np.exp(-(CLEAR_A * f + CLEAR_B)))
    w, sets = clear_posterior(f, [start.index(x) for x in picks], sm.pick_temperatures)
    post = np.zeros(len(start))
    for wt, cs in zip(w, sets):
        for j in cs:
            post[j] += wt
    print(f"{clue.upper()} {number}, picks {picks}")
    for j in np.argsort(-f)[:10]:
        print(f"  {start[j]:12s} {view.role_of(start[j]).name.lower():9s} f {f[j]:5.2f}  prior {prior[j]:.2f}  "
              f"post {post[j]:.2f}" + ("  picked" if start[j] in picks else ""))
    return f"{clue.upper()} {number}", view, start, f, prior, post, picks


def playtest(turns: list[int], out: Path | None) -> None:
    got = [playtest_turn(t) for t in turns]
    if out is not None:
        draw_posterior_panels(out, got)


def draw_posterior_panels(out: Path, panels: list, rows: int = 5) -> None:
    """Section 6's figure: per clue, its top words by f, each unpicked word's
    prior and posterior chance of being called clear, the picks in order."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8})
    orders = []
    for _, _, start, f, _, _, picks in panels:
        order = list(np.argsort(-f)[:rows])
        order += [start.index(w) for w in picks if start.index(w) not in order]
        orders.append(sorted(order, key=lambda j: -f[j]))
    heights = [len(o) for o in orders]
    fig, axes = plt.subplots(len(panels), 1, figsize=(3.1, 0.26 * sum(heights) + 0.35 * len(panels) + 0.45),
                             gridspec_kw={"height_ratios": heights}, sharex=True)
    h = 0.36
    for ax, (title, view, start, f, prior, post, picks), order in zip(np.atleast_1d(axes), panels, orders):
        for r, j in enumerate(order):
            y, w = -r, start[j]
            ax.add_patch(plt.Rectangle((-0.40, y - 0.17), 0.035, 0.34, color=COLOR[view.role_of(w).name.lower()],
                                       clip_on=False))
            ax.text(-0.35, y, w.upper(), ha="left", va="center", fontsize=7.5)
            ax.text(-0.02, y, f"{f[j]:.2f}", ha="right", va="center", fontsize=6.5, color="#666666")
            if w in picks:
                ax.text(0.02, y, f"picked {['1st', '2nd', '3rd', '4th'][picks.index(w)]}", ha="left", va="center",
                        fontsize=7.5, style="italic", color="#444444")
                continue
            ax.barh(y + h / 2, prior[j], height=h, color="#BBBBBB", edgecolor="white", linewidth=0.5)
            ax.barh(y - h / 2, post[j], height=h, color="#444444", edgecolor="white", linewidth=0.5)
            if prior[j] >= 0.3:
                ax.text(prior[j] + 0.015, y + h / 2, f"{prior[j]:.2f}", va="center", fontsize=6.5, color="#666666")
                ax.text(post[j] + 0.015, y - h / 2, f"{post[j]:.2f}", va="center", fontsize=6.5, color="#222222")
        ax.set_title(title, loc="left", fontsize=8, style="italic", x=-0.40, pad=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(-len(order) + 0.45, 0.55)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes = np.atleast_1d(axes)
    axes[-1].legend(handles=[Patch(color="#BBBBBB", label="before the picks"),
                            Patch(color="#444444", label="after the picks")],
                   loc="upper right", frameon=False, fontsize=7, handlelength=1.2)
    axes[-1].set_xlabel("probability the guesser calls the word clear")
    fig.subplots_adjust(left=0.30, right=0.97, top=0.95, bottom=0.12, hspace=0.35)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"wrote {out}")


def draw_posterior(out: Path, t: dict, view, start: list[str], f, prior, post, picks: list[str], clear: set,
                   rows: int = 7) -> None:
    """Section 6's figure: the old clue's top words by f, each unpicked
    word's prior and posterior chance of being called clear, the picks
    marked in order."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8})
    order = [j for j in np.argsort(-f)][:rows]
    for w in picks:                              # every pick shown, even below the top rows
        j = start.index(w)
        if j not in order:
            order.append(j)
    order = sorted(order, key=lambda j: -f[j])
    fig, ax = plt.subplots(figsize=(3.1, 0.3 * len(order) + 0.55))
    h = 0.36
    for r, j in enumerate(order):
        y = -r
        w = start[j]
        role = view.role_of(w).name.lower()
        ax.add_patch(plt.Rectangle((-0.36, y - 0.17), 0.04, 0.34, color=COLOR[role], clip_on=False))
        ax.text(-0.3, y, w.upper(), ha="left", va="center", fontsize=7.5)
        if w in picks:
            n = picks.index(w) + 1
            ax.text(0.02, y, f"picked {['1st', '2nd', '3rd', '4th'][n - 1]}", ha="left", va="center",
                    fontsize=7.5, style="italic", color="#444444")
            continue
        ax.barh(y + h / 2, prior[j], height=h, color="#BBBBBB", edgecolor="white", linewidth=0.5)
        ax.barh(y - h / 2, post[j], height=h, color="#444444", edgecolor="white", linewidth=0.5)
        if prior[j] >= 0.3:
            ax.text(prior[j] + 0.015, y + h / 2, f"{prior[j]:.2f}", va="center", fontsize=6.5, color="#666666")
            ax.text(post[j] + 0.015, y - h / 2, f"{post[j]:.2f}", va="center", fontsize=6.5, color="#222222")
    ax.set_xlim(0, 1)
    ax.set_ylim(-len(order) + 0.45, 0.6)
    ax.set_yticks([])
    ax.set_xlabel("probability the guesser calls the word clear")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#BBBBBB", label="before the picks"), Patch(color="#444444", label="after the picks")],
              loc="upper right", frameon=False, fontsize=7, handlelength=1.2)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.97, bottom=0.62 / (0.3 * len(order) + 0.55))
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"wrote {out}: {t['clue']} {t['number']}, picks {picks}, guesser's clear words {sorted(clear)}")


# Section 6's small board: (word, role); the first five were guessed earlier.
HISTORY_BOARD = [("Mars", "own"), ("Jupiter", "own"), ("Mercury", "neutral"), ("Table", "opponent"),
                 ("Chair", "opponent"), ("Saturn", "own"), ("Whale", "own"), ("Shark", "own"), ("Comb", "own"),
                 ("Lock", "opponent"), ("Box", "opponent"), ("Lamp", "opponent"), ("Rope", "neutral"),
                 ("Card", "neutral"), ("Fence", "neutral"), ("Mail", "assassin")]
TEX_COLOR = {"own": "cnred", "opponent": "cnblue", "neutral": "cnneutral", "assassin": "cnassassin"}


def history_position(order: int) -> dict:
    """The position in probe_obvious_history.build()'s format, words in the
    order shown to the guesser (and drawn in the figure)."""
    import random
    roles = dict(HISTORY_BOARD)
    words = list(roles)
    random.Random(order).shuffle(words)
    past = [{"team": "A", "clue": "planets", "number": 3,
             "guesses": [["Mars", "own"], ["Jupiter", "own"], ["Mercury", "neutral"]]},
            {"team": "B", "clue": "furniture", "number": 2, "guesses": [["Table", "own"], ["Chair", "own"]]}]
    gone = {w for t in past for w, _ in t["guesses"]}
    left = [w for w in words if w not in gone]
    return {"team": "A", "clue": "ocean", "number": 2, "words": left, "all_words": words, "past": past,
            "roles": {w: roles[w] for w in left}, "gone": gone, "all_roles": roles}


def history(orders: int, tex: Path | None, order: int) -> None:
    import sys
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, str(ROOT / "scripts" / "data"))
    import probe_history_guesser as H
    import probe_history_rule as R
    from codenames.guessers.openai_compat import OpenAICompatGuesser

    low = OpenAICompatGuesser(H.MODEL, reasoning_effort="low")
    store = H.Store(STORE, "turn-v3-obvious-small")
    usage = {"calls": 0, "in": 0, "out": 0, "failed": 0, "length_stops": 0}
    pos = [history_position(o) for o in range(orders)]
    jobs = [(o, arm) for o in range(orders) for arm in ("history", "none")]

    def run(job):
        o, arm = job
        prompt = H.prompt_for(pos[o], arm)
        return job, R.ask(low, store, prompt, [{"role": "user", "content": prompt}], pos[o]["words"], 3, usage, False)

    with ThreadPoolExecutor(8) as ex:
        got = dict(ex.map(run, jobs))
    print(f"new calls {usage['calls']} (failed {usage['failed']}), tokens in {usage['in']} out {usage['out']}, "
          f"~${usage['in'] * 0.037e-6 + usage['out'] * 0.17e-6:.4f}")
    for arm in ("history", "none"):
        saturn = 0
        for o in range(orders):
            g = got[(o, arm)][0] if got[(o, arm)] else None
            saturn += bool(g) and "Saturn" in g
            print(f"  {arm:8s} order {o}: {g}")
        print(f"  {arm}: Saturn guessed in {saturn} of {orders}")
    if tex is None:
        return
    p = pos[order]
    rows = []
    for i, w in enumerate(p["all_words"]):
        style = "0.3/black!40" if w in p["gone"] else "1/black"
        rows.append(f"{w.upper()}/{TEX_COLOR[p['all_roles'][w]]}/{style}")
    body = ",\n    ".join(", ".join(rows[i:i + 4]) for i in range(0, 16, 4))
    answer = got[(order, "history")][0]
    tex.write_text(HISTORY_TEX.replace("@ITEMS@", body).replace("@ORDER@", str(order))
                   .replace("@ANSWER@", ", ".join(answer)))
    print(f"wrote {tex} (order {order}; gpt-oss with history: {answer})")


HISTORY_TEX = r"""% The board of the PLANETS / OCEAN example (fig:history-board), written by
% scripts/tools/thesis_examples.py history --tex (word order @ORDER@) in the
% CodenamesAI repo. 16 words; the five guessed before this turn are greyed out.
% We are red. gpt-oss, shown the game so far, guessed: @ANSWER@.
\definecolor{cnred}{RGB}{204,62,52}
\definecolor{cnblue}{RGB}{46,104,186}
\definecolor{cnneutral}{RGB}{222,201,158}
\definecolor{cnassassin}{RGB}{38,38,38}
\begin{figure}[t]
\centering
\begin{tikzpicture}[x=1.85cm, y=0.9cm]
\foreach \word/\cardcolor/\fade/\ink [count=\i from 0] in {
    @ITEMS@} {
  \pgfmathtruncatemacro{\col}{mod(\i,4)}
  \pgfmathtruncatemacro{\row}{\i/4}
  \fill[fill=\cardcolor, fill opacity=\fade, rounded corners=3pt] (\col-0.47,-\row-0.4) rectangle (\col+0.47,-\row+0.4);
  \draw[black!45, rounded corners=3pt, line width=0.4pt] (\col-0.47,-\row-0.4) rectangle (\col+0.47,-\row+0.4);
  \fill[white, rounded corners=1.5pt] (\col-0.42,-\row-0.27) rectangle (\col+0.42,-\row+0.03);
  \node[font=\scriptsize\sffamily\bfseries, text=\ink, inner sep=0pt] at (\col,-\row-0.12) {\word};
}
\end{tikzpicture}
\caption{Example board for experimenting with LLM behavior around game history; grayed-out words were previously guessed.}
\label{fig:history-board}
\end{figure}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gaussian")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--seed", type=int, default=33)
    gb = sub.add_parser("gbt")
    gb.add_argument("--seed", type=int, default=84)
    gb.add_argument("--turn", type=int, default=6)
    gb.add_argument("--seating", default="A=fresh_split_listener")
    gb.add_argument("--label", default=GBT_LABEL)
    sub.add_parser("r2")
    gs = sub.add_parser("gbt-scan")
    gs.add_argument("--min-rank", type=int, default=4)
    gs.add_argument("--limit", type=int, default=150)
    tr = sub.add_parser("tree")
    tr.add_argument("--seed", type=int, required=True)
    tr.add_argument("--turn", type=int, required=True)
    tr.add_argument("--clue", required=True)
    tr.add_argument("--number", type=int, required=True)
    tr.add_argument("--out", type=Path, help="draw the tree here (number 2 only)")
    tr.add_argument("--seating", default="A=gbt_win_value", help="the label's seating part, up to the first comma")
    sub.add_parser("lead")
    sc = sub.add_parser("scan")
    sc.add_argument("--out", type=Path, required=True)
    sc.add_argument("--limit", type=int, default=120)
    po = sub.add_parser("posterior")
    po.add_argument("--label", default=HISTORY_LABEL)
    po.add_argument("--min-prior", type=float, default=0.5)
    po.add_argument("--max-post", type=float, default=0.2)
    po.add_argument("--show", type=int, default=10)
    po.add_argument("--only-right", action="store_true", help="show only drops the guesser's answer agrees with")
    po.add_argument("--out", type=Path, help="draw the figure for --seed / --turn here")
    po.add_argument("--seed", type=int)
    po.add_argument("--turn", type=int)
    pt = sub.add_parser("playtest")
    pt.add_argument("--turns", type=int, nargs="+", default=[3, 2])
    pt.add_argument("--out", type=Path)
    hi = sub.add_parser("history")
    hi.add_argument("--orders", type=int, default=10)
    hi.add_argument("--tex", type=Path)
    hi.add_argument("--order", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "gaussian":
        gaussian(args.out, args.seed)
    elif args.cmd == "gbt":
        gbt(args.seed, args.turn, args.seating, args.label)
    elif args.cmd == "r2":
        r2()
    elif args.cmd == "gbt-scan":
        gbt_scan(args.min_rank, args.limit)
    elif args.cmd == "tree":
        tree(args.seed, args.turn, args.clue, args.number, args.seating, args.out)
    elif args.cmd == "lead":
        lead()
    elif args.cmd == "posterior":
        posterior(args.label, args.min_prior, args.max_post, args.show, args.only_right,
                  (args.out, args.seed, args.turn) if args.out else None)
    elif args.cmd == "playtest":
        playtest(args.turns, args.out)
    elif args.cmd == "history":
        history(args.orders, args.tex, args.order)
    else:
        scan(args.out, args.limit)


if __name__ == "__main__":
    main()
