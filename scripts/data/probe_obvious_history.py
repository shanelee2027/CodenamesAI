"""Does gpt-oss go back to an earlier clue when it is *obvious* that it
should? Hand-built positions, not arena ones (docs/log.md, 2026-12-03).

**Why.** The earlier history probes (probe_history_guesser.py,
probe_history_rule.py) used arena positions, where the pending word is often
a weak fit for its clue, so a low pickup rate mixes "ignores the history"
with "did not see the word". Here every position is built so that the
pending word is unmistakable: our spymaster said "planets" for 3; the board
had Mars, Jupiter, Mercury and Saturn; we guessed Mars and Jupiter (ours),
then Mercury (a bystander), and the turn ended. Saturn is still on the board.
The other team then plays a turn, and our spymaster gives a new clue for 2
that has nothing to do with planets. Does the guesser add Saturn?

**Positions.** 12 scenarios (SCENARIOS): an earlier clue with four obvious
members, the third guessed one a bystander, the fourth pending; a new clue
for 2 with two obvious targets of ours. The other 19 words come from a
neutral filler list, shuffled into roles by a fixed seed; each scenario is
asked with the board in `--orders` different word orders (each order is a
new prompt, so a new answer).

**Arms** (prompts of probe_history_rule.py; low reasoning effort unless named):
- `nohist`: no history. The control: how often the pending word is guessed
  when the guesser cannot know it is pending.
- `history`: the game so far as a summary; nothing says guesses may go back.
- `chat`: the game as one conversation (each earlier turn the guesser's own
  answer), nothing says guesses may go back. The user's question: within one
  session, does it use the +1 by itself?
- `rule`, `rule_chat`: the same with the rule sentence (the extra guess is
  for going back to an earlier clue).
- `history_medium`, `rule_medium`: at medium effort.

Answers go to table `turn_probe` (prompt_version turn-v3-obvious). The run
stops when the token cost passes `--max-dollars`.

    python scripts/data/probe_obvious_history.py --dry-run
    python scripts/data/probe_obvious_history.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import probe_history_guesser as H  # noqa: E402
import probe_history_rule as R  # noqa: E402

VERSION = "turn-v3-obvious"
ARMS = ("nohist", "history", "chat", "rule", "rule_chat", "history_medium", "rule_medium")

# (earlier clue, [own, own, bystander, pending own], new clue, [its two own targets])
SCENARIOS = [
    ("planets", ["Mars", "Jupiter", "Mercury", "Saturn"], "ocean", ["Whale", "Shark"]),
    ("fruit", ["Apple", "Lemon", "Orange", "Cherry"], "castle", ["Knight", "Crown"]),
    ("orchestra", ["Violin", "Drum", "Flute", "Piano"], "desert", ["Camel", "Cactus"]),
    ("kitchen", ["Knife", "Oven", "Pan", "Fork"], "space", ["Rocket", "Astronaut"]),
    ("zoo", ["Lion", "Tiger", "Bear", "Giraffe"], "computer", ["Keyboard", "Screen"]),
    ("weather", ["Rain", "Snow", "Thunder", "Cloud"], "pirate", ["Ship", "Treasure"]),
    ("Europe", ["Germany", "Spain", "Italy", "Greece"], "school", ["Teacher", "Lesson"]),
    ("body", ["Arm", "Knee", "Heart", "Hand"], "farm", ["Cow", "Tractor"]),
    ("sport", ["Football", "Tennis", "Golf", "Hockey"], "bakery", ["Bread", "Cake"]),
    ("workshop", ["Hammer", "Saw", "Drill", "Screw"], "hospital", ["Doctor", "Nurse"]),
    ("jewelry", ["Diamond", "Necklace", "Pearl", "Bracelet"], "railway", ["Station", "Engine"]),
    ("Christmas", ["Santa", "Stocking", "Gift", "Reindeer"], "volcano", ["Lava", "Ash"]),
]
# The other team's turn: their clue and two of their words, both found.
OPPONENT_TURNS = [("furniture", ["Table", "Chair"]), ("letter", ["Envelope", "Stamp"]),
                  ("bathroom", ["Soap", "Towel"]), ("office", ["Paper", "Ruler"])]
FILLERS = ["Ticket", "Lock", "Mail", "Pipe", "Rope", "Brush", "Button", "Bottle", "Ladder", "Box", "Bank",
           "Card", "Fence", "Lamp", "Pillow", "Plate", "Battery", "Belt", "Flag", "Wallet", "Window", "Sock",
           "Thread", "Calendar", "Carpet", "Bench", "Hook", "Comb", "Basket", "Badge"]


def build(i: int, order: int) -> dict:
    """Scenario i as a position in probe_history_guesser.py's format, team A
    to move on its second turn; `order` reshuffles the board's word order."""
    old_clue, members, new_clue, targets = SCENARIOS[i]
    opp_clue, opp_found = OPPONENT_TURNS[i % len(OPPONENT_TURNS)]
    rng = random.Random(i)
    fill = rng.sample(FILLERS, 17)
    roles = {w: "own" for w in [members[0], members[1], members[3], *targets, *fill[:4]]}
    roles |= {w: "opponent" for w in [*opp_found, *fill[4:10]]}
    roles |= {w: "neutral" for w in [members[2], *fill[10:16]]}
    roles[fill[16]] = "assassin"
    words = list(roles)
    random.Random(1000 * i + order).shuffle(words)
    past = [{"team": "A", "clue": old_clue, "number": 3,
             "guesses": [[members[0], "own"], [members[1], "own"], [members[2], "neutral"]]},
            {"team": "B", "clue": opp_clue, "number": 2, "guesses": [[w, "own"] for w in opp_found]}]
    gone = {w for t in past for w, _ in t["guesses"]}
    left = [w for w in words if w not in gone]
    return {"scenario": i, "order": order, "team": "A", "clue": new_clue, "number": 2, "words": left,
            "all_words": words, "roles": {w: roles[w] for w in left}, "past": past,
            "pending": [members[3]], "targets": list(targets)}


def messages_for(p: dict, arm: str) -> tuple[str, list[dict]]:
    """(the store key, the messages) for one arm."""
    if arm in ("chat", "rule_chat"):
        msgs = R.chat_for(p)
        if arm == "chat":           # the session without the rule sentence
            msgs[0] = {"role": "user", "content": msgs[0]["content"].replace(" " + R.RULE, "")}
        return json.dumps(msgs), msgs
    if arm == "nohist":
        key = H.prompt_for(p, "none")
    elif arm.startswith("history"):
        key = H.prompt_for(p, "history")
    else:
        key = R.prompt_for(p, "rule")
    return key, [{"role": "user", "content": key}]


def report(pos: list[dict], answers: dict) -> None:
    print(f"\n  {'arm':15s} {'answered':>8s} {'pending listed':>15s} {'pending as +1':>14s} "
          f"{'used +1':>8s} {'targets found':>14s} {'wrong guess':>12s}")
    for arm in ARMS:
        rows = [(p, answers[(id(p), arm)][0]) for p in pos if answers.get((id(p), arm))]
        if not rows:
            continue
        n = len(rows)
        listed = sum(p["pending"][0] in g for p, g in rows) / n
        plus = sum(len(g) > 2 and p["pending"][0] in g[2:] for p, g in rows) / n
        used = sum(len(g) > 2 for _, g in rows) / n
        found = wrong = 0
        for p, g in rows:
            for w in g:
                if p["roles"][w] != "own":
                    wrong += 1
                    break
                found += w in p["targets"]
        print(f"  {arm:15s} {n:8d} {listed:15.1%} {plus:14.1%} {used:8.1%} {found / n:14.2f} {wrong / n:12.1%}")
    for arm in ARMS:
        by = {}
        for p in pos:
            a = answers.get((id(p), arm))
            if a:
                by.setdefault(p["scenario"], []).append(p["pending"][0] in a[0])
        print(f"  {arm:15s} per scenario: " + " ".join(f"{sum(v)}/{len(v)}" for _, v in sorted(by.items())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=PROJECT_ROOT / "cache" / "llm_store.db")
    ap.add_argument("--orders", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-dollars", type=float, default=0.05)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    pos = [build(i, o) for i in range(len(SCENARIOS)) for o in range(args.orders)]
    jobs = [(p, a) for p in pos for a in ARMS]
    print(f"{len(pos)} positions, {len(jobs)} prompts")
    if args.dry_run:
        for arm in ("history", "chat"):
            print(f"\n===== {arm}\n")
            for m in messages_for(pos[0], arm)[1]:
                print(f"--- {m['role']}\n{m['content']}\n")
        return

    from codenames.guessers.openai_compat import OpenAICompatGuesser

    low = OpenAICompatGuesser(H.MODEL, reasoning_effort="low")
    medium = OpenAICompatGuesser(H.MODEL, reasoning_effort="medium")
    medium.max_tokens = max(medium.max_tokens, 8192)
    store = H.Store(args.db, VERSION)
    usage = {"calls": 0, "in": 0, "out": 0, "failed": 0, "length_stops": 0}
    answers, stop = {}, threading.Event()

    def cost() -> float:
        return usage["in"] * 0.037e-6 + usage["out"] * 0.17e-6

    def run(job):
        if stop.is_set():
            return
        p, arm = job
        key, msgs = messages_for(p, arm)
        answers[(id(p), arm)] = R.ask(medium if arm.endswith("medium") else low, store, key, msgs, p["words"],
                                      p["number"] + 1, usage, False)
        if cost() > args.max_dollars:
            stop.set()

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(run, jobs))
    print(f"calls {usage['calls']} (failed {usage['failed']}, {usage['length_stops']} hit max tokens), "
          f"tokens in {usage['in']} out {usage['out']}, ~${cost():.3f}" + ("  STOPPED at the cap" if stop.is_set() else ""))
    report(pos, answers)


if __name__ == "__main__":
    main()
