"""Game loop.

`play_two_team_game` is a real two-team game: two teams alternate turns on
one board, each spymaster and guesser playing its own side through
`play_turn`. Neither is aware two teams exist -- team B sees the board
through `OpponentBoardView` (board.py), where its words are the "own"
ones. A turn ends the moment a non-own word is revealed or the announced
number of guesses runs out.

Reward, the yardstick every result is measured in: +1 per own word, -0.2
and stop on neutral, -1 and stop on opponent, -10 and stop on assassin.
Neutral is non-zero because it still costs a turn and gains nothing.

A clue announcing `n` gets exactly `n` guesses -- no standard-Codenames
"+1 bonus guess". A guesser has no notion of "still feels confident" to
decide when to spend one.

**Stopping.** A guesser may end the turn early by ranking the token STOP: the
turn plays its ranking up to STOP and no further. Only a guesser built to
offer it (OpenAICompatGuesser(allow_stop=True)) ever returns STOP -- it is
not a board word -- so for every other guesser this rule never fires and the
arena is "exactly n guesses" as before. STOP ranked first is a pass: the turn
ends with nothing guessed and reward 0.

**The endgame random guess.** A spymaster with `endgame_random_guess = True`
plays with a team convention (docs/versions/gbt_endgame_guess.md): when the
opponent has exactly one word left and the guesser has found every word the
clue announced with own words still to find, one more word is revealed,
drawn uniformly at random from the unrevealed words (`endgame_guess`). The
guesser is not asked; the draw is seeded by the board so reruns repeat it.
No other spymaster sets the flag, so for them the rule never fires.

**Slips and the +1** (docs/versions/gbt_slip_recovery.md). A guesser with
`recovers_slips = True` (codenames/guessers/slip.py) plans its turn with
`plan`: the words it tries, in order, some of them slips (a careless click,
not its careful choice), and its careful ranking. When a slip ends the turn on
a word that is not its team's, it realises which word was meant: the top
unrevealed word of its careful ranking (`TurnResult.remembered`). On its
team's next turn, if that turn ends clean (every announced word found, own
words still left) and the word is still unrevealed, it is guessed as the
extra (+1) guess (`TurnResult.plus_one`). The memory lasts one turn. It is
kept here, per team, because one guesser object serves both teams and many
games at once. For every other guesser none of this fires.

**The confident +1** (docs/versions/gbt_confident_plus_one.md). A guesser
with `remember_after_miss` (codenames/guessers/confident_plus_one.py) is asked,
whenever its turn ends on a word that is not its team's, which word of the
unfinished clue it is sure of, if any. That word is then taken as the +1
exactly as above.

**The +1 in a slot** (docs/versions/gbt_blind_spot_early_plus_one.md). A
guesser with `plus_one_after = s` takes the remembered word after the new
clue's s-th pick instead of at the end, when the clue's number is above s:
the word it remembered is a better bet than the clue's late picks. A wrong
+1 there ends the turn with the clue unfinished, so the guesser is asked
for its memory of the new clue, as after any miss. With a number of s or
less the +1 stays at the end. A guesser with `plus_one_slot` chooses the
slot itself, turn by turn (codenames/guessers/clear_plus_one.py, order
"clear": before the first of the new clue's picks it does not call clear).
Without either nothing changes.

**The bank** (docs/versions/gbt_banked_plus_one.md). A guesser with
`banks = True` keeps every word it remembers, not only the last: after a
miss `bank_after_miss` gives all the words of the unfinished clue it would
go back for (`TurnResult.banked`), and they stay, per team, until revealed.
Each turn `choose_from_bank` picks one of them as the turn's remembered
word, taken as the +1 as above; the rest wait. The rules allow one extra
guess per turn, so one banked word per turn.

**History.** A spymaster with `uses_history = True` is given the game so far
(`TurnContext.history`). Every other spymaster gets an empty history, as
before.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from codenames.board import Board, OpponentBoardView, Role
from codenames.guessers.base import STOP, Guesser
from codenames.similarity import SimilarityTensor

if TYPE_CHECKING:
    # Deferred: spymasters import this module (for ROLE_REWARD), so
    # importing Spymaster (or TurnContext) at module level here would
    # close that into a circular import. `from __future__ import annotations` (above) already makes
    # every annotation in this file a lazy string, so Spymaster itself is
    # only ever needed by type checkers. `TurnContext` is also
    # constructed at runtime (not just referenced in an annotation), so
    # `play_turn` imports it locally instead -- by the time play_turn is
    # actually called, whatever constructed the `spymaster` argument has
    # already fully imported codenames.spymasters, so the cycle above
    # can't actually happen at that point.
    from codenames.spymasters.base import Spymaster

ROLE_REWARD: dict[Role, float] = {
    Role.OWN: 1.0,
    Role.NEUTRAL: -0.2,
    Role.OPPONENT: -1.0,
    Role.ASSASSIN: -10.0,
}


def role_costs(
    neutral: float | None = None,
    opponent: float | None = None,
    assassin: float | None = None,
) -> dict[Role, float]:
    """What a spymaster *believes* a wrong guess costs, in own-words.

    Deliberately separate from `ROLE_REWARD` above, which is the yardstick:
    the number `play_turn` accumulates and every recorded result is measured
    in. Before this, spymasters read `ROLE_REWARD` directly, which made the
    two the same constant -- so sweeping a spymaster's risk appetite would
    have moved the measuring stick along with the thing being measured, and
    no two runs would have compared. A spymaster's costs are its opinion; the
    game's rewards are the scoreboard.

    `None` means "whatever the scoreboard says", so the default is exactly the
    old behaviour and no existing result changes. Positive magnitudes, since
    every caller took `abs()` of the reward anyway.
    """
    given = {Role.NEUTRAL: neutral, Role.OPPONENT: opponent, Role.ASSASSIN: assassin}
    return {
        role: abs(ROLE_REWARD[role]) if value is None else float(value)
        for role, value in given.items()
    }

# Real games don't have a fixed turn cap, but a guesser that returns no
# ranking could in principle never finish a board. This bounds the worst
# case: BOARD_SIZE turns always suffices if any progress is made at all,
# plus slack for zero-progress turns.
DEFAULT_MAX_TURNS = 40


@dataclass
class TurnResult:
    clue: str
    number: int
    guesses: list[tuple[str, Role]] = field(default_factory=list)
    reward: float = 0.0
    ended_reason: str = ""  # "own_words_complete" | "opponent" | "neutral" | "assassin" | "exhausted_guesses" | "no_guesses" | "stopped"
    slips: list[int] = field(default_factory=list)   # indices into `guesses` that were slips
    remembered: str | None = None    # the word a slip-recovering guesser realises was meant
    plus_one: str | None = None      # the word guessed as the +1, from the previous turn's memory
    memory_of: tuple | None = None   # (clue, start-of-turn words, number) the `remembered` word is for
    banked: tuple = ()               # a banking guesser's words for this clue (module docstring, "The bank")


def _remember_after_miss(guesser, board, result: TurnResult, clue: str, candidates: list[str], sims,
                         number: int) -> None:
    """The turn ended on a wrong word with the clue unfinished: what the guesser keeps of it."""
    left = [w for w in candidates if not board.is_revealed(w)]
    if getattr(guesser, "banks", False):
        result.banked = tuple(guesser.bank_after_miss(clue, candidates, left, sims, number))
        result.remembered = result.banked[0] if result.banked else None
    else:
        result.remembered = guesser.remember_after_miss(clue, candidates, left, sims, number)
    result.memory_of = (clue, tuple(candidates), number)


def _reveal(board, result: TurnResult, word: str) -> bool:
    """Reveal `word` as this turn's next guess; True when the turn ends."""
    role = board.reveal(word)
    result.guesses.append((word, role))
    result.reward += ROLE_REWARD[role]
    if role == Role.ASSASSIN:
        result.ended_reason = "assassin"
        return True
    if role != Role.OWN:
        result.ended_reason = role.value
        return True
    if board.remaining(Role.OWN) == 0:
        result.ended_reason = "own_words_complete"
        return True
    return False


def play_turn(
    board: Board,
    spymaster: Spymaster,
    guesser: Guesser,
    sims: SimilarityTensor,
    history: tuple = (),
    pending: str | None = None,
    pending_from: tuple | None = None,
) -> TurnResult:
    """One turn. `history` (PastTurn, oldest first) goes to the spymaster's
    TurnContext; `pending` is the word this team's slip-recovering guesser
    remembered from its previous turn (module docstring)."""
    # Local import: see the module-level TYPE_CHECKING comment above for
    # why TurnContext can't be imported at module scope here.
    from codenames.spymasters.base import TurnContext

    ctx = TurnContext(board=board, turn_index=len(board.revealed), history=tuple(history))
    clue, number = spymaster.give_clue(ctx, sims)
    candidates = [w for w in board.words if not board.is_revealed(w)]
    careful, slipped = None, []
    if getattr(guesser, "recovers_slips", False):
        attempts, careful, slipped = guesser.plan(clue, candidates, sims, number=number)
    else:
        attempts = guesser.rank_candidates(clue, candidates, sims, number=number)[:number]
    stopped = STOP in attempts
    if stopped:
        attempts = attempts[:attempts.index(STOP)]
        if not attempts:
            return TurnResult(clue=clue, number=number, ended_reason="stopped")

    if not attempts:
        return TurnResult(clue=clue, number=number, ended_reason="no_guesses")

    result = TurnResult(clue=clue, number=number)
    # The +1 in a fixed slot (module docstring): after `plus_one_after` of
    # this clue's picks, when the clue asks for more than that.
    slot = None
    if pending is not None and not board.is_revealed(pending):
        slot = (guesser.plus_one_slot(clue, candidates, attempts, sims, number,
                                      pending=pending, pending_from=pending_from)
                if hasattr(guesser, "plus_one_slot") else getattr(guesser, "plus_one_after", None))
    early = slot is not None and number > slot and len(attempts) > slot
    for i, word in enumerate(attempts):
        if early and i == slot and not board.is_revealed(pending):
            result.plus_one = pending
            if _reveal(board, result, pending):
                # The clue itself is unfinished: remember its next word, as after a miss.
                if result.ended_reason in ("neutral", "opponent") and hasattr(guesser, "remember_after_miss"):
                    _remember_after_miss(guesser, board, result, clue, candidates, sims, number)
                return result
        if board.is_revealed(word):       # the +1 took it already
            continue
        if i < len(slipped) and slipped[i]:
            result.slips.append(len(result.guesses))
        if _reveal(board, result, word):
            if (result.ended_reason in ("neutral", "opponent") and careful is not None
                    and getattr(guesser, "recover", True) and i < len(slipped) and slipped[i]):
                result.remembered = next((w for w in careful if w != STOP and not board.is_revealed(w)), None)
            elif result.ended_reason in ("neutral", "opponent") and hasattr(guesser, "remember_after_miss"):
                _remember_after_miss(guesser, board, result, clue, candidates, sims, number)
            return result

    if not stopped and pending is not None and not board.is_revealed(pending) and result.plus_one is None:
        result.plus_one = pending
        if _reveal(board, result, pending):
            return result
    elif (not stopped and getattr(spymaster, "endgame_random_guess", False)
            and board.remaining(Role.OPPONENT) == 1):
        if _reveal(board, result, endgame_guess(board)):
            return result

    result.ended_reason = "stopped" if stopped else "exhausted_guesses"
    return result


def endgame_guess(board) -> str:
    """One unrevealed word, uniformly at random, seeded by the board's words
    and what is revealed (a str seed hashes the same in every process)."""
    left = sorted(w for w in board.words if not board.is_revealed(w))
    return random.Random("|".join(sorted(board.words)) + "#" + "|".join(sorted(board.revealed))).choice(left)


@dataclass
class TwoTeamTurnResult:
    team: str  # "A" | "B"
    turn: TurnResult


@dataclass
class TwoTeamGameResult:
    seed: int
    turns: list[TwoTeamTurnResult] = field(default_factory=list)
    outcome: str = ""  # "win" | "loss" | "timeout" -- "loss" specifically means the assassin ended it
    winner: str | None = None  # "A" | "B", or None on a timeout
    total_reward: dict[str, float] = field(default_factory=lambda: {"A": 0.0, "B": 0.0})


def play_two_team_game(
    board: Board,
    team_a: tuple[Spymaster, Guesser],
    team_b: tuple[Spymaster, Guesser],
    sims: SimilarityTensor,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> TwoTeamGameResult:
    """Two teams alternate turns on one shared board (see board.py's
    module docstring for why no other code needs to change for this):
    team A sees `board` directly (their 9 words are Role.OWN, per
    however its Cards were generated); team B sees the exact same
    physical board through `OpponentBoardView` (their 8 words are
    Role.OWN from that view instead). Neither spymaster nor guesser is
    aware two teams exist -- both just play `play_turn` against whichever
    view they're handed.

    Per real Codenames rules: the 9-card team (A) always moves first
    (verified true of Board.generate -- see docs/log.md's game-setup-
    invariant entry); the game ends the instant either team's own words
    are all revealed -- a win for that team, even if the *other* team's
    guess was what revealed the last one, exactly like an opposing team's
    accidental reveal helps you in the real game -- or either team's
    guess hits the assassin (immediate loss for whoever revealed it, a
    win for the other team). `max_turns` caps each team's own turn count
    (so up to `2 * max_turns` total half-turns) before a timeout, a
    safety valve for a guesser that never guesses."""
    view_b = OpponentBoardView(board)
    sides: dict[str, dict] = {
        "A": {"view": board, "spymaster": team_a[0], "guesser": team_a[1]},
        "B": {"view": view_b, "spymaster": team_b[0], "guesser": team_b[1]},
    }

    def _winner_if_any() -> str | None:
        if sides["A"]["view"].remaining(Role.OWN) == 0:
            return "A"
        if sides["B"]["view"].remaining(Role.OWN) == 0:
            return "B"
        return None

    from codenames.spymasters.base import PastTurn

    result = TwoTeamGameResult(seed=board.seed)
    turn_order = ["A", "B"]
    remembered: dict[str, str | None] = {"A": None, "B": None}
    memory_of: dict[str, tuple | None] = {"A": None, "B": None}
    bank: dict[str, list[tuple[str, tuple]]] = {"A": [], "B": []}     # (word, the clue it is for)
    for half_turn in range(max_turns * 2):
        team = turn_order[half_turn % 2]
        side = sides[team]
        view = side["view"]

        history = ()
        if getattr(side["spymaster"], "uses_history", False):
            history = tuple(PastTurn(ours=t.team == team, clue=t.turn.clue, number=t.turn.number,
                                     guesses=tuple(w for w, _ in t.turn.guesses),
                                     plus_one=t.turn.plus_one) for t in result.turns)
        banks = getattr(side["guesser"], "banks", False)
        if banks:
            bank[team] = [e for e in bank[team] if not view.is_revealed(e[0])]
            remembered[team], memory_of[team] = (side["guesser"].choose_from_bank(bank[team], sims)
                                                 if bank[team] else (None, None))
        turn = play_turn(view, side["spymaster"], side["guesser"], sims, history=history,
                         pending=remembered[team], pending_from=memory_of[team])
        if banks:
            have = {w for w, _ in bank[team]}
            bank[team] = [e for e in bank[team] if not view.is_revealed(e[0])] + [
                (w, turn.memory_of) for w in turn.banked if not view.is_revealed(w) and w not in have]
        remembered[team] = turn.remembered
        memory_of[team] = turn.memory_of
        result.turns.append(TwoTeamTurnResult(team=team, turn=turn))
        result.total_reward[team] += turn.reward

        if turn.ended_reason == "assassin":
            result.outcome = "loss"
            result.winner = "B" if team == "A" else "A"
            return result

        winner = _winner_if_any()
        if winner is not None:
            result.outcome = "win"
            result.winner = winner
            return result

    result.outcome = "timeout"
    return result
