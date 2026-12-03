"""Persistent SQLite-backed storage for real-money LLM eval runs (see
docs/log.md): API responses, so a crash or accidental rerun never re-pays
for an identical (model, clue, candidates, number) query, and full game
records (board layout + turn sequence), so a human can inspect exactly
what happened in a real run without replaying it -- see
scripts/tools/dump_game_records.py for the human-readable view.

Both live in the same on-disk file (default cache/llm_store.db,
gitignored like the rest of cache/) so the arena's multiprocessing
workers only need one WAL-mode SQLite connection each, rather than two
separate storage mechanisms to reason about. WAL mode is what makes
concurrent writers *across processes* (the CPU arena's workers) safe
without any extra locking here. Within one process, a single
sqlite3.Connection isn't safe to use from multiple threads at once (the
GPU-batched arena now plays many games' LLMGuesser calls concurrently on
a thread pool -- see two_team_gpu_arena.py) -- LLMResponseCache guards
that with its own lock.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from codenames.board import Role

if TYPE_CHECKING:
    # Deferred: codenames/guessers/llm.py (which depends on this module)
    # is imported by codenames/guessers/__init__.py, which codenames/game.py
    # itself imports -- a real import here would close that into a
    # circular import. `from __future__ import annotations` already makes
    # every annotation in this file a lazy string, so this is only ever
    # needed by type checkers.
    from codenames.game import TwoTeamGameResult

# Anchored to the repo, not the working directory: a relative path run from
# anywhere else would quietly start a second, empty store.
DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "cache" / "llm_store.db"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: callers that touch this connection from more
    # than one thread (LLMResponseCache, from LLMGuesser instances shared
    # across a GPU-batched arena's thread pool) are responsible for their
    # own locking around it -- see LLMResponseCache's `_lock`.
    conn = sqlite3.connect(db_path, timeout=30.0, check_same_thread=False)
    conn.execute("PRAGMA busy_timeout=30000")
    # Switching journal modes needs a brief exclusive lock, and SQLite
    # answers SQLITE_BUSY immediately for it rather than waiting out
    # busy_timeout the way it does for ordinary writes. With many worker
    # processes opening a fresh db at once (see
    # codenames/two_team_arena.py::run_two_team_matchup, which
    # deliberately oversubscribes workers), they collide. Reading the
    # current mode takes no exclusive lock, so ask first and only set it
    # when it isn't already WAL -- which makes this a no-op for every
    # worker after the first. Failure is survivable: WAL is a concurrency
    # optimization, and the default rollback journal is still correct.
    try:
        if (conn.execute("PRAGMA journal_mode").fetchone() or ("",))[0].lower() != "wal":
            conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.OperationalError:
        pass
    conn.execute(
        """CREATE TABLE IF NOT EXISTS responses (
            cache_key TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            clue TEXT NOT NULL,
            candidates TEXT NOT NULL,
            number INTEGER,
            ranking TEXT NOT NULL
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS game_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            seed INTEGER NOT NULL,
            label TEXT,
            spymaster_id TEXT,
            suite_id TEXT,
            board TEXT NOT NULL,
            turns TEXT NOT NULL,
            outcome TEXT NOT NULL,
            winner TEXT,
            total_reward TEXT NOT NULL
        )"""
    )
    # Migration for a db file created before spymaster_id/suite_id
    # existed (docs/iteration-architecture.md step 6) -- CREATE TABLE IF
    # NOT EXISTS above is a no-op against an already-existing table, so
    # an old cache/llm_store.db needs these columns added explicitly.
    existing_columns = {row[1] for row in conn.execute("PRAGMA table_info(game_records)").fetchall()}
    for column in ("spymaster_id", "suite_id"):
        if column not in existing_columns:
            conn.execute(f"ALTER TABLE game_records ADD COLUMN {column} TEXT")
    # Rows without both spymaster_id and suite_id (every pre-step-6 row,
    # and any caller still using `label` alone) are exempt from this --
    # SQLite treats NULL as distinct from every other value, including
    # another NULL, in a UNIQUE index, so they never collide with each
    # other regardless of duplicate seeds. Only rows with both keys set
    # are deduplicated -- exactly the (spymaster_id, suite_id, board_seed)
    # key docs/iteration-architecture.md step 6 asks for.
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_game_records_key ON game_records(spymaster_id, suite_id, seed)"
    )
    conn.commit()
    return conn


def board_by_role(board) -> dict[Role, list[str]]:
    """Snapshot a board's word layout by role -- must be called before any
    word is revealed (play mutates the same Board object in place)."""
    return {role: board.words_by_role(role) for role in (Role.OWN, Role.OPPONENT, Role.NEUTRAL, Role.ASSASSIN)}


class LLMResponseCache:
    """Write-through disk cache for LLMGuesser's API calls, keyed by the
    exact (model, clue, candidates, number) tuple -- the same key
    LLMGuesser's in-memory `_cache` already uses, just durable across
    process restarts and shared across the arena's worker processes."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self._conn = _connect(db_path)
        self._lock = threading.Lock()

    @staticmethod
    def _key(model: str, clue: str, candidates: tuple[str, ...], number: int | None) -> str:
        return json.dumps([model, clue, list(candidates), number], sort_keys=True)

    def get(self, model: str, clue: str, candidates: tuple[str, ...], number: int | None) -> list[str] | None:
        key = self._key(model, clue, candidates, number)
        with self._lock:
            row = self._conn.execute("SELECT ranking FROM responses WHERE cache_key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, model: str, clue: str, candidates: tuple[str, ...], number: int | None, ranking: list[str]) -> None:
        key = self._key(model, clue, candidates, number)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses (cache_key, model, clue, candidates, number, ranking) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (key, model, clue, json.dumps(list(candidates)), number, json.dumps(ranking)),
            )
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class SpymasterResponseCache:
    """Write-through cache for an LLM *spymaster's* answers
    (codenames/spymasters/llm_spymaster.py), in its own table so nothing
    that reads `responses` -- every one of those rows is a guesser ranking
    -- ever sees a clue. Keyed by (model, exact prompt): the prompt holds
    the whole board state, so a replayed position gets the clue it got
    before, the same consistency the guesser cache gives. The raw response
    and token usage are kept, so a clue can be audited and a run's cost is
    measured rather than estimated."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self._conn = _connect(db_path)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS spymaster_responses (
                cache_key TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                prompt TEXT NOT NULL,
                text TEXT NOT NULL,
                clue TEXT NOT NULL,
                number INTEGER NOT NULL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                attempts INTEGER
            )"""
        )
        self._conn.commit()
        self._lock = threading.Lock()

    @staticmethod
    def _key(model: str, prompt: str) -> str:
        import hashlib

        return hashlib.sha256(json.dumps([model, prompt]).encode()).hexdigest()

    def get(self, model: str, prompt: str) -> tuple[str, int] | None:
        with self._lock:
            row = self._conn.execute("SELECT clue, number FROM spymaster_responses WHERE cache_key = ?",
                                     (self._key(model, prompt),)).fetchone()
        return (row[0], int(row[1])) if row else None

    def put(self, model: str, prompt: str, text: str, clue: str, number: int,
            input_tokens: int, output_tokens: int, attempts: int) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO spymaster_responses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (self._key(model, prompt), model, prompt, text, clue, number,
                 input_tokens, output_tokens, attempts),
            )
            self._conn.commit()


class GameRecordStore:
    """Durable, human-inspectable record of a real two-team game: the
    board layout by role (captured before any reveals, from team A's
    perspective -- Role.OWN is A's words, Role.OPPONENT is B's) and the
    full turn-by-turn sequence. Written once per game, so a run's
    transcripts survive after the process exits and never need to be
    replayed (re-paying for API calls) to inspect."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self._conn = _connect(db_path)

    def add_game(
        self,
        by_role: dict[Role, list[str]],
        result: TwoTeamGameResult,
        label: str = "",
        spymaster_id: str | None = None,
        suite_id: str | None = None,
    ) -> None:
        """`spymaster_id`/`suite_id` (docs/iteration-architecture.md step
        6): when both are given, this row is keyed by
        (spymaster_id, suite_id, result.seed) -- INSERT OR REPLACE means
        re-running an already-recorded (spymaster, suite, board) game
        overwrites its old row instead of duplicating it, which is what
        makes a rerun idempotent. `label` alone (the pre-step-6 calling
        convention, still used by scripts/pipeline/run_two_team_arena.py-style
        training diagnostics) never collides with anything -- see
        `_connect`'s note on NULL uniqueness -- so existing callers that
        don't pass these two keep appending exactly as before."""
        board_json = json.dumps({role.value: words for role, words in by_role.items()})
        turns_json = json.dumps(
            [
                {
                    "team": tt.team,
                    "clue": tt.turn.clue,
                    "number": tt.turn.number,
                    "guesses": [[w, role.value] for w, role in tt.turn.guesses],
                    "ended_reason": tt.turn.ended_reason,
                    # Slip-recovering guessers only (codenames/game.py), so
                    # every other record keeps its old shape.
                    **({"slips": tt.turn.slips} if getattr(tt.turn, "slips", None) else {}),
                    **({"plus_one": tt.turn.plus_one} if getattr(tt.turn, "plus_one", None) else {}),
                    **({"remembered": tt.turn.remembered} if getattr(tt.turn, "remembered", None) else {}),
                    **({"banked": list(tt.turn.banked)} if getattr(tt.turn, "banked", None) else {}),
                }
                for tt in result.turns
            ]
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO game_records "
            "(seed, label, spymaster_id, suite_id, board, turns, outcome, winner, total_reward) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                result.seed,
                label,
                spymaster_id,
                suite_id,
                board_json,
                turns_json,
                result.outcome,
                result.winner,
                json.dumps(result.total_reward),
            ),
        )
        self._conn.commit()

    def all_games(self, label: str | None = None) -> list[sqlite3.Row]:
        self._conn.row_factory = sqlite3.Row
        if label is None:
            rows = self._conn.execute("SELECT * FROM game_records ORDER BY id").fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM game_records WHERE label = ? ORDER BY id", (label,)).fetchall()
        self._conn.row_factory = None
        return rows

    def recorded_seeds(self, spymaster_id: str, suite_id: str) -> set[int]:
        """Which board seeds already have a game recorded for this exact
        (spymaster, suite) pair -- what an eval runner filters
        `suite.board_seeds` against so a rerun (or a suite extended with
        more seeds) only plays the boards that are actually missing."""
        rows = self._conn.execute(
            "SELECT seed FROM game_records WHERE spymaster_id = ? AND suite_id = ?",
            (spymaster_id, suite_id),
        ).fetchall()
        return {row[0] for row in rows}

    def games_for_suite(self, spymaster_id: str, suite_id: str) -> list[sqlite3.Row]:
        """Every recorded game for this (spymaster, suite) pair, old and
        newly-played alike -- what an eval runner aggregates stats over
        after topping up any missing boards."""
        self._conn.row_factory = sqlite3.Row
        rows = self._conn.execute(
            "SELECT * FROM game_records WHERE spymaster_id = ? AND suite_id = ? ORDER BY id",
            (spymaster_id, suite_id),
        ).fetchall()
        self._conn.row_factory = None
        return rows

    def close(self) -> None:
        self._conn.close()
