"""An external, independent listener -- for evaluation, never training
(see docs/log.md). Every other guesser in the pool was handcrafted
specifically to be a training target: the spymaster learns to please
exactly the listeners it's shown. That makes a high self-play score
ambiguous -- it could mean "this spymaster is genuinely good," or it
could just mean "this spymaster and this guesser happen to share the
same blind spots." A real LLM was never part of that training loop, so
scoring against it breaks the coupling: it's the closest cheap proxy
this project has for "would an actual human guess this."

Deliberately NOT used anywhere a model is tuned or diagnosed -- see
docs/iteration-architecture.md's "two roles for guessers": training
against the LLM would fit the model to one specific listener and
collapse the train/eval distinction. This is wired into evaluation the same way any other guesser
is (codenames/two_team_arena.py, scripts/pipeline/run_two_team_arena.py), just
never into training_pool()'s sampling.

One call per (clue, candidate_words, number) triple, not one call per
candidate word -- the model ranks the whole remaining board at once, the
same shape of question a real guesser answers each turn. Responses are
cached per exact (clue, candidates, number) key: this keeps repeated
calls for the same inputs both cheap (no redundant spend) and consistent
with every other guesser's "re-scoring the same input reproduces the
same answer" property, which codenames/guessers/base.py's backlog
mechanism depends on (see codenames/guessers/noisy.py's docstring for
why that property matters) -- real LLM sampling isn't perfectly
deterministic even at temperature 0, so without this cache reusing an
LLMGuesser inside HistoryAwareGuesser would reintroduce that exact bug.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from codenames.guessers.base import Guesser
from codenames.llm_store import LLMResponseCache
from codenames.similarity import SimilarityTensor

DEFAULT_MODEL = "claude-haiku-4-5"

# Attempts per ranking before LLMGuesser gives up and raises, as
# OpenAICompatGuesser does. An unusable answer is never stored: it used to be
# backfilled in board order and cached as if it were the model's ranking
# (docs/log.md, "Unparsed LLM rankings are stored as board order").
ATTEMPTS = 3


def json_array(text: str, candidate_words: list[str]) -> list:
    """The answer array in a response: the LAST JSON array that parses and
    names at least one candidate word.

    Models sometimes correct themselves ("Wait, 'Turkey' isn't in the list.
    Corrected answer: [...]") or reason in the visible text before the array.
    A greedy first-[-to-last-] match spans several arrays and fails to parse,
    which discarded the whole answer. Shared by both LLM guessers so what is
    parsed and what is counted as named cannot disagree.

    Words are matched ignoring case and returned in the board's spelling.
    The online bank capitalizes its words ("Blind"), and gpt-oss sometimes
    answers a whole board in lower case; matching exactly rejected those
    answers on every retry and discarded the board (docs/log.md, 2026-11-11)."""
    canonical = {w.casefold(): w for w in candidate_words}
    for chunk in reversed(re.findall(r"\[[^\[\]]*\]", text)):
        try:
            raw = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if not isinstance(raw, list):
            continue
        raw = [canonical.get(w.strip().casefold(), w) if isinstance(w, str) else w for w in raw]
        if any(isinstance(w, str) and w in canonical.values() for w in raw):
            return raw
    return []


def required_named(total: int, number: int | None, min_coverage: float = 0.8) -> int:
    """How many candidate words a usable answer must name: enough to cover
    what a turn reads off the top (number + 2, at least 3), or `min_coverage`
    of the board when a full ranking is wanted. Same rule as
    OpenAICompatGuesser._reject."""
    import math

    if number is not None:
        return min(total, max(number + 2, 3))
    return math.ceil(min_coverage * total)

_PROMPT_TEMPLATE = """You are playing the guesser role in the board game Codenames. Your \
spymaster gave the clue "{clue}"{count_note}. Here are the words still available to guess:

{words}

Rank ALL of the words above by how likely you would guess them for this clue, most \
likely first. Respond with ONLY a JSON array of the words as strings, e.g. \
["word1", "word2", ...] -- no other text. Every word listed above must appear exactly \
once in your answer."""


class LLMGuesser(Guesser):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 2048,
        client=None,
        cache_path: str | Path | None = None,
        effort: str | None = None,
    ):
        """`effort` (low/medium/high/xhigh/max) is the cost-vs-thoroughness
        knob on current models, passed as `output_config={"effort": ...}`.

        It is opt-in per model rather than a default because the API
        surface genuinely differs: Claude Opus 5 runs adaptive thinking by
        default and takes `effort`, while the older Haiku 4.5 that
        `DEFAULT_MODEL` still points at *rejects* `effort` outright. Sending
        it unconditionally would break the default guesser.

        Setting `effort` also switches this guesser off the explicit
        `thinking={"type": "disabled"}` path (see `_query`). On Opus 5,
        disabling thinking is the discouraged way to cut cost -- it can leak
        `<thinking>` tags into the visible response -- and lowering effort
        with thinking left on achieves the same saving without that failure
        mode."""
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        # Constructed lazily (not at __init__ time) so importing/building a
        # guesser pool that includes this one doesn't require an API key
        # unless it's actually used -- e.g. tests that inject a fake
        # `client` never touch the real SDK at all.
        self._client = client
        self._cache: dict[tuple[str, tuple[str, ...], int | None], list[str]] = {}
        # Disk-backed, so a query already paid for in a past run (or by a
        # sibling worker process in this one) is never re-billed -- see
        # codenames/llm_store.py. Opt-in via cache_path: off by default so
        # tests with a fake client never touch the filesystem.
        self._disk_cache = LLMResponseCache(Path(cache_path)) if cache_path is not None else None
        # Tokens billed by this instance's API calls (cache hits add nothing),
        # so a paid collection can stop at a budget (collect_listener_data.py).
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "retries": 0, "max_tokens_stops": 0}
        self._thinking_off = "disabled"
        # One LLMGuesser instance is shared across every game in a batch
        # (codenames/two_team_gpu_arena.py plays them concurrently on a
        # thread pool specifically so their network calls overlap -- see
        # that module's docstring), so `_cache`/`_client` construction need
        # to be safe under concurrent access. This guards only the shared
        # dict/lazy-init, never the network call itself -- holding it
        # across `_query` would serialize every call back onto one thread
        # and defeat the whole point of running them concurrently.
        self._lock = threading.Lock()

    @property
    def client(self):
        with self._lock:
            if self._client is None:
                import os

                import anthropic

                from codenames.env import load_env

                # The key lives in a gitignored .env rather than the shell
                # profile, so that a global ANTHROPIC_API_KEY can't move
                # Claude Code itself onto API billing -- see
                # codenames/env.py. Loaded here, at the same lazy point the
                # client is built, so importing this module still needs no
                # key at all.
                load_env()

                # Some API keys are "identity-linked" (Console access tied
                # to an org/SSO identity rather than a plain personal
                # account) and are rejected with a 400 unless every request
                # names which workspace it acts in. This is per-account
                # setup, not something the library should hardcode --
                # ANTHROPIC_WORKSPACE_ID is unset (and this header omitted)
                # for a plain personal key.
                workspace_id = os.environ.get("ANTHROPIC_WORKSPACE_ID")
                headers = {"anthropic-workspace-id": workspace_id} if workspace_id else None
                # max_retries above the SDK's default of 2: a matchup or
                # eval run deliberately oversubscribes workers far past
                # CPU count (these calls are network-bound, not
                # CPU-bound), so 429s are expected rather than
                # exceptional. The SDK backs off exponentially and honors
                # Retry-After, so the cost of a high ceiling is latency on
                # a throttled run, while the cost of too low a ceiling is
                # a half-finished paid run.
                self._client = anthropic.Anthropic(default_headers=headers, max_retries=8)
            return self._client

    @property
    def cache_model_id(self) -> str:
        """What the response cache is keyed by. `effort` changes the
        response, so two runs of the same model at different efforts must
        not share cached rankings -- otherwise lowering effort once would
        silently keep serving the old, more expensive answers (or worse,
        the reverse). Falls back to the bare model name when no effort is
        set, so entries cached before this existed stay valid."""
        return self.model if self.effort is None else f"{self.model}+effort={self.effort}"

    def _ranked(self, clue: str, candidate_words: list[str], number: int | None) -> list[str]:
        key = (clue, tuple(candidate_words), number)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached

        # Neither lock is held past this point while the disk read/API
        # call happens -- both are what let many games' calls actually run
        # concurrently instead of one at a time (see __init__'s note).
        cached = self._disk_cache.get(self.cache_model_id, clue, key[1], number) if self._disk_cache else None
        if cached is None:
            cached = self._query(clue, candidate_words, number)
            if self._disk_cache is not None:
                self._disk_cache.put(self.cache_model_id, clue, key[1], number, cached)

        with self._lock:
            self._cache[key] = cached
        return cached

    def _query(self, clue: str, candidate_words: list[str], number: int | None) -> list[str]:
        """The model's ranking, retried up to ATTEMPTS times until it names
        enough words (`required_named`); raises RuntimeError("... did not
        return a usable ranking ...") otherwise, which the arenas treat as a
        refusal and the collectors as an error. Nothing unusable is returned,
        so nothing unusable is cached."""
        need = required_named(len(candidate_words), number)
        problems = []
        for attempt in range(ATTEMPTS):
            if attempt:
                with self._lock:
                    self.usage["retries"] += 1
            text, stop = self._request(clue, candidate_words, number)
            named = {w for w in json_array(text, candidate_words) if isinstance(w, str)} & set(candidate_words)
            if len(named) >= need:
                ranking = self._parse_ranking(text, candidate_words)
                return list(dict.fromkeys(ranking))           # a word listed twice counts once
            problems.append(f"named {len(named)}/{len(candidate_words)} (stop {stop})")
        raise RuntimeError(f"{self.cache_model_id} did not return a usable ranking for clue {clue!r} "
                           f"over {len(candidate_words)} words, need {need}: " + "; ".join(problems))

    def _request(self, clue: str, candidate_words: list[str], number: int | None) -> tuple[str, str | None]:
        count_note = f" for {number} word(s)" if number else ""
        prompt = _PROMPT_TEMPLATE.format(clue=clue, count_note=count_note, words="\n".join(candidate_words))
        return self.complete(prompt)

    def complete(self, prompt: str) -> tuple[str, str | None]:
        """(the text answer, the stop reason) for one user prompt, with this
        guesser's model, effort and thinking settings. Not cached here: the
        ranking cache is _ranked's, and other questions (the relatedness
        question, codenames/relatedness.py) keep their own."""
        request = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.effort is not None:
            # Thinking stays on (adaptive, the default on current models);
            # `effort` is what trades thoroughness against token spend. This
            # is the recommended way to cut cost on Opus 5 -- see __init__
            # on why disabling thinking there is the worse option.
            request["output_config"] = {"effort": self.effort}
        else:
            # Ranking a short word list against one clue is a single-shot
            # associative judgment, not the multi-step reasoning extended
            # thinking is built for -- a direct comparison on a real
            # scenario (see docs/log.md) found identical top-ranked
            # guesses with thinking on vs off, but ~2.7x fewer output
            # tokens and lower latency with it off. Some models still
            # reason inline in the visible text even with thinking
            # disabled; _parse_ranking's regex search handles that either
            # way by finding the JSON array wherever it appears.
            request["thinking"] = {"type": self._thinking_off}
        try:
            response = self.client.messages.create(**request)
        except Exception as exc:
            # Newer models (Sonnet 5.5) reject "disabled" and name
            # "between_tools" as their way to turn thinking off: no thinking
            # before the answer, and with no tools in the request, none at
            # all. Switch only when the API says so, so older models keep the
            # request they were measured with.
            if request.get("thinking", {}).get("type") != "disabled" or "between_tools" not in str(exc):
                raise
            self._thinking_off = "between_tools"
            request["thinking"] = {"type": self._thinking_off}
            response = self.client.messages.create(**request)
        with self._lock:
            self.usage["calls"] += 1
            self.usage["input_tokens"] += response.usage.input_tokens
            self.usage["output_tokens"] += response.usage.output_tokens
            self.usage["max_tokens_stops"] += response.stop_reason == "max_tokens"
        text = next((block.text for block in response.content if block.type == "text"), "")
        return text, response.stop_reason

    @staticmethod
    def _parse_ranking(text: str, candidate_words: list[str]) -> list[str]:
        """Never lets a malformed or partial response drop a word from
        consideration: anything the model didn't mention (or the whole
        response, if it couldn't be parsed at all) falls back to the
        board's own original order, appended after whatever the model did
        rank."""
        raw = json_array(text, candidate_words)
        valid = [w for w in raw if isinstance(w, str) and w in candidate_words]
        missing = [w for w in candidate_words if w not in valid]
        return valid + missing

    def score_candidates(self, clue: str, candidate_words: list[str], sims: SimilarityTensor) -> dict[str, float]:
        ranking = self._ranked(clue, candidate_words, number=None)
        n = len(ranking)
        return {w: float(n - i) for i, w in enumerate(ranking)}

    def rank_candidates(
        self,
        clue: str,
        candidate_words: list[str],
        sims: SimilarityTensor,
        number: int | None = None,
    ) -> list[str]:
        return self._ranked(clue, candidate_words, number)

    def __repr__(self) -> str:
        return f"LLMGuesser(model={self.model!r})"
