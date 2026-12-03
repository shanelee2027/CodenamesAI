"""Guesser pool registry.

Pool composition lives in configs/guesser_pool.json, not in code, per
docs/design-decisions.md's "composition lives in a config file, not in
code" note -- results are reported as "under pool configuration X, we
observe Y."
This module only
knows how to build guessers *from* a config; it has no opinion on what the
pool should contain.

Config format: {"guessers": [{"name", "type", "params", "held_out"}, ...]}.
`type` selects a class from GUESSER_CLASSES. `params` are passed as
keyword args to that class's constructor. A wrapper guesser (noisy)
references its base either:
  - by name (a string) -- that name must appear *earlier* in the list,
    since entries are built in order and a wrapper's base must already
    exist as a separately-visible pool member; or
  - inline (a nested `{"type", "params"}` object, no "name") -- built
    anonymously and never added to the pool, for when a base only exists
    to be wrapped and shouldn't also show up as its own pool entry (e.g.
    configs/guesser_pool.json's noisy_* entries, which wrap a bare
    single_space guesser that isn't meant to be independently sampled).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from codenames.guessers.base import Guesser
from codenames.guessers.llm import LLMGuesser
from codenames.guessers.noisy import NoisyGuesser
from codenames.guessers.openai_compat import PROVIDERS, OpenAICompatGuesser
from codenames.guessers.single_space import SingleSpaceGuesser
from codenames.llm_store import DEFAULT_DB_PATH

DEFAULT_POOL_CONFIG = Path(__file__).parent.parent.parent / "configs" / "guesser_pool.json"

GUESSER_CLASSES: dict[str, type[Guesser]] = {
    "single_space": SingleSpaceGuesser,
    "noisy": NoisyGuesser,
    "llm": LLMGuesser,
    "openai_compat": OpenAICompatGuesser,
}


@dataclass
class GuesserEntry:
    name: str
    guesser: Guesser
    held_out: bool


def _resolve_base(base_spec, entry_name: str, built: dict[str, Guesser]) -> Guesser:
    if isinstance(base_spec, str):
        if base_spec not in built:
            raise ValueError(
                f"guesser {entry_name!r} references base {base_spec!r}, "
                "which isn't defined earlier in the config"
            )
        return built[base_spec]
    if isinstance(base_spec, dict):
        # Anonymous inline base -- built but never added to `built`, so it
        # can't be referenced by name and never appears as its own pool entry.
        return _build_one(base_spec, built)
    raise ValueError(
        f"guesser {entry_name!r}'s base must be a string name or an inline "
        f"{{'type', 'params'}} object, got {base_spec!r}"
    )


def _build_one(entry_config: dict, built: dict[str, Guesser]) -> Guesser:
    guesser_type = entry_config["type"]
    if guesser_type not in GUESSER_CLASSES:
        raise ValueError(f"unknown guesser type {guesser_type!r}, must be one of {list(GUESSER_CLASSES)}")
    cls = GUESSER_CLASSES[guesser_type]
    params = dict(entry_config.get("params", {}))
    if "base" in params:
        entry_name = entry_config.get("name", "<anonymous>")
        params["base"] = _resolve_base(params["base"], entry_name, built)
    return cls(**params)


def load_pool(config: Path | dict = DEFAULT_POOL_CONFIG) -> dict[str, GuesserEntry]:
    """`config` is either a path to a pool config file, or an
    already-parsed config dict (e.g. a copy of one with `noise_std`
    overridden in memory for a sweep, without needing to write a temp
    file first)."""
    parsed = json.loads(config.read_text()) if isinstance(config, Path) else config
    built: dict[str, Guesser] = {}
    entries: dict[str, GuesserEntry] = {}
    for entry_config in parsed["guessers"]:
        name = entry_config["name"]
        if name in built:
            raise ValueError(f"duplicate guesser name {name!r} in {config}")
        guesser = _build_one(entry_config, built)
        built[name] = guesser
        entries[name] = GuesserEntry(name=name, guesser=guesser, held_out=entry_config.get("held_out", False))
    return entries


def training_pool(config_path: Path = DEFAULT_POOL_CONFIG) -> dict[str, Guesser]:
    """Guessers training code is allowed to use. Never includes held-out
    guessers -- training code must never touch them."""
    return {name: e.guesser for name, e in load_pool(config_path).items() if not e.held_out}


def held_out_pool(config_path: Path = DEFAULT_POOL_CONFIG) -> dict[str, Guesser]:
    """The evaluation-only guessers of a pool, if it marks any."""
    return {name: e.guesser for name, e in load_pool(config_path).items() if e.held_out}


def build_guesser(spec: str, pool_config: Path | dict = DEFAULT_POOL_CONFIG) -> Guesser:
    """One guesser from a one-line spec, or by name from `pool_config`.

        anthropic:<model>[:<effort>]    LLMGuesser, e.g. anthropic:claude-sonnet-5:medium
        <provider>:<model>[:<effort>][:temperature=<t>][:stop=1]
                                        OpenAICompatGuesser, for any provider in
                                        codenames/guessers/openai_compat.py::PROVIDERS,
                                        e.g. deepinfra:openai/gpt-oss-120b:low:temperature=1.0
        <name>                          an entry in `pool_config` (the synthetic guessers)
        slip:<rate>[:norecover]:<spec>  SlipGuesser around the guesser <spec>: careless
                                        clicks at <rate> per pick, recovered with the +1
                                        (codenames/guessers/slip.py), e.g.
                                        slip:0.2:deepinfra:openai/gpt-oss-120b:low;
                                        norecover: the same slips, never a +1
        plusone:<confidence>:<spec>     ConfidentPlusOneGuesser around a sim: guesser:
                                        after a turn ends on a wrong word, takes the
                                        clue's top remaining word with the +1 next turn
                                        if its probability is at least <confidence>
                                        (codenames/guessers/confident_plus_one.py)
        blindspot:<rate>:<confidence>:<spec>
                                        BlindSpotGuesser around a sim: guesser with pick
                                        temperatures: per clue, each word is a blind spot
                                        with probability <rate>; picks and the +1 use only
                                        the words it sees (codenames/guessers/blind_spot.py)
        clearplusone[:bank][:after=<s>|:order=clear|:order=rank]:<spec>
                                        ClearPlusOneGuesser around an LLM ranking guesser:
                                        after a turn ends on a wrong word, takes the +1 on
                                        the highest-ranked word the clue clearly points at
                                        (relatedness "guess" set), if one is left; at the
                                        end of the next clean turn, or with after=<s> after
                                        that turn's s-th pick, or with order=clear before
                                        the new clue's first pick it does not call clear,
                                        or with order=rank at a slot set by the +1 word's
                                        rank for its own clue (codenames/guessers/clear_plus_one.py);
                                        `bank` keeps every such word across turns, one +1
                                        a turn, placed by rank
        sim:<preset>[:seed=<n>][:frozen]
                                        ListenerSampleGuesser: a fitted listener as the
                                        guesser, no API calls (codenames/guessers/
                                        listener_sample.py; presets assoc, conceptnet,
                                        incumbent, and fresh_split: the thesis's GBT with
                                        its per-pick temperatures). `frozen` drops the
                                        within-turn model.

    Every LLM guesser caches to cache/llm_store.db, keyed by model and
    effort (and temperature, when set), so two specs never share an answer and
    the same spec never pays twice.

    Effort is part of the cache key, and its default differs by provider on
    purpose. An Anthropic model left without one runs with thinking disabled
    (see LLMGuesser.__init__). gpt-oss-120b left to its own default reasons at
    medium: 8x the completion tokens for the same one-shot judgment, and on a
    small budget an empty answer -- so OpenAICompatGuesser defaults to low.

    Temperature is accepted for OpenAI-compatible providers only: Claude Sonnet
    5 and later reject the sampling parameters outright. `stop=1` lets the
    guesser end its turn early (OpenAICompatGuesser.allow_stop), likewise
    OpenAI-compatible only. `subset=stretch` (or `subset=guess`) makes it the
    two-call guesser that picks the words a clue points at before ranking
    them, and stops when they run out (codenames/guessers/subset_first.py).
    """
    provider, sep, rest = spec.partition(":")
    if not sep:
        return load_pool(pool_config)[spec].guesser
    if provider == "slip":
        from codenames.guessers.slip import SlipGuesser

        rate, sep2, base_spec = rest.partition(":")
        if not sep2:
            raise ValueError(f"{spec!r}: use slip:<rate>[:norecover]:<guesser spec>")
        recover = not base_spec.startswith("norecover:")
        base_spec = base_spec.removeprefix("norecover:")
        return SlipGuesser(build_guesser(base_spec, pool_config), slip_rate=float(rate), recover=recover)
    if provider == "plusone":
        from codenames.guessers.confident_plus_one import ConfidentPlusOneGuesser

        conf, sep2, base_spec = rest.partition(":")
        if not sep2:
            raise ValueError(f"{spec!r}: use plusone:<confidence>:<guesser spec>")
        return ConfidentPlusOneGuesser(build_guesser(base_spec, pool_config), confidence=float(conf))
    if provider == "blindspot":
        from codenames.guessers.blind_spot import BlindSpotGuesser

        rate, _, rest2 = rest.partition(":")
        conf, sep2, base_spec = rest2.partition(":")
        if not sep2:
            raise ValueError(f"{spec!r}: use blindspot:<rate>:<confidence>:<guesser spec>")
        return BlindSpotGuesser(build_guesser(base_spec, pool_config), blind_rate=float(rate),
                                confidence=float(conf))
    if provider == "clearplusone":
        from codenames.guessers.clear_plus_one import ClearPlusOneGuesser

        after, order, bank = None, None, False
        if rest.startswith("bank:"):
            bank, rest = True, rest.removeprefix("bank:")
        if rest.startswith("after="):
            a, _, rest = rest.partition(":")
            after = int(a.partition("=")[2])
        elif rest.startswith("order="):
            a, _, rest = rest.partition(":")
            order = a.partition("=")[2]
        inner = build_guesser(rest, pool_config)
        if not isinstance(inner, (OpenAICompatGuesser, LLMGuesser)):
            raise ValueError(f"{spec!r}: clearplusone wraps a plain LLM ranking guesser "
                             "(OpenAI-compatible or Anthropic)")
        return ClearPlusOneGuesser(inner, DEFAULT_DB_PATH, plus_one_after=after, order=order, bank=bank)
    if provider == "sim":
        from codenames.guessers.listener_sample import PRESETS, ListenerSampleGuesser

        name, *opts = rest.split(":")
        if name not in PRESETS:
            raise ValueError(f"unknown sim preset {name!r}; known: {sorted(PRESETS)}")
        seed = next((int(o.partition("=")[2]) for o in opts if o.startswith("seed=")), 0)
        g = ListenerSampleGuesser.preset(name, seed=seed)
        if "frozen" in opts:
            g.seq = None
        return g
    model, _, tail = rest.partition(":")
    if not model:
        raise ValueError(f"guesser spec {spec!r} names no model")
    fields = tail.split(":") if tail else []
    effort = fields.pop(0) if fields and "=" not in fields[0] else ""
    options = {}
    subset = None
    for f in fields:
        key, eq, value = f.partition("=")
        if not eq or key not in ("temperature", "stop", "subset"):
            raise ValueError(f"unknown guesser option {f!r} in {spec!r}; "
                             "supported: temperature=<t>, stop=1, subset=stretch|guess")
        if key == "subset":
            subset = value
            continue
        options[key if key == "temperature" else "allow_stop"] = (
            float(value) if key == "temperature" else value.lower() in ("1", "true", "yes"))
    if provider == "anthropic":
        if options or subset:
            raise ValueError(f"{spec!r}: Anthropic guessers take no options here (temperature is "
                             "rejected by the API; stop is not implemented for them)")
        return LLMGuesser(model=model, effort=effort or None, cache_path=DEFAULT_DB_PATH)
    if provider in PROVIDERS:
        kwargs = {"reasoning_effort": effort} if effort else {}
        g = OpenAICompatGuesser(model=model, provider=provider, cache_path=DEFAULT_DB_PATH,
                                **kwargs, **options)
        if subset is None:
            return g
        from codenames.guessers.subset_first import SubsetFirstGuesser
        return SubsetFirstGuesser(g, DEFAULT_DB_PATH, subset=subset)
    raise ValueError(f"unknown guesser provider {provider!r} in {spec!r}; "
                     f"use anthropic or one of {sorted(PROVIDERS)}")
