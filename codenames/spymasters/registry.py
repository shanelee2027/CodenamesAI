"""Spymaster registry (docs/iteration-architecture.md step 2), mirroring
codenames/guessers/registry.py.

Spymaster composition lives in configs/spymasters.json, not hardcoded in
every script that needs one -- same "composition lives in a config file"
stance codenames/guessers/registry.py already takes for the guesser pool
(see docs/design-decisions.md). This module only knows how to build a
spymaster spec *from* a config; it has no opinion on which spymasters
should exist.

Config format: {"spymasters": [{"name", "type", "params", "trained",
"roles"}, ...]}.
`type` selects a class from SPYMASTER_CLASSES. `params` are passed as
keyword args to that class's constructor. `trained` marks whether this
entry expects a trained artifact (a checkpoint) to exist before it can be
built. Only the clue policies do (`imitation_policy`, `gptoss_reward_policy`,
`win_actor_critic`: checkpoints from scripts/pipeline/train_imitation_policy.py,
train_reward_policy.py and train_win_actor_critic.py); the learned listener loads its booster from a fixed
cache path, so every other entry is constructible straight from its params.

`roles` is how a script says *which kind* of spymaster it wants without
naming names: `scripts/pipeline/run_arena.py` takes the "baseline" role, and
`scripts/pipeline/run_two_team_arena.py` additionally takes "exploration".
Adding a spymaster is then a config entry and
nothing else: it appears everywhere its roles say it belongs, with no
script edited. `roles` defaults to ("baseline",) precisely so a new entry
shows up by default rather than being silently invisible.

**Picklability.** `codenames/arena.py:188` constructs spymasters *inside*
spawned worker processes -- it needs a `(class, kwargs)` spec, not a live
instance, since a live instance (especially one holding a torch model)
isn't guaranteed to survive a `spawn`-context pickle/unpickle round trip.
`SpymasterEntry.spec` gives exactly that; `SpymasterEntry.build()` is for
callers that want a live instance directly, in the same process.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from codenames.spymasters.association_listener import AssociationListenerSpymaster
from codenames.spymasters.assoc_feature_listener import AssocFeatureListenerSpymaster
from codenames.spymasters.assoc_profile_listener import AssocProfileListenerSpymaster
from codenames.spymasters.conceptnet_listener import ConceptnetListenerSpymaster
from codenames.spymasters.win_prob_listener import WinProbListenerSpymaster
from codenames.spymasters.board_value_listener import BoardValueListenerSpymaster
from codenames.spymasters.pick_index_lookahead_listener import PickIndexLookaheadListenerSpymaster
from codenames.spymasters.reply_lookahead_listener import ReplyLookaheadListenerSpymaster
from codenames.spymasters.stop_listener import StopListenerSpymaster
from codenames.spymasters.stop_net_words_listener import StopNetWordsListenerSpymaster
from codenames.spymasters.overpromise_listener import OverpromiseListenerSpymaster
from codenames.spymasters.win_prob_overpromise_listener import WinProbOverpromiseListenerSpymaster
from codenames.spymasters.margin_value_overpromise_listener import MarginValueOverpromiseListenerSpymaster
from codenames.spymasters.floored_overpromise_listener import FlooredOverpromiseListenerSpymaster
from codenames.spymasters.online_vocab_listener import OnlineVocabListenerSpymaster
from codenames.spymasters.fresh_split_listener import FreshSplitListenerSpymaster
from codenames.spymasters.leftover_plus_one_listener import LeftoverPlusOneListenerSpymaster
from codenames.spymasters.profile_temperature_listener import ProfileTemperatureListenerSpymaster
from codenames.spymasters.isa_listener import IsaListenerSpymaster
from codenames.spymasters.within_turn_listener import WithinTurnListenerSpymaster
from codenames.spymasters.base import Spymaster
from codenames.spymasters.centroid import CentroidSpymaster
from codenames.spymasters.expected_words import ExpectedWordsSpymaster
from codenames.spymasters.gaussian_win_value import GaussianWinValueSpymaster
from codenames.spymasters.gbt_endgame_guess import GbtEndgameGuessSpymaster
from codenames.spymasters.gbt_slip_recovery import GbtSlipRecoverySpymaster
from codenames.spymasters.gbt_blind_spot_early_plus_one import GbtBlindSpotEarlyPlusOneSpymaster
from codenames.spymasters.gbt_blind_spot_ordered_plus_one import GbtBlindSpotOrderedPlusOneSpymaster
from codenames.spymasters.gbt_blind_spot_plus_one import GbtBlindSpotPlusOneSpymaster
from codenames.spymasters.gbt_blind_spot_ranked_plus_one import GbtBlindSpotRankedPlusOneSpymaster
from codenames.spymasters.gbt_clear_spot_plus_one import GbtClearSpotPlusOneSpymaster
from codenames.spymasters.gbt_banked_plus_one import GbtBankedPlusOneSpymaster
from codenames.spymasters.gbt_confident_plus_one import GbtConfidentPlusOneSpymaster
from codenames.spymasters.gbt_reply_lookahead import GbtReplyLookaheadSpymaster
from codenames.spymasters.gbt_win_value import GbtWinValueSpymaster
from codenames.spymasters.gptoss_reward_policy import GptossRewardPolicySpymaster
from codenames.spymasters.imitation_policy import ImitationPolicySpymaster
from codenames.spymasters.learned_listener import LearnedListenerSpymaster
from codenames.spymasters.llm_spymaster import LLMSpymaster
from codenames.spymasters.pick_temperature_listener import PickTemperatureListenerSpymaster
from codenames.spymasters.win_actor_critic import WinActorCriticSpymaster

DEFAULT_SPYMASTER_CONFIG = Path(__file__).parent.parent.parent / "configs" / "spymasters.json"

SPYMASTER_CLASSES: dict[str, type[Spymaster]] = {
    "centroid": CentroidSpymaster,
    "expected_words": ExpectedWordsSpymaster,
    "gaussian_win_value": GaussianWinValueSpymaster,
    "learned_listener": LearnedListenerSpymaster,
    "llm": LLMSpymaster,
    "association_listener": AssociationListenerSpymaster,
    "isa_listener": IsaListenerSpymaster,
    "conceptnet_listener": ConceptnetListenerSpymaster,
    "assoc_feature_listener": AssocFeatureListenerSpymaster,
    "assoc_profile_listener": AssocProfileListenerSpymaster,
    "win_prob_listener": WinProbListenerSpymaster,
    "board_value_listener": BoardValueListenerSpymaster,
    "reply_lookahead_listener": ReplyLookaheadListenerSpymaster,
    "pick_index_lookahead_listener": PickIndexLookaheadListenerSpymaster,
    "stop_listener": StopListenerSpymaster,
    "stop_net_words_listener": StopNetWordsListenerSpymaster,
    "overpromise_listener": OverpromiseListenerSpymaster,
    "win_prob_overpromise_listener": WinProbOverpromiseListenerSpymaster,
    "margin_value_overpromise_listener": MarginValueOverpromiseListenerSpymaster,
    "floored_overpromise_listener": FlooredOverpromiseListenerSpymaster,
    "online_vocab_listener": OnlineVocabListenerSpymaster,
    "fresh_split_listener": FreshSplitListenerSpymaster,
    "gbt_win_value": GbtWinValueSpymaster,
    "gbt_reply_lookahead": GbtReplyLookaheadSpymaster,
    "gbt_endgame_guess": GbtEndgameGuessSpymaster,
    "gbt_slip_recovery": GbtSlipRecoverySpymaster,
    "gbt_confident_plus_one": GbtConfidentPlusOneSpymaster,
    "gbt_blind_spot_plus_one": GbtBlindSpotPlusOneSpymaster,
    "gbt_blind_spot_early_plus_one": GbtBlindSpotEarlyPlusOneSpymaster,
    "gbt_blind_spot_ordered_plus_one": GbtBlindSpotOrderedPlusOneSpymaster,
    "gbt_blind_spot_ranked_plus_one": GbtBlindSpotRankedPlusOneSpymaster,
    "gbt_clear_spot_plus_one": GbtClearSpotPlusOneSpymaster,
    "gbt_banked_plus_one": GbtBankedPlusOneSpymaster,
    "leftover_plus_one_listener": LeftoverPlusOneListenerSpymaster,
    "profile_temperature_listener": ProfileTemperatureListenerSpymaster,
    "within_turn_listener": WithinTurnListenerSpymaster,
    "imitation_policy": ImitationPolicySpymaster,
    "gptoss_reward_policy": GptossRewardPolicySpymaster,
    "win_actor_critic": WinActorCriticSpymaster,
    "pick_temperature_listener": PickTemperatureListenerSpymaster,
}


@dataclass
class SpymasterEntry:
    name: str
    cls: type[Spymaster]
    params: dict
    trained: bool
    roles: tuple[str, ...]

    @property
    def spec(self) -> tuple[type[Spymaster], dict]:
        """Picklable (class, kwargs) form -- see this module's docstring
        and codenames/arena.py:188."""
        return (self.cls, self.params)

    def build(self) -> Spymaster:
        return self.cls(**self.params)


def _build_entry(entry_config: dict) -> SpymasterEntry:
    name = entry_config["name"]
    spymaster_type = entry_config["type"]
    if spymaster_type not in SPYMASTER_CLASSES:
        raise ValueError(f"unknown spymaster type {spymaster_type!r}, must be one of {list(SPYMASTER_CLASSES)}")
    return SpymasterEntry(
        name=name,
        cls=SPYMASTER_CLASSES[spymaster_type],
        params=dict(entry_config.get("params", {})),
        trained=entry_config.get("trained", False),
        roles=tuple(entry_config.get("roles", ("baseline",))),
    )


def load_spymasters(config: Path | dict = DEFAULT_SPYMASTER_CONFIG) -> dict[str, SpymasterEntry]:
    """`config` is either a path to a spymaster config file, or an
    already-parsed config dict (same in-memory-override convenience
    codenames/guessers/registry.py::load_pool offers)."""
    parsed = json.loads(config.read_text()) if isinstance(config, Path) else config
    entries: dict[str, SpymasterEntry] = {}
    for entry_config in parsed["spymasters"]:
        entry = _build_entry(entry_config)
        if entry.name in entries:
            raise ValueError(f"duplicate spymaster name {entry.name!r} in {config}")
        entries[entry.name] = entry
    return entries


def spymaster_spec(
    name: str, config: Path | dict = DEFAULT_SPYMASTER_CONFIG, **overrides
) -> tuple[type[Spymaster], dict]:
    """One entry's (class, kwargs) spec, with `overrides` merged into its
    config params -- anything a static config can't supply. Raises
    KeyError if `name` isn't in `config`."""
    entries = load_spymasters(config)
    if name not in entries:
        raise KeyError(f"unknown spymaster {name!r}, must be one of {list(entries)}")
    entry = entries[name]
    return entry.cls, {**entry.params, **overrides}


def spymaster_names(*roles: str, config: Path | dict = DEFAULT_SPYMASTER_CONFIG) -> list[str]:
    """Names of every entry carrying at least one of `roles`, in config
    order -- what a script asks for instead of hardcoding a name list, so
    a newly-added config entry needs no script change to show up. See
    this module's docstring on `roles`."""
    wanted = set(roles)
    return [name for name, entry in load_spymasters(config).items() if wanted & set(entry.roles)]
