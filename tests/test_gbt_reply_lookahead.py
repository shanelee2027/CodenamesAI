"""codenames/spymasters/gbt_reply_lookahead.py: the tempered turn enumeration
agrees with the reward model the search uses."""

from __future__ import annotations

import numpy as np

from codenames.spymasters.gbt_reply_lookahead import tempered_turn_outcomes
from codenames.spymasters.pick_temperature_listener import tempered_gain_and_penalty

TEMPS = (1.0, 1.5, 2.5)


def test_enumeration_matches_the_exact_reward_model():
    """P(all k own words found) and P(exactly j own, then a bad word) from the
    enumeration equal tempered_gain_and_penalty's, with nothing pruned."""
    rng = np.random.default_rng(0)
    n_own, n_bad, k = 4, 5, 3
    s = rng.normal(size=n_own + n_bad)
    out = tempered_turn_outcomes(s, n_own, k, TEMPS, prune=0.0)
    assert np.isclose(sum(out.values()), 1.0)
    gain, pen = tempered_gain_and_penalty(s[None, :n_own], s[None, n_own:], np.ones(n_bad), k, TEMPS)
    p_all = sum(p for (found, end), p in out.items() if end is None)
    reach_k = gain[0, k - 1] - gain[0, k - 2]                 # P(the k-th own word is found)
    assert np.isclose(p_all, reach_k, atol=1e-6)
    for j in range(k):
        p_end = sum(p for (found, end), p in out.items() if end is not None and len(found) == j)
        assert np.isclose(p_end, pen[0, j] - (pen[0, j - 1] if j else 0.0), atol=1e-6)
