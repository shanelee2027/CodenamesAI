"""The clear-set +1 prediction (codenames/spymasters/gbt_clear_spot_plus_one.py)."""

from __future__ import annotations

import numpy as np

from codenames.spymasters.gbt_clear_spot_plus_one import clear_set_leftover

TEMPS = (1.026, 1.137, 1.372, 1.626, 1.863, 2.238, 2.904)
REST = [-1.0] * 12


def test_tied_words_still_bring_the_guesser_back():
    """Three words at 5 after a miss on a 10: the 0.5 gate says no +1 (each
    has a third), the clear rule says the guesser goes back."""
    words = ["Ten", "A", "B", "C"] + [f"w{i}" for i in range(12)]
    s = np.array([10.0, 5.0, 5.0, 5.0] + REST)
    pi = clear_set_leftover(s, words, [0], TEMPS, [1, 2, 3] + list(range(4, 16)))
    assert sum(pi.values()) > 0.9 and all(abs(pi[w] - pi["A"]) < 1e-9 for w in ("B", "C"))


def test_a_surprising_miss_makes_the_skipped_word_unlikely():
    """TASTY 2: Pie, then China (-0.57) over Goat (2.58)."""
    words = ["Pie", "Goat", "China", "Mexico"] + [f"w{i}" for i in range(12)]
    s = np.array([5.24, 2.58, -0.57, 0.08] + REST)
    left = [1, 3] + list(range(4, 16))
    surprised = clear_set_leftover(s, words, [0, 2], TEMPS, left)
    plain = clear_set_leftover(s, words, [0], TEMPS, left)
    assert surprised.get("Goat", 0) < 0.6 * plain["Goat"]


def test_weak_leftovers_rarely_bring_the_guesser_back():
    """Only words near -1 left (each clear with chance about 3%): a +1 is far
    less likely than with one strong word left."""
    words = ["Top", "Next"] + [f"w{i}" for i in range(12)]
    left = list(range(1, 14))
    weak = sum(clear_set_leftover(np.array([4.0, -0.5] + REST), words, [0], TEMPS, left).values())
    strong = sum(clear_set_leftover(np.array([4.0, 3.5] + REST), words, [0], TEMPS, left).values())
    assert weak < 0.3 and strong > 0.75
