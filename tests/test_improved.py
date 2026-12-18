"""Checks for the improved model's career scoring rules."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1rating import improved  # noqa: E402


def seasons(spec):
    rows = []
    for name, ratings in spec.items():
        for i, d in enumerate(ratings):
            rows.append({"driverId": name, "name": name, "year": 2000 + i, "D": d})
    return pd.DataFrame(rows)


def score(c, name):
    return c.set_index("name").loc[name, "score"]


def test_uniform_points():
    assert improved.POINTS[1] == 25 and improved.POINTS[10] == 1 and 11 not in improved.POINTS


def test_long_average_career_gets_no_bonus():
    c = improved.career_ratings(seasons({"steady": [0.5] * 15, "other": [0.6, 0.4, 0.55]}))
    assert abs(score(c, "steady") - 0.5) < 0.03


def test_long_good_career_beats_short_slightly_better_one():
    c = improved.career_ratings(seasons({"long": [0.68] * 12, "short": [0.72, 0.72]}))
    assert score(c, "long") > score(c, "short")


def test_consistency_rewarded():
    c = improved.career_ratings(seasons({"steady": [0.65] * 10, "swingy": [0.85, 0.45] * 5}))
    assert score(c, "steady") > score(c, "swingy")


def test_two_seasons_cannot_look_extra_consistent():
    c = improved.career_ratings(seasons({"pair": [0.7, 0.7], "many": [0.6, 0.8] * 6}))
    assert c.set_index("name").loc["pair", "consistency_sd"] > 0.05


def test_peaks_and_range():
    c = improved.career_ratings(seasons({"d": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]}), min_seasons=2)
    row = c.iloc[0]
    assert abs(row.peak3 - 0.8) < 1e-9 and abs(row.peak5 - 0.7) < 1e-9
    assert row.range_low <= row.average <= row.range_high
