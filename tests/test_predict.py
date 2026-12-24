"""Checks for the title prediction simulator, on small made up fields."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1rating import predict as P  # noqa: E402


def field(mus):
    f = pd.DataFrame({"driverId": [f"d{i}" for i in range(len(mus))],
                      "constructorId": [f"t{i // 2}" for i in range(len(mus))]})
    return f, np.array(mus, dtype=float)


def test_pace_follows_predicted_order_even_with_a_runaway_leader():
    mu = np.array([17.0, 11.0, 6.0, 3.0, 1.5, 1.5, 1.0, 0.5])
    ms, zs = P.pace_map(mu, 20, 0.15, np.random.default_rng(0), iters=30, sims=300)
    assert np.all(np.diff(zs) >= 0)
    assert np.all(np.diff(ms) >= 0)


def test_chances_sum_to_one_and_follow_strength():
    f, mu = field([14, 10, 6, 3, 1, 0.5])
    res = P.simulate(f, mu, tau=2.0, nu=1.5, races=20, dnf=0.1, sims=2000, seed=1)
    assert abs(res.title_chance.sum() - 1) < 1e-9
    assert res.driverId.iloc[0] == "d0"
    assert res.set_index("driverId").title_chance["d5"] < 0.01


def test_more_surprise_spreads_the_odds():
    f, mu = field([12, 10, 8, 6, 4, 2])
    calm = P.simulate(f, mu, 2.0, 1.5, 20, 0.1, sims=2000, seed=2, scale=0.2).title_chance.max()
    wild = P.simulate(f, mu, 2.0, 1.5, 20, 0.1, sims=2000, seed=2, scale=2.0).title_chance.max()
    assert wild < calm


def test_score_counts_hits():
    bt = pd.DataFrame({"favourite": ["a", "b"], "champion": ["a", "c"], "champion_chance": [0.5, 0.1],
                       "champion_model_rank": [1, 3], "field_size": [20, 20]})
    s = P.score(bt)
    assert s["favourite_won"] == 1 and s["champion_in_top3"] == 2 and s["bits_better_than_guessing"] > 0
