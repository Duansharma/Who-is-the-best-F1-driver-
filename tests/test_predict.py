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


def test_points_already_scored_are_kept():
    f, mu = field([10, 10, 10, 10])
    res = P.simulate(f, mu, 1.0, 1.0, races=0, dnf=0.1, sims=500, seed=3,
                     start_points=np.array([0, 0, 120, 0]))
    assert res.driverId.iloc[0] == "d2" and res.title_chance.iloc[0] == 1.0


def test_in_season_dominance_needs_a_clear_gap():
    import pandas as pd
    assert P.in_season_dominant(pd.Series({"a": 18.0, "b": 10.0}))[0] == "a"
    assert P.in_season_dominant(pd.Series({"a": 11.0, "b": 10.0}))[0] is None


def test_qualifying_gaps_put_pole_at_zero():
    g = P.qualifying_gaps()
    last = g[g.raceId == g.raceId.max()]
    assert last.gap.min() == 0 and (last.gap >= 0).all() and last.gap.max() <= 7.0


def test_short_careers_are_pulled_toward_average_more():
    r = pd.DataFrame({"driverId": ["rook", "vet"] + ["vet"] * 9,
                      "year": [2026, 2026] + list(range(2017, 2026)), "D": [0.9, 0.9] + [0.9] * 9})
    rook, _ = P.skill_at(r, "rook", 2026, prior=0.4, shrink=1.0)
    vet, _ = P.skill_at(r, "vet", 2026, prior=0.4, shrink=1.0)
    assert abs(rook - 0.65) < 1e-9 and vet > 0.85


def test_team_surprise_can_differ_by_team():
    f, mu = field([10, 10, 10, 10])
    res = P.simulate(f, mu, tau={"t0": 0.01, "t1": 8.0}, nu=0.01, races=20, dnf=0.0, sims=2000, seed=4)
    assert res.title_chance.sum() > 0.999
