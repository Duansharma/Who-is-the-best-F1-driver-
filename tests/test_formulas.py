"""Check each formula against the worked examples in the method description."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1rating import formulas as fx  # noqa: E402


def close(a, b, tol=0.005):
    return math.isclose(a, b, abs_tol=tol)


def test_k_rank_fifth_of_eleven():
    assert close(fx.k_rank(5, 11), 0.6)


def test_k_rank_ends():
    assert fx.k_rank(1, 10) == 1.0 and fx.k_rank(10, 10) == 0.0


def test_k_pts_example():
    assert close(fx.k_pts(280, 20, 600), 260 / 580)


def test_s_fin_fourth_of_eighteen():
    assert close(fx.share_beaten(4, 18), 14 / 17)


def test_s_start_fourth_of_twenty_is_higher():
    assert fx.share_beaten(4, 20) > fx.share_beaten(4, 18)


def test_e_top_500_vs_600():
    assert close(fx.e_top(600, [500]), 2.32)


def test_e_top_minimum():
    assert fx.e_top(600, [10]) == 2.1


def test_expected_position_midfield():
    assert close(fx.expected_position(fx.e_top(600, [500]), 22, 0.5241), 11.84)


def test_expected_position_leader():
    assert fx.expected_position(2.32, 22, 1.0) == 2.32


def test_expected_score_midfield():
    assert close(fx.expected_score(11.84, 22), 0.484)


def test_floor_ends():
    assert fx.floor(0.0) == 0.15 and fx.floor(0.5241) == 0.0 and fx.floor(1.0) == 0.0


def test_gamma_midfield():
    assert close(fx.gamma(0.0, 0.484), 0.95, 0.01)


def test_rating_anchor_points():
    for k in (0.0, 0.3, 0.5241, 1.0):
        f = fx.floor(k)
        s_e = fx.expected_score(fx.expected_position(2.32, 22, k), 22)
        g = fx.gamma(f, s_e)
        assert close(fx.rating(s_e, f, g), 0.5, 1e-9)   # expected result -> 0.5
        assert close(fx.rating(1.0, f, g), 1.0, 1e-9)   # perfect -> 1.0
        assert close(fx.rating(0.0, f, g), f, 1e-9)     # last every race -> floor
