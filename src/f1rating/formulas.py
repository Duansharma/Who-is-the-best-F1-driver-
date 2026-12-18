"""The rating equations, one function per formula.

Notation follows the method description in the README:
    C  constructor championship position      N  number of constructors
    T  constructor points                     K  car strength (0 to 1)
    G  number of cars in the field            E  expected finishing position
    s  driver performance score               sE expected performance score
    F  floor                                  gamma  curve shape
    D  final driver rating (0 to 1)
"""
import math

FLOOR_MAX = 0.15
FINISHER_WEIGHT = 0.85


# Step 1: car strength

def k_rank(position: int, n_teams: int) -> float:
    """K_rank = 1 - (C - 1) / (N - 1)"""
    if n_teams <= 1:
        return 1.0
    return 1 - (position - 1) / (n_teams - 1)


def k_pts(points: float, t_min: float, t_max: float) -> float:
    """K_pts = (T - T_min) / (T_max - T_min)"""
    if t_max == t_min:
        return 1.0
    return (points - t_min) / (t_max - t_min)


def car_strength(kr: float, kp: float) -> float:
    """K = 0.5 K_rank + 0.5 K_pts"""
    return 0.5 * kr + 0.5 * kp


# Step 2: driver performance

def share_beaten(position: int, field: int) -> float:
    """s = (field - position) / (field - 1). Used for finishers and for starters."""
    if field <= 1:
        return 1.0
    return (field - position) / (field - 1)


def performance(mean_s_fin: float, mean_s_start: float) -> float:
    """s = 0.85 mean(s_fin) + 0.15 mean(s_start)"""
    return FINISHER_WEIGHT * mean_s_fin + (1 - FINISHER_WEIGHT) * mean_s_start


# Step 3: expected performance

def e_top(leader_points: float, rival_points: list[float]) -> float:
    """E_top = max(2.1, 1.5 + 2 * sum_j T_j^2 / (T_1^2 + T_j^2))"""
    t1 = leader_points ** 2
    total = sum(t ** 2 / (t1 + t ** 2) for t in rival_points if t1 + t ** 2 > 0)
    return max(2.1, 1.5 + 2 * total)


def expected_position(etop: float, g: int, k: float) -> float:
    """E = min(E_top + (G - 2)(1 - K), G - 2)"""
    return min(etop + (g - 2) * (1 - k), g - 2)


def expected_score(e: float, g: int) -> float:
    """s_E = (G - E) / (G - 1)"""
    return (g - e) / (g - 1)


def floor(k: float) -> float:
    """F: 0.15 for the weakest car, falling linearly to 0 at K = 0.5.

    The source gives the floor's endpoints (0.15 for the worst car, 0 for
    midfield and top cars) but not its exact equation; this linear form
    matches both endpoints and the worked midfield example.
    """
    return FLOOR_MAX * max(0.0, 1 - 2 * k)


def gamma(f: float, s_e: float) -> float:
    """gamma = ln((0.5 - F) / (1 - F)) / ln(s_E)"""
    return math.log((0.5 - f) / (1 - f)) / math.log(s_e)


# Step 4: final rating

def rating(s: float, f: float, g: float) -> float:
    """D = F + (1 - F) * s^gamma"""
    return f + (1 - f) * max(s, 0.0) ** g
