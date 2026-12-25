"""Predict next season's drivers' champion.

1. A regression learned from every season to season change since 1958 predicts
   each driver's points per start next year from what is known at the end of
   this year: how strong their next team's car was (whole season and the last
   third), the driver's improved model rating, and whether rules reset.
2. A simulation runs the season race by race thousands of times. Each run draws
   a team wide surprise (a car better or worse than expected), a driver surprise,
   race to race noise and retirements, then scores 25-18-15-12-10-8-6-4-2-1.
3. A driver's title chance is the share of runs they win.

The surprise sizes come from how wrong the regression was in past seasons, and
the whole method is backtested by predicting every season from 2000 on using
only the data that existed before it.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from . import improved
from .improved import POINTS

REG_RESETS = {1961, 1966, 1983, 1989, 1995, 1998, 2009, 2014, 2017, 2022, 2026}
POINTS_BY_PLACE = np.array([POINTS.get(p, 0) for p in range(1, 41)], dtype=float)
SPRINT_POINTS = np.array([8, 7, 6, 5, 4, 3, 2, 1] + [0] * 32, dtype=float)
SURPRISE_SCALE = 0.75     # chosen by backtest: best log score among 0.5, 0.75, 1.0
BASE_FEATURES = ["car_full", "car_late", "skill", "car_full_x_skill", "car_late_x_skill",
                 "reset_x_car_full", "reset_x_car_late", "rookie", "new_team"]
# Last year's best car, and how far ahead it was: huge leads tend to shrink, narrow ones to grow.
DOMINANCE_FEATURES = ["was_best", "best_lead", "best_dominant"]
FEATURES = BASE_FEATURES + DOMINANCE_FEATURES
MIN_STARTS = 5


# Data -------------------------------------------------------------------------

def season_tables(seasons: pd.DataFrame | None = None):
    """Per race results, team strength by season, driver ratings and next team."""
    r = improved.race_results()
    r = r[~r.sharedCar]
    last = r.groupby("year")["round"].transform("max")
    r["late"] = r["round"] > last * 2 / 3

    team = r.groupby(["year", "constructorId"]).agg(pts=("uni_pts", "sum"), n=("uni_pts", "size"))
    late = r[r.late].groupby(["year", "constructorId"]).agg(pts=("uni_pts", "sum"), n=("uni_pts", "size"))
    cars = pd.DataFrame({"car_full": team.pts / team.n, "car_late": late.pts / late.n}).reset_index()
    cars["car_late"] = cars.car_late.fillna(cars.car_full)

    drv = r.groupby(["year", "driverId"]).agg(pps=("uni_pts", "mean"), starts=("uni_pts", "size")).reset_index()
    main = (r.groupby(["year", "driverId", "constructorId"]).size().rename("n").reset_index()
            .sort_values("n", ascending=False).drop_duplicates(["year", "driverId"]))
    drv = drv.merge(main[["year", "driverId", "constructorId"]], on=["year", "driverId"])

    if seasons is None:
        seasons = improved.season_ratings()
    rating = seasons[["year", "driverId", "D"]]
    races = r.groupby("year").raceId.nunique()
    dnf = (~r.classified).groupby(r.year).mean()
    return cars, drv, rating, races, dnf


def rookie_prior(rating: pd.DataFrame) -> float:
    first = rating.sort_values("year").drop_duplicates("driverId")
    return float(first.D.mean())


def skill_at(rating: pd.DataFrame, driver: str, year: int, prior: float) -> tuple[float, bool]:
    """Driver rating known at the end of `year`: that season, else a blend of the last two."""
    d = rating[(rating.driverId == driver) & (rating.year <= year) & (rating.year >= year - 2)]
    if d.empty:
        return prior, True
    d = d.sort_values("year", ascending=False)
    w = np.array([1.0, 0.5, 0.25][: len(d)])
    return float((d.D.to_numpy() * w).sum() / w.sum()), False


def features(field: pd.DataFrame, year: int, cars: pd.DataFrame, rating: pd.DataFrame,
             prior: float) -> pd.DataFrame:
    """Feature rows for drivers racing in `year + 1` for the teams in `field`."""
    c = cars[cars.year == year].set_index("constructorId")
    weak = cars[cars.year == year][["car_full", "car_late"]].quantile(0.1)
    reset = float(year + 1 in REG_RESETS)
    ranked = c.car_full.sort_values(ascending=False)
    best = ranked.index[0] if len(ranked) else None
    margin = float(ranked.iloc[0] / max(ranked.iloc[1], 1e-6)) if len(ranked) > 1 else 1.0
    lead = float(np.log(min(margin, 4.0)))
    rows = []
    for drv, tm in zip(field.driverId, field.constructorId):
        known = tm in c.index
        full, late_ = (c.loc[tm, "car_full"], c.loc[tm, "car_late"]) if known else (weak.car_full, weak.car_late)
        skill, rookie = skill_at(rating, drv, year, prior)
        rows.append({"car_full": full, "car_late": late_, "skill": skill,
                     "car_full_x_skill": full * (skill - 0.5), "car_late_x_skill": late_ * (skill - 0.5),
                     "reset_x_car_full": reset * full, "reset_x_car_late": reset * late_,
                     "rookie": float(rookie), "new_team": float(not known),
                     "was_best": float(tm == best), "best_lead": float(tm == best) * lead,
                     "best_dominant": float(tm == best and margin >= 1.5)})
    return pd.concat([field.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def training_rows(cars, drv, rating, prior, upto: int) -> pd.DataFrame:
    """Every (season t -> t+1) driver change with t+1 before `upto`."""
    out = []
    for y in range(1958, upto):
        nxt = drv[(drv.year == y + 1) & (drv.starts >= MIN_STARTS)]
        if nxt.empty or y + 1 >= upto:
            continue
        f = features(nxt[["driverId", "constructorId"]], y, cars, rating, prior)
        f["target"] = nxt.pps.to_numpy()
        f["year"] = y + 1
        out.append(f)
    return pd.concat(out, ignore_index=True)


# Model ------------------------------------------------------------------------

def fit(train: pd.DataFrame, feats=None):
    feats = feats or FEATURES
    model = Ridge(alpha=1.0).fit(train[feats], train.target)
    model.feats = feats
    resid = train.target - model.predict(train[feats]).clip(min=0)
    team_mean = resid.groupby([train.year, train.constructorId]).transform("mean")
    tau = float(resid.groupby([train.year, train.constructorId]).mean().std())
    nu = float((resid - team_mean).std())
    return model, tau, nu


# Simulation -------------------------------------------------------------------

def _season_points(z: np.ndarray, races: int, dnf: float, rng, table=POINTS_BY_PLACE) -> np.ndarray:
    """z: (sims, drivers) latent pace. Returns (sims, drivers) season points."""
    sims, n = z.shape
    total = np.zeros((sims, n))
    for _ in range(races):
        pace = z + rng.standard_normal((sims, n))
        pace[rng.random((sims, n)) < dnf] = -np.inf
        order = np.argsort(-pace, axis=1)
        place = np.empty_like(order)
        place[np.arange(sims)[:, None], order] = np.arange(n)
        pts = table[place]
        pts[np.isinf(pace)] = 0.0
        total += pts
    return total


def pace_map(mu: np.ndarray, races: int, dnf: float, rng, iters: int = 40, sims: int = 600):
    """Latent pace z for each driver so that simulated points per start match mu.

    Damped, capped steps keep it stable when one driver is far ahead, and the
    pace order is forced to follow the predicted order of mu.
    """
    order = np.argsort(mu, kind="stable")
    target = np.minimum(mu, 0.97 * POINTS_BY_PLACE[0] * (1 - dnf))
    z = (target - target.mean()) / 6.0
    for _ in range(iters):
        got = _season_points(z[None, :].repeat(sims, 0), races, dnf, rng).mean(0) / races
        z = z + np.clip(0.05 * (target - got), -0.25, 0.25)
        zs = np.maximum.accumulate(z[order])          # keep pace in the same order as mu
        z[order] = zs
    return target[order], z[order]


def simulate(field: pd.DataFrame, mu: np.ndarray, tau: float, nu: float, races: int, dnf: float,
             sims: int = 5000, seed: int = 0, sprints: int = 0, scale: float | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mu_s, z_s = pace_map(mu, races, dnf, rng)
    teams = field.constructorId.astype("category").cat.codes.to_numpy()
    k = SURPRISE_SCALE if scale is None else scale
    u = rng.normal(0, k * tau, (sims, teams.max() + 1))[:, teams]
    v = rng.normal(0, k * nu, (sims, len(mu)))
    mu_draw = np.clip(mu[None, :] + u + v, 0, 25)
    slope_lo = (z_s[1] - z_s[0]) / max(mu_s[1] - mu_s[0], 1e-6)
    slope_hi = (z_s[-1] - z_s[-2]) / max(mu_s[-1] - mu_s[-2], 1e-6)
    z = np.interp(mu_draw, mu_s, z_s)
    z = np.where(mu_draw < mu_s[0], z_s[0] + (mu_draw - mu_s[0]) * slope_lo, z)
    z = np.where(mu_draw > mu_s[-1], z_s[-1] + (mu_draw - mu_s[-1]) * slope_hi, z)

    pts = _season_points(z, races, dnf, rng)
    if sprints:
        pts += _season_points(z, sprints, dnf / 2, rng, SPRINT_POINTS)
    pts += rng.random(pts.shape) * 1e-3                         # random tie break
    rank = (-pts).argsort(1).argsort(1)
    out = field.reset_index(drop=True).copy()
    out["predicted_pts_per_race"] = mu
    out["expected_points"] = pts.mean(0)
    out["title_chance"] = (rank == 0).mean(0)
    out["top3_chance"] = (rank < 3).mean(0)
    out["expected_position"] = rank.mean(0) + 1
    return out.sort_values("title_chance", ascending=False).reset_index(drop=True)


# Public entry points ----------------------------------------------------------------

def predict(year: int, field: pd.DataFrame, races: int, tables=None, sims: int = 20000,
            sprints: int = 0, scale: float | None = None, feats=None):
    """Title odds for `year` given its line up (driverId, constructorId)."""
    cars, drv, rating, race_counts, dnf = tables or season_tables()
    prior = rookie_prior(rating[rating.year < year])
    model, tau, nu = fit(training_rows(cars, drv, rating, prior, upto=year), feats)
    f = features(field, year - 1, cars, rating, prior)
    mu = model.predict(f[model.feats]).clip(min=0)
    res = simulate(field, mu, tau, nu, races, float(dnf.loc[year - 1]), sims=sims, sprints=sprints, scale=scale)
    return res, model, tau, nu


def backtest(first: int = 2000, last: int = 2026, tables=None, sims: int = 4000,
             scale: float | None = None, feats=None) -> pd.DataFrame:
    """Predict each season from the data before it, and score the predictions."""
    tables = tables or season_tables()
    cars, drv, rating, race_counts, dnf = tables
    standings = pd.read_csv(improved.RAW / "f1db-seasons-driver-standings.csv")
    champs = standings[standings.positionNumber == 1].set_index("year").driverId
    rows = []
    for y in range(first, last + 1):
        field = drv[(drv.year == y) & (drv.starts >= MIN_STARTS)][["driverId", "constructorId"]]
        res, *_ = predict(y, field, int(race_counts.loc[y]), tables, sims=sims, scale=scale, feats=feats)
        champ = champs.get(y)
        hit = res[res.driverId == champ]
        rows.append({
            "year": y, "champion": champ,
            "favourite": res.driverId.iloc[0], "favourite_chance": res.title_chance.iloc[0],
            "champion_chance": float(hit.title_chance.iloc[0]) if len(hit) else 0.0,
            "champion_model_rank": int(hit.index[0]) + 1 if len(hit) else None,
            "field_size": len(res),
        })
    return pd.DataFrame(rows)


def score(bt: pd.DataFrame) -> dict:
    """How good a backtest is: hit rate, top 3 rate, chance given to champions, log score."""
    gain = np.log2(bt.champion_chance.clip(lower=1e-3)) - np.log2(1 / bt.field_size)
    return {"seasons": len(bt), "favourite_won": int((bt.favourite == bt.champion).sum()),
            "champion_in_top3": int((bt.champion_model_rank <= 3).sum()),
            "avg_chance_given_to_champion": float(bt.champion_chance.mean()),
            "avg_chance_by_blind_guess": float((1 / bt.field_size).mean()),
            "bits_better_than_guessing": float(gain.mean())}
