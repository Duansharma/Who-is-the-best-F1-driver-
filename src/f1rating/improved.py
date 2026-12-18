"""Improved rating model, built alongside the original four step method.

Changes from the baseline (see README, "Improved model"):
 1. Expected performance is calibrated from the data, so a driver who does
    what cars of that strength usually do rates 0.5.
 2. Car strength for a driver excludes that driver's own results (teammates only).
 3. Car strength is measured per race, over a window of nearby races.
 4. Season ratings are pulled toward 0.5 when they rest on few races.
 5. Every season is rescored with one points system (25-18-15-12-10-8-6-4-2-1).
 6. Driver-caused retirements count as finishing last; mechanical ones are skipped.
 7. A teammate head to head score is blended into each season.
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from . import formulas as fx
from .pipeline import MIN_FINISHES, RAW, TEAM, load_results, field_sizes

POINTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
WINDOW = 3            # rounds either side of a race used to judge the car
SEASON_PRIOR = 3      # races at 0.5 added to every season rating
H2H_WEIGHT = 0.3      # share of the season rating from beating the teammate
H2H_PRIOR = 2         # comparisons at 0.5 added to the head to head score
ERAS = [(1950, 1969), (1970, 1989), (1990, 2009), (2010, 2100)]

DRIVER_ERROR = {
    "Accident", "Collision", "Spun off", "Spun Off", "Spin", "Collision damage",
    "Accident damage", "Stalled", "Accident on formation lap", "Caused collision with Trulli",
}


def race_results() -> pd.DataFrame:
    """Every started car with uniform points, field sizes and an eligibility flag."""
    r = load_results().join(field_sizes(load_results()), on="raceId")
    r["uni_pts"] = r.positionNumber.where(r.classified).map(POINTS).fillna(0.0)
    r["driver_error"] = ~r.classified & r.reasonRetired.isin(DRIVER_ERROR) & (r.positionText == "DNF")
    r["eligible"] = (r.classified | r.driver_error) & ~r.sharedCar
    r["s_fin"] = np.where(r.classified, (r.finishers - r.positionNumber) / (r.finishers - 1).clip(lower=1), 0.0)
    r["s_start"] = np.where(r.classified, (r.starters - r.positionNumber) / (r.starters - 1).clip(lower=1), 0.0)
    r["s_race"] = fx.FINISHER_WEIGHT * r.s_fin + (1 - fx.FINISHER_WEIGHT) * r.s_start
    return r


def per_race_car_strength(r: pd.DataFrame) -> pd.DataFrame:
    """K for every driver in every race, judged on nearby races without that driver."""
    r = r.copy()
    r["team"] = r.constructorId + "/" + r.engineManufacturerId
    rounds = r[["raceId", "year", "round"]].drop_duplicates()
    cars = r[~r.sharedCar | ~r.duplicated(["raceId", "driverNumber"])]
    out = []
    for year, season in rounds.groupby("year"):
        s_cars = cars[cars.year == year]
        for rid, rnd in zip(season.raceId, season["round"]):
            w = s_cars[(s_cars["round"] - rnd).abs() <= WINDOW]
            team = w.groupby("team").agg(pts=("uni_pts", "sum"), starts=("uni_pts", "size"))
            mine = w.groupby(["team", "driverId"]).agg(pts=("uni_pts", "sum"), starts=("uni_pts", "size"))
            here = r[(r.raceId == rid) & r.eligible]
            rate = team.pts / team.starts
            for idx, tm, drv in zip(here.index, here.team, here.driverId):
                tp, ts = team.loc[tm, ["pts", "starts"]]
                dp, ds = mine.loc[(tm, drv), ["pts", "starts"]] if (tm, drv) in mine.index else (0.0, 0)
                own = (tp - dp) / (ts - ds) if ts - ds > 0 else tp / ts
                vals = rate.drop(tm)
                n = len(vals) + 1
                rank = 1 + int((vals > own).sum()) if own > 0 else n
                lo, hi = min(vals.min(), own), max(vals.max(), own)
                k = fx.car_strength(fx.k_rank(rank, n), fx.k_pts(own, lo, hi))
                out.append((idx, k))
    k = pd.Series(dict(out), name="K_race")
    return r.join(k)


def calibrate(r: pd.DataFrame) -> pd.DataFrame:
    """Expected race score for each car strength, fitted per era (monotone in K)."""
    r = r.copy()
    r["s_E_race"] = np.nan
    e = r[r.eligible & r.K_race.notna()]
    for lo, hi in ERAS:
        m = e.year.between(lo, hi)
        iso = IsotonicRegression(y_min=0.02, y_max=0.98, increasing=True, out_of_bounds="clip")
        iso.fit(e.loc[m, "K_race"], e.loc[m, "s_race"])
        r.loc[e.index[m], "s_E_race"] = iso.predict(e.loc[m, "K_race"])
    return r


def head_to_head(r: pd.DataFrame) -> pd.DataFrame:
    """Share of races a driver beat their teammate, among races both were eligible."""
    e = r[r.eligible].copy()
    e["rank"] = np.where(e.classified, e.positionNumber, 999.0)
    pairs = e.merge(e, on=["raceId", "year", *TEAM], suffixes=("", "_tm"))
    pairs = pairs[(pairs.driverId != pairs.driverId_tm) & ~(pairs.driver_error & pairs.driver_error_tm)]
    pairs["win"] = (pairs["rank"] < pairs.rank_tm).astype(float)
    h = pairs.groupby(["year", "driverId"]).agg(h2h_wins=("win", "sum"), h2h_n=("win", "size")).reset_index()
    h["H"] = (h.h2h_wins + H2H_PRIOR * 0.5) / (h.h2h_n + H2H_PRIOR)
    return h


def season_ratings() -> pd.DataFrame:
    r = calibrate(per_race_car_strength(race_results()))
    e = r[r.eligible]
    team = (r[~r.sharedCar].groupby(["year", "driverId", *TEAM]).size().rename("n").reset_index()
            .sort_values("n", ascending=False).drop_duplicates(["year", "driverId"]).drop(columns="n"))
    g = e.groupby(["year", "driverId"]).agg(
        races=("raceId", "size"), finishes=("classified", "sum"), errors=("driver_error", "sum"),
        avg_finish=("positionNumber", "mean"), s=("s_race", "mean"),
        s_E=("s_E_race", "mean"), K=("K_race", "mean"), G=("starters", "median"),
    ).reset_index()
    g = g[g.finishes >= MIN_FINISHES].merge(team, on=["year", "driverId"])
    g["F"] = g.K.map(fx.floor)
    g["gamma"] = [fx.gamma(f, se) for f, se in zip(g.F, g.s_E)]
    g["D_cal"] = [fx.rating(s, f, gm) for s, f, gm in zip(g.s, g.F, g.gamma)]
    g = g.merge(head_to_head(r), on=["year", "driverId"], how="left")
    g["H"] = g.H.fillna(0.5)
    g["D_blend"] = (1 - H2H_WEIGHT) * g.D_cal + H2H_WEIGHT * g.H
    g["D"] = (g.races * g.D_blend + SEASON_PRIOR * 0.5) / (g.races + SEASON_PRIOR)
    g["E"] = g.G - g.s_E * (g.G - 1)

    base = _baseline_team_positions()
    names = pd.read_csv(RAW / "f1db-drivers.csv", usecols=["id", "name"]).rename(columns={"id": "driverId"})
    g = g.merge(names, on="driverId").merge(base, on=["year", *TEAM], how="left")
    cols = ["year", "driverId", "name", "constructorId", "engineManufacturerId", "C", "K", "G", "E", "s_E",
            "F", "gamma", "races", "finishes", "errors", "avg_finish", "s", "D_cal",
            "h2h_wins", "h2h_n", "H", "D"]
    return g[cols].sort_values(["year", "D"], ascending=[True, False]).reset_index(drop=True)


def _baseline_team_positions() -> pd.DataFrame:
    from .pipeline import team_table
    return team_table(load_results())[["year", *TEAM, "C"]]


CAREER_PRIOR = 3        # seasons at 0.5 added to the time weighted score
SD_PRIOR = 3            # seasons at the average spread added to each driver's spread
CONSISTENCY_WEIGHT = 0.5
BOOTSTRAP = 2000


def career_ratings(seasons: pd.DataFrame, min_seasons: int = 2, seed: int = 0) -> pd.DataFrame:
    """Career tables: plain average, time + consistency score, peaks and a 90% range."""
    rng = np.random.default_rng(seed)
    grp = seasons.groupby(["driverId", "name"]).D
    c = grp.agg(average="mean", seasons="size", sd="std").reset_index()
    span = seasons.groupby("driverId").year.agg(first="min", last="max")
    c = c.join(span, on="driverId")
    c = c[c.seasons >= min_seasons].copy()

    pooled_var = np.nanmean(c.sd ** 2)
    n = c.seasons
    var = ((n - 1) * c.sd.fillna(0) ** 2 + SD_PRIOR * pooled_var) / ((n - 1) + SD_PRIOR)
    c["consistency_sd"] = np.sqrt(var)
    total = grp.sum().reset_index(level=1, drop=True).reindex(c.driverId).values
    c["time_weighted"] = (total + CAREER_PRIOR * 0.5) / (n + CAREER_PRIOR)
    c["score"] = c.time_weighted - CONSISTENCY_WEIGHT * (c.consistency_sd - np.sqrt(pooled_var))

    by_driver = {d: g.D.to_numpy() for d, g in seasons.groupby("driverId")}
    peak3, peak5, lo, hi = [], [], [], []
    for d in c.driverId:
        v = np.sort(by_driver[d])[::-1]
        peak3.append(v[:3].mean() if len(v) >= 3 else np.nan)
        peak5.append(v[:5].mean() if len(v) >= 5 else np.nan)
        boot = rng.choice(v, size=(BOOTSTRAP, len(v)), replace=True).mean(axis=1)
        lo.append(np.percentile(boot, 5))
        hi.append(np.percentile(boot, 95))
    c["peak3"], c["peak5"], c["range_low"], c["range_high"] = peak3, peak5, lo, hi

    c = c.sort_values("score", ascending=False).reset_index(drop=True)
    c.index += 1
    c["average_rank"] = c.average.rank(ascending=False, method="min").astype(int)
    return c[["driverId", "name", "score", "average", "average_rank", "time_weighted", "consistency_sd",
              "peak3", "peak5", "range_low", "range_high", "seasons", "first", "last"]]
