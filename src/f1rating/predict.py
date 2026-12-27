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
# Qualifying pace: a team's best lap as a % gap to pole, averaged over the season and its last third,
# and q_lead, a pace based dominance gap. Tested in December 2026 (README, "Qualifying pace") and left
# out of FEATURES: it moved the 2000 to 2026 backtest by less than simulation noise, before or during
# the season. Pass feats=FEATURES + QUAL_FEATURES to use it.
QUAL_FEATURES = ["q_gap_full", "q_gap_late", "q_lead"]
FEATURES = BASE_FEATURES + DOMINANCE_FEATURES
MIN_STARTS = 5
_RACES = None           # per race results, cached by season_tables() for the in-season mode
_QGAPS = None           # per race qualifying gaps, cached by season_tables()

# Honest uncertainty (step 3). Each switch is backtested on its own; see README.
SKILL_PRIOR_SEASONS = 1.0   # pull toward the rookie average by m / (career seasons + m); best of 0, 1, 2
UNCERTAINTY = {
    "experience_nu": True,   # driver surprise sized by how many rated seasons the driver has (kept: small gain)
    "reset_tau": True,       # bigger team surprise in rule reset years, sized from past resets (kept: small gain)
    "best_tau": False,       # bigger team surprise for last year's best car (tested, made the backtest worse)
}
IN_SEASON_PRIOR = 10    # preseason estimate counts as this many races of evidence (best of 3, 6, 10 after race 6)
IN_SEASON_SURPRISE_FLOOR = 0.0  # surprises never shrink below this share of their preseason size
DOMINANT_TEAM_PRIOR = 5 # drivers of a car clearly ahead this season lean harder on their own results (best of 3, 5, 10)


# Data -------------------------------------------------------------------------

def qualifying_gaps(max_gap: float = 7.0) -> pd.DataFrame:
    """Each team's best qualifying lap per race as a % gap to pole (capped to limit wet or broken sessions)."""
    q = pd.read_csv(improved.RAW / "f1db-races-qualifying-results.csv", low_memory=False)
    q["best"] = q[["timeMillis", "q1Millis", "q2Millis", "q3Millis"]].min(axis=1)
    q = q.dropna(subset=["best"])
    team = q.groupby(["raceId", "year", "round", "constructorId"]).best.min().reset_index()
    team["pole"] = team.groupby("raceId").best.transform("min")
    team["gap"] = ((team.best / team.pole - 1) * 100).clip(upper=max_gap)
    return team


def team_qualifying(gaps: pd.DataFrame, upto_round: int | None = None) -> pd.DataFrame:
    """Season average gap to pole per team (and over the last third of the rounds used)."""
    g = gaps if upto_round is None else gaps[gaps["round"] <= upto_round]
    last = g.groupby("year")["round"].transform("max")
    full = g.groupby(["year", "constructorId"]).gap.mean().rename("q_full")
    late = g[g["round"] > last * 2 / 3].groupby(["year", "constructorId"]).gap.mean().rename("q_late")
    out = pd.concat([full, late], axis=1).reset_index()
    out["q_late"] = out.q_late.fillna(out.q_full)
    return out


def season_tables(seasons: pd.DataFrame | None = None):
    """Per race results, team strength by season, driver ratings and next team."""
    r = improved.race_results()
    r = r[~r.sharedCar]
    global _RACES
    _RACES = r
    last = r.groupby("year")["round"].transform("max")
    r["late"] = r["round"] > last * 2 / 3

    team = r.groupby(["year", "constructorId"]).agg(pts=("uni_pts", "sum"), n=("uni_pts", "size"))
    late = r[r.late].groupby(["year", "constructorId"]).agg(pts=("uni_pts", "sum"), n=("uni_pts", "size"))
    cars = pd.DataFrame({"car_full": team.pts / team.n, "car_late": late.pts / late.n}).reset_index()
    cars["car_late"] = cars.car_late.fillna(cars.car_full)
    global _QGAPS
    _QGAPS = qualifying_gaps()
    cars = cars.merge(team_qualifying(_QGAPS), on=["year", "constructorId"], how="left")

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


def skill_at(rating: pd.DataFrame, driver: str, year: int, prior: float,
             shrink: float | None = None) -> tuple[float, bool]:
    """Driver rating known at the end of `year`: that season, else a blend of the last two.

    With `shrink` = m > 0 the rating is pulled toward the rookie average by m / (n + m),
    where n is the driver's total rated seasons: one season is pulled hard, a long
    career barely at all.
    """
    m = SKILL_PRIOR_SEASONS if shrink is None else shrink
    d = rating[(rating.driverId == driver) & (rating.year <= year) & (rating.year >= year - 2)]
    if d.empty:
        return prior, True
    d = d.sort_values("year", ascending=False)
    w = np.array([1.0, 0.5, 0.25][: len(d)])
    recent = float((d.D.to_numpy() * w).sum() / w.sum())
    n = rated_seasons(rating, driver, year)
    return (n * recent + m * prior) / (n + m), False


def rated_seasons(rating: pd.DataFrame, driver: str, year: int) -> int:
    return int(((rating.driverId == driver) & (rating.year <= year)).sum())


def features(field: pd.DataFrame, year: int, cars: pd.DataFrame, rating: pd.DataFrame,
             prior: float, qual: pd.DataFrame | None = None) -> pd.DataFrame:
    """Feature rows for drivers racing in `year + 1` for the teams in `field`.

    `qual` replaces last season's qualifying gaps (columns constructorId, q_full, q_late),
    for example with this season's qualifying so far in the in-season mode.
    """
    c = cars[cars.year == year].set_index("constructorId")
    qc = qual.set_index("constructorId") if qual is not None else c[["q_full", "q_late"]].dropna()
    q_slow = qc[["q_full", "q_late"]].quantile(0.9) if len(qc) else pd.Series({"q_full": 3.0, "q_late": 3.0})
    q_rank = qc.q_full.sort_values() if len(qc) else pd.Series(dtype=float)
    q_best = q_rank.index[0] if len(q_rank) > 1 else None
    q_lead_gap = float(q_rank.iloc[1] - q_rank.iloc[0]) if len(q_rank) > 1 else 0.0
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
        rows.append({"n_rated": rated_seasons(rating, drv, year),"car_full": full, "car_late": late_, "skill": skill,
                     "car_full_x_skill": full * (skill - 0.5), "car_late_x_skill": late_ * (skill - 0.5),
                     "reset_x_car_full": reset * full, "reset_x_car_late": reset * late_,
                     "rookie": float(rookie), "new_team": float(not known),
                     "was_best": float(tm == best), "best_lead": float(tm == best) * lead,
                     "best_dominant": float(tm == best and margin >= 1.5),
                     "q_gap_full": float(qc.loc[tm, "q_full"]) if tm in qc.index else float(q_slow.q_full),
                     "q_gap_late": float(qc.loc[tm, "q_late"]) if tm in qc.index else float(q_slow.q_late),
                     "q_lead": float(tm == q_best) * q_lead_gap})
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
    keys = [train.year, train.constructorId]
    team_mean = resid.groupby(keys).transform("mean")
    tau = float(resid.groupby(keys).mean().std())
    nu = float((resid - team_mean).std())
    teams = pd.DataFrame({"resid": team_mean, "year": train.year, "best": train.was_best}).groupby(keys).first()
    reset = teams.year.isin(REG_RESETS)
    within = resid - team_mean
    bucket = train.n_rated.clip(upper=3)
    model.unc = {
        "tau_normal": float(teams.resid[~reset].std()),
        "tau_reset": float(teams.resid[reset].std()),
        "tau_best": float(teams.resid[teams.best == 1].std()),
        "nu_by_exp": {int(b): float(within[bucket == b].std()) for b in sorted(bucket.unique())},
    }
    return model, tau, nu


def surprise_sizes(model, f: pd.DataFrame, year: int, tau: float, nu: float, switches=None):
    """Per team and per driver surprise sizes for the simulation, following UNCERTAINTY."""
    s = {**UNCERTAINTY, **(switches or {})}
    u = getattr(model, "unc", None)
    if u is None or not any(s.values()):
        return tau, nu
    team_tau = {}
    for tm, best in zip(f.constructorId, f.was_best):
        x = u["tau_normal"] if s["reset_tau"] else tau
        if s["reset_tau"] and year in REG_RESETS:
            x = u["tau_reset"]
        if s["best_tau"] and best == 1:
            x = max(x, u["tau_best"])
        team_tau[tm] = x
    nus = f.n_rated.clip(upper=3).map(u["nu_by_exp"]).fillna(nu).to_numpy() if s["experience_nu"] else nu
    return team_tau, nus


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
             sims: int = 5000, seed: int = 0, sprints: int = 0, scale: float | None = None,
             start_points: np.ndarray | None = None, surprise_mult: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mu_s, z_s = pace_map(mu, max(races, 1), dnf, rng)
    teams = field.constructorId.astype("category").cat.codes.to_numpy()
    k = (SURPRISE_SCALE if scale is None else scale) * surprise_mult
    codes = field.constructorId.astype("category")
    if isinstance(tau, dict):
        tau_t = np.array([tau.get(c, np.mean(list(tau.values()))) for c in codes.cat.categories])
    else:
        tau_t = np.full(len(codes.cat.categories), float(tau))
    u = (rng.standard_normal((sims, teams.max() + 1)) * k * tau_t[None, :])[:, teams]
    v = rng.standard_normal((sims, len(mu))) * k * np.broadcast_to(np.asarray(nu, dtype=float), (len(mu),))[None, :]
    mu_draw = np.clip(mu[None, :] + u + v, 0, 25)
    slope_lo = (z_s[1] - z_s[0]) / max(mu_s[1] - mu_s[0], 1e-6)
    slope_hi = (z_s[-1] - z_s[-2]) / max(mu_s[-1] - mu_s[-2], 1e-6)
    z = np.interp(mu_draw, mu_s, z_s)
    z = np.where(mu_draw < mu_s[0], z_s[0] + (mu_draw - mu_s[0]) * slope_lo, z)
    z = np.where(mu_draw > mu_s[-1], z_s[-1] + (mu_draw - mu_s[-1]) * slope_hi, z)

    pts = _season_points(z, races, dnf, rng) if races > 0 else np.zeros_like(z)
    if start_points is not None:
        pts += np.asarray(start_points, dtype=float)[None, :]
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
            sprints: int = 0, scale: float | None = None, feats=None, qual: pd.DataFrame | None = None,
            switches=None):
    """Title odds for `year` given its line up (driverId, constructorId)."""
    cars, drv, rating, race_counts, dnf = tables or season_tables()
    prior = rookie_prior(rating[rating.year < year])
    model, tau, nu = fit(training_rows(cars, drv, rating, prior, upto=year), feats)
    f = features(field, year - 1, cars, rating, prior, qual=qual)
    mu = model.predict(f[model.feats]).clip(min=0)
    tau_s, nu_s = surprise_sizes(model, f, year, tau, nu, switches)
    res = simulate(field, mu, tau_s, nu_s, races, float(dnf.loc[year - 1]), sims=sims, sprints=sprints, scale=scale)
    return res, model, tau, nu


def backtest(first: int = 2000, last: int = 2026, tables=None, sims: int = 4000,
             scale: float | None = None, feats=None, switches=None) -> pd.DataFrame:
    """Predict each season from the data before it, and score the predictions."""
    tables = tables or season_tables()
    cars, drv, rating, race_counts, dnf = tables
    standings = pd.read_csv(improved.RAW / "f1db-seasons-driver-standings.csv")
    champs = standings[standings.positionNumber == 1].set_index("year").driverId
    rows = []
    for y in range(first, last + 1):
        field = drv[(drv.year == y) & (drv.starts >= MIN_STARTS)][["driverId", "constructorId"]]
        res, *_ = predict(y, field, int(race_counts.loc[y]), tables, sims=sims, scale=scale, feats=feats,
                          switches=switches)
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


# In-season updating -----------------------------------------------------------------

def season_so_far(year: int, after: int) -> pd.DataFrame:
    """Each driver's starts, points (25-18-15 system) and points per start in rounds 1 to `after`."""
    r = _RACES if _RACES is not None else improved.race_results().query("~sharedCar")
    s = r[(r.year == year) & (r["round"] <= after)]
    g = s.groupby("driverId").agg(starts=("uni_pts", "size"), points=("uni_pts", "sum"))
    g["pps"] = g.points / g.starts
    team = s.groupby("constructorId").uni_pts.agg(["sum", "size"])
    return g, (team["sum"] / team["size"]).sort_values(ascending=False)


def in_season_dominant(team_pps: pd.Series) -> tuple[str | None, float]:
    """The team clearly ahead so far (15%+ more points per car than the next), and its margin."""
    if len(team_pps) < 2 or team_pps.iloc[0] <= 0:
        return None, 1.0
    margin = float(team_pps.iloc[0] / max(team_pps.iloc[1], 1e-6))
    return (team_pps.index[0] if margin >= 1.15 else None), margin


def predict_in_season(year: int, field: pd.DataFrame, races: int, after: int, tables=None,
                      sims: int = 20000, sprints: int = 0, sprints_done: int = 0, feats=None,
                      prior: float | None = None, dominant_prior: float | None = None,
                      current_qual: bool = False, qual_smooth: float = 0.0):
    """Title odds after `after` rounds: blend the preseason estimate with this season's form.

    Each driver's expected points per race is a weighted average of the preseason
    prediction (worth IN_SEASON_PRIOR races) and their points per start so far.
    Drivers of a car that is clearly ahead this season lean harder on their own
    results (DOMINANT_TEAM_PRIOR), because in those seasons the title is a fight
    between teammates. Points already scored are kept, only the remaining races
    are simulated, and surprises shrink as the season goes on.
    """
    if after <= 0:
        return predict(year, field, races, tables, sims=sims, sprints=sprints, feats=feats)
    tables = tables or season_tables()
    cars, drv, rating, race_counts, dnf = tables
    k = IN_SEASON_PRIOR if prior is None else prior
    kd = DOMINANT_TEAM_PRIOR if dominant_prior is None else dominant_prior

    qual = None
    if current_qual and _QGAPS is not None:
        q = team_qualifying(_QGAPS[_QGAPS.year == year], upto_round=after)
        qual = q[["constructorId", "q_full", "q_late"]] if len(q) else None
    pre, model, tau, nu = predict(year, field, races, tables, sims=200, feats=feats, qual=qual)
    mu0 = field.merge(pre[["driverId", "predicted_pts_per_race"]], on="driverId").predicted_pts_per_race.to_numpy()
    so_far, team_pps = season_so_far(year, after)
    dom_team, margin = in_season_dominant(team_pps)

    n = field.driverId.map(so_far.starts).fillna(0).to_numpy()
    cur = field.driverId.map(so_far.pps).fillna(0).to_numpy()
    if qual_smooth and qual is not None and len(qual) > 3:
        # Team pace from this season's qualifying: fit team points per car on qualifying gap so far,
        # then pull each team's points toward what its qualifying pace says (qualifying is steadier).
        tq = qual.set_index("constructorId").q_full.reindex(team_pps.index).dropna()
        tp = team_pps.reindex(tq.index)
        if len(tq) > 3 and tq.std() > 0:
            b, a = np.polyfit(tq.to_numpy(), tp.to_numpy(), 1)
            fitted = (a + b * tq).clip(lower=0)
            shift = (qual_smooth * (fitted - tp)).reindex(field.constructorId).fillna(0).to_numpy()
            cur = np.clip(cur + shift, 0, 25)
    prior_w = np.where(field.constructorId.to_numpy() == dom_team, kd, k)
    mu = (prior_w * mu0 + n * cur) / (prior_w + n)
    start = field.driverId.map(so_far.points).fillna(0).to_numpy()

    left = max(races - after, 0)
    mult = max(float(np.sqrt(k / (k + after))), IN_SEASON_SURPRISE_FLOOR)
    res = simulate(field, mu, tau, nu, left, float(dnf.loc[year - 1]), sims=sims,
                   sprints=max(sprints - sprints_done, 0), start_points=start, surprise_mult=mult)
    res["points_so_far"] = res.driverId.map(so_far.points).fillna(0)
    res.attrs.update({"after": after, "dominant_team": dom_team, "dominant_margin": margin})
    return res, model, tau, nu


def backtest_in_season(after: int, first: int = 2000, last: int = 2026, tables=None, sims: int = 4000,
                       prior: float | None = None, dominant_prior: float | None = None,
                       feats=None, current_qual: bool = False, qual_smooth: float = 0.0) -> pd.DataFrame:
    """Like backtest(), but each season is predicted after `after` of its rounds."""
    tables = tables or season_tables()
    cars, drv, rating, race_counts, dnf = tables
    standings = pd.read_csv(improved.RAW / "f1db-seasons-driver-standings.csv")
    champs = standings[standings.positionNumber == 1].set_index("year").driverId
    rows = []
    for y in range(first, last + 1):
        field = drv[(drv.year == y) & (drv.starts >= MIN_STARTS)][["driverId", "constructorId"]].reset_index(drop=True)
        res, *_ = predict_in_season(y, field, int(race_counts.loc[y]), after, tables, sims=sims,
                                    prior=prior, dominant_prior=dominant_prior, feats=feats,
                                    current_qual=current_qual, qual_smooth=qual_smooth)
        champ = champs.get(y)
        hit = res[res.driverId == champ]
        rows.append({"year": y, "after": after, "champion": champ,
                     "favourite": res.driverId.iloc[0], "favourite_chance": res.title_chance.iloc[0],
                     "champion_chance": float(hit.title_chance.iloc[0]) if len(hit) else 0.0,
                     "champion_model_rank": int(hit.index[0]) + 1 if len(hit) else None,
                     "field_size": len(res), "dominant_team": res.attrs.get("dominant_team")})
    return pd.DataFrame(rows)
