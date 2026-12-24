"""Build season and career ratings from the raw F1DB CSVs."""
from pathlib import Path

import pandas as pd

from . import formulas as fx

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"

NOT_STARTED = {"DNQ", "DNPQ", "DNS", "DNP", "EX"}
MIN_FINISHES = 6        # classified finishes needed for a season rating
MIN_SEASONS = 2         # rated seasons needed for a career rating
TEAM = ["constructorId", "engineManufacturerId"]


def load_results() -> pd.DataFrame:
    """Race results for cars that started, Indianapolis 500 excluded."""
    r = pd.read_csv(RAW / "f1db-races-race-results.csv", low_memory=False)
    races = pd.read_csv(RAW / "f1db-races.csv", usecols=["id", "grandPrixId"])
    indy = set(races.loc[races.grandPrixId == "indianapolis", "id"])
    r = r[~r.raceId.isin(indy) & ~r.positionText.isin(NOT_STARTED)].copy()
    r["classified"] = r.positionText.str.isnumeric()
    return r


def field_sizes(r: pd.DataFrame) -> pd.DataFrame:
    """Finishers and starters per race, counting a shared car once."""
    return pd.DataFrame({
        "finishers": r[r.classified].groupby("raceId").positionNumber.max(),
        "starters": r.groupby("raceId").driverNumber.nunique(),
    }).fillna({"finishers": 0})


# Step 1 -----------------------------------------------------------------

def team_table(r: pd.DataFrame) -> pd.DataFrame:
    """One row per team per season: position C, points T, N, car strength K."""
    teams = r[["year", *TEAM]].drop_duplicates()
    official = pd.read_csv(RAW / "f1db-seasons-constructor-standings.csv")
    official = official[["year", *TEAM, "positionNumber", "points"]]
    summed = r.groupby(["year", *TEAM]).points.sum().reset_index()

    t = teams.merge(official, on=["year", *TEAM], how="left")
    t = t.merge(summed, on=["year", *TEAM], how="left", suffixes=("", "_sum"))
    t["points_sum"] = t.points_sum.fillna(0.0)
    # Before 1958 there is no constructors' table. A team excluded from the
    # table (McLaren 2007) also keeps the points its drivers scored.
    no_table = t.year < 1958
    excluded = (t.points.fillna(0) <= 0) & (t.points_sum > 0) & ~no_table
    t.loc[no_table | excluded, "points"] = t.points_sum
    t["points"] = t.points.fillna(0.0)
    # A team listed twice in one season (Force India 2018, restructured midyear) counts once.
    t = t.sort_values("points", ascending=False).drop_duplicates(["year", *TEAM])
    reranked = set(t.loc[no_table | excluded, "year"])

    rows = []
    for year, s in t.groupby("year"):
        s = s.copy()
        n = len(s)
        if year not in reranked:
            pos = s.positionNumber.copy()
        else:
            pos = s.points.rank(method="min", ascending=False)
        pos[s.points <= 0] = n                       # zero-point teams tie for last
        pos = pos.fillna(n)
        s["C"], s["N"] = pos.astype(int), n
        lo, hi = s.points.min(), s.points.max()
        s["K_rank"] = [fx.k_rank(c, n) for c in s.C]
        s["K_pts"] = [fx.k_pts(p, lo, hi) for p in s.points]
        s["K"] = [fx.car_strength(a, b) for a, b in zip(s.K_rank, s.K_pts)]
        leader = s.points.idxmax()
        s["E_top"] = fx.e_top(s.points[leader], s.points.drop(leader).tolist())
        rows.append(s)
    return pd.concat(rows)[["year", *TEAM, "C", "N", "points", "K_rank", "K_pts", "K", "E_top"]]


# Step 2 -----------------------------------------------------------------

def driver_performance(r: pd.DataFrame, fields: pd.DataFrame) -> pd.DataFrame:
    """Per driver season: classified finishes, mean s_fin, mean s_start, s."""
    fin = r[r.classified & ~r.sharedCar].join(fields, on="raceId")
    fin["s_fin"] = [fx.share_beaten(p, f) for p, f in zip(fin.positionNumber, fin.finishers)]
    fin["s_start"] = [fx.share_beaten(p, n) for p, n in zip(fin.positionNumber, fin.starters)]
    perf = fin.groupby(["year", "driverId"]).agg(
        finishes=("raceId", "size"),
        avg_finish=("positionNumber", "mean"),
        s_fin=("s_fin", "mean"),
        s_start=("s_start", "mean"),
    ).reset_index()
    perf["s"] = [fx.performance(a, b) for a, b in zip(perf.s_fin, perf.s_start)]
    return perf


def main_team(r: pd.DataFrame) -> pd.DataFrame:
    """The team each driver started the most races for in each season."""
    counts = r[~r.sharedCar].groupby(["year", "driverId", *TEAM]).size().rename("n").reset_index()
    counts = counts.sort_values("n", ascending=False).drop_duplicates(["year", "driverId"])
    return counts.drop(columns="n")


# Steps 3 and 4 ------------------------------------------------------------

def season_ratings() -> pd.DataFrame:
    r = load_results()
    fields = field_sizes(r)
    teams = team_table(r)

    g = (fields.join(r.drop_duplicates("raceId").set_index("raceId").year)
         .groupby("year").starters.median().round().astype(int).rename("G"))

    df = (driver_performance(r, fields)
          .merge(main_team(r), on=["year", "driverId"])
          .merge(teams, on=["year", *TEAM])
          .join(g, on="year"))
    df = df[df.finishes >= MIN_FINISHES].copy()

    df["E"] = [fx.expected_position(et, n, k) for et, n, k in zip(df.E_top, df.G, df.K)]
    df["s_E"] = [fx.expected_score(e, n) for e, n in zip(df.E, df.G)]
    df["F"] = [fx.floor(k) for k in df.K]
    df["gamma"] = [fx.gamma(f, se) for f, se in zip(df.F, df.s_E)]
    df["D"] = [fx.rating(s, f, gm) for s, f, gm in zip(df.s, df.F, df.gamma)]

    names = pd.read_csv(RAW / "f1db-drivers.csv", usecols=["id", "name"]).rename(columns={"id": "driverId"})
    df = df.merge(names, on="driverId")
    cols = ["year", "driverId", "name", "constructorId", "engineManufacturerId", "C", "N", "points",
            "K", "G", "E_top", "E", "s_E", "F", "gamma", "finishes", "avg_finish",
            "s_fin", "s_start", "s", "D"]
    return df[cols].sort_values(["year", "D"], ascending=[True, False]).reset_index(drop=True)


def career_ratings(seasons: pd.DataFrame) -> pd.DataFrame:
    c = seasons.groupby(["driverId", "name"]).agg(
        rating=("D", "mean"),
        seasons=("D", "size"),
        first=("year", "min"),
        last=("year", "max"),
        best_season=("D", "max"),
        worst_season=("D", "min"),
    ).reset_index()
    c = c[c.seasons >= MIN_SEASONS].sort_values("rating", ascending=False).reset_index(drop=True)
    c.index += 1
    return c
