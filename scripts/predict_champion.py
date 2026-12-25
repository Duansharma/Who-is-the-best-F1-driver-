"""Predict next season's drivers' champion, and backtest the method.

Usage:  python3 scripts/predict_champion.py            (2027, 24 races, 10 sprints)
        python3 scripts/predict_champion.py --year 2027 --races 24 --sprints 10 --no-backtest
Writes results/prediction/<year>_title_odds.csv, results/prediction/backtest.csv
and docs/images/prediction_<year>.png. Run scripts/run_ratings.py first.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from f1rating import predict as P  # noqa: E402

OUT = ROOT / "results" / "prediction"


def chart(res: pd.DataFrame, year: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TEXT, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": TEXT, "axes.spines.top": False,
                         "axes.spines.right": False, "text.color": TEXT, "axes.labelcolor": MUTED})
    top = res[res.title_chance >= 0.005].iloc[::-1]
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=150)
    y = list(range(len(top)))
    ax.barh(y, top.title_chance * 100, color=BLUE, height=0.62)
    for i, (c, team) in enumerate(zip(top.title_chance, top.team)):
        ax.text(c * 100 + 0.5, i, f"{c:.0%}   {team}", va="center", fontsize=11)
    ax.set_yticks(y)
    ax.set_yticklabels(top.name)
    ax.set_xlim(0, max(40, top.title_chance.max() * 100 + 12))
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("Chance of winning the drivers' title (%)")
    fig.suptitle(f"Who wins the {year} F1 drivers' title?", x=0.06, ha="left", fontsize=18, fontweight="bold")
    ax.set_title("Share of 20,000 simulated seasons each driver won", loc="left", fontsize=12, color=MUTED)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2027)
    ap.add_argument("--races", type=int, default=24)
    ap.add_argument("--sprints", type=int, default=10)
    ap.add_argument("--sims", type=int, default=20000)
    ap.add_argument("--no-backtest", action="store_true")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    seasons = pd.read_csv(ROOT / "results" / "improved" / "season_ratings.csv")
    tables = P.season_tables(seasons)

    if not a.no_backtest:
        print("Backtesting 2000 to last season (about a minute)...")
        bt = P.backtest(2000, a.year - 1, tables)
        bt.round(4).to_csv(OUT / "backtest.csv", index=False)
        s = P.score(bt)
        (OUT / "backtest_score.json").write_text(json.dumps({k: round(v, 3) for k, v in s.items()}, indent=2))
        print(f"Favourite won {s['favourite_won']} of {s['seasons']} seasons; champion in model's top 3 "
              f"{s['champion_in_top3']} times; average chance given to the champion "
              f"{s['avg_chance_given_to_champion']:.0%} vs {s['avg_chance_by_blind_guess']:.0%} by guessing.\n")

    field = pd.read_csv(ROOT / "data" / "grids" / f"{a.year}.csv")
    res, *_ = P.predict(a.year, field, a.races, tables, sims=a.sims, sprints=a.sprints)
    names = pd.read_csv(ROOT / "data" / "raw" / "f1db-drivers.csv", usecols=["id", "name"])
    teams = pd.read_csv(ROOT / "data" / "raw" / "f1db-constructors.csv", usecols=["id", "name"])
    res = (res.merge(names.rename(columns={"id": "driverId"}), on="driverId")
              .merge(teams.rename(columns={"id": "constructorId", "name": "team"}), on="constructorId")
              .sort_values("title_chance", ascending=False).reset_index(drop=True))
    res.index += 1
    cols = ["name", "team", "title_chance", "top3_chance", "expected_points", "expected_position",
            "predicted_pts_per_race", "driverId", "constructorId"]
    res[cols].round(4).to_csv(OUT / f"{a.year}_title_odds.csv", index_label="rank")
    chart(res, a.year, ROOT / "docs" / "images" / f"prediction_{a.year}.png")

    print(f"{a.year} drivers' title odds ({a.sims:,} simulated seasons, {a.races} races, {a.sprints} sprints):")
    show = res[cols[:6]].head(10).copy()
    for c in ("title_chance", "top3_chance"):
        show[c] = (show[c] * 100).round(1).astype(str) + "%"
    print(show.round(1).to_string())


if __name__ == "__main__":
    main()
