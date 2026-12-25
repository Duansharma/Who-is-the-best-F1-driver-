"""Ask the F1 driver ratings questions from the terminal.

Examples:
    python3 f1.py top 10
    python3 f1.py top 10 --since 2020
    python3 f1.py driver "Max Verstappen"
    python3 f1.py season 2021
    python3 f1.py compare Hamilton Verstappen
    python3 f1.py team ferrari
    python3 f1.py graph Alonso
    python3 f1.py predict                (2027 title odds)
    python3 f1.py predict 2026 --after-race 6   (odds after 6 rounds of a season)
    python3 f1.py --baseline top 10      (original four step method)
"""
import argparse
import subprocess
import sys
import unicodedata
import webbrowser
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
MODEL = "improved"

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 500)


def plain(text: str) -> str:
    """Lower case with accents removed, so 'hulkenberg' finds 'Hülkenberg'."""
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()


def load() -> pd.DataFrame:
    SEASONS = RES / MODEL / "season_ratings.csv"
    if not SEASONS.exists():
        print("No results yet, running the ratings first...")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_ratings.py")], check=True)
    s = pd.read_csv(SEASONS)
    s["key"] = s.name.map(plain)
    return s


def find_driver(s: pd.DataFrame, query: str) -> str:
    q = plain(query)
    names = s.loc[s.key.str.contains(q, regex=False), "name"].unique()
    exact = [n for n in names if plain(n) == q]
    if exact:
        return exact[0]
    if len(names) == 1:
        return names[0]
    if not len(names):
        sys.exit(f"No rated driver matches '{query}'. Try part of the surname, e.g. 'hamilton'.")
    counts = s[s.name.isin(names)].name.value_counts()
    pick = counts.index[0]
    others = ", ".join(n for n in counts.index[1:])
    print(f"('{query}' also matches {others}; showing {pick}. Use the full name for another.)\n")
    return pick


def careers(s: pd.DataFrame, min_seasons: int) -> pd.DataFrame:
    if MODEL == "improved":
        from f1rating.improved import career_ratings
        c = career_ratings(s, min_seasons).rename(columns={"score": "rating"})
        return c[["name", "rating", "average", "peak3", "range_low", "range_high", "seasons", "first", "last"]]
    c = s.groupby("name").agg(rating=("D", "mean"), seasons=("D", "size"),
                              first=("year", "min"), last=("year", "max"),
                              best=("D", "max")).reset_index()
    c = c[c.seasons >= min_seasons].sort_values("rating", ascending=False).reset_index(drop=True)
    c.index += 1
    return c


def season_cols(d: pd.DataFrame) -> pd.DataFrame:
    out = d[["year", "name", "constructorId", "C", "K", "E", "avg_finish", "finishes", "D"]].copy()
    out.columns = ["year", "driver", "team", "team pos", "car K", "expected pos", "avg finish", "finishes", "rating"]
    return out.round(3)


def cmd_top(a, s):
    if a.since:
        s = s[s.year >= a.since]
    if a.until:
        s = s[s.year <= a.until]
    c = careers(s, a.min_seasons)
    span = f"{a.since or s.year.min()} to {a.until or s.year.max()}"
    print(f"Top {a.n} careers, {span}, {MODEL} model (at least {a.min_seasons} rated seasons)\n")
    print(c.head(a.n).round(3).to_string())


def cmd_driver(a, s):
    name = find_driver(s, a.name)
    d = s[s.name == name].sort_values("year")
    rank = careers(s, 2)
    r = rank.index[rank.name == name]
    if len(r):
        print(f"{name}: career rating {rank.loc[r[0], 'rating']:.3f}, rank {r[0]} of {len(rank)} ({MODEL} model)\n")
    else:
        print(f"{name}: average season rating {d.D.mean():.3f}, not ranked (needs 2 rated seasons)\n")
    print(season_cols(d).drop(columns="driver").to_string(index=False))


def cmd_season(a, s):
    d = s[s.year == a.year].sort_values("D", ascending=False)
    if d.empty:
        sys.exit(f"No rated drivers in {a.year}.")
    print(f"{a.year}: {len(d)} rated drivers, best to worst\n")
    out = season_cols(d).drop(columns="year").reset_index(drop=True)
    out.index += 1
    print(out.to_string())


def cmd_compare(a, s):
    names = [find_driver(s, n) for n in a.names]
    c = careers(s, 1).set_index("name").loc[names]
    print(c.round(3).to_string(), "\n")
    wide = s[s.name.isin(names)].pivot_table(index="year", columns="name", values="D")[names]
    print("Season ratings\n" + wide.round(3).to_string(na_rep="  -"))


def cmd_team(a, s):
    q = plain(a.team)
    d = s[s.constructorId.map(plain).str.contains(q, regex=False)].sort_values("D", ascending=False)
    if d.empty:
        sys.exit(f"No team matches '{a.team}'. Teams look like: ferrari, mclaren, red-bull, mercedes, williams.")
    print(f"Best driver seasons in a '{a.team}' car\n")
    out = season_cols(d.head(a.n)).reset_index(drop=True)
    out.index += 1
    print(out.to_string())


def cmd_graph(a, s):
    import plotly.graph_objects as go
    names = [find_driver(s, n) for n in a.names]
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    fig = go.Figure()
    for i, name in enumerate(names):
        d = s[s.name == name].sort_values("year")
        col = colors[i % len(colors)]
        fig.add_trace(go.Scatter3d(
            x=d.year, y=d.K, z=d.D, mode="lines+markers", name=name,
            line=dict(color=col, width=5), marker=dict(size=5, color=col),
            customdata=d[["constructorId", "avg_finish"]],
            hovertemplate=f"<b>{name}</b> %{{x}}<br>%{{customdata[0]}}<br>Car strength %{{y:.2f}}"
                          "<br>Avg finish %{customdata[1]:.1f}<br>Rating %{z:.3f}<extra></extra>"))
    fig.update_layout(title=" vs ".join(names) + ": rating by season and car strength",
                      scene=dict(xaxis_title="Season", yaxis_title="Car strength K", zaxis_title="Rating D",
                                 yaxis_range=[0, 1], zaxis_range=[0, 1]),
                      paper_bgcolor="#ffffff", height=700)
    out = RES / "graphs" / ("driver_" + "_vs_".join(plain(n).replace(" ", "-") for n in names) + ".html")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"Saved {out.relative_to(ROOT)}, opening it in your browser")
    webbrowser.open(out.as_uri())


def cmd_predict(a, s):
    suffix = f"_after_race_{a.after_race}" if a.after_race else ""
    f = RES / "prediction" / f"{a.year}_title_odds{suffix}.csv"
    if not f.exists():
        cmd = [sys.executable, str(ROOT / "scripts" / "predict_champion.py"), "--year", str(a.year), "--no-backtest"]
        if a.after_race:
            cmd += ["--after-race", str(a.after_race)]
        print("Running the prediction (about 30 seconds)...")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    p = pd.read_csv(f, index_col="rank")
    keep = ["name", "team", "title_chance", "top3_chance"] + (["points_so_far"] if "points_so_far" in p else []) + ["expected_points"]
    out = p[keep].head(a.n).copy()
    for c in ("title_chance", "top3_chance"):
        out[c] = (out[c] * 100).round(1).astype(str) + "%"
    out["expected_points"] = out.expected_points.round(0).astype(int)
    when = f"after race {a.after_race}" if a.after_race else "before the season"
    print(f"{a.year} drivers' title odds {when}, from 20,000 simulated seasons\n")
    print(out.to_string())


def main() -> None:
    p = argparse.ArgumentParser(prog="python3 f1.py", description="Ask the F1 driver ratings questions.",
                                epilog=__doc__.split("Examples:")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", action="store_true", help="use the original four step method")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("top", help="best careers")
    t.add_argument("n", type=int, nargs="?", default=10)
    t.add_argument("--since", type=int, help="only count seasons from this year")
    t.add_argument("--until", type=int, help="only count seasons up to this year")
    t.add_argument("--min-seasons", type=int, default=2, help="rated seasons needed (default 2)")
    t.set_defaults(fn=cmd_top)

    d = sub.add_parser("driver", help="one driver's season by season ratings")
    d.add_argument("name")
    d.set_defaults(fn=cmd_driver)

    se = sub.add_parser("season", help="every rated driver in one year")
    se.add_argument("year", type=int)
    se.set_defaults(fn=cmd_season)

    c = sub.add_parser("compare", help="compare two or more drivers")
    c.add_argument("names", nargs="+")
    c.set_defaults(fn=cmd_compare)

    tm = sub.add_parser("team", help="best driver seasons for a team")
    tm.add_argument("team")
    tm.add_argument("n", type=int, nargs="?", default=15)
    tm.set_defaults(fn=cmd_team)

    g = sub.add_parser("graph", help="3D graph of one or more drivers' careers")
    g.add_argument("names", nargs="+")
    g.set_defaults(fn=cmd_graph)

    pr = sub.add_parser("predict", help="next season's title odds")
    pr.add_argument("year", type=int, nargs="?", default=2027)
    pr.add_argument("n", type=int, nargs="?", default=10)
    pr.add_argument("--after-race", type=int, default=0, help="odds after this many rounds of the season")
    pr.set_defaults(fn=cmd_predict)

    a = p.parse_args()
    global MODEL
    MODEL = "baseline" if a.baseline else "improved"
    a.fn(a, None if a.fn is cmd_predict else load())


if __name__ == "__main__":
    main()
