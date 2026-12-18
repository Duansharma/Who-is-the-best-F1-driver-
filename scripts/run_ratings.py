"""Compute baseline and improved ratings and write them to results/.

Usage:  python3 scripts/run_ratings.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1rating import improved, pipeline  # noqa: E402

OUT = ROOT / "results"
BANDS, LABELS = [0, 1, 2, 3, 5, 8, 40], ["1st", "2nd", "3rd", "4th-5th", "6th-8th", "9th+"]


def calibration(base: pd.DataFrame, imp: pd.DataFrame) -> pd.DataFrame:
    """Average season rating by the team's constructors' position. 0.5 everywhere is ideal."""
    rows = {}
    for name, d in (("baseline", base), ("improved", imp)):
        band = pd.cut(d.C, BANDS, labels=LABELS)
        rows[name] = d.groupby(band, observed=True).D.mean()
    t = pd.DataFrame(rows).round(3)
    t.index.name = "team position"
    return t


def main() -> None:
    (OUT / "baseline").mkdir(parents=True, exist_ok=True)
    (OUT / "improved").mkdir(parents=True, exist_ok=True)

    base = pipeline.season_ratings()
    base.round(4).to_csv(OUT / "baseline" / "season_ratings.csv", index=False)
    pipeline.career_ratings(base).round(4).to_csv(OUT / "baseline" / "career_ratings.csv", index_label="rank")
    pipeline.career_ratings(base[base.year >= 1996]).round(4).to_csv(
        OUT / "baseline" / "career_ratings_since_1996.csv", index_label="rank")

    print("Building improved ratings (about 30 seconds)...")
    imp = improved.season_ratings()
    imp.round(4).to_csv(OUT / "improved" / "season_ratings.csv", index=False)
    careers = improved.career_ratings(imp)
    careers.round(4).to_csv(OUT / "improved" / "career_ratings.csv", index_label="rank")
    improved.career_ratings(imp[imp.year >= 1996]).round(4).to_csv(
        OUT / "improved" / "career_ratings_since_1996.csv", index_label="rank")

    cal = calibration(base, imp)
    cal.to_csv(OUT / "calibration.csv")

    print(f"{len(imp)} rated seasons, {len(careers)} rated careers\n")
    print("Average season rating by team position (0.5 is ideal):")
    print(cal.to_string(), "\n")
    print("Top 20 careers, improved model (time + consistency score):")
    print(careers.head(20)[["name", "score", "average", "peak3", "seasons", "first", "last"]].round(3).to_string())


if __name__ == "__main__":
    main()
