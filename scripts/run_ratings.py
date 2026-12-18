"""Compute season and career ratings and write them to results/.

Usage:  python scripts/run_ratings.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1rating.pipeline import career_ratings, season_ratings  # noqa: E402

OUT = ROOT / "results"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    seasons = season_ratings()
    careers = career_ratings(seasons)
    modern = career_ratings(seasons[seasons.year >= 1996])

    seasons.round(4).to_csv(OUT / "season_ratings.csv", index=False)
    careers.round(4).to_csv(OUT / "career_ratings.csv", index_label="rank")
    modern.round(4).to_csv(OUT / "career_ratings_since_1996.csv", index_label="rank")

    print(f"{len(seasons)} rated seasons, {len(careers)} rated careers")
    print("\nTop 20 careers, 1950 to present:")
    print(careers.head(20)[["name", "rating", "seasons", "first", "last"]].round(3).to_string())


if __name__ == "__main__":
    main()
