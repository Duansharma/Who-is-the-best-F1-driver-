# Season line ups for predictions

One CSV per season: `driverId,constructorId`, using F1DB ids (see `data/raw/f1db-drivers.csv` and `f1db-constructors.csv`).

`2027.csv` is the confirmed 2027 grid as published by Formula 1 in December 2026
(https://www.formula1.com/en/latest/article/2027-f1-line-ups-confirmed-in-full-who-is-on-the-grid-for-next-season.4CSw0BzYUotJ459iJ8jEGX).
If a seat changes, edit the file and rerun `python3 scripts/predict_champion.py`.
