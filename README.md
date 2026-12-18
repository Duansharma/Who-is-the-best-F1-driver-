# Who is the best F1 driver?

A data driven attempt to answer the oldest argument in Formula 1.

## Data

All raw data lives in `data/raw/` and comes from [F1DB](https://github.com/f1db/f1db),
an open database covering every World Championship race from 1950 to the present
(licensed CC BY 4.0).

Current snapshot: 1950 through the 2026 Abu Dhabi Grand Prix (77 seasons, 1,172 races, 921 drivers).

To refresh it:

```bash
python scripts/fetch_data.py
```

### Key files

| File | What it holds |
|------|---------------|
| `f1db-drivers.csv` | Every driver, with nationality and career totals |
| `f1db-races.csv` | Every race: date, circuit, season, round |
| `f1db-races-race-results.csv` | Finishing positions, points, laps, retirements, grid slot |
| `f1db-races-qualifying-results.csv` | Qualifying positions and times |
| `f1db-races-starting-grid-positions.csv` | Actual grid after penalties |
| `f1db-races-sprint-race-results.csv` | Sprint results (2021 onward) |
| `f1db-races-fastest-laps.csv` | Fastest lap per driver per race |
| `f1db-races-pit-stops.csv` | Pit stop timing (recent era) |
| `f1db-seasons-driver-standings.csv` | Final championship standings by season |
| `f1db-seasons-entrants-drivers.csv` | Which driver drove for which team each season (teammate pairs) |
| `f1db-constructors.csv`, `f1db-engines.csv`, `f1db-chassis.csv` | Car and team info |

Records join on IDs such as `driverId`, `constructorId`, and `raceId`.

## Method

Coming soon.
