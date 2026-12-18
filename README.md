# Who is the best F1 driver?

A data driven attempt to answer the oldest argument in Formula 1.

Drivers are rated on where they finished **relative to what their car should have achieved**, not on raw finishing position. A driver who finishes eighth in a weak car can rate higher than one who finishes fourth in the fastest car.

## Results

Ratings run from 0 to 1. A rating of **0.5 means the driver finished exactly where their car was expected to**. Above 0.5 means they beat expectations; below means they fell short.

### Best careers, 1950 to 2026

| Rank | Driver | Rating | Rated seasons | Years |
|---:|:---|---:|---:|:---|
| 1 | James Hunt | 0.764 | 6 | 1973 to 1978 |
| 2 | Max Verstappen | 0.752 | 12 | 2015 to 2026 |
| 3 | Jaime Alguersuari | 0.737 | 2 | 2010 to 2011 |
| 4 | Jean-Éric Vergne | 0.735 | 3 | 2012 to 2014 |
| 5 | Tom Pryce | 0.730 | 2 | 1975 to 1976 |
| 6 | Oliver Bearman | 0.722 | 2 | 2025 to 2026 |
| 7 | Sébastien Buemi | 0.720 | 3 | 2009 to 2011 |
| 8 | John Surtees | 0.716 | 2 | 1964 to 1971 |
| 9 | Carlos Pace | 0.713 | 4 | 1973 to 1976 |
| 10 | Jean Alesi | 0.713 | 11 | 1990 to 2001 |

Full tables are in [`results/`](results):

- `season_ratings.csv`: every rated driver season, with every intermediate value (K, E, s, F, gamma, D)
- `career_ratings.csv`: career averages, 1950 to present
- `career_ratings_since_1996.csv`: career averages using only 1996 onward

### 3D graphs

Interactive graphs live in [`results/graphs/`](results/graphs). Download and open `index.html` in a browser (GitHub shows HTML as code), then drag to rotate, scroll to zoom and hover for details.

- `season_cloud.html`: every rated season by year, car strength and rating
- `formula_surface.html`: the rating the formula gives for any car strength and performance score
- `career_paths.html`: season by season ratings for the top careers

## Method

Ratings are calculated once per driver per season in four steps.

### 1. Car strength

For each team each season:

```
K_rank = 1 - (C - 1) / (N - 1)            C = constructors' position, N = number of teams
K_pts  = (T - T_min) / (T_max - T_min)    T = constructors' points
K      = 0.5 K_rank + 0.5 K_pts
```

The best car gets K = 1 and the worst gets K = 0. A driver who changed teams mid season is assigned the team they started the most races for.

### 2. Driver performance

Only races where the driver was a classified finisher count. A driver needs at least **6 classified finishes** in a season to be rated.

```
s_fin   = (finishers - position) / (finishers - 1)    compared with classified finishers
s_start = (starters  - position) / (starters  - 1)    compared with every car that started
s       = 0.85 mean(s_fin) + 0.15 mean(s_start)
```

### 3. Expected performance

```
E_top = max(2.1, 1.5 + 2 Σ_j T_j² / (T_1² + T_j²))   T_1 = leader's points, j = every other team
E     = min(E_top + (G - 2)(1 - K), G - 2)            G = cars in the field
s_E   = (G - E) / (G - 1)                             expected share of the field beaten
F     = 0.15 max(0, 1 - 2K)                           floor: 0.15 for the worst car, 0 from midfield up
γ     = ln((0.5 - F) / (1 - F)) / ln(s_E)             curve shape
```

E_top rises above 2.1 when the title fight is close, so a leading car with a strong rival is held to a slightly less strict standard.

### 4. Final rating

```
D = F + (1 - F) s^γ
```

This guarantees D = 0.5 when s = s_E, D = 1 for a perfect season, and D = F for finishing last every race. A career rating is the average of a driver's season ratings, with at least **2 rated seasons** required.

### Data handling decisions

- **Constructor standings.** Official standings start in 1958 and, before about 2000, leave out teams that scored no points. Every team that started a race is included; zero point teams tie for last. For 1950 to 1957, and for McLaren in 2007 (excluded from the championship), team points are the sum of their drivers' points.
- **Teams** are identified by constructor plus engine (for example Cooper Climax and Cooper Maserati are separate cars), matching how the official standings list them.
- **G** is the median number of starters per race that season.
- **Indianapolis 500** (part of the championship 1950 to 1960) is excluded, since regular F1 teams rarely entered.
- **Shared drives** (two drivers in one car, mostly 1950s) are not scored, though the car still counts toward the field size.
- **Floor.** The method fixes the floor at 0.15 for the weakest car and 0 for midfield and top cars. The linear form above is the assumption used between those points.

### Known limitations

- Car strength comes from team results, which include the drivers' own results. A dominant driver can make their car look stronger than it was, raising the bar they are judged against.
- DNFs are skipped entirely, so neither mechanical failures nor driver errors affect a rating.
- Older seasons had fewer races and more retirements, so fewer drivers reach 6 classified finishes and early careers have fewer rated seasons.

### Validation

Using only 1996 to 2025 the pipeline reproduces the method's original findings closely: Max Verstappen first (0.749), Rubens Barrichello closest to 0.5 (0.503), Oscar Piastri lowest (0.456), and Verstappen's 2023 at 0.880. `tests/test_formulas.py` checks every equation against its worked examples.

## Ask it questions

```bash
python3 f1.py top 10                        # best careers
python3 f1.py top 10 --since 2020           # best careers using only seasons from 2020
python3 f1.py driver "Max Verstappen"       # every season: team, car strength, expected vs actual
python3 f1.py season 2021                   # every rated driver that year, best to worst
python3 f1.py compare Hamilton Verstappen   # careers side by side
python3 f1.py team ferrari                  # best driver seasons in a Ferrari
python3 f1.py graph Alonso Hamilton         # 3D career graph, opens in your browser
python3 f1.py --help                        # all options
```

Names ignore case and accents, and part of a name works (`hulkenberg`, `leclerc`).

## Usage

```bash
pip install pandas plotly pytest
python scripts/fetch_data.py     # refresh raw data
python scripts/run_ratings.py    # write results/
python scripts/make_graphs.py    # write results/graphs/
python -m pytest tests           # check the formulas
```

## Data

All raw data lives in `data/raw/` and comes from [F1DB](https://github.com/f1db/f1db), an open database covering every World Championship race from 1950 to the present (licensed CC BY 4.0). Current snapshot: 1950 through the 2026 Abu Dhabi Grand Prix.

| File | What it holds |
|------|---------------|
| `f1db-races-race-results.csv` | Finishing positions, points, laps, retirements, grid slot |
| `f1db-seasons-constructor-standings.csv` | Final constructors' standings by season (1958 onward) |
| `f1db-races.csv` | Every race: date, circuit, season, round |
| `f1db-drivers.csv` | Every driver, with nationality and career totals |
| `f1db-races-qualifying-results.csv` | Qualifying positions and times |
| `f1db-seasons-entrants-drivers.csv` | Which driver drove for which team each season |

Records join on IDs such as `driverId`, `constructorId`, and `raceId`.
