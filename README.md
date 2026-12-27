# Who is the best F1 driver?

[![Tests](https://github.com/Duansharma/Who-is-the-best-F1-driver-/actions/workflows/tests.yml/badge.svg)](https://github.com/Duansharma/Who-is-the-best-F1-driver-/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Data: F1DB](https://img.shields.io/badge/data-F1DB%20CC%20BY%204.0-lightgrey)](https://github.com/f1db/f1db)
![Seasons](https://img.shields.io/badge/seasons-1950%20to%202026-red)

A data driven attempt to answer the oldest argument in Formula 1.

Drivers are rated on where they finished **relative to what their car should have achieved**, not on raw finishing position. A driver who finishes eighth in a weak car can rate higher than one who finishes fourth in the fastest car.

![Top 10 careers](docs/images/top10.png)

![Original formula vs improved model](docs/images/calibration.png)

<details>
<summary>The math in one image</summary>

![The formulas](docs/images/formulas.png)

</details>

## Who wins in 2027?

![2027 title odds](docs/images/prediction_2027.png)

| Driver | Team | Title chance | Top 3 chance | Expected points |
|:---|:---|---:|---:|---:|
| Max Verstappen | Red Bull | 35.2% | 71.1% | 329 |
| Kimi Antonelli | Mercedes | 22.6% | 62.9% | 311 |
| George Russell | Mercedes | 18.0% | 56.8% | 300 |
| Lando Norris | McLaren | 10.3% | 36.8% | 265 |
| Charles Leclerc | Ferrari | 6.1% | 26.3% | 245 |
| Lewis Hamilton | Ferrari | 4.6% | 21.5% | 234 |
| Oscar Piastri | McLaren | 2.3% | 13.6% | 213 |
| Isack Hadjar | Red Bull | 0.9% | 9.9% | 198 |

No driver outside the top four teams wins in more than 0.1% of simulations. Full table: `results/prediction/2027_title_odds.csv`.

**How it works** (code: `src/f1rating/predict.py`):

1. **Predict each driver's pace.** A regression trained on every season to season change since 1958 (about 1,600 driver seasons) predicts points per race next year from what is known now: the strength of the driver's 2027 team in 2026 (whole season and the last third, to catch late development such as Red Bull's), the driver's improved model rating, rookie status, whether the rules reset, and whether the team had last year's best car and by how much (see below). It explains about half the variation in next season results.
2. **Simulate the season.** Each of 20,000 runs draws a surprise for every team (a car better or worse than expected) and every driver, then races all 24 Grands Prix and 10 Sprints with race to race noise and retirements, scored with the real points systems. A driver's title chance is the share of runs they win.
3. **Size the surprises from history.** How wrong the regression was in past seasons sets how big the surprises are, scaled to the size that predicted past seasons best. Team surprises are bigger in rule reset years, driver surprises are bigger for drivers with few seasons, and a short career's rating is pulled toward the average (see "Honest uncertainty").

**Does it work?** Each season from 2000 to 2026 was predicted using only data from before it:

| Backtest, 27 seasons | Result |
|---|---|
| Model's favourite won the title | 17 times (63%) |
| Champion was in the model's top 3 | 24 times (89%) |
| Average title chance given to the real champion | 41%, against 5% by blind guessing |

Most misses are close calls, with the champion as the model's second or third pick. The bad misses come at rule resets (2009, 2014, 2026), when last year's car order says little; Jenson Button in 2009 was ranked 18th. 2027 keeps the 2026 rules, which suits the model. Full results: `results/prediction/backtest.csv`.

**Dominant cars.** Since 2000, the car with a clear or dominant edge (15% or more points per car than the next team) won the drivers' title 16 times out of 16, and in dominant seasons the title was a fight between its two drivers: the teammate finished second in 7 of 9. But dominance often does not carry over: a dominant car was still the best car the next year only 5 times out of 9, and the model used to overrate last year's dominant team by about 1.7 points per race. So the model now knows whether a team had last year's best car and by how much. It learned that a narrow leader tends to stay ahead while a huge lead tends to shrink. This raised the backtest log score from 2.16 to 2.34 bits better than guessing, mostly by giving more chance to the champions who ended dynasties (Alonso 2005, Hamilton 2014, Verstappen 2021). For 2027 it trims Mercedes slightly after its clear 2026 lead.

During a season, the model also watches for a car that is clearly ahead so far (15% or more points per car than the next team). Its two drivers then lean harder on their own results, because in those seasons the title is a fight between teammates. In the backtest after race 6 this nudged the average chance given to the champion from 71.1% to 72.6%: a small gain, kept because it never hurt.

**During the season.** The model updates after every race: each driver's expected pace becomes a blend of the preseason estimate (worth 10 races of evidence) and their points per start so far, points already scored are kept, only the remaining races are simulated, and surprises shrink as the season goes on. Backtest, 2000 to 2026:

| Predicted | Favourite won | Champion in top 3 | Average chance given to the champion |
|---|---:|---:|---:|
| Before race 1 | 17 of 27 | 24 of 27 | 41% |
| After race 3 | 21 of 27 | 27 of 27 | 62% |
| After race 6 | 22 of 27 | 26 of 27 | 72% |
| After race 10 | 19 of 27 | 26 of 27 | 70% |

The recent misses fix themselves quickly. Chance given to the real champion at each point:

| Season | Champion | Before | After 3 | After 6 | After 10 |
|---|---|---:|---:|---:|---:|
| 2022 | Max Verstappen | 31% | 14% | 78% | 93% |
| 2023 | Max Verstappen | 79% | 95% | 99% | 100% |
| 2024 | Max Verstappen | 96% | 96% | 99% | 100% |
| 2025 | Lando Norris | 18% | 44% | 35% | 28% |
| 2026 | Kimi Antonelli | 1% | 40% | 99% | 93% |

2025 stays hard because it was a teammate fight: Piastri led for much of the season. Odds after race 10 are still overconfident in the middle (favourites given 50 to 80% won 2 of 7). These are mostly close teammate fights; letting surprises shrink more slowly through the season did not change it. Try it: `python3 f1.py predict 2026 --after-race 6`.

**Qualifying pace (tested, not used).** Qualifying should measure a car more cleanly than points, since crashes, strategy and safety cars don't distort it. So each team's best lap as a percentage gap to pole was averaged per season, along with a pace based dominance gap, and tested three ways on 2000 to 2026: as a preseason input, as this season's qualifying during the season, and as a way to smooth each team's points so far. None helped:

| Test | Current model | With qualifying |
|---|---:|---:|
| Before the season, chance given to champion | 39.5% | 40.1% |
| After race 3, chance given to champion | 61.6% | 62.1% |
| After race 6, chance given to champion | 72.7% | 72.8% |
| After race 6, smoothing points with qualifying | 72.7% | 72.0% |

Every difference is within about one point, which is simulation noise, and the favourite hit rate went down as often as up. Points already contain what qualifying knows, and by race 3 the season's results say more than qualifying does. The code stays in `predict.py` for anyone who wants to try it (`feats=FEATURES + QUAL_FEATURES`); details in `results/prediction/qualifying_test.json`.

**Honest uncertainty.** Three changes, each backtested on its own on 2000 to 2026:

1. **Short careers are pulled toward the average.** A driver's rating is pulled toward the rookie average by 1 / (career seasons + 1), so one season counts half and a ten season career barely moves. Average chance given to the champion went from 39.5% to 41.0%.
2. **Driver surprises depend on experience.** Second season drivers were the hardest to predict in history (2.05 points per race of surprise against about 1.6 for everyone else), so their surprises are sized that way. Small gain.
3. **Bigger team surprises in rule reset years** (2.86 against 2.46 points per race, from past resets). Small gain.

A fourth change, a bigger surprise for last year's best car, made the backtest slightly worse and is left out; the dominant car inputs already handle it. Together the three raised the log score from 2.34 to 2.38 bits better than guessing and put the champion in the top 3 one more time, with the same favourite hit rate. The Brier score, another accuracy measure, got slightly worse (0.595 to 0.608), so the overall gain is small.

Calibration, every driver in every season from 2000 to 2026:

| Model gave the driver | Drivers | Average chance | Actually won |
|---|---:|---:|---:|
| 0 to 2% | 460 | 0.2% | 0.4% |
| 2 to 10% | 64 | 4.8% | 4.7% |
| 10 to 25% | 37 | 16.0% | 8.1% |
| 25 to 50% | 16 | 34.6% | 56.2% |
| 50 to 75% | 11 | 60.7% | 45.5% |
| 75 to 100% | 6 | 83.4% | 83.3% |

Long shots and strong favourites are well calibrated. The middle is uneven, but those rows hold only 11 to 37 drivers. The 2026 Antonelli miss barely moves (0.4% to 1.3%): it came from Mercedes finding a huge step at the 2026 rule reset, which no preseason model built on 2025 results can see.

**What it cannot know:** winter development, so a team that finds a big step over the off season will beat these odds; 2027 testing; mid season driver swaps. Rerun it after preseason testing for a sharper view.

## Results

Ratings run from 0 to 1. A rating of **0.5 means the driver did what cars of that strength usually do**. Above 0.5 means they beat expectations; below means they fell short.

The project has two models:

- **Improved model** (headline results): the original method plus fixes for its known biases. See [Improved model](#improved-model).
- **Original method** (baseline): the four step method exactly as designed, kept for comparison. See [Method](#method).

### Best careers, improved model, 1950 to 2026

Ranked by the time and consistency score: drivers who beat their car for many seasons, every season, rank highest.

| Rank | Driver | Score | Average season | 90% range | Rated seasons | Years |
|---:|:---|---:|---:|:---|---:|:---|
| 1 | Jackie Stewart | 0.639 | 0.693 | 0.66 to 0.73 | 6 | 1965 to 1973 |
| 2 | Alain Prost | 0.637 | 0.654 | 0.63 to 0.68 | 13 | 1980 to 1993 |
| 3 | Max Verstappen | 0.633 | 0.685 | 0.62 to 0.75 | 12 | 2015 to 2026 |
| 4 | Ayrton Senna | 0.623 | 0.659 | 0.61 to 0.70 | 10 | 1984 to 1993 |
| 5 | Fernando Alonso | 0.620 | 0.638 | 0.61 to 0.67 | 23 | 2001 to 2026 |
| 6 | Jim Clark | 0.616 | 0.712 | 0.61 to 0.79 | 4 | 1961 to 1967 |
| 7 | Juan Manuel Fangio | 0.611 | 0.738 | 0.66 to 0.82 | 3 | 1951 to 1957 |
| 8 | Michael Schumacher | 0.607 | 0.644 | 0.59 to 0.69 | 18 | 1992 to 2012 |
| 9 | Nelson Piquet | 0.602 | 0.622 | 0.58 to 0.66 | 12 | 1979 to 1991 |
| 10 | Alberto Ascari | 0.591 | 0.738 | 0.65 to 0.83 | 2 | 1952 to 1953 |

**Best peak** (average of a driver's best 3 seasons): Max Verstappen 0.864, Michael Schumacher 0.822, Sebastian Vettel 0.812, Fernando Alonso 0.782, Lewis Hamilton 0.774.

### Best careers, original method

| Rank | Driver | Rating | Rated seasons | Years |
|---:|:---|---:|---:|:---|
| 1 | James Hunt | 0.764 | 6 | 1973 to 1978 |
| 2 | Max Verstappen | 0.752 | 12 | 2015 to 2026 |
| 3 | Jaime Alguersuari | 0.737 | 2 | 2010 to 2011 |
| 4 | Jean-Éric Vergne | 0.735 | 3 | 2012 to 2014 |
| 5 | Tom Pryce | 0.730 | 2 | 1975 to 1976 |

### Why the improved model

If 0.5 truly means "as expected", the average driver in every kind of car should rate about 0.5. Average season rating by the team's constructors' championship position:

| Team position | Original method | Improved model |
|---|---:|---:|
| 1st | 0.358 | 0.592 |
| 2nd | 0.561 | 0.560 |
| 3rd | 0.608 | 0.537 |
| 4th to 5th | 0.650 | 0.523 |
| 6th to 8th | 0.678 | 0.500 |
| 9th or lower | 0.637 | 0.477 |

The original method sets the bar too high for top cars and too low for midfield ones, which is why short midfield careers dominate its top 10. In the improved model the spread is much smaller. Top team drivers still average a bit above 0.5, which is expected: their car strength no longer counts their own results, and top teams hire the best drivers.

### Result files

- `results/improved/` and `results/baseline/`: `season_ratings.csv` (every driver season with every intermediate value), `career_ratings.csv`, `career_ratings_since_1996.csv`
- `results/calibration.csv`: the table above
- `results/prediction/`: 2027 title odds, the season by season backtest (2000 to 2026) and its score, and the in-season backtest after races 0, 3, 6 and 10

### 3D graphs

Interactive graphs live in [`results/graphs/`](results/graphs). Download and open `index.html` in a browser (GitHub shows HTML as code), then drag to rotate, scroll to zoom and hover for details.

- `season_cloud.html`: every rated season by year, car strength and rating (improved model)
- `career_paths.html`: season by season ratings for the top careers (improved model)
- `season_cloud_baseline.html`: the same cloud under the original method
- `formula_surface.html`: the rating the original formula gives for any car strength and performance score

## Method

This is the original four step method, which the baseline results use. The improved model changes it as described in [Improved model](#improved-model).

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

### Known limitations of the original method

The improved model addresses the first two.

- Car strength comes from team results, which include the drivers' own results. A dominant driver can make their car look stronger than it was, raising the bar they are judged against.
- DNFs are skipped entirely, so neither mechanical failures nor driver errors affect a rating.
- Older seasons had fewer races and more retirements, so fewer drivers reach 6 classified finishes and early careers have fewer rated seasons. This applies to both models.
- Which retirements count as driver errors is a judgment call. Collisions count, even though some are another driver's fault.

### Validation

Using only 1996 to 2025 the pipeline reproduces the method's original findings closely: Max Verstappen first (0.749), Rubens Barrichello closest to 0.5 (0.503), Oscar Piastri lowest (0.456), and Verstappen's 2023 at 0.880. `tests/test_formulas.py` checks every equation against its worked examples.

## Improved model

Same structure as the original method, with these changes (code: `src/f1rating/improved.py`):

1. **Calibrated expectation.** Instead of the hand set E_top and linear E formulas, the expected race score s_E for a car of strength K is fitted from the data (a monotone regression of race score on K, fitted separately for 1950 to 1969, 1970 to 1989, 1990 to 2009 and 2010 onward). The floor F and curve shape γ are then applied exactly as before, so D = 0.5 still means "as expected".
2. **No self credit.** A driver's car strength is judged from their teammates' results only, measured as points per start, so a dominant driver no longer raises their own bar.
3. **Per race car strength.** Car strength is measured for every race from the 7 races around it (3 rounds either side) instead of the whole season, so in season development counts.
4. **Small sample correction.** Every season rating gets 3 extra races at 0.5, so a 6 race season can't hit an extreme as easily as a full one.
5. **One points system.** Car strength uses 25, 18, 15, 12, 10, 8, 6, 4, 2, 1 for every era, so 1970s and 2020s points compare fairly.
6. **Driver errors count.** Retirements from accidents, spins and collisions count as finishing last. Mechanical failures are still skipped.
7. **Teammate head to head.** 30% of each season rating is the share of races the driver beat their teammate (with 2 extra comparisons at 0.5).

Career rankings in the improved model:

- **Score** (headline): time weighted average minus a consistency penalty. Time weighting adds 3 seasons at 0.5, so long proven careers keep their rating while 2 season careers are pulled toward average. The consistency penalty is half the amount a driver's season to season spread exceeds the all driver average spread; short careers are assumed to have average spread until they show otherwise. There is no flat bonus per year, so a long career at 0.5 stays at 0.5.
- **Average**: plain mean of season ratings.
- **Peak 3 / Peak 5**: mean of the best 3 or 5 seasons.
- **90% range**: bootstrap range of the career average, resampling seasons. Wide ranges mean few seasons.

## Ask it questions

```bash
python3 f1.py top 10                        # best careers
python3 f1.py top 10 --since 2020           # best careers using only seasons from 2020
python3 f1.py driver "Max Verstappen"       # every season: team, car strength, expected vs actual
python3 f1.py season 2021                   # every rated driver that year, best to worst
python3 f1.py compare Hamilton Verstappen   # careers side by side
python3 f1.py team ferrari                  # best driver seasons in a Ferrari
python3 f1.py graph Alonso Hamilton         # 3D career graph, opens in your browser
python3 f1.py predict                       # 2027 title odds
python3 f1.py predict 2026 --after-race 6   # odds after 6 rounds of a season
python3 f1.py --baseline top 10             # same questions, original method
python3 f1.py --help                        # all options
```

Answers use the improved model unless you add `--baseline`. Names ignore case and accents, and part of a name works (`hulkenberg`, `leclerc`).

## Usage

```bash
pip install -r requirements.txt
python scripts/fetch_data.py     # refresh raw data
python scripts/run_ratings.py    # write results/ (both models, about 30 seconds)
python scripts/make_graphs.py    # write results/graphs/
python scripts/make_readme_charts.py  # rebuild the README images in docs/images/
python scripts/predict_champion.py    # 2027 title odds and the backtest (about a minute)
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

## License

Code: [MIT](LICENSE). Data: [F1DB](https://github.com/f1db/f1db), CC BY 4.0.
