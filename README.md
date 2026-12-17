# Does a Star Lift Everyone on the Court?
### Caitlin Clark and Attention Spillovers in the WNBA

Avishkar Rawal · Nikita Jadhav. Applied Econometrics (EC4102), Monsoon Semester 2026–27.

## What this project asks?

Does Caitlin Clark playing in a WNBA game make people look up the *other* players in that game more? We measure attention with daily English Wikipedia pageviews for each player and compare games Clark played with the 44 Indiana Fever games she missed (mostly through injury in 2025).

## Main findings

- **Opponents:** about **35% more** game-day pageviews when Clark plays (coefficient 0.303, s.e. 0.080, p < 0.01). There is no effect the day before the game, and the effect lasts into the next day. It holds within a season and passes both placebo tests and all robustness checks.
- **Teammates:** the estimate is +51% but very imprecise (s.e. 0.352). It falls to +8% within a season, so we treat it as **inconclusive**.
- **Teammates vs opponents:** we cannot statistically reject that the two effects are equal (p = 0.75).

## Files in this folder

| File | What it is |
|---|---|
| `clark_final_analysis.ipynb` | The full analysis. Runs from the raw data and reproduces every number, table and figure in the paper. |
| `clark_final_analysis.html` | The same notebook with all outputs, viewable in any browser without Python. |
| `final_dataset_with_adjacent_pageviews.csv` | The dataset (never edited; all cleaning happens in the notebook). |
| `fig2_causal_diagram.png` | The causal diagram (Figure 2). It is a drawn diagram, not computed from data; the notebook displays it. |
| `notebook_outputs/` | Every table as a CSV, every figure (Figures 1–6) as a PNG, and `verification.csv` (paper vs notebook check). |
| `data_build/` | The script that creates the dataset from the original sources (see *How the dataset was built*). |
| `trade_check.ipynb` | A check added after the paper: does the result hold once players who changed teams are accounted for? Its table is `notebook_outputs/table9_trade_check.csv`. |
| `clark_final_paper.pdf` | The final paper. |
| `requirements.txt` | Python packages (with tested versions) for the notebook and the data build. |
| `.gitignore` | Keeps caches, checkpoints and temporary files out of Git. |

## How to run the analysis

1. Install Python 3.10 or newer and the packages:
   ```
   pip install -r requirements.txt
   ```
   (or only the analysis packages: `pip install pandas numpy matplotlib scipy pyfixest jupyter`)
   (Tested with Python 3.13, pandas 3.0.5, numpy 2.5.3, matplotlib 3.11.2, scipy 1.18.1, pyfixest 0.70.0.)
2. Keep the CSV and `fig2_causal_diagram.png` in the same folder as the notebook.
3. Open the notebook and choose **Run All**, or run it from the command line:
   ```
   jupyter nbconvert --to notebook --execute clark_final_analysis.ipynb
   ```
   It takes about 1–2 minutes. All random steps use fixed seeds, so the results are identical every time.

## What the notebook does, section by section

| Section | Content | In the paper |
|---|---|---|
| 0 | Setup and helper functions | |
| 1 | Load and clean the data, build the variables | Section 3 |
| 2 | Descriptive tables, attention over time, causal diagram | Tables 1, 2, 7 · Figures 1, 2 |
| 3 | Main regressions (OLS → fixed effects), R² and adjusted R² | Table 4 · Figure 3 |
| 4 | Test of equal effects for teammates and opponents (β_T = β_O) | Section 5.2 |
| 5 | Timing (day before / game day / day after) and performance check | Table 5 · Figure 4 |
| 6 | Placebo tests: day before, and a fake "Fever game" on the same date (200 draws) | Table 6 · Figure 5 |
| 7 | Robustness checks | Table 8 · Figure 6 |
| 8 | Other numbers quoted in the text | Sections 4–5 |
| 9 | **Verification:** 247 numbers from the paper compared with the notebook; all match | All |
| A | Permutation test (used in the slides, not in the paper) | Slides |

## Trade check (added after the paper)

`trade_check.ipynb` asks whether players who changed teams drive the result. `teammate` and `opponent` already follow the team a player played for in each game, but the player fixed effect keeps one level of popularity across teams, and the player-by-season model only lets it change between seasons. 124 of the 292 players played for more than one team in 2024–2026, and 55 changed team in the middle of a season (10 of them into or out of the Fever).

| Check | Opponents | Teammates |
|---|---|---|
| Main specification (4) | 0.303*** (0.080) | 0.412 (0.352) |
| Player × team fixed effects | 0.307*** (0.081) | 0.666 (0.440) |
| Player × team × season fixed effects | 0.283*** (0.078) | 0.159 (0.132) |
| Drop mid-season movers | 0.299*** (0.081) | 0.557 (0.378) |
| Drop everyone who changed team | 0.216** (0.094) | 0.265* (0.142) |

Two-way clustered standard errors in parentheses. The opponent effect holds once team changes are accounted for. The last row keeps only players who never moved, fewer than half the rows, so its smaller estimate partly reflects who those players are. The teammate estimate stays imprecise. It runs in under a minute with the same packages as the main notebook.

## How the dataset was built (optional step)

You do **not** need this to run the analysis; the dataset is already included. It is here so the data can be traced back to its sources.

`data_build/master_ds_cerator.py` is a single self-contained script that:
1. downloads ESPN WNBA player box scores for 2023–2026 (SportsDataverse release files);
2. marks the games where Clark was listed in the box score and where she actually played;
3. finds each player's English Wikipedia article and downloads daily pageviews (Wikimedia Pageviews API, user traffic only), caching them per player in `outputs/pageview_cache/`;
4. merges game-day pageviews onto each player-game, then adds the pageviews on the day before and the day after;
5. writes `outputs/final_dataset_with_adjacent_pageviews.csv`.

To rebuild:
```
pip install -r requirements.txt
cd data_build
python master_ds_cerator.py
```
Notes:
- It needs internet access, and downloading pageviews for about 300 players takes several minutes (the script waits 1 second between requests to respect the API).
- Pageviews are read from `outputs/pageview_cache/` when it exists, so reruns with the same cache give the same numbers. A fresh download can differ slightly because Wikimedia occasionally revises counts.
- `scikit-learn` is only a fallback for older SciPy versions; with the SciPy version in `requirements.txt` it is not used.
- **Verified:** running this exact script with our pageview cache produced a file byte-for-byte identical to the included dataset (MD5 `daed185ae6a9c686cbf015b891b5dc1b`, 27,458 rows, 36 columns).

## Data

- **Sources:** ESPN WNBA schedules and box scores (SportsDataverse) and daily pageviews from the Wikimedia Pageviews API.
- **Raw file:** 27,458 player-game rows, 19 May 2023 to 29 October 2026.
- **Cleaning:** drop the 4 All-Star games, 1 duplicate row, the 2023 season, Clark's own rows and 534 rows with missing pageviews.
- **Analysis sample:** **20,924 player-games**, 292 players, 927 games, 343 game dates (2024–2026).

Key columns used from the raw file:

| Column | Meaning |
|---|---|
| `athlete_id`, `player_name` | Player |
| `date`, `season`, `season_type`, `game_id` | Game (season type 2 = regular, 3 = playoffs) |
| `team_name`, `opponent_team_name`, `home_away` | Who played whom, and where |
| `caitlin_played_in_game` | 1 if Clark actually played in that Fever game (our treatment) |
| `same_game_as_clark` | 1 if Clark was listed in the box score (used only as a robustness check; it is 1 in 34 of the 44 games she missed) |
| `pageviews`, `previous_day_pageviews`, `next_day_pageviews` | Wikipedia pageviews on the game day, the day before and the day after |
| `minutes`, `points`, `did_not_play` | Performance (used only as a check) |

## Method in one paragraph

The outcome is ln(1 + game-day pageviews). The main model regresses it on *Teammate × ClarkPlayed* and *Opponent × ClarkPlayed*, with player fixed effects (each player's usual popularity), date fixed effects (anything common to all players that day), Fever-game indicators and a home dummy. This compares Fever-game players with players in other games on the same date, when Clark plays versus when she does not. Standard errors are clustered by player and by date. A second model uses player-by-season fixed effects so that only within-season variation is used.

## Limitations

Clark's absences were not random (mostly one injury spell in 2025), within-season variation comes mainly from that one season, the teammate estimate rests on about 33 Fever players, and Wikipedia pageviews measure only one kind of attention.
