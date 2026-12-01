# Applied Econ: Caitlin Clark and WNBA Player Attention

This project builds a player-day panel of WNBA games and matches it with daily
English Wikipedia pageviews to study exposure to Caitlin Clark.

## Main output

The primary 2023-2026 deliverables are:

- `outputs/wnba_full_caitlin_exposure_panel_2023_2026.csv`
- `outputs/wnba_full_caitlin_exposure_panel_summary_2023_2026.csv`
- `outputs/wnba_player_wikipedia_articles_2023_2026.csv`
- `outputs/wnba_pageview_request_errors_2023_2026.csv`

The panel contains WNBA player-game observations, Caitlin Clark exposure
indicators, performance fields, and daily Wikipedia pageviews.

The 2023 season is the pre-Clark period. The panel uses player-game rows for
2023-2026 and merges Wikipedia pageviews on player name and game date.

## Source layout

- `build_full_clark_exposure_panel.py`: builds the full 2023-2026 exposure panel
- `add_adjacent_pageviews.py`: adds previous- and next-calendar-day pageviews to a copy of the final dataset using the downloaded daily pageview caches
- `main_pipeline.py`: runs the broader project pipeline
- `clark_exposure_eda.py`: performs exposure-based exploratory analysis
- `wnba_seasonality_clark.py`: analyzes seasonality and Clark exposure
- `src/`: shared data-loading and analysis helpers
- `outputs/`: generated datasets, plots, and cache files

## Rebuilding

Use a Python environment with the project dependencies installed, for example:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install pandas numpy scipy scikit-learn requests sportsdataverse matplotlib seaborn
python build_full_clark_exposure_panel.py
```

Generated pageview requests are cached in `outputs/pageview_cache/`.

To create `outputs/final_dataset_with_adjacent_pageviews.csv` with the
calendar-day-before and calendar-day-after pageviews, run:

```powershell
python add_adjacent_pageviews.py
```

Rows without an available player pageview cache retain blank adjacent-day values.
