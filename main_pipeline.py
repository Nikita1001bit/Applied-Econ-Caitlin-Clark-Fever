import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.compat import ensure_scipy_compat
from src.data_sources import (
    build_all_player_daily_dataset,
    build_boston_dataset,
    download_aliyah_pageviews,
    load_wnba_recent_data,
    write_outputs,
)

ensure_scipy_compat()

project_dir = Path(__file__).resolve().parent
outputs_dir = project_dir / "outputs"
outputs_dir.mkdir(exist_ok=True)

schedule, box = load_wnba_recent_data(seasons=(2024, 2025, 2026))

# Boston analysis
boston_df = build_boston_dataset(schedule, box)
# keep real daily pageviews for Aliyah Boston
boston_pv = download_aliyah_pageviews(schedule, box)
merged = boston_df.merge(boston_pv, on="date", how="left")
merged["clark_played"] = merged["caitlin_clark_played"].fillna(False).astype(bool)
merged["same_day_pageviews"] = pd.to_numeric(merged["pageviews"], errors="coerce")
merged["next_day_pageviews"] = merged["date"].map(
    lambda d: boston_pv.set_index("date").get("pageviews", pd.Series(dtype=float)).reindex([d + pd.Timedelta(days=1)]).iloc[0]
    if (d + pd.Timedelta(days=1)) in boston_pv["date"].values else np.nan
)
merged["two_day_pageviews"] = merged["date"].map(
    lambda d: boston_pv.set_index("date").get("pageviews", pd.Series(dtype=float)).reindex([d + pd.Timedelta(days=2)]).iloc[0]
    if (d + pd.Timedelta(days=2)) in boston_pv["date"].values else np.nan
)
merged = merged.sort_values("date").reset_index(drop=True)
merged.to_csv(project_dir / "boston_clark_pageviews_eda.csv", index=False)

# master dataset for a small set of players
master = build_all_player_daily_dataset(schedule, box)
master.to_csv(outputs_dir / "master_player_day_dataset.csv", index=False)

# descriptive summary after merge
summary = {
    "n_games": schedule.shape[0],
    "n_player_game_obs": box.shape[0],
    "n_pageview_obs": len(boston_pv),
    "n_successfully_merged": int(merged.notna().all(axis=1).sum()),
    "n_missing_pageviews": int(merged["pageviews"].isna().sum()),
    "n_players_with_wiki": 1,
    "clark_on": int(merged["clark_played"].sum()),
    "clark_off": int((~merged["clark_played"]).sum()),
    "teammate_exposure": int((merged["caitlin_clark_played"] & merged["boston_played"]).sum()),
    "opponent_exposure": 0,
}

# try to record summary using actual outputs
summary_df = pd.DataFrame([summary])
summary_df.to_csv(outputs_dir / "data_quality_summary.csv", index=False)

write_outputs(project_dir, outputs_dir, merged, master, summary_df)
print("Boston merged dataset rows:", merged.shape[0])
print("Boston pageviews rows:", len(boston_pv))
print("Master dataset rows:", master.shape[0])
print("Files saved in", outputs_dir)
