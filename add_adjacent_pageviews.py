import re
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_DIR / "outputs" / "final_dataset.csv"
OUTPUT_PATH = PROJECT_DIR / "outputs" / "final_dataset_with_adjacent_pageviews.csv"
CACHE_DIR = PROJECT_DIR / "outputs" / "pageview_cache"
CACHE_SUFFIX = "2023_2026"


def safe_slug(name):
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
    return slug or "player"


def add_adjacent_pageviews(dataset):
    required_columns = {"player_name", "date"}
    missing_columns = required_columns.difference(dataset.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    dates = pd.to_datetime(dataset["date"], errors="raise").dt.normalize()
    dataset["previous_day_pageviews"] = float("nan")
    dataset["next_day_pageviews"] = float("nan")
    players_without_cache = []

    for player_name, row_indices in dataset.groupby("player_name", sort=False).groups.items():
        cache_path = CACHE_DIR / f"{safe_slug(player_name)}_{CACHE_SUFFIX}.csv"
        if not cache_path.exists():
            players_without_cache.append(player_name)
            continue

        daily = pd.read_csv(cache_path, parse_dates=["date"])
        if not {"date", "pageviews"}.issubset(daily.columns):
            raise ValueError(f"Pageview cache has unexpected columns: {cache_path}")
        daily["date"] = pd.to_datetime(daily["date"], errors="raise").dt.normalize()
        pageviews_by_date = (
            daily.drop_duplicates("date", keep="last")
            .set_index("date")["pageviews"]
        )
        player_dates = dates.loc[row_indices]
        dataset.loc[row_indices, "previous_day_pageviews"] = player_dates.sub(
            pd.Timedelta(days=1)
        ).map(pageviews_by_date)
        dataset.loc[row_indices, "next_day_pageviews"] = player_dates.add(
            pd.Timedelta(days=1)
        ).map(pageviews_by_date)

    return players_without_cache


def main():
    dataset = pd.read_csv(INPUT_PATH)
    players_without_cache = add_adjacent_pageviews(dataset)

    temporary_path = OUTPUT_PATH.with_name("final_dataset_with_adjacent_pageviews.tmp.csv")
    try:
        dataset.to_csv(temporary_path, index=False)
        temporary_path.replace(OUTPUT_PATH)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print(f"Added adjacent-day pageviews to {OUTPUT_PATH}")
    print(f"Rows: {len(dataset):,}")
    print(
        "Previous-day values:",
        f"{dataset['previous_day_pageviews'].notna().sum():,}",
    )
    print(
        "Next-day values:",
        f"{dataset['next_day_pageviews'].notna().sum():,}",
    )
    if players_without_cache:
        print(
            "Players without a daily pageview cache:",
            ", ".join(sorted(players_without_cache)),
        )


if __name__ == "__main__":
    main()
