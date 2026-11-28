import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import scipy.optimize
from sklearn.isotonic import IsotonicRegression

if not hasattr(scipy.optimize, 'isotonic_regression'):
    def isotonic_regression(y, weights=None, increasing=True):
        x = np.arange(len(y), dtype=float)
        model = IsotonicRegression(increasing=increasing)
        if weights is None:
            model.fit(x, y)
        else:
            model.fit(x, y, sample_weight=weights)
        return model.predict(x)
    scipy.optimize.isotonic_regression = isotonic_regression

from sportsdataverse.wnba import load_wnba_schedule, load_wnba_player_boxscore

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def to_pandas(df):
    return df.to_pandas() if hasattr(df, 'to_pandas') else df.copy()


def wikipedia_title(player_name):
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "titles": player_name.replace(" ", "_"),
        "prop": "info",
        "format": "json",
        "inprop": "url",
    }
    r = requests.get(url, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    for page in pages.values():
        if page.get("missing") is None:
            return page.get("title")
    return None


def wikiviews_daily(title, start, end):
    title_safe = title.replace(" ", "_")
    url = (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/user/{title_safe}/daily/{start}/{end}"
    )
    r = requests.get(url, headers=HEADERS, timeout=60)
    if r.status_code == 404:
        return pd.DataFrame(columns=["date", "pageviews"])
    r.raise_for_status()
    rows = []
    for item in r.json().get("items", []):
        rows.append({
            "date": pd.to_datetime(item["timestamp"], format="%Y%m%d%H").normalize(),
            "pageviews": int(item.get("views", 0)),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("date").drop_duplicates(subset="date").reset_index(drop=True)


def build_pageviews(player_name, start_date, end_date):
    title = wikipedia_title(player_name)
    if title is None:
        raise ValueError(f"No Wikipedia article found for {player_name}")
    df = wikiviews_daily(title, start_date.strftime("%Y%m%d00"), end_date.strftime("%Y%m%d00"))
    df["player"] = player_name
    df["wikipedia_title"] = title
    return df


def main():
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    schedule = to_pandas(load_wnba_schedule([2024, 2025]))
    box = to_pandas(load_wnba_player_boxscore([2024, 2025]))

    schedule["game_date"] = pd.to_datetime(schedule["game_date"], errors="coerce")
    schedule["date"] = schedule["game_date"].dt.normalize()
    box["game_date"] = pd.to_datetime(box["game_date"], errors="coerce")
    box["date"] = box["game_date"].dt.normalize()

    clark = box[box["athlete_display_name"].str.contains("Caitlin Clark", na=False, case=False, regex=False)].copy()
    boston = box[box["athlete_display_name"].str.contains("Aliyah Boston", na=False, case=False, regex=False)].copy()

    clark = clark[["game_id", "game_date", "date", "athlete_display_name", "team_name", "minutes", "points", "assists", "rebounds", "did_not_play"]].copy()
    boston = boston[["game_id", "game_date", "date", "athlete_display_name", "team_name", "minutes", "points", "assists", "rebounds", "did_not_play"]].copy()

    clark["minutes"] = pd.to_numeric(clark["minutes"], errors="coerce")
    clark["points"] = pd.to_numeric(clark["points"], errors="coerce")
    clark["assists"] = pd.to_numeric(clark["assists"], errors="coerce")
    clark["rebounds"] = pd.to_numeric(clark["rebounds"], errors="coerce")
    clark["clark_played"] = clark["did_not_play"].fillna(False).eq(False) & clark["minutes"].fillna(0).gt(0)

    boston["minutes"] = pd.to_numeric(boston["minutes"], errors="coerce")
    boston["points"] = pd.to_numeric(boston["points"], errors="coerce")
    boston["assists"] = pd.to_numeric(boston["assists"], errors="coerce")
    boston["rebounds"] = pd.to_numeric(boston["rebounds"], errors="coerce")
    boston["boston_played"] = boston["did_not_play"].fillna(False).eq(False) & boston["minutes"].fillna(0).gt(0)

    fever_games = schedule[(schedule["home_name"] == "Fever") | (schedule["away_name"] == "Fever")].copy()
    fever_games["game_id"] = pd.to_numeric(fever_games["game_id"], errors="coerce")
    fever_games["date"] = pd.to_datetime(fever_games["date"], errors="coerce").dt.normalize()
    fever_games["opponent"] = np.where(fever_games["home_name"] == "Fever", fever_games["away_name"], fever_games["home_name"])
    fever_games = fever_games[["game_id", "date", "opponent", "home_name", "away_name", "home_score", "away_score"]].copy()

    clark_game_level = fever_games.merge(
        clark[["game_id", "clark_played", "minutes", "points", "assists", "rebounds"]],
        on="game_id",
        how="left",
    )
    clark_game_level["clark_played"] = clark_game_level["clark_played"].fillna(False).astype(bool)

    boston_game_level = fever_games.merge(
        boston[["game_id", "boston_played", "minutes", "points", "assists", "rebounds"]],
        on="game_id",
        how="left",
    )
    boston_game_level["boston_played"] = boston_game_level["boston_played"].fillna(False).astype(bool)

    start_date = pd.Timestamp("2024-04-01")
    end_date = pd.Timestamp("2025-12-31")
    boston_pages = build_pageviews("Aliyah Boston", start_date, end_date)

    all_dates = pd.date_range(start_date, end_date, freq="D")
    daily_pageviews = pd.DataFrame({"date": all_dates})
    daily_pageviews = daily_pageviews.merge(boston_pages[["date", "pageviews"]], on="date", how="left")
    daily_pageviews = daily_pageviews.rename(columns={"pageviews": "boston_pageviews"})
    daily_pageviews["boston_pageviews"] = pd.to_numeric(daily_pageviews["boston_pageviews"], errors="coerce")

    merged = clark_game_level.merge(daily_pageviews, on="date", how="left")
    merged = merged.rename(columns={"minutes": "clark_minutes", "points": "clark_points", "assists": "clark_assists", "rebounds": "clark_rebounds"})
    merged["same_day_pageviews"] = merged["boston_pageviews"]
    merged["next_day_pageviews"] = merged["date"].map(lambda d: daily_pageviews.loc[daily_pageviews["date"] == d + pd.Timedelta(days=1), "boston_pageviews"].values[0] if (d + pd.Timedelta(days=1)) in daily_pageviews["date"].values else np.nan)
    merged["two_day_pageviews"] = merged["date"].map(lambda d: daily_pageviews.loc[daily_pageviews["date"] == d + pd.Timedelta(days=2), "boston_pageviews"].values[0] if (d + pd.Timedelta(days=2)) in daily_pageviews["date"].values else np.nan)

    merged.to_csv(out_dir / "fever_clark_pageviews_merge.csv", index=False)
    boston_pages.to_csv(out_dir / "boston_daily_wikipedia_pageviews.csv", index=False)

    # summary stats
    summary = {
        "n_schedule_rows": int(len(schedule)),
        "n_box_rows": int(len(box)),
        "n_fever_games": int(len(fever_games)),
        "n_clark_box_rows": int(len(clark)),
        "n_boston_box_rows": int(len(boston)),
        "n_clark_games_with_minutes": int(clark["minutes"].notna().sum()),
        "n_clark_games_played": int(clark["clark_played"].sum()),
        "n_boston_games_played": int(boston["boston_played"].sum()),
        "n_daily_pageviews": int(len(boston_pages)),
        "pageview_min": float(boston_pages["pageviews"].min()) if not boston_pages.empty else np.nan,
        "pageview_max": float(boston_pages["pageviews"].max()) if not boston_pages.empty else np.nan,
        "pageview_mean": float(boston_pages["pageviews"].mean()) if not boston_pages.empty else np.nan,
        "same_day_non_missing": int(merged["same_day_pageviews"].notna().sum()),
        "next_day_non_missing": int(merged["next_day_pageviews"].notna().sum()),
        "two_day_non_missing": int(merged["two_day_pageviews"].notna().sum()),
        "shared_game_coverage": int(merged["clark_played"].notna().sum()),
        "fever_games_with_clark": int(merged["clark_played"].sum()),
    }

    pd.DataFrame([summary]).to_csv(out_dir / "feasibility_summary.csv", index=False)

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
