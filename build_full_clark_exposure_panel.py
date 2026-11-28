import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import scipy.optimize

if not hasattr(scipy.optimize, "isotonic_regression"):
    from sklearn.isotonic import IsotonicRegression

    def isotonic_regression(y, weights=None, increasing=True):
        x = np.arange(len(y), dtype=float)
        model = IsotonicRegression(increasing=increasing)
        model.fit(x, y, sample_weight=weights)
        return model.predict(x)

    scipy.optimize.isotonic_regression = isotonic_regression

from sportsdataverse.wnba import load_wnba_player_boxscore


SEASONS = [2023, 2024, 2025, 2026]
START_DATE = pd.Timestamp("2023-01-01")
END_DATE = pd.Timestamp("2026-12-31")
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
CACHE_DIR = OUTPUT_DIR / "pageview_cache"
CACHE_SUFFIX = "2023_2026"
HEADERS = {"User-Agent": "AppliedEconResearch/1.0 (WNBA player-day panel)"}
PERFORMANCE_COLUMNS = [
    "minutes",
    "points",
    "field_goals_made",
    "field_goals_attempted",
    "three_point_field_goals_made",
    "three_point_field_goals_attempted",
    "free_throws_made",
    "free_throws_attempted",
    "offensive_rebounds",
    "defensive_rebounds",
    "rebounds",
    "assists",
    "steals",
    "blocks",
    "turnovers",
    "fouls",
    "plus_minus",
]


def request_with_retry(url, *, params=None, timeout=60):
    last_error = None
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if response.status_code == 404:
                return response
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 2:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 30 * (attempt + 1)
                time.sleep(min(delay, 180))
                continue
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last_error = error
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
    if last_error:
        raise last_error
    response.raise_for_status()


def safe_slug(name):
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
    return slug or "player"


def resolve_wikipedia_titles(player_names):
    resolved_titles = {}
    for offset in range(0, len(player_names), 50):
        names = player_names[offset:offset + 50]
        response = request_with_retry(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "titles": "|".join(names),
                "redirects": 1,
                "prop": "info",
                "format": "json",
                "inprop": "url",
            },
            timeout=45,
        )
        if response.status_code == 404:
            resolved_titles.update({name: None for name in names})
            continue
        payload = response.json().get("query", {})
        normalized = {entry["from"]: entry["to"] for entry in payload.get("normalized", [])}
        redirects = {entry["from"]: entry["to"] for entry in payload.get("redirects", [])}
        pages_by_title = {page["title"].casefold(): page for page in payload.get("pages", {}).values()}
        for name in names:
            target = normalized.get(name, name)
            target = redirects.get(target, target)
            page = pages_by_title.get(target.casefold())
            resolved_titles[name] = page["title"] if page and "missing" not in page else None
    return resolved_titles


def fetch_player_pageviews(player_name, title):
    if title is None:
        return player_name, None, pd.DataFrame(columns=["date", "pageviews"]), "no_article"

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{safe_slug(player_name)}_{CACHE_SUFFIX}.csv"
    if cache_path.exists():
        cached = pd.read_csv(cache_path, parse_dates=["date"])
        return player_name, title, cached, "cached"

    legacy_cache_path = CACHE_DIR / f"{safe_slug(player_name)}_2022_2025.csv"
    if legacy_cache_path.exists():
        cached = pd.read_csv(legacy_cache_path, parse_dates=["date"])
    else:
        cached = pd.DataFrame(columns=["date", "pageviews"])

    start = (
        pd.Timestamp("2026-01-01").strftime("%Y%m%d00")
        if not cached.empty
        else START_DATE.strftime("%Y%m%d00")
    )
    end = END_DATE.strftime("%Y%m%d00")
    encoded_title = quote(title.replace(" ", "_"), safe="_")
    time.sleep(1.0)
    response = request_with_retry(
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/user/{encoded_title}/daily/{start}/{end}",
        timeout=90,
    )
    if response.status_code == 404:
        return player_name, title, pd.DataFrame(columns=["date", "pageviews"]), "no_pageview_data"

    items = response.json().get("items", [])
    data = pd.DataFrame(
        {
            "date": pd.to_datetime([item["timestamp"] for item in items], format="%Y%m%d%H"),
            "pageviews": [int(item["views"]) for item in items],
        }
    )
    if not data.empty:
        data = pd.concat([cached, data], ignore_index=True)
        data = data.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        data.to_csv(cache_path, index=False)
    elif not cached.empty:
        cached.to_csv(cache_path, index=False)
    else:
        return player_name, title, data, "no_pageview_data"
    return player_name, title, data if not data.empty else cached, "downloaded" if not data.empty else "cached"


def load_boxscores():
    box = load_wnba_player_boxscore(SEASONS).to_pandas()
    box["game_date"] = pd.to_datetime(box["game_date"], errors="coerce").dt.normalize()
    box = box[box["game_date"].between(START_DATE, END_DATE)].copy()
    box["game_id"] = box["game_id"].astype("string")

    numeric_columns = [column for column in PERFORMANCE_COLUMNS if column in box.columns]
    for column in numeric_columns:
        box[column] = pd.to_numeric(box[column], errors="coerce")
    box["did_not_play"] = box["did_not_play"].fillna(False).astype(bool)
    box["played"] = box["minutes"].fillna(0).gt(0) & ~box["did_not_play"]
    return box


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    box = load_boxscores()
    clark_rows = box[
        box["athlete_display_name"].str.fullmatch("Caitlin Clark", case=False, na=False)
    ]
    if clark_rows.empty:
        raise ValueError("Caitlin Clark was not found in the 2023-2026 player box scores")

    clark_games = set(clark_rows.loc[clark_rows["played"], "game_id"])
    clark_game_ids = set(clark_rows["game_id"])
    player_box = box[
        ~box["athlete_display_name"].str.fullmatch("Caitlin Clark", case=False, na=False)
    ].copy()
    player_box["same_game_as_clark"] = player_box["game_id"].isin(clark_game_ids)
    player_box["caitlin_played_in_game"] = player_box["game_id"].isin(clark_games)
    player_box["caitlin_exposure"] = np.where(
        player_box["played"] & player_box["caitlin_played_in_game"], "yes", "no"
    )

    player_names = sorted(player_box["athlete_display_name"].dropna().unique())
    pageview_by_player = {}
    title_rows = []
    errors = []
    cached_names = {
        name for name in player_names
        if (CACHE_DIR / f"{safe_slug(name)}_{CACHE_SUFFIX}.csv").exists()
    }
    uncached_names = [name for name in player_names if name not in cached_names]
    resolved_titles = {name: name for name in cached_names}
    if uncached_names:
        resolved_titles.update(resolve_wikipedia_titles(uncached_names))
    completed = 0
    with ThreadPoolExecutor(max_workers=1) as executor:
        futures = {
            executor.submit(fetch_player_pageviews, name, resolved_titles[name]): name
            for name in player_names
        }
        for future in as_completed(futures):
            completed += 1
            player_name = futures[future]
            try:
                name, title, pageviews, status = future.result()
                if not pageviews.empty:
                    pageview_by_player[name] = pageviews
                title_rows.append({
                    "player_name": name,
                    "wikipedia_title": title,
                    "pageview_status": status,
                    "daily_pageview_rows": len(pageviews),
                })
            except Exception as error:
                errors.append({"player_name": player_name, "error": str(error)})
                title_rows.append({
                    "player_name": player_name,
                    "wikipedia_title": None,
                    "pageview_status": "request_error",
                    "daily_pageview_rows": 0,
                })
            if completed % 25 == 0 or completed == len(futures):
                print(f"Resolved pageviews for {completed}/{len(futures)} players", flush=True)

    titles = pd.DataFrame(title_rows)
    titles.to_csv(OUTPUT_DIR / "wnba_player_wikipedia_articles_2023_2026.csv", index=False)
    pd.DataFrame(errors, columns=["player_name", "error"]).to_csv(
        OUTPUT_DIR / "wnba_pageview_request_errors_2023_2026.csv", index=False
    )

    pageview_frames = []
    for player_name, pageviews in pageview_by_player.items():
        player_data = pageviews.copy()
        player_data["athlete_display_name"] = player_name
        pageview_frames.append(player_data)
    if pageview_frames:
        all_pageviews = pd.concat(pageview_frames, ignore_index=True)
        all_pageviews["date"] = pd.to_datetime(all_pageviews["date"], errors="coerce").dt.normalize()
        all_pageviews = all_pageviews.drop_duplicates(
            ["athlete_display_name", "date"], keep="last"
        )
        player_box["game_date"] = pd.to_datetime(
            player_box["game_date"], errors="coerce"
        ).dt.normalize()
        panel = player_box.merge(
            all_pageviews,
            left_on=["athlete_display_name", "game_date"],
            right_on=["athlete_display_name", "date"],
            how="left",
        ).drop(columns="date")
    else:
        panel = player_box.copy()
        panel["pageviews"] = np.nan

    panel = panel.rename(columns={
        "athlete_display_name": "player_name",
        "game_date": "date",
        "season": "season",
        "season_type": "season_type",
    })
    requested_columns = [
        "player_name", "athlete_id", "date", "season", "season_type", "game_id",
        "team_name", "opponent_team_name", "home_away", "starter", "played",
        "did_not_play", "reason", "same_game_as_clark", "caitlin_played_in_game",
        "caitlin_exposure", *PERFORMANCE_COLUMNS, "pageviews",
    ]
    output_columns = [column for column in requested_columns if column in panel.columns]
    panel = panel[output_columns].sort_values(["date", "game_id", "player_name"]).reset_index(drop=True)

    panel_path = OUTPUT_DIR / "wnba_full_caitlin_exposure_panel_2023_2026.csv"
    panel.to_csv(panel_path, index=False)

    summary = panel.groupby("caitlin_exposure").agg(
        player_game_rows=("game_id", "size"),
        games=("game_id", "nunique"),
        players=("player_name", "nunique"),
        pageviews_observed=("pageviews", "count"),
        pageviews_missing=("pageviews", lambda values: int(values.isna().sum())),
        mean_pageviews=("pageviews", "mean"),
        median_pageviews=("pageviews", "median"),
        played_rows=("played", "sum"),
        mean_points=("points", "mean"),
        mean_minutes=("minutes", "mean"),
    ).reset_index()
    summary.to_csv(OUTPUT_DIR / "wnba_full_caitlin_exposure_panel_summary_2023_2026.csv", index=False)

    print(f"Box-score player-game rows: {len(panel):,}")
    print(f"Unique non-Clark players: {panel['player_name'].nunique():,}")
    print(f"Unique games: {panel['game_id'].nunique():,}")
    print(f"Date range: {panel['date'].min().date()} to {panel['date'].max().date()}")
    print(f"Clark exposure games: {len(clark_games):,}")
    print(f"Players with pageview data: {len(pageview_by_player):,} of {len(player_names):,}")
    if errors:
        print(f"Wikipedia request errors: {len(errors)} (see request-errors CSV)")
    print("\nExposure summary:")
    print(summary.to_string(index=False))
    print(f"\nSaved full panel: {panel_path}")
    print(f"Saved summary: {OUTPUT_DIR / 'wnba_full_caitlin_exposure_panel_summary_2023_2026.csv'}")


if __name__ == "__main__":
    main()