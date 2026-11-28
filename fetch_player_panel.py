import argparse
import json
from pathlib import Path

import pandas as pd
import requests

try:
    import sportsdataverse
    from sportsdataverse.wnba import load_wnba_player_boxscore
except Exception:
    raise SystemExit("sportsdataverse is required. Install it first: pip install sportsdataverse")

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def normalize_date(s):
    return pd.to_datetime(s, errors="coerce")


def get_wikipedia_title(player_name):
    api = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "titles": player_name.replace(" ", "_"),
        "format": "json",
        "prop": "info",
        "inprop": "url",
    }
    r = requests.get(api, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    for v in pages.values():
        if v.get("missing") is None:
            return v.get("title")
    return None


def get_pageviews_for_player(player_name, start_date, end_date):
    title = get_wikipedia_title(player_name)
    if title is None:
        raise ValueError(f"No Wikipedia page found for {player_name}")

    safe_title = title.replace(" ", "_")
    start = pd.Timestamp(start_date).strftime("%Y%m%d00")
    end = pd.Timestamp(end_date).strftime("%Y%m%d00")
    url = (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/user/{safe_title}/daily/{start}/{end}"
    )
    r = requests.get(url, headers=HEADERS, timeout=60)
    if r.status_code == 404:
        return pd.DataFrame(columns=["date", "pageviews"])
    r.raise_for_status()

    payload = r.json()
    rows = []
    for item in payload.get("items", []):
        rows.append({
            "date": pd.to_datetime(item["timestamp"], format="%Y%m%d%H").normalize(),
            "pageviews": int(item.get("views", 0)),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("date").drop_duplicates(subset="date").reset_index(drop=True)
    df["player_name"] = player_name
    df["wikipedia_title"] = title
    return df


def build_player_panel(player_name, start_date, end_date):
    box = load_wnba_player_boxscore([2024, 2025]).to_pandas()
    box["game_date"] = pd.to_datetime(box["game_date"], errors="coerce")
    box["game_date"] = box["game_date"].dt.normalize()

    player_games = box[
        box["athlete_display_name"].str.contains(player_name, case=False, na=False)
    ].copy()

    if player_games.empty:
        raise ValueError(f"No WNBA game records found for {player_name}")

    player_games = player_games[["game_id", "game_date", "athlete_display_name", "team_name", "minutes", "points", "assists", "rebounds"]].drop_duplicates()
    player_games = player_games.rename(columns={"game_date": "game_date_raw"})
    player_games["minutes"] = pd.to_numeric(player_games["minutes"], errors="coerce")
    player_games["points"] = pd.to_numeric(player_games["points"], errors="coerce")
    player_games["assists"] = pd.to_numeric(player_games["assists"], errors="coerce")
    player_games["rebounds"] = pd.to_numeric(player_games["rebounds"], errors="coerce")
    player_games["played"] = player_games["minutes"].fillna(0).gt(0)
    player_games["date"] = pd.to_datetime(player_games["game_date_raw"], errors="coerce").dt.normalize()

    pageviews = get_pageviews_for_player(player_name, start_date, end_date)
    if pageviews.empty:
        raise ValueError(f"No Wikipedia pageviews for {player_name} in the given date range.")

    pageviews["date"] = pd.to_datetime(pageviews["date"]).dt.normalize()
    panel = player_games.merge(pageviews[["date", "pageviews"]], on="date", how="left")
    panel["player_name"] = player_name
    panel = panel[["player_name", "date", "game_id", "team_name", "minutes", "points", "assists", "rebounds", "played", "pageviews"]]
    return panel.sort_values("date").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Build a player-level WNBA + Wikipedia pageview panel for a given player and date range.")
    parser.add_argument("--player", required=True, help="Player name, e.g. 'Caitlin Clark'")
    parser.add_argument("--start", required=True, help="Start date, e.g. 2024-04-01")
    parser.add_argument("--end", required=True, help="End date, e.g. 2025-12-31")
    parser.add_argument("--out", default="player_panel.csv", help="Output CSV path")
    args = parser.parse_args()

    panel = build_player_panel(args.player, args.start, args.end)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out_path, index=False)
    print(panel.head().to_string(index=False))
    print(f"\nSaved {len(panel)} rows to {out_path}")


if __name__ == "__main__":
    main()
