from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
from urllib.parse import quote


START_DATE = "2016-01-01"
END_DATE = "2026-09-30"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
HEADERS = {"User-Agent": "AppliedEconResearch/1.0 (Wikipedia pageview time series)"}
PLAYERS = ["Breanna Stewart", "A'ja Wilson", "Napheesa Collier"]
PLAYER_COLORS = {
    "Breanna Stewart": "#b23a48",
    "A'ja Wilson": "#26707a",
    "Napheesa Collier": "#d28b26",
}


def fetch_pageviews(player_name):
    title_response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "titles": player_name,
            "prop": "info",
            "format": "json",
            "inprop": "url",
        },
        headers=HEADERS,
        timeout=30,
    )
    title_response.raise_for_status()
    pages = title_response.json()["query"]["pages"]
    title = next((page["title"] for page in pages.values() if "missing" not in page), None)
    if title is None:
        raise ValueError(f"Could not resolve {player_name}'s Wikipedia article")

    start = pd.Timestamp(START_DATE).strftime("%Y%m%d00")
    end = pd.Timestamp(END_DATE).strftime("%Y%m%d00")
    response = requests.get(
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/user/{quote(title.replace(' ', '_'), safe='_')}/daily/{start}/{end}",
        headers=HEADERS,
        timeout=90,
    )
    response.raise_for_status()
    items = response.json().get("items", [])
    if not items:
        raise ValueError(f"Wikimedia returned no pageview observations for {player_name}")

    data = pd.DataFrame(
        {
            "date": pd.to_datetime([item["timestamp"] for item in items], format="%Y%m%d%H"),
            "pageviews": [int(item["views"]) for item in items],
        }
    ).sort_values("date")
    data["player_name"] = player_name
    data["wikipedia_title"] = title
    return title, data


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    series = []
    titles = {}
    for player in PLAYERS:
        title, player_data = fetch_pageviews(player)
        titles[player] = title
        series.append(player_data)
    combined = pd.concat(series, ignore_index=True)
    breanna = combined[combined["player_name"].eq("Breanna Stewart")].drop(columns=["player_name", "wikipedia_title"])
    csv_path = OUTPUT_DIR / "breanna_stewart_daily_pageviews_2016_2026.csv"
    combined_csv_path = OUTPUT_DIR / "wnba_players_daily_pageviews_2016_2026.csv"
    figure_path = OUTPUT_DIR / "breanna_stewart_pageviews_timeseries_2016_2026.png"
    breanna.to_csv(csv_path, index=False)
    combined.to_csv(combined_csv_path, index=False)

    fig, ax = plt.subplots(figsize=(14, 6))
    for player in PLAYERS:
        player_data = combined[combined["player_name"].eq(player)].sort_values("date")
        color = PLAYER_COLORS[player]
        ax.plot(player_data["date"], player_data["pageviews"], color=color, alpha=0.23, linewidth=0.6,
                label=f"{player} daily")
        yearly_medians = player_data.groupby(player_data["date"].dt.year)["pageviews"].median()
        yearly_dates = pd.to_datetime(yearly_medians.index.astype(str) + "-07-01")
        ax.plot(yearly_dates, yearly_medians.values, color=color, marker="o", linewidth=2.2, markersize=5,
                label=f"{player} annual median")

    breakout_date = pd.Timestamp("2023-01-01")
    debut_date = pd.Timestamp("2024-05-14")
    ax.axvline(breakout_date, color="#d28b26", linestyle="--", linewidth=1.6)
    ax.axvline(debut_date, color="#7d2943", linestyle=":", linewidth=1.8)
    ax.text(breakout_date + pd.Timedelta(days=28), 0.97, "Clark breakout year (2023)", color="#9b6414",
            rotation=90, va="top", ha="left", transform=ax.get_xaxis_transform(), fontsize=9)
    ax.text(debut_date + pd.Timedelta(days=28), 0.97, "WNBA debut (May 14, 2024)", color="#7d2943",
            rotation=90, va="top", ha="left", transform=ax.get_xaxis_transform(), fontsize=9)
    ax.set_yscale("log")
    ax.set_title("Daily English Wikipedia Pageviews: WNBA Players\nAnnual medians highlight the longer-term trend")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily pageviews (log scale)")
    ax.grid(axis="y", alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)

    for player in PLAYERS:
        player_data = combined[combined["player_name"].eq(player)]
        print(f"{player} ({titles[player]}): {len(player_data):,} observations, "
              f"{player_data['date'].min().date()} to {player_data['date'].max().date()}, "
              f"mean={player_data['pageviews'].mean():,.1f} pageviews")
    print(f"Saved data: {csv_path}")
    print(f"Saved combined data: {combined_csv_path}")
    print(f"Saved graph: {figure_path}")


if __name__ == "__main__":
    main()