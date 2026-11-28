import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns

from sportsdataverse.wnba import load_wnba_schedule, load_wnba_player_boxscore

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def get_wikipedia_title(player_name):
    params = {
        "action": "query",
        "titles": player_name.replace(" ", "_"),
        "prop": "info",
        "format": "json",
        "inprop": "url",
    }
    r = requests.get("https://en.wikipedia.org/w/api.php", params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    for v in pages.values():
        if v.get("missing") is None:
            return v.get("title")
    return None


def get_player_pageviews(player_name, start_date, end_date):
    title = get_wikipedia_title(player_name)
    if title is None:
        raise ValueError(f"No Wikipedia article found for {player_name}")
    safe = title.replace(" ", "_")
    start = pd.Timestamp(start_date).strftime("%Y%m%d00")
    end = pd.Timestamp(end_date).strftime("%Y%m%d00")
    url = (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/user/{safe}/daily/{start}/{end}"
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


def build_player_clark_exposure(player_names, start_date, end_date):
    schedule = load_wnba_schedule([2024, 2025]).to_pandas()
    box = load_wnba_player_boxscore([2024, 2025]).to_pandas()

    schedule["date"] = pd.to_datetime(schedule["date"], errors="coerce").dt.normalize()
    schedule["game_id"] = pd.to_numeric(schedule["game_id"], errors="coerce")
    box["game_date"] = pd.to_datetime(box["game_date"], errors="coerce").dt.normalize()
    box["game_id"] = pd.to_numeric(box["game_id"], errors="coerce")
    box["minutes"] = pd.to_numeric(box["minutes"], errors="coerce")
    box["points"] = pd.to_numeric(box["points"], errors="coerce")
    box["assists"] = pd.to_numeric(box["assists"], errors="coerce")
    box["rebounds"] = pd.to_numeric(box["rebounds"], errors="coerce")
    box["did_not_play"] = box["did_not_play"].fillna(False)

    clark_games = box[
        box["athlete_display_name"].str.contains("Caitlin Clark", case=False, na=False)
    ].copy()
    clark_games["clark_played"] = clark_games["minutes"].fillna(0).gt(0) & ~clark_games["did_not_play"].fillna(False)
    clark_id_map = clark_games[["game_id", "team_name", "clark_played"]].drop_duplicates().rename(columns={"team_name": "clark_team_name"})

    frames = []
    for player in player_names:
        player_rows = box[
            box["athlete_display_name"].str.contains(player, case=False, na=False)
        ].copy()
        if player_rows.empty:
            continue

        player_rows = player_rows[["game_id", "game_date", "athlete_display_name", "team_name", "minutes", "points", "assists", "rebounds", "did_not_play"]].drop_duplicates().copy()
        player_rows = player_rows.merge(clark_id_map, on="game_id", how="left")
        player_rows["same_game_as_clark"] = player_rows["game_id"].isin(clark_id_map["game_id"].unique())
        player_rows["clark_played"] = player_rows["clark_played"].fillna(False)
        player_rows["same_team_with_clark"] = player_rows["same_game_as_clark"] & player_rows["team_name"].eq(player_rows["clark_team_name"])
        player_rows["opposing_clark"] = player_rows["same_game_as_clark"] & ~player_rows["team_name"].eq(player_rows["clark_team_name"])
        player_rows["played"] = player_rows["minutes"].fillna(0).gt(0) & (~player_rows["did_not_play"].fillna(False))

        pageviews = get_player_pageviews(player, start_date, end_date)
        if pageviews.empty:
            continue
        player_rows = player_rows.rename(columns={"game_date": "date"})
        player_rows["date"] = pd.to_datetime(player_rows["date"]).dt.normalize()
        player_rows = player_rows.merge(pageviews, on="date", how="left")
        next_day_pageviews = pageviews.assign(
            date=pageviews["date"] - pd.Timedelta(days=1)
        ).rename(columns={"pageviews": "pageviews_next_day"})
        player_rows = player_rows.merge(next_day_pageviews, on="date", how="left")
        player_rows["player_name"] = player
        player_rows["treatment_group"] = np.select(
            [player_rows["same_team_with_clark"], player_rows["opposing_clark"], player_rows["same_game_as_clark"].eq(False)],
            ["with_clark", "against_clark", "no_clark"],
            default="no_clark",
        )
        frames.append(player_rows)

    if not frames:
        raise ValueError("No player records matched the selected players")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[[
        "player_name", "date", "game_id", "team_name", "minutes", "points", "assists", "rebounds", "played",
        "clark_played", "same_game_as_clark", "same_team_with_clark", "opposing_clark", "treatment_group", "pageviews", "pageviews_next_day"
    ]]
    combined["pageviews"] = pd.to_numeric(combined["pageviews"], errors="coerce")
    combined["pageviews_next_day"] = pd.to_numeric(combined["pageviews_next_day"], errors="coerce")
    return combined


def summarize_exposure(combined):
    summary = (
        combined.groupby(["player_name", "treatment_group"], dropna=False)
        .agg(
            mean_pageviews=("pageviews", "mean"),
            median_pageviews=("pageviews", "median"),
            obs=("pageviews", "size"),
            mean_pageviews_next_day=("pageviews_next_day", "mean"),
            median_pageviews_next_day=("pageviews_next_day", "median"),
            next_day_obs=("pageviews_next_day", "count"),
            mean_points=("points", "mean"),
            mean_minutes=("minutes", "mean"),
        )
        .reset_index()
    )
    return summary


def save_sophie_clark_comparison(combined, out_dir):
    sophie_games = combined[
        combined["player_name"].str.casefold().eq("sophie cunningham")
        & combined["same_game_as_clark"]
        & combined["played"]
        & combined["clark_played"]
        & combined["pageviews"].notna()
    ].copy()
    if sophie_games.empty:
        print("No Sophie Cunningham games found where both she and Caitlin Clark played.")
        return

    sophie_games["exposure"] = np.where(sophie_games["same_team_with_clark"], "With Clark", "Against Clark")
    sophie_games = sophie_games.sort_values("date")
    sophie_games.to_csv(out_dir / "sophie_clark_shared_games.csv", index=False)

    comparison = (
        sophie_games.groupby("exposure")
        .agg(
            games=("game_id", "nunique"),
            mean_same_day_pageviews=("pageviews", "mean"),
            median_same_day_pageviews=("pageviews", "median"),
            mean_next_day_pageviews=("pageviews_next_day", "mean"),
            median_next_day_pageviews=("pageviews_next_day", "median"),
        )
        .reset_index()
    )
    with_means = comparison.set_index("exposure")
    difference = {
        "exposure": "With minus against",
        "games": np.nan,
        "mean_same_day_pageviews": with_means.loc["With Clark", "mean_same_day_pageviews"] - with_means.loc["Against Clark", "mean_same_day_pageviews"] if {"With Clark", "Against Clark"}.issubset(with_means.index) else np.nan,
        "median_same_day_pageviews": with_means.loc["With Clark", "median_same_day_pageviews"] - with_means.loc["Against Clark", "median_same_day_pageviews"] if {"With Clark", "Against Clark"}.issubset(with_means.index) else np.nan,
        "mean_next_day_pageviews": with_means.loc["With Clark", "mean_next_day_pageviews"] - with_means.loc["Against Clark", "mean_next_day_pageviews"] if {"With Clark", "Against Clark"}.issubset(with_means.index) else np.nan,
        "median_next_day_pageviews": with_means.loc["With Clark", "median_next_day_pageviews"] - with_means.loc["Against Clark", "median_next_day_pageviews"] if {"With Clark", "Against Clark"}.issubset(with_means.index) else np.nan,
    }
    comparison = pd.concat([comparison, pd.DataFrame([difference])], ignore_index=True)
    comparison.to_csv(out_dir / "sophie_clark_pageview_comparison.csv", index=False)

    plot_data = comparison[comparison["exposure"].isin(["With Clark", "Against Clark"])].melt(
        id_vars=["exposure", "games"],
        value_vars=["mean_same_day_pageviews", "mean_next_day_pageviews"],
        var_name="pageview_timing",
        value_name="mean_pageviews",
    )
    plot_data["pageview_timing"] = plot_data["pageview_timing"].map({
        "mean_same_day_pageviews": "Game day",
        "mean_next_day_pageviews": "Next day",
    })
    fig, ax = plt.subplots(figsize=(8, 5))
    exposure_order = ["Against Clark", "With Clark"]
    sns.barplot(data=plot_data, x="exposure", y="mean_pageviews", hue="pageview_timing", order=exposure_order, ax=ax)
    ax.set_title("Sophie Cunningham pageviews in shared games with Caitlin Clark")
    ax.set_xlabel("")
    ax.set_ylabel("Mean Wikipedia pageviews")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3, fontsize=9)
    for xpos, exposure in enumerate(exposure_order):
        row = comparison.loc[comparison["exposure"].eq(exposure)]
        if not row.empty:
            ax.text(xpos, -0.18, f"n = {int(row.iloc[0]['games'])} games", ha="center", transform=ax.get_xaxis_transform())
    fig.tight_layout()
    fig.savefig(out_dir / "sophie_clark_pageview_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_plots(combined, out_dir):
    sns.set_theme(style="whitegrid")
    plot_data = combined[combined["player_name"].str.casefold() != "caitlin clark"].copy()

    # Boxplot by treatment group within player
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=plot_data, x="player_name", y="pageviews", hue="treatment_group", ax=ax)
    ax.set_title("Daily pageviews by Clark exposure status")
    ax.set_xlabel("Player")
    ax.set_ylabel("Wikipedia pageviews")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_dir / "pageviews_by_clark_exposure_boxplot.png", dpi=200)
    plt.close(fig)

    # Group means by style
    group_means = (
        plot_data.groupby(["player_name", "treatment_group"], dropna=False)["pageviews"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=group_means, x="player_name", y="pageviews", hue="treatment_group", ax=ax)
    ax.set_title("Mean pageviews by Clark exposure category")
    ax.set_xlabel("Player")
    ax.set_ylabel("Mean daily pageviews")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_dir / "mean_pageviews_by_clark_exposure.png", dpi=200)
    plt.close(fig)

    next_day_means = (
        plot_data.groupby(["player_name", "treatment_group"], dropna=False)["pageviews_next_day"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=next_day_means, x="player_name", y="pageviews_next_day", hue="treatment_group", ax=ax)
    ax.set_title("Mean next-day pageviews by Clark exposure category")
    ax.set_xlabel("Player")
    ax.set_ylabel("Mean pageviews on day after game")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_dir / "mean_next_day_pageviews_by_clark_exposure.png", dpi=200)
    plt.close(fig)

    # Scatter of points vs pageviews, color by exposure status
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=plot_data, x="points", y="pageviews", hue="treatment_group", s=60, alpha=0.8, ax=ax)
    ax.set_title("Player points vs daily pageviews, by Clark exposure status")
    ax.set_xlabel("Points scored")
    ax.set_ylabel("Daily pageviews")
    fig.tight_layout()
    fig.savefig(out_dir / "points_vs_pageviews_by_exposure.png", dpi=200)
    plt.close(fig)

    # Player-specific difference plot
    player_diff = (
        plot_data.groupby(["player_name", "treatment_group"], dropna=False)["pageviews"]
        .mean()
        .unstack(fill_value=np.nan)
        .reset_index()
    )
    if {"with_clark", "against_clark", "no_clark"}.issubset(player_diff.columns):
        player_diff["diff_with_clark"] = player_diff["with_clark"] - player_diff["no_clark"]
        player_diff["diff_against_clark"] = player_diff["against_clark"] - player_diff["no_clark"]
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=player_diff.melt(id_vars=["player_name"], value_vars=["diff_with_clark", "diff_against_clark"], var_name="comparison", value_name="diff"), x="player_name", y="diff", hue="comparison", ax=ax)
        ax.set_title("Difference in average pageviews relative to no-Clark games")
        ax.set_xlabel("Player")
        ax.set_ylabel("Pageview difference")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(out_dir / "pageview_differences_vs_no_clark.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a Clark-exposure EDA dataset and plot pageviews by exposure type.")
    parser.add_argument("--players", nargs="+", default=["Caitlin Clark", "Angel Reese", "Sonia Citron", "Kiki Iriafen", "Paige Bueckers", "Sophie Cunningham"], help="Players to inspect")
    parser.add_argument("--start", default="2024-04-01", help="Start date")
    parser.add_argument("--end", default="2025-12-31", help="End date")
    parser.add_argument("--outdir", default="outputs", help="Directory for outputs")
    args = parser.parse_args()

    out_dir = Path(args.outdir)
    out_dir.mkdir(exist_ok=True)
    panel = build_player_clark_exposure(args.players, args.start, args.end)
    panel.to_csv(out_dir / "clark_exposure_panel.csv", index=False)
    summary = summarize_exposure(panel)
    summary.to_csv(out_dir / "clark_exposure_summary.csv", index=False)
    generate_plots(panel, out_dir)
    save_sophie_clark_comparison(panel, out_dir)
    print(panel.head().to_string(index=False))
    print("\nSummary rows:")
    print(summary.to_string(index=False))
    print(f"\nSaved {len(panel)} rows to {out_dir / 'clark_exposure_panel.csv'}")
