from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

PLAYER_FILES = [
    OUTPUT_DIR / "caitlin_clark_panel.csv",
    OUTPUT_DIR / "sonia_citron_panel.csv",
    OUTPUT_DIR / "kiki_iriafen_panel.csv",
    OUTPUT_DIR / "paige_bueckers_panel.csv",
    OUTPUT_DIR / "angel__reese_panel.csv",
]


def load_all_panels():
    frames = []
    for path in PLAYER_FILES:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["player_name"] = df["player_name"].astype(str)
        for col in ["minutes", "points", "assists", "rebounds", "pageviews"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No player panel CSVs were found in outputs/")
    combined = pd.concat(frames, ignore_index=True)
    return combined


def save_summary_table(combined):
    summary = (
        combined.groupby("player_name")
        .agg(
            games=("game_id", "nunique"),
            mean_pageviews=("pageviews", "mean"),
            median_pageviews=("pageviews", "median"),
            mean_points=("points", "mean"),
            mean_minutes=("minutes", "mean"),
            mean_assists=("assists", "mean"),
            mean_rebounds=("rebounds", "mean"),
        )
        .reset_index()
        .sort_values("mean_pageviews", ascending=False)
    )
    summary.to_csv(OUTPUT_DIR / "player_level_summary.csv", index=False)
    return summary


def plot_player_pageviews_boxplot(combined):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=combined, x="player_name", y="pageviews", order=sorted(combined["player_name"].unique()), ax=ax)
    ax.set_title("Distribution of daily Wikipedia pageviews by player")
    ax.set_xlabel("Player")
    ax.set_ylabel("Wikipedia pageviews")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pageviews_boxplot_by_player.png", dpi=200)
    plt.close(fig)


def plot_points_vs_pageviews(combined):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=combined, x="points", y="pageviews", hue="player_name", s=60, alpha=0.75, ax=ax)
    ax.set_title("Player-game points vs daily Wikipedia pageviews")
    ax.set_xlabel("Points scored in the WNBA game")
    ax.set_ylabel("Wikipedia pageviews")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "points_vs_pageviews_scatter.png", dpi=200)
    plt.close(fig)


def plot_pageviews_histogram(combined):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.histplot(combined["pageviews"].dropna(), bins=30, kde=True, ax=ax)
    ax.set_title("Histogram of daily pageviews across all player-game observations")
    ax.set_xlabel("Pageviews")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pageviews_histogram.png", dpi=200)
    plt.close(fig)


def plot_player_trends(combined):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12, 6))
    for player, g in combined.groupby("player_name"):
        g = g.sort_values("date")
        ax.plot(g["date"], g["pageviews"], marker="o", linewidth=1.5, alpha=0.8, label=player)
    ax.set_title("Pageview time series by player")
    ax.set_xlabel("Date")
    ax.set_ylabel("Wikipedia pageviews")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "player_pageview_time_series.png", dpi=200)
    plt.close(fig)


def plot_points_by_player(combined):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=combined, x="player_name", y="points", order=sorted(combined["player_name"].unique()), ax=ax)
    ax.set_title("Points distribution by player")
    ax.set_xlabel("Player")
    ax.set_ylabel("Points scored")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "points_boxplot_by_player.png", dpi=200)
    plt.close(fig)


def main():
    combined = load_all_panels()
    save_summary_table(combined)
    plot_player_pageviews_boxplot(combined)
    plot_points_vs_pageviews(combined)
    plot_pageviews_histogram(combined)
    plot_player_trends(combined)
    plot_points_by_player(combined)

    print("Combined rows:", len(combined))
    print("Players:", sorted(combined["player_name"].unique().tolist()))
    print("Saved plots to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
