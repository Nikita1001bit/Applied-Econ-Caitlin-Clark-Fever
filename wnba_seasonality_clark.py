from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import scipy.optimize
import seaborn as sns

if not hasattr(scipy.optimize, "isotonic_regression"):
    from sklearn.isotonic import IsotonicRegression

    def isotonic_regression(y, weights=None, increasing=True):
        x = np.arange(len(y), dtype=float)
        model = IsotonicRegression(increasing=increasing)
        model.fit(x, y, sample_weight=weights)
        return model.predict(x)

    scipy.optimize.isotonic_regression = isotonic_regression

from sportsdataverse.wnba import load_wnba_schedule


START_YEAR = 2016
END_YEAR = 2026
DATA_CUTOFF = pd.Timestamp("2026-09-30")
CLARK_DEBUT = pd.Timestamp("2024-05-14")
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_game_dates():
    schedule = load_wnba_schedule(list(range(START_YEAR, END_YEAR + 1))).to_pandas()
    date_column = "game_date" if "game_date" in schedule.columns else "date"
    id_column = "game_id" if "game_id" in schedule.columns else "id"
    games = schedule[[id_column, date_column]].copy()
    games = games.rename(columns={id_column: "game_id", date_column: "date"})
    games["date"] = pd.to_datetime(games["date"], errors="coerce").dt.normalize()
    games = games.dropna(subset=["game_id", "date"])
    games = games[games["date"].between(f"{START_YEAR}-01-01", DATA_CUTOFF)]
    games = games.drop_duplicates(subset="game_id").copy()
    games["year"] = games["date"].dt.year
    games["month"] = games["date"].dt.month
    return games.sort_values("date").reset_index(drop=True)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    games = load_game_dates()
    if games.empty:
        raise ValueError("No WNBA schedule games returned for the requested years")

    counts = games.groupby(["year", "month"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=range(START_YEAR, END_YEAR + 1), columns=range(1, 13), fill_value=0)
    counts.to_csv(OUTPUT_DIR / "wnba_monthly_game_counts_2016_2026.csv", index_label="year")

    fig, ax = plt.subplots(figsize=(13, 7))
    image = ax.imshow(counts.values, aspect="auto", cmap="YlGnBu", interpolation="nearest")
    ax.set_xticks(np.arange(12), labels=MONTH_LABELS)
    ax.set_yticks(np.arange(len(counts.index)), labels=counts.index)
    ax.set_xlabel("Month")
    ax.set_ylabel("Season year")
    ax.set_title("When WNBA Games Take Place, 2016-2026")

    for row_index in range(len(counts.index)):
        for month_index in range(12):
            value = int(counts.iat[row_index, month_index])
            if value:
                ax.text(month_index, row_index, str(value), ha="center", va="center", fontsize=8,
                        color="white" if value >= counts.values.max() * 0.52 else "#1d292b")

    clark_row = list(counts.index).index(2024)
    clark_month = CLARK_DEBUT.month - 1
    ax.add_patch(Rectangle(
        (clark_month - 0.5, clark_row - 0.5),
        1,
        1,
        fill=False,
        edgecolor="#bd3d3a",
        linewidth=3,
    ))
    colorbar = fig.colorbar(image, ax=ax, pad=0.04)
    colorbar.set_label("Number of unique scheduled games")
    ax.text(
        0,
        -0.13,
        f"Counts are by scheduled game date; one count per unique game ID. Red outline marks Caitlin Clark's WNBA debut month ({CLARK_DEBUT:%b %d, %Y}). Data through {games['date'].max():%Y-%m-%d}.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#4b5557",
    )
    fig.subplots_adjust(right=0.9, bottom=0.15)
    fig.savefig(OUTPUT_DIR / "wnba_seasonality_caitlin_clark_entry.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Unique games: {len(games):,}")
    print(f"Date range: {games['date'].min().date()} to {games['date'].max().date()}")
    print("Games by season:")
    print(games.groupby("year").size().to_string())
    print(f"Saved counts: {OUTPUT_DIR / 'wnba_monthly_game_counts_2016_2026.csv'}")
    print(f"Saved graph: {OUTPUT_DIR / 'wnba_seasonality_caitlin_clark_entry.png'}")


if __name__ == "__main__":
    main()