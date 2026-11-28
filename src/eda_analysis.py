import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def add_pageview_windows(df):
    df = df.copy()
    df["same_day_pageviews"] = df["pageviews"]
    df["next_day_pageviews"] = df["date"].map(lambda d: df.loc[df["date"] == d + pd.Timedelta(days=1), "pageviews"].iloc[0] if (d + pd.Timedelta(days=1)) in df["date"].values else np.nan)
    df["two_day_pageviews"] = df["date"].map(lambda d: df.loc[df["date"] == d + pd.Timedelta(days=2), "pageviews"].iloc[0] if (d + pd.Timedelta(days=2)) in df["date"].values else np.nan)
    return df


def summarize_group_stats(df, value_cols, group_col="clark_played"):
    out = []
    for value_col in value_cols:
        g = df.groupby(group_col)[value_col]
        stats = g.agg(["count", "mean", "median", "std", "min", "max"]).reset_index()
        stats["metric"] = value_col
        out.append(stats)
    return pd.concat(out, ignore_index=True)


def save_plots(boston, outputs_dir):
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(14, 5))
    boston.set_index("date")["pageviews"].plot(ax=ax)
    clark_dates = boston.loc[boston["clark_played"] == 1, "date"]
    for d in clark_dates:
        ax.axvline(pd.Timestamp(d), color="C3", alpha=0.35, linewidth=1)
    ax.set_title("Aliyah Boston Wikipedia pageviews with Caitlin Clark game dates")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily pageviews")
    fig.tight_layout()
    fig.savefig(outputs_dir / "boston_pageviews_with_clark_dates.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.boxplot(data=boston, x="clark_played", y="same_day_pageviews", ax=ax)
    ax.set_title("Same-day pageviews by Clark exposure")
    ax.set_xlabel("Clark played")
    ax.set_ylabel("Same-day pageviews")
    fig.tight_layout()
    fig.savefig(outputs_dir / "boston_same_day_boxplot.png", dpi=200)
    plt.close(fig)

    # event plot
    event_df = boston[boston["clark_played"] == 1].copy()
    event_df["game_date"] = pd.to_datetime(event_df["date"])
    relative = []
    for d in event_df["game_date"]:
        for offset in [-3, -2, -1, 0, 1, 2, 3]:
            rel_date = d + pd.Timedelta(days=offset)
            val = boston.loc[boston["date"] == rel_date, "pageviews"].values
            if len(val):
                relative.append({"game_date": d, "offset": offset, "pageviews": val[0]})
    rel_df = pd.DataFrame(relative)
    if not rel_df.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        rel_df.groupby("offset")["pageviews"].mean().plot(ax=ax, marker="o")
        ax.set_title("Average Boston pageviews around Clark game dates")
        ax.set_xticks(sorted(rel_df["offset"].unique()))
        ax.set_xlabel("Days relative to Clark game")
        ax.set_ylabel("Average pageviews")
        fig.tight_layout()
        fig.savefig(outputs_dir / "boston_event_plot.png", dpi=200)
        plt.close(fig)

    # scatter of Boston points vs next-day pageviews
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.scatterplot(data=boston, x="boston_points", y="next_day_pageviews", ax=ax)
    ax.set_title("Boston points vs next-day pageviews")
    ax.set_xlabel("Boston points")
    ax.set_ylabel("Next-day pageviews")
    fig.tight_layout()
    fig.savefig(outputs_dir / "boston_points_vs_next_day_pageviews.png", dpi=200)
    plt.close(fig)

    return None
