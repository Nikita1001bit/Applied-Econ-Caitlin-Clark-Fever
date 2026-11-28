import pandas as pd
import numpy as np
from sportsdataverse.wnba import load_wnba_schedule, load_wnba_player_boxscore

# compatibility shim for package import
import scipy.optimize
if not hasattr(scipy.optimize, 'isotonic_regression'):
    from sklearn.isotonic import IsotonicRegression
    def isotonic_regression(y, weights=None, increasing=True):
        x = np.arange(len(y), dtype=float)
        model = IsotonicRegression(increasing=increasing)
        if weights is None:
            model.fit(x, y)
        else:
            model.fit(x, y, sample_weight=weights)
        out = model.predict(x)
        class _Result:
            def __init__(self, x):
                self.x = x
        return _Result(out)
    scipy.optimize.isotonic_regression = isotonic_regression


def load_recent_wnba_data(seasons=(2024, 2025, 2026)):
    schedule = load_wnba_schedule(list(seasons)).to_pandas()
    box = load_wnba_player_boxscore(list(seasons)).to_pandas()

    schedule["game_date"] = pd.to_datetime(schedule["game_date"], errors="coerce")
    schedule["date"] = schedule["game_date"].dt.normalize()
    box["game_date"] = pd.to_datetime(box["game_date"], errors="coerce")
    box["date"] = box["game_date"].dt.normalize()
    return schedule, box


def clark_game_participation(schedule, box, team_name="Indiana Fever"):
    fever_games = schedule[(schedule["home_name"] == team_name) | (schedule["away_name"] == team_name)].copy()
    fever_games = fever_games[["game_id", "season", "date", "home_name", "away_name", "home_score", "away_score"]].copy()
    fever_games["opponent"] = np.where(fever_games["home_name"] == team_name, fever_games["away_name"], fever_games["home_name"])
    fever_games["home_away"] = np.where(fever_games["home_name"] == team_name, "home", "away")

    clark = box[box["athlete_display_name"].str.contains("Caitlin Clark", na=False, case=False)].copy()
    if clark.empty:
        raise ValueError("Caitlin Clark not found in boxscore data.")
    clark = clark[["game_id", "date", "team_name", "team_location", "minutes", "points", "assists", "rebounds", "did_not_play", "active", "reason"]].copy()
    clark["minutes"] = pd.to_numeric(clark["minutes"], errors="coerce")
    clark["points"] = pd.to_numeric(clark["points"], errors="coerce")
    clark["assists"] = pd.to_numeric(clark["assists"], errors="coerce")
    clark["rebounds"] = pd.to_numeric(clark["rebounds"], errors="coerce")
    clark["played"] = clark["did_not_play"].fillna(False).eq(False) & clark["minutes"].fillna(0).gt(0)

    merged = fever_games.merge(
        clark[["game_id", "played", "minutes", "points", "assists", "rebounds", "did_not_play", "reason"]],
        on="game_id",
        how="left",
    )
    merged = merged.rename(columns={
        "played": "caitlin_clark_played",
        "minutes": "caitlin_clark_minutes",
        "points": "caitlin_clark_points",
        "assists": "caitlin_clark_assists",
        "rebounds": "caitlin_clark_rebounds",
        "did_not_play": "caitlin_clark_did_not_play",
        "reason": "caitlin_clark_reason",
    })
    merged["caitlin_clark_played"] = merged["caitlin_clark_played"].fillna(False).astype(bool)
    merged["caitlin_clark_did_not_play"] = merged["caitlin_clark_did_not_play"].fillna(False)
    merged["caitlin_clark_minutes"] = pd.to_numeric(merged["caitlin_clark_minutes"], errors="coerce")
    return merged


def build_boston_dataset(schedule, box):
    boston = box[box["athlete_display_name"].str.contains("Aliyah Boston", na=False, case=False)].copy()
    if boston.empty:
        raise ValueError("Aliyah Boston not found in boxscore data.")
    boston = boston[["game_id", "date", "team_name", "team_location", "minutes", "points", "assists", "rebounds", "did_not_play"]].copy()
    boston["minutes"] = pd.to_numeric(boston["minutes"], errors="coerce")
    boston["points"] = pd.to_numeric(boston["points"], errors="coerce")
    boston["assists"] = pd.to_numeric(boston["assists"], errors="coerce")
    boston["rebounds"] = pd.to_numeric(boston["rebounds"], errors="coerce")
    boston["played"] = boston["did_not_play"].fillna(False).eq(False) & boston["minutes"].fillna(0).gt(0)
    boston = boston.rename(columns={
        "minutes": "boston_minutes",
        "points": "boston_points",
        "assists": "boston_assists",
        "rebounds": "boston_rebounds",
        "played": "boston_played",
    })

    clark = clark_game_participation(schedule, box)
    boston_games = schedule[(schedule["home_name"] == "Indiana Fever") | (schedule["away_name"] == "Indiana Fever")].copy()
    boston_games["opponent"] = np.where(boston_games["home_name"] == "Indiana Fever", boston_games["away_name"], boston_games["home_name"])
    boston_games = boston_games[["game_id", "season", "date", "opponent"]].copy()
    out = boston_games.merge(boston[["game_id", "boston_played", "boston_minutes", "boston_points", "boston_rebounds", "boston_assists"]], on="game_id", how="left")
    out = out.merge(clark[["game_id", "caitlin_clark_played", "caitlin_clark_minutes", "caitlin_clark_points"]], on="game_id", how="left")
    out["boston_played"] = out["boston_played"].fillna(False).astype(bool)
    out["caitlin_clark_played"] = out["caitlin_clark_played"].fillna(False).astype(bool)
    out["exposure"] = np.where(out["boston_played"] & out["caitlin_clark_played"], 1, 0)
    return out
