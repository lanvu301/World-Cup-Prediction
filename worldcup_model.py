# worldcup_model.py

import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, log_loss
from sklearn.model_selection import train_test_split


DATA_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"


def load_data():
    df = pd.read_csv(DATA_URL)

    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["home_score", "away_score"])
    df = df.sort_values("date").reset_index(drop=True)

    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].astype(int)

    def label(row):
        if row["home_score"] > row["away_score"]:
            return "home_win"
        elif row["home_score"] < row["away_score"]:
            return "away_win"
        else:
            return "draw"

    df["target"] = df.apply(label, axis=1)
    return df


def get_team_stats(df, team, date, n=5):
    past = df[
        ((df["home_team"] == team) | (df["away_team"] == team)) &
        (df["date"] < date)
    ].sort_values("date").tail(n)

    points = 0
    goals_for = 0
    goals_against = 0
    wins = 0
    draws = 0
    losses = 0

    for _, r in past.iterrows():
        if r["home_team"] == team:
            gf = r["home_score"]
            ga = r["away_score"]
        else:
            gf = r["away_score"]
            ga = r["home_score"]

        goals_for += gf
        goals_against += ga

        if gf > ga:
            points += 3
            wins += 1
        elif gf == ga:
            points += 1
            draws += 1
        else:
            losses += 1

    return {
        "points": points,
        "gf": goals_for,
        "ga": goals_against,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "matches": len(past)
    }


def build_features(df):
    rows = []

    for _, r in df.iterrows():
        home = get_team_stats(df, r["home_team"], r["date"])
        away = get_team_stats(df, r["away_team"], r["date"])

        rows.append({
            "date": r["date"],
            "home_team": r["home_team"],
            "away_team": r["away_team"],
            "neutral": r["neutral"],

            "home_points": home["points"],
            "away_points": away["points"],
            "point_diff": home["points"] - away["points"],

            "home_gf": home["gf"],
            "away_gf": away["gf"],
            "gf_diff": home["gf"] - away["gf"],

            "home_ga": home["ga"],
            "away_ga": away["ga"],
            "ga_diff": home["ga"] - away["ga"],

            "home_wins": home["wins"],
            "away_wins": away["wins"],
            "win_diff": home["wins"] - away["wins"],

            "home_draws": home["draws"],
            "away_draws": away["draws"],

            "home_losses": home["losses"],
            "away_losses": away["losses"],

            "target": r["target"]
        })

    return pd.DataFrame(rows)


def train_model(model_df):
    features = [
        "neutral",
        "home_points", "away_points", "point_diff",
        "home_gf", "away_gf", "gf_diff",
        "home_ga", "away_ga", "ga_diff",
        "home_wins", "away_wins", "win_diff",
        "home_draws", "away_draws",
        "home_losses", "away_losses"
    ]

    X = model_df[features]
    y = model_df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=7,
        min_samples_leaf=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)

    print("\nModel performance:")
    print(classification_report(y_test, pred))
    print("Log loss:", round(log_loss(y_test, proba), 4))

    joblib.dump(model, "worldcup_model.pkl")
    joblib.dump(features, "model_features.pkl")

    return model, features


def predict_match(model, features, df, home_team, away_team, neutral=1):
    latest_date = df["date"].max() + pd.Timedelta(days=1)

    home = get_team_stats(df, home_team, latest_date)
    away = get_team_stats(df, away_team, latest_date)

    row = pd.DataFrame([{
        "neutral": neutral,

        "home_points": home["points"],
        "away_points": away["points"],
        "point_diff": home["points"] - away["points"],

        "home_gf": home["gf"],
        "away_gf": away["gf"],
        "gf_diff": home["gf"] - away["gf"],

        "home_ga": home["ga"],
        "away_ga": away["ga"],
        "ga_diff": home["ga"] - away["ga"],

        "home_wins": home["wins"],
        "away_wins": away["wins"],
        "win_diff": home["wins"] - away["wins"],

        "home_draws": home["draws"],
        "away_draws": away["draws"],

        "home_losses": home["losses"],
        "away_losses": away["losses"]
    }])

    row = row[features]
    probs = model.predict_proba(row)[0]

    result = dict(zip(model.classes_, probs))

    print(f"\nPrediction: {home_team} vs {away_team}")
    for k, v in result.items():
        print(f"{k}: {v:.2%}")

    return result


def fair_american_odds(prob):
    if prob <= 0:
        return None
    if prob >= 1:
        return None

    if prob >= 0.5:
        return round(-100 * prob / (1 - prob))
    else:
        return round(100 * (1 - prob) / prob)


def print_betting_view(prediction):
    print("\nFair odds:")
    for outcome, prob in prediction.items():
        print(f"{outcome}: {fair_american_odds(prob)}")


if __name__ == "__main__":
    print("Loading data...")
    results = load_data()

    print("Building features...")
    model_df = build_features(results)

    print("Training model...")
    model, features = train_model(model_df)

    prediction = predict_match(
        model=model,
        features=features,
        df=results,
        home_team="Switzerland",
        away_team="Canada",
        neutral=1
    )

    print_betting_view(prediction)