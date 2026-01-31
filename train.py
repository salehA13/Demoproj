"""
Premier League Match Predictor — Training Pipeline
===================================================
Downloads historical match data from football-data.co.uk, engineers features,
trains Random Forest & XGBoost classifiers, and saves the best model.
"""

import os
import glob
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
MODEL_DIR = "models"

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ── 1. Load & Combine Raw CSVs ───────────────────────────────────────────────
def load_raw_data() -> pd.DataFrame:
    """Load all season CSVs and combine into one DataFrame."""
    files = sorted(glob.glob(os.path.join(RAW_DIR, "E0_*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR}. Run download first.")

    frames = []
    for f in files:
        season_code = os.path.basename(f).replace("E0_", "").replace(".csv", "")
        df = pd.read_csv(f, encoding="latin-1")
        # Drop rows that are entirely empty (trailing rows in some files)
        df = df.dropna(how="all")
        # Drop rows missing essential columns
        df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTR"])
        df["Season"] = season_code
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    print(f"Loaded {len(combined)} matches from {len(files)} seasons")
    return combined


# ── 2. Clean & Parse ─────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Parse dates, select useful columns, ensure numeric types."""
    # Parse date — football-data uses dd/mm/yyyy or dd/mm/yy
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df = df.sort_values("Date").reset_index(drop=True)

    # Core columns we care about
    core_cols = [
        "Date", "Season", "HomeTeam", "AwayTeam",
        "FTHG", "FTAG", "FTR",  # Full-time goals & result
        "HTHG", "HTAG", "HTR",  # Half-time
        "HS", "AS",             # Shots
        "HST", "AST",           # Shots on target
        "HC", "AC",             # Corners
        "HF", "AF",             # Fouls
        "HY", "AY",             # Yellow cards
        "HR", "AR",             # Red cards
    ]

    available = [c for c in core_cols if c in df.columns]
    df = df[available].copy()

    # Convert numeric columns
    num_cols = ["FTHG", "FTAG", "HTHG", "HTAG", "HS", "AS", "HST", "AST",
                "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


# ── 3. Feature Engineering ───────────────────────────────────────────────────
def build_team_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build rolling / cumulative features for each team at each match.
    This is the core of the prediction system.
    """
    df = df.copy()
    df = df.sort_values("Date").reset_index(drop=True)

    # Map result to numeric for the home team perspective
    result_map = {"H": 3, "D": 1, "A": 0}
    df["HomePoints"] = df["FTR"].map(result_map)
    df["AwayPoints"] = df["FTR"].map({"H": 0, "D": 1, "A": 3})

    # --- Build per-team running stats ---
    # We'll iterate chronologically and compute rolling stats for each team
    teams = sorted(set(df["HomeTeam"].unique()) | set(df["AwayTeam"].unique()))

    # Accumulators per team
    team_stats = {t: {
        "matches": [], "points": [], "goals_scored": [], "goals_conceded": [],
        "shots": [], "shots_on_target": [], "corners": [], "fouls": [],
        "yellows": [], "reds": [],
        "home_wins": 0, "home_matches": 0, "away_wins": 0, "away_matches": 0,
        "last_match_date": None,
        "season_points": 0, "season_matches": 0, "current_season": None,
    } for t in teams}

    # H2H record
    h2h_record = {}  # (teamA, teamB) -> [results from teamA perspective]

    # Feature arrays
    feature_rows = []

    WINDOW = 5  # Rolling window size

    for idx, row in df.iterrows():
        home = row["HomeTeam"]
        away = row["AwayTeam"]
        date = row["Date"]
        season = row["Season"]

        hs = team_stats[home]
        aws = team_stats[away]

        # Reset season counters if new season
        for team, ts in [(home, hs), (away, aws)]:
            if ts["current_season"] != season:
                ts["season_points"] = 0
                ts["season_matches"] = 0
                ts["current_season"] = season

        features = {}

        # --- Rolling averages (last WINDOW matches) ---
        for prefix, ts in [("home", hs), ("away", aws)]:
            n = len(ts["matches"])
            w = min(n, WINDOW)

            features[f"{prefix}_form_points"] = (
                np.mean(ts["points"][-w:]) if w > 0 else 1.0
            )
            features[f"{prefix}_form_goals_scored"] = (
                np.mean(ts["goals_scored"][-w:]) if w > 0 else 1.0
            )
            features[f"{prefix}_form_goals_conceded"] = (
                np.mean(ts["goals_conceded"][-w:]) if w > 0 else 1.0
            )
            features[f"{prefix}_form_shots"] = (
                np.mean(ts["shots"][-w:]) if w > 0 else 10.0
            )
            features[f"{prefix}_form_sot"] = (
                np.mean(ts["shots_on_target"][-w:]) if w > 0 else 4.0
            )
            features[f"{prefix}_form_corners"] = (
                np.mean(ts["corners"][-w:]) if w > 0 else 5.0
            )
            features[f"{prefix}_form_fouls"] = (
                np.mean(ts["fouls"][-w:]) if w > 0 else 10.0
            )

            # Days since last match (fatigue / rest)
            if ts["last_match_date"] is not None:
                delta = (date - ts["last_match_date"]).days
                features[f"{prefix}_days_rest"] = min(delta, 30)
            else:
                features[f"{prefix}_days_rest"] = 7  # default

            # Season position proxy: points per match
            features[f"{prefix}_season_ppg"] = (
                ts["season_points"] / ts["season_matches"]
                if ts["season_matches"] > 0 else 1.0
            )

            # Matches played (experience in dataset)
            features[f"{prefix}_matches_played"] = n

        # Home/away specific win rates
        if hs["home_matches"] > 0:
            features["home_home_winrate"] = hs["home_wins"] / hs["home_matches"]
        else:
            features["home_home_winrate"] = 0.45  # prior

        if aws["away_matches"] > 0:
            features["away_away_winrate"] = aws["away_wins"] / aws["away_matches"]
        else:
            features["away_away_winrate"] = 0.28  # prior

        # Head-to-head
        h2h_key = tuple(sorted([home, away]))
        if h2h_key in h2h_record:
            h2h_matches = h2h_record[h2h_key]
            home_h2h = [r for r in h2h_matches if r[0] == home]
            features["h2h_home_winrate"] = (
                sum(1 for r in home_h2h if r[1] == "W") / max(len(home_h2h), 1)
            )
            features["h2h_total_matches"] = len(h2h_matches)
        else:
            features["h2h_home_winrate"] = 0.4
            features["h2h_total_matches"] = 0

        # Difference features (home advantage signal)
        features["form_points_diff"] = (
            features["home_form_points"] - features["away_form_points"]
        )
        features["form_goals_diff"] = (
            features["home_form_goals_scored"] - features["away_form_goals_scored"]
        )
        features["form_sot_diff"] = (
            features["home_form_sot"] - features["away_form_sot"]
        )
        features["season_ppg_diff"] = (
            features["home_season_ppg"] - features["away_season_ppg"]
        )
        features["rest_diff"] = (
            features["home_days_rest"] - features["away_days_rest"]
        )

        # Goal difference proxy
        features["home_goal_diff_form"] = (
            features["home_form_goals_scored"] - features["home_form_goals_conceded"]
        )
        features["away_goal_diff_form"] = (
            features["away_form_goals_scored"] - features["away_form_goals_conceded"]
        )

        feature_rows.append(features)

        # --- Update accumulators AFTER extracting features (no leakage) ---
        ftr = row["FTR"]
        hg = row.get("FTHG", 0) or 0
        ag = row.get("FTAG", 0) or 0

        for team, ts, is_home in [(home, hs, True), (away, aws, False)]:
            gs = hg if is_home else ag
            gc = ag if is_home else hg
            pts = row["HomePoints"] if is_home else row["AwayPoints"]
            shots = row.get("HS" if is_home else "AS", 10) or 10
            sot = row.get("HST" if is_home else "AST", 4) or 4
            corners = row.get("HC" if is_home else "AC", 5) or 5
            fouls = row.get("HF" if is_home else "AF", 10) or 10
            yellows = row.get("HY" if is_home else "AY", 1) or 1
            reds = row.get("HR" if is_home else "AR", 0) or 0

            ts["matches"].append(idx)
            ts["points"].append(pts)
            ts["goals_scored"].append(gs)
            ts["goals_conceded"].append(gc)
            ts["shots"].append(shots)
            ts["shots_on_target"].append(sot)
            ts["corners"].append(corners)
            ts["fouls"].append(fouls)
            ts["yellows"].append(yellows)
            ts["reds"].append(reds)
            ts["last_match_date"] = date
            ts["season_points"] += pts
            ts["season_matches"] += 1

            if is_home:
                ts["home_matches"] += 1
                if ftr == "H":
                    ts["home_wins"] += 1
            else:
                ts["away_matches"] += 1
                if ftr == "A":
                    ts["away_wins"] += 1

        # Update H2H
        if h2h_key not in h2h_record:
            h2h_record[h2h_key] = []
        if ftr == "H":
            h2h_record[h2h_key].append((home, "W"))
            h2h_record[h2h_key].append((away, "L"))
        elif ftr == "A":
            h2h_record[h2h_key].append((home, "L"))
            h2h_record[h2h_key].append((away, "W"))
        else:
            h2h_record[h2h_key].append((home, "D"))
            h2h_record[h2h_key].append((away, "D"))

    features_df = pd.DataFrame(feature_rows)
    result = pd.concat([df.reset_index(drop=True), features_df], axis=1)

    # Save team stats for the Streamlit app (latest snapshot)
    team_snapshot = {}
    for team, ts in team_stats.items():
        w = min(len(ts["points"]), WINDOW)
        team_snapshot[team] = {
            "form_points": float(np.mean(ts["points"][-w:])) if w > 0 else 1.0,
            "form_goals_scored": float(np.mean(ts["goals_scored"][-w:])) if w > 0 else 1.0,
            "form_goals_conceded": float(np.mean(ts["goals_conceded"][-w:])) if w > 0 else 1.0,
            "form_shots": float(np.mean(ts["shots"][-w:])) if w > 0 else 10.0,
            "form_sot": float(np.mean(ts["shots_on_target"][-w:])) if w > 0 else 4.0,
            "form_corners": float(np.mean(ts["corners"][-w:])) if w > 0 else 5.0,
            "form_fouls": float(np.mean(ts["fouls"][-w:])) if w > 0 else 10.0,
            "last_match_date": ts["last_match_date"].isoformat() if ts["last_match_date"] else None,
            "season_ppg": float(ts["season_points"] / ts["season_matches"]) if ts["season_matches"] > 0 else 1.0,
            "home_winrate": float(ts["home_wins"] / ts["home_matches"]) if ts["home_matches"] > 0 else 0.45,
            "away_winrate": float(ts["away_wins"] / ts["away_matches"]) if ts["away_matches"] > 0 else 0.28,
            "total_matches": len(ts["matches"]),
        }

    # Save H2H for app
    h2h_snapshot = {}
    for key, records in h2h_record.items():
        h2h_snapshot[f"{key[0]}_vs_{key[1]}"] = {
            "total": len(records) // 2,
            "records": records[-20:],  # keep last 10 matchups (20 entries = 10 games)
        }

    joblib.dump(team_snapshot, os.path.join(MODEL_DIR, "team_stats.pkl"))
    joblib.dump(h2h_snapshot, os.path.join(MODEL_DIR, "h2h_stats.pkl"))

    return result


# ── 4. Prepare Feature Matrix ────────────────────────────────────────────────
FEATURE_COLS = [
    "home_form_points", "away_form_points",
    "home_form_goals_scored", "away_form_goals_scored",
    "home_form_goals_conceded", "away_form_goals_conceded",
    "home_form_shots", "away_form_shots",
    "home_form_sot", "away_form_sot",
    "home_form_corners", "away_form_corners",
    "home_form_fouls", "away_form_fouls",
    "home_days_rest", "away_days_rest",
    "home_season_ppg", "away_season_ppg",
    "home_home_winrate", "away_away_winrate",
    "h2h_home_winrate", "h2h_total_matches",
    "form_points_diff", "form_goals_diff", "form_sot_diff",
    "season_ppg_diff", "rest_diff",
    "home_goal_diff_form", "away_goal_diff_form",
    "home_matches_played", "away_matches_played",
]


def prepare_matrices(df: pd.DataFrame):
    """Build X, y and apply time-based train/test split."""
    # Drop early matches where teams have < 3 prior matches (cold start)
    mask = (df["home_matches_played"] >= 3) & (df["away_matches_played"] >= 3)
    df_filtered = df[mask].copy()
    print(f"After cold-start filter: {len(df_filtered)} matches "
          f"(dropped {len(df) - len(df_filtered)})")

    X = df_filtered[FEATURE_COLS].values
    y_raw = df_filtered["FTR"].values  # H, D, A

    le = LabelEncoder()
    y = le.fit_transform(y_raw)  # A=0, D=1, H=2

    # Time-based split: last season as test
    dates = df_filtered["Date"].values
    seasons = df_filtered["Season"].values
    last_season = sorted(df_filtered["Season"].unique())[-1]

    train_mask = seasons != last_season
    test_mask = seasons == last_season

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    print(f"Train: {len(X_train)} matches | Test: {len(X_test)} matches "
          f"(last season: {last_season})")

    return X_train, X_test, y_train, y_test, le, df_filtered


# ── 5. Train Models ──────────────────────────────────────────────────────────
def train_and_evaluate():
    """Full training pipeline."""
    print("=" * 60)
    print("Premier League Match Predictor — Training")
    print("=" * 60)

    # Load & process
    raw = load_raw_data()
    cleaned = clean_data(raw)
    featured = build_team_features(cleaned)

    # Save processed data
    featured.to_csv(os.path.join(PROCESSED_DIR, "featured_matches.csv"), index=False)
    print(f"Saved processed data to {PROCESSED_DIR}/featured_matches.csv")

    X_train, X_test, y_train, y_test, le, df_filtered = prepare_matrices(featured)

    # Save label encoder and feature columns
    joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))
    joblib.dump(FEATURE_COLS, os.path.join(MODEL_DIR, "feature_cols.pkl"))

    results = {}

    # --- Random Forest ---
    print("\n" + "─" * 40)
    print("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    # Time-series cross-validation on training set
    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = cross_val_score(rf, X_train, y_train, cv=tscv, scoring="accuracy")
    print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    print(f"Test Accuracy: {acc_rf:.4f}")
    print("\nClassification Report:")
    report_rf = classification_report(y_test, y_pred_rf, target_names=le.classes_)
    print(report_rf)

    results["random_forest"] = {
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "test_accuracy": float(acc_rf),
        "report": classification_report(y_test, y_pred_rf,
                                         target_names=le.classes_, output_dict=True),
    }

    # Feature importance
    fi_rf = dict(zip(FEATURE_COLS, rf.feature_importances_))
    fi_rf_sorted = dict(sorted(fi_rf.items(), key=lambda x: x[1], reverse=True))
    print("Top 10 Features (RF):")
    for fname, imp in list(fi_rf_sorted.items())[:10]:
        print(f"  {fname}: {imp:.4f}")

    # --- XGBoost ---
    print("\n" + "─" * 40)
    print("Training XGBoost...")
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="multi:softprob",
        num_class=3,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )

    cv_scores_xgb = cross_val_score(xgb, X_train, y_train, cv=tscv, scoring="accuracy")
    print(f"CV Accuracy: {cv_scores_xgb.mean():.4f} (+/- {cv_scores_xgb.std():.4f})")

    xgb.fit(X_train, y_train)
    y_pred_xgb = xgb.predict(X_test)
    acc_xgb = accuracy_score(y_test, y_pred_xgb)
    print(f"Test Accuracy: {acc_xgb:.4f}")
    print("\nClassification Report:")
    report_xgb = classification_report(y_test, y_pred_xgb, target_names=le.classes_)
    print(report_xgb)

    results["xgboost"] = {
        "cv_accuracy_mean": float(cv_scores_xgb.mean()),
        "cv_accuracy_std": float(cv_scores_xgb.std()),
        "test_accuracy": float(acc_xgb),
        "report": classification_report(y_test, y_pred_xgb,
                                         target_names=le.classes_, output_dict=True),
    }

    fi_xgb = dict(zip(FEATURE_COLS, xgb.feature_importances_))
    fi_xgb_sorted = dict(sorted(fi_xgb.items(), key=lambda x: x[1], reverse=True))
    print("Top 10 Features (XGB):")
    for fname, imp in list(fi_xgb_sorted.items())[:10]:
        print(f"  {fname}: {imp:.4f}")

    # --- Save models ---
    joblib.dump(rf, os.path.join(MODEL_DIR, "random_forest.pkl"))
    joblib.dump(xgb, os.path.join(MODEL_DIR, "xgboost.pkl"))

    # Save feature importances
    results["feature_importance"] = {
        "random_forest": fi_rf_sorted,
        "xgboost": fi_xgb_sorted,
    }

    # Pick best model
    best = "xgboost" if acc_xgb >= acc_rf else "random_forest"
    results["best_model"] = best
    print(f"\n{'=' * 40}")
    print(f"Best model: {best} (accuracy: {max(acc_rf, acc_xgb):.4f})")

    # Save results
    with open(os.path.join(MODEL_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nAll artifacts saved to {MODEL_DIR}/")
    print("Done!")

    return results


if __name__ == "__main__":
    train_and_evaluate()
