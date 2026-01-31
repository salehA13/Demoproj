"""
Premier League Match Predictor — Streamlit App
===============================================
Interactive interface for predicting Premier League match outcomes.
"""

import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_DIR = "models"
st.set_page_config(
    page_title="PL Match Predictor",
    page_icon="⚽",
    layout="wide",
)


# ── Load Artifacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    rf = joblib.load(os.path.join(MODEL_DIR, "random_forest.pkl"))
    xgb = joblib.load(os.path.join(MODEL_DIR, "xgboost.pkl"))
    le = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))
    team_stats = joblib.load(os.path.join(MODEL_DIR, "team_stats.pkl"))
    h2h_stats = joblib.load(os.path.join(MODEL_DIR, "h2h_stats.pkl"))
    with open(os.path.join(MODEL_DIR, "results.json")) as f:
        results = json.load(f)
    return rf, xgb, le, feature_cols, team_stats, h2h_stats, results


rf, xgb, le, feature_cols, team_stats, h2h_stats, results = load_models()


# ── Helper: Build feature vector for a matchup ──────────────────────────────
def build_features(home_team: str, away_team: str) -> np.ndarray:
    """Construct a feature vector for a new matchup using latest team stats."""
    hs = team_stats.get(home_team, {})
    aws = team_stats.get(away_team, {})
    today = datetime.now()

    def days_since(date_str):
        if date_str is None:
            return 7
        try:
            d = datetime.fromisoformat(date_str)
            return min((today - d).days, 30)
        except Exception:
            return 7

    # H2H lookup
    h2h_key = tuple(sorted([home_team, away_team]))
    h2h_k = f"{h2h_key[0]}_vs_{h2h_key[1]}"
    h2h_data = h2h_stats.get(h2h_k, {"total": 0, "records": []})

    if h2h_data["total"] > 0:
        home_h2h_records = [r for r in h2h_data["records"] if r[0] == home_team]
        h2h_home_wr = sum(1 for r in home_h2h_records if r[1] == "W") / max(len(home_h2h_records), 1)
    else:
        h2h_home_wr = 0.4

    features = {
        "home_form_points": hs.get("form_points", 1.0),
        "away_form_points": aws.get("form_points", 1.0),
        "home_form_goals_scored": hs.get("form_goals_scored", 1.0),
        "away_form_goals_scored": aws.get("form_goals_scored", 1.0),
        "home_form_goals_conceded": hs.get("form_goals_conceded", 1.0),
        "away_form_goals_conceded": aws.get("form_goals_conceded", 1.0),
        "home_form_shots": hs.get("form_shots", 10.0),
        "away_form_shots": aws.get("form_shots", 10.0),
        "home_form_sot": hs.get("form_sot", 4.0),
        "away_form_sot": aws.get("form_sot", 4.0),
        "home_form_corners": hs.get("form_corners", 5.0),
        "away_form_corners": aws.get("form_corners", 5.0),
        "home_form_fouls": hs.get("form_fouls", 10.0),
        "away_form_fouls": aws.get("form_fouls", 10.0),
        "home_days_rest": days_since(hs.get("last_match_date")),
        "away_days_rest": days_since(aws.get("last_match_date")),
        "home_season_ppg": hs.get("season_ppg", 1.0),
        "away_season_ppg": aws.get("season_ppg", 1.0),
        "home_home_winrate": hs.get("home_winrate", 0.45),
        "away_away_winrate": aws.get("away_winrate", 0.28),
        "h2h_home_winrate": h2h_home_wr,
        "h2h_total_matches": h2h_data["total"],
        "form_points_diff": hs.get("form_points", 1.0) - aws.get("form_points", 1.0),
        "form_goals_diff": hs.get("form_goals_scored", 1.0) - aws.get("form_goals_scored", 1.0),
        "form_sot_diff": hs.get("form_sot", 4.0) - aws.get("form_sot", 4.0),
        "season_ppg_diff": hs.get("season_ppg", 1.0) - aws.get("season_ppg", 1.0),
        "rest_diff": days_since(hs.get("last_match_date")) - days_since(aws.get("last_match_date")),
        "home_goal_diff_form": hs.get("form_goals_scored", 1.0) - hs.get("form_goals_conceded", 1.0),
        "away_goal_diff_form": aws.get("form_goals_scored", 1.0) - aws.get("form_goals_conceded", 1.0),
        "home_matches_played": hs.get("total_matches", 0),
        "away_matches_played": aws.get("total_matches", 0),
    }

    return np.array([[features[c] for c in feature_cols]])


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("⚽ Premier League Match Predictor")
st.markdown(
    "Predict match outcomes using machine learning trained on **8 seasons** "
    "of Premier League data (2018–2026)."
)

# Sidebar — model info
with st.sidebar:
    st.header("📊 Model Info")
    best = results.get("best_model", "xgboost")
    st.success(f"Active model: **{best.replace('_', ' ').title()}**")

    for model_name in ["random_forest", "xgboost"]:
        r = results.get(model_name, {})
        with st.expander(f"{model_name.replace('_', ' ').title()}", expanded=(model_name == best)):
            st.metric("Test Accuracy", f"{r.get('test_accuracy', 0):.1%}")
            st.metric("CV Accuracy", f"{r.get('cv_accuracy_mean', 0):.1%} ± {r.get('cv_accuracy_std', 0):.1%}")

            report = r.get("report", {})
            for cls in ["A", "D", "H"]:
                if cls in report:
                    label = {"A": "Away Win", "D": "Draw", "H": "Home Win"}[cls]
                    st.caption(f"**{label}** — P: {report[cls]['precision']:.2f} | "
                               f"R: {report[cls]['recall']:.2f} | "
                               f"F1: {report[cls]['f1-score']:.2f}")

    st.markdown("---")
    st.caption("Data: football-data.co.uk")
    st.caption("Models: Random Forest + XGBoost")

# Main area
current_teams = sorted([t for t in team_stats.keys() if team_stats[t]["total_matches"] > 10])

col1, col2 = st.columns(2)
with col1:
    st.subheader("🏠 Home Team")
    home_team = st.selectbox("Select home team", current_teams, index=current_teams.index("Arsenal") if "Arsenal" in current_teams else 0)

with col2:
    st.subheader("✈️ Away Team")
    away_options = [t for t in current_teams if t != home_team]
    default_away = "Chelsea" if "Chelsea" in away_options else away_options[0]
    away_team = st.selectbox("Select away team", away_options, index=away_options.index(default_away) if default_away in away_options else 0)

st.markdown("---")

if st.button("🔮 Predict Match Outcome", type="primary", use_container_width=True):
    X_new = build_features(home_team, away_team)

    # Get predictions from both models
    model = xgb if best == "xgboost" else rf
    proba = model.predict_proba(X_new)[0]
    pred_class = le.inverse_transform([model.predict(X_new)[0]])[0]

    # Map probabilities to labels
    prob_dict = {}
    for i, cls in enumerate(le.classes_):
        label = {"A": "Away Win", "D": "Draw", "H": "Home Win"}[cls]
        prob_dict[label] = float(proba[i])

    # Display prediction
    st.markdown("### 🎯 Prediction")

    result_label = {"H": "Home Win", "D": "Draw", "A": "Away Win"}[pred_class]
    result_emoji = {"H": "🏠", "D": "🤝", "A": "✈️"}[pred_class]
    result_color = {"H": "#22c55e", "D": "#eab308", "A": "#ef4444"}[pred_class]

    st.markdown(
        f'<div style="text-align:center; padding:20px; background:linear-gradient(135deg, {result_color}22, {result_color}44); '
        f'border-radius:12px; border:2px solid {result_color}">'
        f'<h2 style="margin:0">{result_emoji} {result_label}</h2>'
        f'<p style="font-size:1.2em; margin:5px 0">{home_team} vs {away_team}</p>'
        f'<p style="font-size:1.5em; font-weight:bold; margin:0">'
        f'{prob_dict.get("Home Win", 0):.0%} - {prob_dict.get("Draw", 0):.0%} - {prob_dict.get("Away Win", 0):.0%}</p>'
        f'<p style="color:#666; margin:0">Home - Draw - Away</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("")

    # Probability chart
    col_chart, col_stats = st.columns([1, 1])

    with col_chart:
        st.subheader("📊 Win Probabilities")
        fig = go.Figure(data=[
            go.Bar(
                x=list(prob_dict.keys()),
                y=[v * 100 for v in prob_dict.values()],
                marker_color=["#22c55e", "#eab308", "#ef4444"],
                text=[f"{v:.1%}" for v in prob_dict.values()],
                textposition="auto",
            )
        ])
        fig.update_layout(
            yaxis_title="Probability (%)",
            yaxis_range=[0, 100],
            height=350,
            margin=dict(t=20, b=20),
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_stats:
        st.subheader("📈 Team Form Comparison")
        hs = team_stats.get(home_team, {})
        aws = team_stats.get(away_team, {})

        metrics = [
            ("Points/Match (last 5)", "form_points", True),
            ("Goals Scored/Match", "form_goals_scored", True),
            ("Goals Conceded/Match", "form_goals_conceded", False),
            ("Shots on Target/Match", "form_sot", True),
            ("Season Points/Match", "season_ppg", True),
        ]

        for label, key, higher_better in metrics:
            c1, c2, c3 = st.columns([2, 1, 1])
            hv = hs.get(key, 0)
            av = aws.get(key, 0)
            with c1:
                st.caption(label)
            with c2:
                if higher_better:
                    delta_color = "normal" if hv >= av else "inverse"
                else:
                    delta_color = "inverse" if hv >= av else "normal"
                st.metric(home_team, f"{hv:.2f}", delta_color=delta_color, label_visibility="collapsed")
            with c3:
                if higher_better:
                    delta_color = "normal" if av >= hv else "inverse"
                else:
                    delta_color = "inverse" if av >= hv else "normal"
                st.metric(away_team, f"{av:.2f}", delta_color=delta_color, label_visibility="collapsed")

    # Feature importance
    st.markdown("---")
    st.subheader("🔍 Feature Importance")

    fi_data = results.get("feature_importance", {}).get(best, {})
    if fi_data:
        top_n = 15
        fi_sorted = sorted(fi_data.items(), key=lambda x: x[1], reverse=True)[:top_n]
        names = [x[0].replace("_", " ").title() for x in fi_sorted]
        values = [x[1] for x in fi_sorted]

        fig_fi = go.Figure(data=[
            go.Bar(
                x=values[::-1],
                y=names[::-1],
                orientation="h",
                marker_color=px.colors.sequential.Viridis[:top_n][::-1],
            )
        ])
        fig_fi.update_layout(
            height=450,
            margin=dict(l=0, r=20, t=20, b=20),
            xaxis_title="Importance",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    # Both model probabilities
    st.markdown("---")
    st.subheader("🤖 Model Comparison")

    col_rf, col_xgb = st.columns(2)

    rf_proba = rf.predict_proba(X_new)[0]
    xgb_proba = xgb.predict_proba(X_new)[0]

    for col, name, probs in [(col_rf, "Random Forest", rf_proba),
                              (col_xgb, "XGBoost", xgb_proba)]:
        with col:
            st.markdown(f"**{name}**")
            for i, cls in enumerate(le.classes_):
                label = {"A": "Away Win", "D": "Draw", "H": "Home Win"}[cls]
                st.progress(float(probs[i]), text=f"{label}: {probs[i]:.1%}")

# Footer
st.markdown("---")
st.markdown(
    '<p style="text-align:center; color:#888">Built with Scikit-learn, XGBoost & Streamlit | '
    'Data from football-data.co.uk | 8 seasons (2018–2026)</p>',
    unsafe_allow_html=True,
)
