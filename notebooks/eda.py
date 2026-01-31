"""
Premier League Match Predictor — Exploratory Data Analysis
==========================================================
Run with: python3 notebooks/eda.py
Generates analysis plots in notebooks/plots/
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PLOT_DIR = os.path.join("notebooks", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# Load processed data
df = pd.read_csv("data/processed/featured_matches.csv")
df["Date"] = pd.to_datetime(df["Date"])

print(f"Dataset: {len(df)} matches")
print(f"Seasons: {df['Season'].unique()}")
print(f"Teams: {df['HomeTeam'].nunique()}")
print()

# ── 1. Result Distribution ───────────────────────────────────────────────────
print("Result Distribution:")
print(df["FTR"].value_counts(normalize=True).round(3))
print()

fig, ax = plt.subplots(figsize=(8, 5))
colors = {"H": "#22c55e", "D": "#eab308", "A": "#ef4444"}
df["FTR"].value_counts().plot(kind="bar", color=[colors.get(x, "#999") for x in df["FTR"].value_counts().index], ax=ax)
ax.set_title("Match Result Distribution", fontsize=14)
ax.set_xlabel("Result (H=Home Win, D=Draw, A=Away Win)")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "result_distribution.png"), dpi=150)
plt.close()

# ── 2. Goals Distribution ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].hist(df["FTHG"].dropna(), bins=range(0, 10), alpha=0.7, color="#22c55e", label="Home Goals")
axes[0].hist(df["FTAG"].dropna(), bins=range(0, 10), alpha=0.7, color="#ef4444", label="Away Goals")
axes[0].set_title("Goals Distribution")
axes[0].legend()

total_goals = df["FTHG"].fillna(0) + df["FTAG"].fillna(0)
axes[1].hist(total_goals, bins=range(0, 12), alpha=0.7, color="#3b82f6")
axes[1].set_title("Total Goals per Match")
axes[1].axvline(total_goals.mean(), color="red", linestyle="--", label=f"Mean: {total_goals.mean():.2f}")
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "goals_distribution.png"), dpi=150)
plt.close()

# ── 3. Home Advantage Over Seasons ──────────────────────────────────────────
home_win_pct = df.groupby("Season")["FTR"].apply(lambda x: (x == "H").mean())
fig, ax = plt.subplots(figsize=(10, 5))
home_win_pct.plot(kind="bar", color="#22c55e", ax=ax)
ax.axhline(y=home_win_pct.mean(), color="red", linestyle="--", label=f"Avg: {home_win_pct.mean():.1%}")
ax.set_title("Home Win Percentage by Season", fontsize=14)
ax.set_ylabel("Home Win %")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "home_advantage.png"), dpi=150)
plt.close()

# ── 4. Feature Correlations ─────────────────────────────────────────────────
feature_cols = [c for c in df.columns if c.startswith(("home_form", "away_form", "form_", "season_ppg", "h2h_", "rest_"))]
if feature_cols:
    corr_with_result = df[feature_cols].corrwith(
        df["FTR"].map({"H": 1, "D": 0, "A": -1}).astype(float)
    ).sort_values()

    fig, ax = plt.subplots(figsize=(10, 8))
    corr_with_result.plot(kind="barh", ax=ax, color=["#ef4444" if v < 0 else "#22c55e" for v in corr_with_result])
    ax.set_title("Feature Correlation with Home Win", fontsize=14)
    ax.set_xlabel("Correlation")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "feature_correlations.png"), dpi=150)
    plt.close()

# ── 5. Top Teams Performance ────────────────────────────────────────────────
# Calculate total points for each team across all seasons
team_points = {}
for _, row in df.iterrows():
    ht, at, ftr = row["HomeTeam"], row["AwayTeam"], row["FTR"]
    if ht not in team_points: team_points[ht] = 0
    if at not in team_points: team_points[at] = 0

    if ftr == "H":
        team_points[ht] += 3
    elif ftr == "A":
        team_points[at] += 3
    else:
        team_points[ht] += 1
        team_points[at] += 1

top_teams = sorted(team_points.items(), key=lambda x: x[1], reverse=True)[:10]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh([t[0] for t in top_teams][::-1], [t[1] for t in top_teams][::-1], color="#3b82f6")
ax.set_title("Top 10 Teams by Total Points (All Seasons)", fontsize=14)
ax.set_xlabel("Total Points")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "top_teams.png"), dpi=150)
plt.close()

print(f"Plots saved to {PLOT_DIR}/")
print("EDA complete!")
