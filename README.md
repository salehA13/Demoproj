# ⚽ Premier League Match Predictor

A machine learning system that predicts Premier League match outcomes (Home Win / Draw / Away Win) using historical data and advanced feature engineering.

Built with **Random Forest** and **XGBoost** classifiers, served through an interactive **Streamlit** dashboard.

## 🎯 What It Does

- Predicts match outcomes between any two Premier League teams
- Shows win probabilities with confidence levels
- Compares predictions across Random Forest and XGBoost models
- Displays team form stats and feature importance analysis
- Uses **31 engineered features** including rolling form, head-to-head records, and fatigue metrics

## 📊 Model Performance

| Metric | Random Forest | XGBoost |
|--------|:------------:|:-------:|
| **Test Accuracy** | **45.4%** | 44.1% |
| **CV Accuracy** | 48.6% ± 3.7% | 46.3% ± 3.8% |

> For a 3-class classification problem (Home/Draw/Away), random baseline is ~33%. Our models achieve **45%+ accuracy**, which is competitive with published academic results on this problem.

### Per-Class Metrics (Random Forest)

| Class | Precision | Recall | F1-Score |
|-------|:---------:|:------:|:--------:|
| Away Win | 0.46 | 0.55 | 0.50 |
| Draw | 0.26 | 0.16 | 0.20 |
| Home Win | 0.52 | 0.57 | 0.55 |

> Draws are inherently the hardest to predict in football — this is consistent with academic literature.

## 🏗️ Project Structure

```
├── app.py                  # Streamlit web interface
├── train.py                # Training pipeline (feature engineering + models)
├── requirements.txt        # Python dependencies
├── data/
│   ├── raw/                # Raw CSVs from football-data.co.uk (8 seasons)
│   └── processed/          # Feature-engineered dataset
├── models/
│   ├── random_forest.pkl   # Trained Random Forest model
│   ├── xgboost.pkl         # Trained XGBoost model
│   ├── team_stats.pkl      # Latest team statistics snapshot
│   ├── h2h_stats.pkl       # Head-to-head records
│   ├── label_encoder.pkl   # Label encoder (A/D/H)
│   ├── feature_cols.pkl    # Feature column order
│   └── results.json        # Training metrics & feature importance
└── notebooks/
    ├── eda.py              # Exploratory data analysis script
    └── plots/              # Generated analysis plots
```

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/salehA13/Demoproj.git
cd Demoproj
pip install -r requirements.txt
```

### 2. Run the App

The trained models are included in the repo — just launch:

```bash
streamlit run app.py
```

### 3. Retrain Models (Optional)

To retrain with fresh data:

```bash
python train.py
```

This will:
- Load 8 seasons of Premier League data (2018-2026)
- Engineer 31 features per match
- Train both Random Forest and XGBoost with time-series cross-validation
- Save models and metrics to `models/`

## 🔬 Feature Engineering

The core of this project is the **31 engineered features** computed for each match:

### Rolling Form (Last 5 Games)
- Points per match, goals scored/conceded
- Shots and shots on target averages
- Corners and fouls averages

### Team Strength
- Season points per game (league position proxy)
- Home win rate / Away win rate (venue-specific)
- Overall matches played (experience factor)

### Matchup Context
- Head-to-head historical win rate
- Total H2H meetings in dataset

### Physical Factors
- Days since last match (rest/fatigue)
- Rest advantage differential

### Derived Signals
- Form differentials (home minus away for key stats)
- Goal difference form (attack vs defense balance)

## 📈 Key Insights

- **Season PPG differential** is the #1 predictor — stronger teams win more often
- **Home win rate** and **shots on target form** are strong secondary signals
- **Head-to-head records** provide meaningful signal for repeat matchups
- **Rest differential** matters — teams with more rest have a measurable advantage
- Draws remain the hardest outcome to predict (26% precision), consistent with academic findings

## 🛠️ Technical Approach

- **Time-based train/test split** — no data leakage; last season held out as test set
- **TimeSeriesSplit cross-validation** — respects temporal ordering during model selection
- **Class balancing** — `class_weight="balanced"` handles the uneven class distribution
- **Cold-start filtering** — drops first ~3 matches per team where insufficient history exists
- **No API keys required** — all data sourced from football-data.co.uk (free, open)

## 📦 Data Source

Match data from [football-data.co.uk](https://www.football-data.co.uk/englandm.php):
- **8 seasons**: 2018/19 through 2025/26 (current)
- **2,890 matches** total
- Includes: goals, shots, shots on target, corners, fouls, cards, and betting odds

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch
3. Run `python train.py` to verify model training
4. Run `streamlit run app.py` to test the UI
5. Submit a pull request

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
