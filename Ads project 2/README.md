# 🏅 Kaggle Success Factor Predictor

> **ADS Project 2** — Predicting Kaggle notebook medal outcomes using a
> Random Forest classifier trained on 100,000 real Kaggle notebooks.

---

## 📁 Project Structure

```
Ads project 2/
├── data/
│   └── kaggle_success_100k.csv        # Raw 100k notebook dataset
├── models/
│   ├── random_forest_v1.pkl           # Trained model + encoders (auto-generated)
│   ├── feature_importance.csv         # Feature rankings (auto-generated)
│   └── metrics.json                   # Accuracy & CV scores (auto-generated)
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py               # Load, clean & encode the 14 features
│   ├── model_engine.py                # Train, evaluate & save Random Forest
│   └── utils.py                       # CSS, Plotly charts, helper functions
├── app_streamlit.py                   # 🌐 Main Streamlit dashboard
├── app_flask.py                       # 🌐 Alternative Flask web app
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start (3 steps)

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train the model
```bash
python -m src.model_engine
```
This will:
- Load and clean `data/kaggle_success_100k.csv`
- Train a `RandomForestClassifier(n_estimators=300, max_depth=20)`
- Save `models/random_forest_v1.pkl`
- Export `models/feature_importance.csv` and `models/metrics.json`

### Step 3 — Launch the app

**Option A — Streamlit Dashboard (recommended)**
```bash
streamlit run app_streamlit.py
```
Open your browser at `http://localhost:8501`

**Option B — Flask Web App**
```bash
python app_flask.py
```
Open your browser at `http://localhost:5000`

---

## 🎯 The 14 Predictor Features

| Feature | Type | Description |
|---|---|---|
| `quality_score` | Numeric | Overall content quality score (0–100) |
| `engagement_rate` | Numeric | (upvotes + comments) / views × 100 |
| `visualization_count` | Numeric | Number of charts/plots in the notebook |
| `views` | Numeric | Total page views |
| `upvotes` | Numeric | Community upvotes received |
| `comments_count` | Numeric | Number of comments |
| `fork_count` | Numeric | Number of forks/copies |
| `code_lines` | Numeric | Total lines of code |
| `markdown_ratio` | Numeric | Fraction of cells that are Markdown |
| `execution_time_seconds` | Numeric | Total notebook execution time |
| `author_followers` | Numeric | Follower count of the notebook author |
| `author_tier` | Categorical | Novice / Contributor / Expert / Master / Grandmaster |
| `programming_language` | Categorical | Python / R / SQLite |
| `primary_topic` | Categorical | Data Visualization, NLP, Computer Vision, etc. |

---

## 🏗️ Architecture & Separation of Concerns

```
┌─────────────────────────────────────────────────────┐
│              data_pipeline.py                        │
│  Load CSV → Clean → Encode 14 features → Return X,y │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│              model_engine.py                         │
│  Train Random Forest → Evaluate → Save .pkl          │
└──────────────────────┬──────────────────────────────┘
                       │  (reads .pkl only, never trains)
         ┌─────────────┴────────────┐
         │                          │
┌────────▼───────┐        ┌─────────▼────────┐
│ app_streamlit  │        │   app_flask.py    │
│  Dashboard UI  │        │   HTML Form UI    │
└────────────────┘        └──────────────────┘
         │                          │
         └─────────┬────────────────┘
                   │
          ┌────────▼────────┐
          │    utils.py      │
          │  CSS, Charts,    │
          │  Helpers         │
          └──────────────────┘
```

---

## 🔌 Flask JSON API

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "quality_score": 80,
    "engagement_rate": 12.5,
    "visualization_count": 8,
    "views": 15000,
    "upvotes": 120,
    "comments_count": 25,
    "fork_count": 45,
    "code_lines": 280,
    "markdown_ratio": 0.55,
    "execution_time_seconds": 300,
    "author_followers": 800,
    "author_tier": "Expert",
    "programming_language": "Python",
    "primary_topic": "Machine Learning"
  }'
```

**Response:**
```json
{
  "medal": "Silver",
  "probabilities": { "None": 0.04, "Bronze": 0.19, "Silver": 0.53, "Gold": 0.24 },
  "confidence": 0.53
}
```

---

## 📦 Tech Stack

| Component | Library |
|---|---|
| Data Processing | `pandas`, `numpy` |
| Model Training | `scikit-learn` (RandomForestClassifier) |
| Model Serialisation | `joblib` |
| Dashboard | `streamlit`, `plotly` |
| Web API | `flask` |

---

*Built as ADS Project 2 — Kaggle Success Factor Predictor*
