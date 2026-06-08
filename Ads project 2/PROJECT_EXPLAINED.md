# 🏅 Kaggle Success Factor Predictor — Full Project Explanation
### ADS Project 2 | Machine Learning + Web Dashboard

---

## 📌 What Does This Project Do?

This project **predicts whether a Kaggle notebook will win a medal** (Bronze 🥉, Silver 🥈, Gold 🥇, or No Medal ⬜) based on 14 measurable features of the notebook.

### 🎯 The Problem It Solves
Kaggle is a data science platform where people share notebooks (code + analysis documents). Kaggle awards medals to the best notebooks based on community engagement and quality. But **how do you know in advance if your notebook will win a medal?**

This project answers that question using **Machine Learning**. It was trained on **100,000 real Kaggle notebooks** to learn what patterns separate medal-winning notebooks from ordinary ones.

---

## 🧠 The Core Idea — In Simple Terms

```
You enter details about your notebook
        ↓
The ML model analyses your inputs
        ↓
It predicts: No Medal / Bronze / Silver / Gold
        ↓
It also shows you WHY (which features matter most)
```

---

## 📥 The 14 Input Features (What You Enter)

These are the things the model looks at to make a prediction:

| # | Feature | Type | What It Means |
|---|---|---|---|
| 1 | `quality_score` | Number (0–100) | Overall content quality score |
| 2 | `engagement_rate` | Number (%) | (upvotes + comments) ÷ views × 100 |
| 3 | `visualization_count` | Number | How many charts/plots are in the notebook |
| 4 | `views` | Number | Total times the notebook was viewed |
| 5 | `upvotes` | Number | Community upvotes received |
| 6 | `comments_count` | Number | Number of comments |
| 7 | `fork_count` | Number | How many times others copied your notebook |
| 8 | `code_lines` | Number | Total lines of code written |
| 9 | `markdown_ratio` | Number (0–1) | What fraction of cells are text (Markdown) |
| 10 | `execution_time_seconds` | Number | How long the notebook takes to run |
| 11 | `author_followers` | Number | How many people follow the author |
| 12 | `author_tier` | Category | Novice / Contributor / Expert / Master / Grandmaster |
| 13 | `programming_language` | Category | Python / R / SQLite |
| 14 | `primary_topic` | Category | Machine Learning, NLP, Computer Vision, etc. |

---

## 🏆 The 4 Output Classes (What It Predicts)

| Medal | Meaning |
|---|---|
| ⬜ **No Medal** | Typical notebook — meets basics but no award |
| 🥉 **Bronze** | Good notebook — solid engagement, 10K+ views, 80+ upvotes |
| 🥈 **Silver** | Great notebook — strong community pull, 35K+ views, 400+ upvotes |
| 🥇 **Gold** | Exceptional — viral, 100K+ views, 1500+ upvotes, top tier author |

---

## 🛠️ Technology Stack

### 1. 🐍 Python
The entire project is written in Python 3. Python is the industry standard for Machine Learning and Data Science.

### 2. 🐼 Pandas
**What it does:** Loads and cleans the CSV data (100,000 rows × 14 columns).
**Used in:** `data_pipeline.py`
- Reads the CSV file into a table
- Removes rows with missing values
- Clips outliers at the 99th percentile
- Encodes categorical text values into numbers

### 3. 🔢 NumPy
**What it does:** Handles fast numerical array operations.
**Used in:** `utils.py`, `data_pipeline.py`
- Normalises values for the radar chart
- Processes probability arrays from the model

### 4. 🤖 Scikit-learn
**What it does:** The core Machine Learning library.
**Used in:** `model_engine.py`
- `RandomForestClassifier` — the actual ML model
- `LabelEncoder` — converts text categories into numbers
- `train_test_split` — splits data 80% training / 20% testing
- `cross_val_score` — validates model with 5-fold cross-validation
- `accuracy_score`, `classification_report`, `confusion_matrix` — evaluation

### 5. 💾 Joblib
**What it does:** Saves and loads the trained model to/from a `.pkl` file.
**Used in:** `model_engine.py`
- After training, saves `random_forest_v1.pkl` (a 23MB file)
- The app loads this file instantly — no re-training needed every time

### 6. 🌐 Streamlit
**What it does:** Builds the interactive web dashboard (the main UI).
**Used in:** `app_streamlit.py`
- Creates all the sidebar sliders and dropdowns
- Shows the medal result card
- Manages state between user interactions (`st.session_state`)
- Runs at: `http://localhost:8501`

### 7. 📊 Plotly
**What it does:** Creates beautiful interactive charts.
**Used in:** `utils.py`
- **Gauge chart** — shows confidence % as a speedometer
- **Horizontal bar chart** — shows probability for each medal class
- **Radar/Spider chart** — shows your notebook's feature profile
- **Feature importance chart** — shows which features the model cares about most

### 8. 🌶️ Flask
**What it does:** Alternative web framework — creates a REST API.
**Used in:** `app_flask.py`
- Provides a `/api/predict` endpoint for programmatic access
- You can send JSON data and get a medal prediction back
- Runs at: `http://localhost:5000`

---

## 🏗️ Project Architecture — How the Files Connect

```
📁 Ads project 2/
│
├── 📄 kaggle_success_factors.csv    ← 100,000 real Kaggle notebooks (raw data)
│
├── 📁 data/
│   └── kaggle_success_100k.csv      ← Cleaned subset used for training
│
├── 📁 src/                          ← Core logic (3 Python modules)
│   ├── data_pipeline.py             ← Step 1: Load & clean data
│   ├── model_engine.py              ← Step 2: Train & save model
│   └── utils.py                     ← Shared helpers (charts, CSS, colors)
│
├── 📁 models/                       ← Saved ML artifacts
│   ├── random_forest_v1.pkl         ← Trained model (23MB)
│   ├── feature_importance.csv       ← Which features matter most
│   └── metrics.json                 ← Accuracy, F1 scores, confusion matrix
│
├── 🖥️ app_streamlit.py              ← Main web dashboard (Streamlit)
├── 🌶️ app_flask.py                  ← REST API (Flask)
└── 📄 requirements.txt              ← All Python libraries needed
```

---

## 🔄 Full Data Flow — Step by Step

### Phase 1: Training (Done Once)
```
kaggle_success_100k.csv
        │
        ▼
[data_pipeline.py]
  • Load 100,000 rows
  • Filter: keep only "notebook" type rows
  • Select 14 feature columns + medal target
  • Drop rows with missing numeric values
  • Clip outliers at 99th percentile
  • Encode categoricals (author_tier, language, topic) → numbers
  • Encode medal → 0=None, 1=Bronze, 2=Silver, 3=Gold
        │
        ▼ X (features), y (medal labels)
        │
[model_engine.py]
  • Split: 80% train / 20% test (stratified)
  • Train RandomForestClassifier
      - 300 decision trees
      - Max depth: 20 levels
      - class_weight="balanced" (handles imbalanced data)
  • Evaluate: 99.53% test accuracy
  • Save model + encoders → models/random_forest_v1.pkl
  • Save feature importance → models/feature_importance.csv
  • Save metrics → models/metrics.json
```

### Phase 2: Prediction (Every Time You Use the App)
```
User fills sidebar sliders (14 inputs)
        │
        ▼
[app_streamlit.py]
  • Reads all 14 input values
  • Calls prepare_single_input() from data_pipeline.py
      → Encodes categorical inputs using saved LabelEncoders
      → Returns a single-row DataFrame
        │
        ▼
[random_forest_v1.pkl] (loaded model)
  • model.predict(X)       → predicted class (0/1/2/3)
  • model.predict_proba(X) → probabilities for all 4 classes
        │
        ▼
[app_streamlit.py] displays:
  • Medal emoji + badge (🥉 Bronze Medal)
  • Confidence % (how sure the model is)
  • Probability strip (None: 5% | Bronze: 72% | Silver: 18% | Gold: 5%)
  • Gauge chart (speedometer-style confidence meter)
  • Probability bar chart
  • Radar chart (your notebook's feature profile)
  • Feature importance chart
```

---

## 🌲 How the Random Forest Works

A **Random Forest** is an ensemble of many **Decision Trees**:

```
Your 14 inputs
     │
     ├──→ Tree 1: "Views > 10000? Yes → Is upvotes > 80? Yes → Bronze"
     ├──→ Tree 2: "Quality > 47? Yes → Author tier Expert? Yes → Silver"
     ├──→ Tree 3: "Forks > 100? Yes → Engagement > 9%? Yes → Bronze"
     │    ... (300 trees total)
     │
     ▼
Each tree votes for a medal class
     │
     ▼
Majority vote → Final prediction
(+ vote fractions = probabilities)
```

**Why Random Forest?**
- Works well with mixed data types (numbers + categories)
- Handles class imbalance well (most notebooks have no medal)
- Gives feature importance scores automatically
- Very accurate (~99.5% on this dataset)

---

## ⚖️ The Class Imbalance Problem

The dataset is heavily imbalanced:

| Medal | Approx. Count | % of Data |
|---|---|---|
| None | ~93,000 | 93.5% |
| Bronze | ~5,500 | 5.5% |
| Silver | ~900 | 0.9% |
| Gold | ~30 | 0.03% |

> **Problem:** Without correction, the model just always predicts "None" since that's most common.
> **Solution:** `class_weight="balanced"` is set in the RandomForest — this makes the model pay more attention to rare classes (Bronze, Silver, Gold) during training.

---

## 🎨 UI Design — How the Dashboard is Built

The Streamlit app uses a **glassmorphism dark theme**:

- **Background:** Deep purple gradient (`#0f0c29 → #302b63 → #24243e`)
- **Cards:** Semi-transparent frosted glass effect (`backdrop-filter: blur`)
- **Animated banner:** Gradient shifts colours automatically (CSS animation)
- **Font:** Inter (Google Fonts) — clean, modern look
- **Charts:** Plotly — fully interactive (hover, zoom)
- **Medal colours:** Grey / Bronze / Silver / Gold

---

## 📐 Separation of Concerns (Clean Code Design)

Each file has **one job only**:

| File | Responsibility | Does NOT do |
|---|---|---|
| `data_pipeline.py` | Load, clean, encode data | Training, UI |
| `model_engine.py` | Train, evaluate, save model | Loading data, UI |
| `utils.py` | Charts, CSS, helper functions | Data, training |
| `app_streamlit.py` | UI only — reads `.pkl`, shows results | Training, data loading |
| `app_flask.py` | REST API — JSON in, prediction out | UI |

This is called **Separation of Concerns** — a software engineering best practice that keeps code clean and easy to maintain.

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| Test Accuracy | **99.53%** |
| 5-Fold CV Accuracy | **99.62%** |
| Bronze F1-Score | 96.2% |
| Silver F1-Score | 92.0% |
| Gold F1-Score | 44.4% (only 4 Gold samples in test set!) |

> **Note:** Gold accuracy is lower because there are very few Gold notebooks in the dataset.

---

## 🚀 Quick Command Reference

```bash
# Navigate to project
cd "/Users/onkargunjal/Desktop/Ads project 2"

# Run Streamlit dashboard
streamlit run app_streamlit.py
# Open: http://localhost:8501

# Run Flask API
python3 app_flask.py
# Open: http://localhost:5000

# Retrain model (only if needed)
python3 -m src.model_engine

# Install dependencies (only if needed)
pip3 install -r requirements.txt
```

---

*Built as ADS Project 2 — Kaggle Success Factor Predictor*
*Stack: Python · Pandas · NumPy · Scikit-learn · Joblib · Streamlit · Plotly · Flask*
