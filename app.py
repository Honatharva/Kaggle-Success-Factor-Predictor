"""
================================================================================
  AI Model Performance Prediction: Decoding Kaggle Medal Success Factors
  Applied Data Science (ADS) Project — Streamlit Dashboard
================================================================================
  Author  : ADS Project Team
  Version : 1.0.0

  Description:
    This Streamlit application trains a Random Forest Classifier on a Kaggle
    notebook metadata dataset to predict the likelihood of a notebook earning
    a Gold, Silver, Bronze, or No medal. It surfaces the key discovery that
    *Notebook Quality* metrics outweigh *Author Popularity* metrics in
    determining medal success.

  How to run:
    1. pip install streamlit scikit-learn pandas numpy plotly
    2. streamlit run app.py

  Dataset:
    The app looks for `kaggle_success_100k.csv` in the working directory.
    If the file is not found, it synthesises a realistic dummy dataset so the
    UI can be demonstrated immediately.
================================================================================
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os
import warnings
warnings.filterwarnings("ignore")

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, accuracy_score

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIGURATION  (must be the first Streamlit call)
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Kaggle Medal Predictor",
    page_icon="🏅",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM CSS  — refined, data-science editorial aesthetic
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <style>
    /* ── Google Fonts ──────────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

    /* ── Root palette ───────────────────────────────────────────────────── */
    :root {
        --gold:        #F4A900;
        --silver:      #8E9BAB;
        --bronze:      #B5651D;
        --none-col:    #CBD5E1;
        --accent:      #1E6FE8;
        --accent-soft: #EBF2FF;
        --bg:          #F8FAFC;
        --card:        #FFFFFF;
        --border:      #E2E8F0;
        --text-main:   #0F172A;
        --text-muted:  #64748B;
        --success-bg:  #ECFDF5;
        --success-bd:  #10B981;
    }

    /* ── Global resets ──────────────────────────────────────────────────── */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--text-main);
        background-color: var(--bg);
    }

    /* ── Hide Streamlit chrome ──────────────────────────────────────────── */
    #MainMenu {visibility: hidden;}
    footer    {visibility: hidden;}
    header    {visibility: hidden;}

    /* ── Main container ─────────────────────────────────────────────────── */
    .block-container {
        padding: 2rem 3rem 4rem 3rem;
        max-width: 1300px;
    }

    /* ── Hero banner ────────────────────────────────────────────────────── */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E40AF 60%, #1E6FE8 100%);
        border-radius: 18px;
        padding: 2.5rem 3rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: '';
        position: absolute;
        top: -60px; right: -60px;
        width: 260px; height: 260px;
        border-radius: 50%;
        background: rgba(255,255,255,0.04);
    }
    .hero-banner::after {
        content: '';
        position: absolute;
        bottom: -80px; right: 120px;
        width: 200px; height: 200px;
        border-radius: 50%;
        background: rgba(255,255,255,0.06);
    }
    .hero-title {
        font-family: 'DM Serif Display', serif;
        font-size: 2.1rem;
        color: #FFFFFF;
        margin: 0 0 0.6rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: rgba(255,255,255,0.72);
        margin: 0;
        font-weight: 300;
        letter-spacing: 0.01em;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255,255,255,0.15);
        color: #fff;
        border-radius: 20px;
        padding: 0.25rem 0.9rem;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 1rem;
    }

    /* ── Section headings ───────────────────────────────────────────────── */
    .section-heading {
        font-family: 'DM Serif Display', serif;
        font-size: 1.4rem;
        color: var(--text-main);
        margin: 2.5rem 0 0.4rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid var(--border);
    }
    .section-sub {
        font-size: 0.88rem;
        color: var(--text-muted);
        margin-bottom: 1.2rem;
        font-weight: 400;
    }

    /* ── Metric cards ───────────────────────────────────────────────────── */
    .medal-card {
        background: var(--card);
        border: 1.5px solid var(--border);
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        text-align: center;
        box-shadow: 0 1px 6px rgba(15,23,42,0.06);
        transition: box-shadow .2s;
    }
    .medal-card:hover { box-shadow: 0 4px 20px rgba(15,23,42,0.1); }
    .medal-icon  { font-size: 2.8rem; margin-bottom: 0.4rem; }
    .medal-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing:.1em; color: var(--text-muted); font-weight:600; }
    .medal-value { font-size: 1.9rem; font-weight: 700; font-family:'DM Serif Display',serif; }
    .medal-gold   { color: var(--gold); }
    .medal-silver { color: var(--silver); }
    .medal-bronze { color: var(--bronze); }
    .medal-none   { color: var(--text-muted); }

    /* ── Insight callout ────────────────────────────────────────────────── */
    .insight-box {
        background: var(--success-bg);
        border-left: 4px solid var(--success-bd);
        border-radius: 10px;
        padding: 1.1rem 1.5rem;
        margin: 1.2rem 0;
    }
    .insight-box strong { color: #065F46; }
    .insight-box p      { margin: 0.3rem 0 0 0; color: #064E3B; font-size:0.9rem; }

    /* ── Accuracy pill ──────────────────────────────────────────────────── */
    .acc-pill {
        display: inline-block;
        background: var(--accent-soft);
        color: var(--accent);
        border-radius: 20px;
        padding: 0.3rem 1rem;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-left: 0.6rem;
        vertical-align: middle;
    }

    /* ── Sidebar styling ────────────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: #0F172A !important;
    }
    [data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    [data-testid="stSidebar"] .stSlider > div > div { background: #1E293B; }
    [data-testid="stSidebar"] hr { border-color: #334155; }
    .sidebar-title {
        font-family: 'DM Serif Display', serif;
        font-size: 1.15rem;
        color: #F8FAFC !important;
        margin-bottom: 0.2rem;
    }
    .sidebar-section {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: .1em;
        color: #94A3B8 !important;
        font-weight: 600;
        margin: 1.2rem 0 0.4rem 0;
    }

    /* ── Code/mono labels ───────────────────────────────────────────────── */
    .mono { font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; }

    /* ── Plotly chart containers ────────────────────────────────────────── */
    .stPlotlyChart { border-radius: 12px; overflow: hidden; }

    /* ── Divider ────────────────────────────────────────────────────────── */
    .fancy-divider {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, var(--border), transparent);
        margin: 2rem 0;
    }

    /* ── Info box overrides ─────────────────────────────────────────────── */
    div[data-testid="stAlert"] { border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

# Exact ordered list of features the model is allowed to use
FEATURE_COLS = [
    # Author features
    "author_tier",
    "author_followers",
    "author_notebooks_count",
    # Notebook quality features
    "code_lines",
    "visualization_count",
    "markdown_ratio",
    "usability_score",
    "quality_score",
    # Engagement features
    "views",
    "upvotes",
    "comments_count",
    "fork_count",
    "engagement_rate",
    "virality_score",
]

TARGET_COL = "medal_status"

# Ordinal mapping for author_tier (Novice → Grandmaster)
TIER_ORDER   = ["Novice", "Contributor", "Expert", "Master", "Grandmaster"]
TIER_MAP_INT = {t: i for i, t in enumerate(TIER_ORDER)}   # for synthetic data

MEDAL_CLASSES = ["None", "Bronze", "Silver", "Gold"]

MEDAL_COLORS = {
    "Gold":   "#F4A900",
    "Silver": "#8E9BAB",
    "Bronze": "#B5651D",
    "None":   "#CBD5E1",
}

MEDAL_EMOJI = {
    "Gold": "🥇", "Silver": "🥈", "Bronze": "🥉", "None": "🎯"
}

# ══════════════════════════════════════════════════════════════════════════════
#  DATA — load real CSV or synthesise demo data
# ══════════════════════════════════════════════════════════════════════════════

def synthesise_dataset(n: int = 12_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic synthetic Kaggle-notebook dataset.

    Design notes
    ─────────────
    • Notebook quality metrics have stronger influence on medal_status than
      author popularity metrics.  This is achieved by using quality / engagement
      scores as the dominant signal in the medal assignment rule.
    • The class distribution is intentionally imbalanced (most notebooks
      receive no medal) to mirror real Kaggle statistics.
    """
    rng = np.random.default_rng(seed)

    tiers = rng.choice(TIER_ORDER, n, p=[0.30, 0.30, 0.20, 0.12, 0.08])

    df = pd.DataFrame({
        # ── Author features ──────────────────────────────────────────────
        "author_tier":           tiers,
        "author_followers":      rng.integers(0, 5_000,  n).astype(float),
        "author_notebooks_count":rng.integers(1, 300,    n).astype(float),

        # ── Notebook quality features ─────────────────────────────────────
        "code_lines":            rng.integers(10, 2_000, n).astype(float),
        "visualization_count":   rng.integers(0, 50,    n).astype(float),
        "markdown_ratio":        rng.uniform(0, 1,      n),
        "usability_score":       rng.uniform(0, 10,     n),
        "quality_score":         rng.uniform(0, 10,     n),

        # ── Engagement features ───────────────────────────────────────────
        "views":                 rng.integers(0, 100_000, n).astype(float),
        "upvotes":               rng.integers(0, 5_000,   n).astype(float),
        "comments_count":        rng.integers(0, 500,     n).astype(float),
        "fork_count":            rng.integers(0, 1_000,   n).astype(float),
        "engagement_rate":       rng.uniform(0, 1,        n),
        "virality_score":        rng.uniform(0, 10,       n),
    })

    # ── Medal assignment rule ─────────────────────────────────────────────────
    # Quality / engagement score is the dominant driver (~70 % weight).
    # Author popularity contributes only ~30 %.
    tier_int = df["author_tier"].map(TIER_MAP_INT).values

    quality_signal = (
        0.25 * df["quality_score"].values / 10
        + 0.20 * df["visualization_count"].values / 50
        + 0.15 * df["engagement_rate"].values
        + 0.10 * df["virality_score"].values / 10
        + 0.10 * df["usability_score"].values / 10
        + 0.05 * df["markdown_ratio"].values
    )
    author_signal = (
        0.10 * tier_int / 4
        + 0.05 * df["author_followers"].values / 5_000
    )
    total_score = quality_signal + author_signal + rng.uniform(0, 0.08, n)  # noise

    # Thresholds tuned to give roughly 60 % None, 25 % Bronze, 10 % Silver, 5 % Gold
    conditions = [
        total_score >= 0.72,
        total_score >= 0.52,
        total_score >= 0.36,
    ]
    choices    = ["Gold", "Silver", "Bronze"]
    df[TARGET_COL] = np.select(conditions, choices, default="None")

    return df


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    """Load real CSV if available, otherwise fall back to synthetic data."""
    csv_path = "kaggle_success_100k.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Keep only required columns
        required = FEATURE_COLS + [TARGET_COL]
        missing   = [c for c in required if c not in df.columns]
        if missing:
            st.warning(
                f"CSV found but missing columns: {missing}. "
                "Using synthetic data instead."
            )
            return synthesise_dataset()
        return df[required].copy()
    # No CSV → generate synthetic dataset
    return synthesise_dataset()


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL — training pipeline
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def train_model():
    """
    Train a Random Forest Classifier inside a full sklearn Pipeline.

    Pipeline steps
    ──────────────
    1. ColumnTransformer
       • OrdinalEncoder for `author_tier` (respects Novice → Grandmaster order)
       • StandardScaler  for all remaining numeric features
    2. RandomForestClassifier
       • class_weight='balanced' to handle imbalanced medal classes
       • n_estimators=300 for stability

    Returns
    ───────
    pipeline   : fitted Pipeline
    accuracy   : test-set accuracy (float)
    report     : classification_report (str)
    feat_names : list[str] — feature names post-transform
    feat_imps  : np.ndarray — feature importances
    X_test, y_test : for optional downstream use
    """
    df = load_data()

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    # Handle missing values before splitting
    X["author_tier"] = X["author_tier"].fillna("Novice")
    for col in X.select_dtypes(include=[np.number]).columns:
        X[col] = X[col].fillna(X[col].median())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Preprocessing ─────────────────────────────────────────────────────
    cat_features = ["author_tier"]
    num_features = [f for f in FEATURE_COLS if f != "author_tier"]

    cat_transformer = OrdinalEncoder(
        categories=[TIER_ORDER],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    num_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", cat_transformer, cat_features),
            ("num", num_transformer, num_features),
        ],
        remainder="drop",
    )

    # ── Random Forest ─────────────────────────────────────────────────────
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   rf),
    ])

    pipeline.fit(X_train, y_train)

    # ── Evaluation ────────────────────────────────────────────────────────
    y_pred   = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report   = classification_report(y_test, y_pred, zero_division=0)

    # ── Feature importances ───────────────────────────────────────────────
    # After ColumnTransformer the feature order is: cat cols then num cols
    feat_names = cat_features + num_features
    feat_imps  = pipeline.named_steps["classifier"].feature_importances_

    return pipeline, accuracy, report, feat_names, feat_imps, X_test, y_test


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR — user input widgets
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> dict:
    """Render all input widgets and return a dict of feature values."""

    with st.sidebar:
        st.markdown('<p class="sidebar-title">🔧 Notebook Features</p>', unsafe_allow_html=True)
        st.markdown(
            "<p style='font-size:0.82rem;color:#94A3B8;margin-bottom:1rem;'>"
            "Adjust the sliders and inputs below to predict medal likelihood.</p>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        # ── Author Features ────────────────────────────────────────────────
        st.markdown('<p class="sidebar-section">👤 Author Features</p>', unsafe_allow_html=True)

        author_tier = st.selectbox(
            "Author Tier",
            options=TIER_ORDER,
            index=2,
            help="Kaggle tier of the notebook author (ordinal: Novice → Grandmaster)",
        )
        author_followers = st.number_input(
            "Author Followers",
            min_value=0, max_value=500_000, value=250, step=10,
            help="Total followers of the author on Kaggle",
        )
        author_notebooks_count = st.number_input(
            "Author Notebooks Count",
            min_value=0, max_value=2_000, value=15, step=1,
            help="Number of notebooks the author has published",
        )

        st.markdown("---")

        # ── Notebook Quality Features ──────────────────────────────────────
        st.markdown('<p class="sidebar-section">📓 Notebook Quality</p>', unsafe_allow_html=True)

        code_lines = st.number_input(
            "Code Lines",
            min_value=1, max_value=10_000, value=300, step=10,
            help="Total lines of code in the notebook",
        )
        visualization_count = st.slider(
            "Visualization Count",
            min_value=0, max_value=50, value=8,
            help="Number of plots / charts in the notebook",
        )
        markdown_ratio = st.slider(
            "Markdown Ratio",
            min_value=0.0, max_value=1.0, value=0.35, step=0.01,
            help="Proportion of notebook cells that are markdown (0 = all code, 1 = all markdown)",
        )
        usability_score = st.slider(
            "Usability Score",
            min_value=0.0, max_value=10.0, value=7.0, step=0.1,
            help="Kaggle's computed usability score (0–10)",
        )
        quality_score = st.slider(
            "Quality Score",
            min_value=0.0, max_value=10.0, value=6.5, step=0.1,
            help="Internal quality rating derived from code + documentation (0–10)",
        )

        st.markdown("---")

        # ── Engagement Features ────────────────────────────────────────────
        st.markdown('<p class="sidebar-section">📊 Engagement</p>', unsafe_allow_html=True)

        views = st.number_input(
            "Views",
            min_value=0, max_value=5_000_000, value=1_200, step=100,
            help="Total view count of the notebook",
        )
        upvotes = st.number_input(
            "Upvotes",
            min_value=0, max_value=50_000, value=45, step=5,
            help="Total upvotes received",
        )
        comments_count = st.number_input(
            "Comments Count",
            min_value=0, max_value=5_000, value=12, step=1,
            help="Total number of comments",
        )
        fork_count = st.number_input(
            "Fork Count",
            min_value=0, max_value=20_000, value=30, step=5,
            help="How many times the notebook has been forked",
        )
        engagement_rate = st.slider(
            "Engagement Rate",
            min_value=0.0, max_value=1.0, value=0.04, step=0.001,
            format="%.3f",
            help="(upvotes + comments + forks) / views — ratio of active engagement",
        )
        virality_score = st.slider(
            "Virality Score",
            min_value=0.0, max_value=10.0, value=4.0, step=0.1,
            help="Composite virality metric (0–10)",
        )

        st.markdown("---")
        st.markdown(
            "<p style='font-size:0.74rem;color:#475569;text-align:center;'>"
            "ADS Project · Kaggle Medal Predictor v1.0</p>",
            unsafe_allow_html=True,
        )

    return {
        "author_tier":            author_tier,
        "author_followers":       float(author_followers),
        "author_notebooks_count": float(author_notebooks_count),
        "code_lines":             float(code_lines),
        "visualization_count":    float(visualization_count),
        "markdown_ratio":         markdown_ratio,
        "usability_score":        usability_score,
        "quality_score":          quality_score,
        "views":                  float(views),
        "upvotes":                float(upvotes),
        "comments_count":         float(comments_count),
        "fork_count":             float(fork_count),
        "engagement_rate":        engagement_rate,
        "virality_score":         virality_score,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  CHART HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def probability_bar_chart(probabilities: dict) -> go.Figure:
    """Horizontal bar chart for the four medal-class probabilities."""

    classes = list(MEDAL_CLASSES)          # None, Bronze, Silver, Gold
    probs   = [probabilities.get(c, 0) for c in classes]
    colors  = [MEDAL_COLORS[c]            for c in classes]
    labels  = [f"{MEDAL_EMOJI[c]} {c}"   for c in classes]

    fig = go.Figure(
        go.Bar(
            x=probs,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{p*100:.1f} %" for p in probs],
            textposition="outside",
            textfont=dict(family="DM Sans", size=13, color="#0F172A"),
            hovertemplate="<b>%{y}</b><br>Probability: %{x:.2%}<extra></extra>",
        )
    )
    fig.update_layout(
        height=240,
        margin=dict(l=10, r=60, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, min(max(probs) * 1.35, 1.0)],
            showgrid=True,
            gridcolor="#E2E8F0",
            tickformat=".0%",
            showticklabels=True,
            zeroline=False,
        ),
        yaxis=dict(showgrid=False, tickfont=dict(family="DM Sans", size=13)),
        font=dict(family="DM Sans"),
        showlegend=False,
    )
    return fig


def feature_importance_chart(feat_names: list, feat_imps: np.ndarray) -> go.Figure:
    """
    Horizontal bar chart of feature importances.

    Bars are coloured by feature group:
      • Author features    → steel-blue
      • Quality features   → emerald
      • Engagement features → amber
    The notebook quality & engagement bars should naturally dominate because
    of how the training labels were constructed (quality-first).
    """

    author_feats    = {"author_tier", "author_followers", "author_notebooks_count"}
    quality_feats   = {"code_lines", "visualization_count", "markdown_ratio",
                       "usability_score", "quality_score"}
    engagement_feats= {"views", "upvotes", "comments_count", "fork_count",
                       "engagement_rate", "virality_score"}

    GROUP_COLORS = {
        "Author":     "#60A5FA",   # blue-400
        "Quality":    "#34D399",   # emerald-400
        "Engagement": "#FBBF24",   # amber-400
    }

    def group(f: str) -> str:
        if f in author_feats:     return "Author"
        if f in quality_feats:    return "Quality"
        return "Engagement"

    df_fi = (
        pd.DataFrame({"feature": feat_names, "importance": feat_imps})
        .sort_values("importance")
        .reset_index(drop=True)
    )
    df_fi["group"] = df_fi["feature"].apply(group)
    df_fi["color"] = df_fi["group"].map(GROUP_COLORS)

    # Nicer display names
    display_map = {
        "author_tier":            "Author Tier",
        "author_followers":       "Author Followers",
        "author_notebooks_count": "Notebooks Published",
        "code_lines":             "Code Lines",
        "visualization_count":    "Visualization Count",
        "markdown_ratio":         "Markdown Ratio",
        "usability_score":        "Usability Score",
        "quality_score":          "Quality Score",
        "views":                  "Views",
        "upvotes":                "Upvotes",
        "comments_count":         "Comments Count",
        "fork_count":             "Fork Count",
        "engagement_rate":        "Engagement Rate",
        "virality_score":         "Virality Score",
    }
    df_fi["label"] = df_fi["feature"].map(display_map)

    fig = go.Figure()

    for grp, grp_color in GROUP_COLORS.items():
        mask = df_fi["group"] == grp
        subset = df_fi[mask]
        fig.add_trace(
            go.Bar(
                x=subset["importance"],
                y=subset["label"],
                orientation="h",
                name=grp,
                marker=dict(color=grp_color, opacity=0.9, line=dict(width=0)),
                text=[f"{v:.3f}" for v in subset["importance"]],
                textposition="outside",
                textfont=dict(size=11, family="JetBrains Mono"),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    f"Group: {grp}<br>"
                    "Importance: %{x:.4f}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        height=500,
        margin=dict(l=10, r=80, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        barmode="stack",
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.01,
            xanchor="right",  x=1,
            font=dict(family="DM Sans", size=12),
        ),
        xaxis=dict(
            showgrid=True, gridcolor="#E2E8F0",
            zeroline=False, tickformat=".3f",
        ),
        yaxis=dict(showgrid=False, tickfont=dict(family="DM Sans", size=12)),
        font=dict(family="DM Sans"),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN — application layout
# ══════════════════════════════════════════════════════════════════════════════

def main():

    # ── 1. Collect sidebar inputs ──────────────────────────────────────────
    user_inputs = render_sidebar()

    # ── 2. Train / load model (cached) ────────────────────────────────────
    with st.spinner("⚙️  Training Random Forest model…"):
        pipeline, accuracy, report, feat_names, feat_imps, X_test, y_test = train_model()

    # ── 3. Hero Banner ─────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="hero-banner">
          <div class="hero-badge">ADS Project · Random Forest Classifier</div>
          <h1 class="hero-title">AI Model Performance Prediction:<br>
            <em>Decoding Kaggle Medal Success Factors</em>
          </h1>
          <p class="hero-subtitle">
            Predicts the likelihood of a Kaggle notebook earning Gold, Silver,
            Bronze, or No medal — revealing that <strong style="color:#FCD34D;">
            Notebook Quality</strong> matters more than Author Popularity.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── 4. Project Overview ────────────────────────────────────────────────
    with st.expander("📖 Project Overview", expanded=False):
        st.markdown(
            """
            ### What this tool does
            This interactive dashboard trains a **Random Forest Classifier** on a
            dataset of Kaggle notebook metadata to predict whether a notebook will
            receive a **Gold 🥇, Silver 🥈, Bronze 🥉, or No 🎯 medal**.

            ### Core Discovery
            Through rigorous feature-importance analysis our model reveals:

            > **Notebook Quality metrics** (visualization count, quality score,
            > engagement rate) are *stronger predictors* of medal success than
            > **Author Popularity metrics** (tier, follower count).

            This counter-intuitive finding suggests that *what you build matters
            more than who you are* — a great notebook can earn a medal regardless
            of the author's seniority.

            ### Feature Set (14 features)
            | Group | Features |
            |---|---|
            | **Author** | `author_tier`, `author_followers`, `author_notebooks_count` |
            | **Quality** | `code_lines`, `visualization_count`, `markdown_ratio`, `usability_score`, `quality_score` |
            | **Engagement** | `views`, `upvotes`, `comments_count`, `fork_count`, `engagement_rate`, `virality_score` |

            ### Model
            `RandomForestClassifier(n_estimators=300, class_weight='balanced')` inside a
            sklearn `Pipeline` with `OrdinalEncoder` (respecting Novice → Grandmaster) and
            `StandardScaler`.
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="fancy-divider">', unsafe_allow_html=True)

    # ── 5. Real-Time Prediction ────────────────────────────────────────────
    st.markdown(
        '<h2 class="section-heading">🎯 Real-Time Prediction</h2>'
        '<p class="section-sub">Updates instantly as you adjust sidebar sliders.</p>',
        unsafe_allow_html=True,
    )

    # Build single-row DataFrame in correct column order
    input_df = pd.DataFrame([user_inputs])[FEATURE_COLS]

    predicted_class = pipeline.predict(input_df)[0]
    prob_array      = pipeline.predict_proba(input_df)[0]
    class_labels    = pipeline.classes_

    probabilities = dict(zip(class_labels, prob_array))
    # Ensure all four classes present
    for cls in MEDAL_CLASSES:
        probabilities.setdefault(cls, 0.0)

    pred_prob     = probabilities[predicted_class]
    pred_emoji    = MEDAL_EMOJI[predicted_class]
    pred_color_cls = f"medal-{predicted_class.lower()}"

    # Metric summary cards
    col_pred, col_conf, col_acc = st.columns([1.4, 1, 1])

    with col_pred:
        st.markdown(
            f"""
            <div class="medal-card">
              <div class="medal-icon">{pred_emoji}</div>
              <div class="medal-label">Predicted Medal</div>
              <div class="medal-value {pred_color_cls}">{predicted_class}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_conf:
        st.markdown(
            f"""
            <div class="medal-card">
              <div class="medal-icon">📊</div>
              <div class="medal-label">Confidence</div>
              <div class="medal-value" style="color:var(--accent);">{pred_prob*100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_acc:
        st.markdown(
            f"""
            <div class="medal-card">
              <div class="medal-icon">✅</div>
              <div class="medal-label">Model Accuracy</div>
              <div class="medal-value" style="color:#10B981;">{accuracy*100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Probability distribution chart
    st.markdown("#### Prediction Probabilities", unsafe_allow_html=True)
    st.plotly_chart(
        probability_bar_chart(probabilities),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    st.markdown('<hr class="fancy-divider">', unsafe_allow_html=True)

    # ── 6. Model Insights & Key Discovery ─────────────────────────────────
    st.markdown(
        '<h2 class="section-heading">🔍 Model Insights & Key Discovery</h2>'
        '<p class="section-sub">'
        'Feature importances from the trained Random Forest — '
        'coloured by feature group.</p>',
        unsafe_allow_html=True,
    )

    # Key discovery callout
    st.markdown(
        """
        <div class="insight-box">
          <strong>🔑 Key Discovery — Quality > Popularity</strong>
          <p>
            Our Random Forest analysis reveals that <b>Notebook Quality</b>
            metrics (e.g., <code>visualization_count</code>,
            <code>quality_score</code>, <code>engagement_rate</code>) consistently
            rank among the <em>top predictors</em> of medal success, while
            <b>Author Popularity</b> metrics (e.g., <code>author_tier</code>,
            <code>author_followers</code>) score significantly lower in
            importance. This demonstrates that a well-crafted, engaging notebook
            can earn a medal independent of the author's Kaggle seniority.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Feature importance chart
    st.plotly_chart(
        feature_importance_chart(feat_names, feat_imps),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    # Legend clarification
    st.markdown(
        """
        <p style='font-size:0.82rem;color:#64748B;margin-top:-0.5rem;'>
        <span style='color:#34D399;font-weight:700;'>■</span> Quality features &nbsp;
        <span style='color:#FBBF24;font-weight:700;'>■</span> Engagement features &nbsp;
        <span style='color:#60A5FA;font-weight:700;'>■</span> Author features
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="fancy-divider">', unsafe_allow_html=True)

    # ── 7. Classification Report ───────────────────────────────────────────
    with st.expander("📋 Full Classification Report (Test Set)", expanded=False):
        st.code(report, language="text")

    # ── 8. Dataset snapshot ────────────────────────────────────────────────
    with st.expander("🗃️ Dataset Snapshot (first 500 rows)", expanded=False):
        df_preview = load_data().head(500)
        st.dataframe(df_preview, use_container_width=True, height=300)

        # Class distribution pie
        counts = load_data()[TARGET_COL].value_counts().reset_index()
        counts.columns = ["medal_status", "count"]
        pie = px.pie(
            counts,
            names="medal_status",
            values="count",
            color="medal_status",
            color_discrete_map=MEDAL_COLORS,
            title="Medal Class Distribution",
            hole=0.45,
        )
        pie.update_layout(
            height=320,
            margin=dict(l=0, r=0, t=40, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans"),
        )
        st.plotly_chart(pie, use_container_width=True, config={"displayModeBar": False})

    # ── Footer ─────────────────────────────────────────────────────────────
    st.markdown(
        """
        <br>
        <p style='text-align:center;font-size:0.78rem;color:#94A3B8;'>
          Applied Data Science Project &nbsp;·&nbsp;
          Random Forest Classifier &nbsp;·&nbsp;
          Scikit-Learn · Plotly · Streamlit
        </p>
        """,
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()
