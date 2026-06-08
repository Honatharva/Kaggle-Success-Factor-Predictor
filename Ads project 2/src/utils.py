"""
=============================================================================
utils.py  ·  Kaggle Success Factor Predictor — ADS Project 2
=============================================================================
Role:
    Shared helper utilities consumed by both model_engine.py and
    app_streamlit.py. Keeps cross-cutting concerns out of both modules:

      ● Custom CSS injection for the Streamlit dashboard (glassmorphism theme)
      ● Colour/label helpers for medal rendering
      ● Plotly chart factories (gauge, bar, radar) used by the UI
      ● Logging & pretty-print utilities

Separation of Concerns:
    Pure utility functions only — no data loading, no model training.
=============================================================================
"""

import os
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


# ---------------------------------------------------------------------------
# Medal display helpers
# ---------------------------------------------------------------------------

MEDAL_COLORS = {
    "None":   "#6B7280",   # slate-grey
    "Bronze": "#CD7F32",   # bronze
    "Silver": "#C0C0C0",   # silver
    "Gold":   "#FFD700",   # gold
}

MEDAL_EMOJIS = {
    "None":   "⬜",
    "Bronze": "🥉",
    "Silver": "🥈",
    "Gold":   "🥇",
}

MEDAL_DESCRIPTIONS = {
    "None":   "No medal awarded. The notebook meets Kaggle quality thresholds but hasn't earned recognition yet.",
    "Bronze": "Bronze Medal — Good quality notebook with solid engagement and well-structured code.",
    "Silver": "Silver Medal — High-quality notebook with strong community engagement and rich visualisations.",
    "Gold":   "Gold Medal — Exceptional notebook. Top-tier quality, viral engagement, and outstanding community value.",
}

AUTHOR_TIER_OPTIONS = ["Novice", "Contributor", "Expert", "Master", "Grandmaster"]
LANGUAGE_OPTIONS    = ["Python", "R", "SQLite"]
TOPIC_OPTIONS = [
    "Data Visualization", "Natural Language Processing", "Computer Vision",
    "Deep Learning", "Machine Learning", "Tabular Data", "Time Series",
    "Recommendation Systems", "Forecasting", "Feature Engineering",
    "Exploratory Data Analysis", "Geospatial Analysis", "Other"
]


# ---------------------------------------------------------------------------
# Streamlit CSS (glassmorphism dark theme)
# ---------------------------------------------------------------------------

def inject_custom_css() -> str:
    """
    Return a <style> block string for st.markdown(unsafe_allow_html=True).
    Provides a dark glassmorphism aesthetic with animated gradient header.
    """
    return """
    <style>
    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Background ── */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        color: #e2e8f0;
        min-height: 100vh;
    }

    /* ── Hero banner ── */
    .hero-banner {
        background: linear-gradient(90deg, #7c3aed, #4f46e5, #0ea5e9);
        background-size: 200% auto;
        animation: gradientShift 4s ease infinite;
        border-radius: 16px;
        padding: 2.5rem 2rem;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(79,70,229,0.4);
    }
    @keyframes gradientShift {
        0%   { background-position: 0% center; }
        50%  { background-position: 100% center; }
        100% { background-position: 0% center; }
    }
    .hero-banner h1 {
        font-size: 2.4rem;
        font-weight: 800;
        color: white;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        color: rgba(255,255,255,0.85);
        font-size: 1.05rem;
        margin-top: 0.5rem;
    }

    /* ── Glass cards ── */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.12);
        backdrop-filter: blur(16px);
        border-radius: 14px;
        padding: 1.5rem;
        margin-bottom: 1.2rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .glass-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 40px rgba(0,0,0,0.3);
    }

    /* ── Section headers ── */
    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #a78bfa;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* ── Medal result badge ── */
    .medal-badge {
        display: inline-block;
        padding: 0.6rem 1.8rem;
        border-radius: 50px;
        font-size: 1.6rem;
        font-weight: 800;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-top: 0.5rem;
    }

    /* ── Metric tiles ── */
    .metric-tile {
        background: rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .metric-tile .value {
        font-size: 2rem;
        font-weight: 700;
        color: #818cf8;
    }
    .metric-tile .label {
        font-size: 0.78rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 0.3rem;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.8) !important;
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    /* ── Streamlit widgets ── */
    .stSlider > div > div { color: #a78bfa !important; }
    .stSelectbox label, .stSlider label { color: #cbd5e1 !important; font-weight: 500; }
    .stButton > button {
        background: linear-gradient(90deg, #7c3aed, #4f46e5);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1rem;
        padding: 0.7rem 2rem;
        transition: all 0.2s ease;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #6d28d9, #4338ca);
        box-shadow: 0 6px 20px rgba(124,58,237,0.45);
        transform: translateY(-1px);
    }

    /* ── Plotly chart bg ── */
    .js-plotly-plot .plotly .bg { fill: transparent !important; }

    /* ── Hide Streamlit branding ── */
    #MainMenu, footer, header { visibility: hidden; }
    </style>
    """


# ---------------------------------------------------------------------------
# Plotly chart factories
# ---------------------------------------------------------------------------

def make_gauge_chart(probability: float, medal_label: str) -> go.Figure:
    """
    Build a Plotly gauge chart showing the probability of winning *any* medal.

    Parameters
    ----------
    probability : float   0.0 – 1.0
    medal_label : str     e.g. 'Gold'
    """
    color = MEDAL_COLORS.get(medal_label, "#6B7280")
    pct   = round(probability * 100, 1)

    fig = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = pct,
        delta = {"reference": 50, "valueformat": ".1f",
                 "increasing": {"color": "#22c55e"},
                 "decreasing": {"color": "#ef4444"}},
        number= {"suffix": "%", "font": {"size": 48, "color": "white"}},
        title = {"text": f"Medal Probability<br><span style='font-size:1.1em'>{MEDAL_EMOJIS.get(medal_label,'')} {medal_label}</span>",
                 "font": {"size": 18, "color": "#e2e8f0"}},
        gauge = {
            "axis":      {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569"},
            "bar":       {"color": color, "thickness": 0.3},
            "bgcolor":   "rgba(30,27,75,0.6)",
            "borderwidth": 2,
            "bordercolor": "rgba(255,255,255,0.1)",
            "steps": [
                {"range": [0, 33],  "color": "rgba(239,68,68,0.15)"},
                {"range": [33, 66], "color": "rgba(234,179,8,0.15)"},
                {"range": [66, 100],"color": "rgba(34,197,94,0.15)"},
            ],
            "threshold": {
                "line":  {"color": color, "width": 4},
                "thickness": 0.75,
                "value": pct,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font         ={"color": "#e2e8f0", "family": "Inter"},
        height       =300,
        margin       =dict(t=60, b=20, l=20, r=20),
    )
    return fig


def make_probability_bar(probabilities: np.ndarray, class_names: list) -> go.Figure:
    """
    Horizontal bar chart of per-class medal probabilities.

    Parameters
    ----------
    probabilities : np.ndarray  shape (4,)
    class_names   : list        ['None','Bronze','Silver','Gold']
    """
    colors = [MEDAL_COLORS[c] for c in class_names]
    pcts   = [round(p * 100, 2) for p in probabilities]

    fig = go.Figure(go.Bar(
        x           = pcts,
        y           = class_names,
        orientation = "h",
        marker_color= colors,
        text        = [f"{p:.1f}%" for p in pcts],
        textposition= "outside",
        textfont    = {"color": "white", "size": 13},
    ))
    fig.update_layout(
        title      = {"text": "📊 Probability Distribution by Medal Class",
                      "font": {"size": 16, "color": "#e2e8f0"}},
        xaxis      = dict(range=[0, 105], showgrid=False, color="#94a3b8",
                          title="Probability (%)"),
        yaxis      = dict(color="#e2e8f0", tickfont={"size": 14}),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font         ={"color": "#e2e8f0", "family": "Inter"},
        height       =300,
        margin       =dict(t=50, b=20, l=80, r=60),
    )
    return fig


def make_feature_importance_chart(fi_df: pd.DataFrame, top_n: int = 14) -> go.Figure:
    """
    Horizontal bar chart of the top-N most important features.

    Parameters
    ----------
    fi_df  : pd.DataFrame  columns=['feature','importance']
    top_n  : int           number of features to display
    """
    df = fi_df.head(top_n).sort_values("importance", ascending=True)
    colors = px.colors.sequential.Purples[3:]

    fig = go.Figure(go.Bar(
        x           = df["importance"].round(4),
        y           = df["feature"],
        orientation = "h",
        marker=dict(
            color    = df["importance"],
            colorscale="Viridis",
            showscale=True,
            colorbar =dict(title="Importance", tickfont={"color":"#e2e8f0"}),
        ),
        text        = df["importance"].round(4),
        textposition= "outside",
        textfont    = {"color": "white", "size": 11},
    ))
    fig.update_layout(
        title      = {"text": "🔬 Feature Importance (Random Forest)",
                      "font": {"size": 16, "color": "#e2e8f0"}},
        xaxis      = dict(showgrid=False, color="#94a3b8", title="Importance Score"),
        yaxis      = dict(color="#e2e8f0", tickfont={"size": 12}),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font         ={"color": "#e2e8f0", "family": "Inter"},
        height       =500,
        margin       =dict(t=60, b=20, l=180, r=80),
    )
    return fig


def make_radar_chart(user_input: dict, feature_cols: list) -> go.Figure:
    """
    Radar/spider chart of the numeric user-input features, normalised 0–1.

    Parameters
    ----------
    user_input   : dict  feature_name → raw value
    feature_cols : list  ordered list of feature column names
    """
    numeric_feats = {
        k: v for k, v in user_input.items()
        if isinstance(v, (int, float)) and k in feature_cols
    }
    if not numeric_feats:
        return go.Figure()

    labels = list(numeric_feats.keys())
    values = list(numeric_feats.values())

    # Min-max normalise to 0-1 for radar visibility
    vmax = max(values) if max(values) != 0 else 1
    norm_vals = [v / vmax for v in values]
    norm_vals.append(norm_vals[0])  # close the radar polygon
    labels_closed = labels + [labels[0]]

    fig = go.Figure(go.Scatterpolar(
        r     = norm_vals,
        theta = labels_closed,
        fill  = "toself",
        fillcolor="rgba(124,58,237,0.25)",
        line  =dict(color="#7c3aed", width=2),
        name  ="Your Notebook",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor  ="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 1],
                            color="#64748b", showticklabels=False),
            angularaxis=dict(color="#94a3b8", tickfont={"size": 11}),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font         ={"color": "#e2e8f0", "family": "Inter"},
        title        ={"text": "🕸️ Notebook Feature Profile",
                       "font": {"size": 16, "color": "#e2e8f0"}},
        height       =400,
        margin       =dict(t=60, b=20, l=20, r=20),
        showlegend   =False,
    )
    return fig


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

def format_number(n: float) -> str:
    """Format large numbers with K/M suffix for display."""
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n/1_000:.1f}K"
    return str(int(n))


def clamp(value, lo, hi):
    """Clamp a numeric value between lo and hi."""
    return max(lo, min(hi, value))
