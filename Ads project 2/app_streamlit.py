"""
=============================================================================
app_streamlit.py  ·  Kaggle Success Factor Predictor — ADS Project 2
=============================================================================
UI-only module. Loads pre-trained .pkl, accepts user inputs, shows predictions.
No training logic lives here.

Run:  streamlit run app_streamlit.py
=============================================================================
"""

import os, sys, json
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

from src.model_engine  import KaggleSuccessModel, MODEL_PATH, IMPORTANCE_PATH, METRICS_PATH
from src.data_pipeline import prepare_single_input, get_medal_label, FEATURE_COLUMNS
from src.utils import (
    inject_custom_css, make_gauge_chart, make_probability_bar,
    make_feature_importance_chart, make_radar_chart,
    MEDAL_COLORS, MEDAL_EMOJIS, MEDAL_DESCRIPTIONS,
    AUTHOR_TIER_OPTIONS, LANGUAGE_OPTIONS, TOPIC_OPTIONS,
)

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Kaggle Success Factor Predictor",
    page_icon="🏅", layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(inject_custom_css(), unsafe_allow_html=True)

# ── Medal preset values (derived from real dataset medians) ──────────────────
PRESETS = {
    "none": dict(
        views=500,    upvotes=1,    comments=0,   forks=2,
        engagement_rate=1.0,  quality_score=25.0, visualization_count=2,
        markdown_ratio=0.40,  code_lines=150,     exec_time=500,
        author_followers=140, author_tier="Novice",
        programming_language="Python", primary_topic="Data Visualization",
    ),
    "bronze": dict(
        views=15000,  upvotes=121,  comments=12,  forks=115,
        engagement_rate=9.2,  quality_score=47.0, visualization_count=5,
        markdown_ratio=0.40,  code_lines=150,     exec_time=55,
        author_followers=200, author_tier="Contributor",
        programming_language="Python", primary_topic="Machine Learning",
    ),
    "silver": dict(
        views=45000,  upvotes=542,  comments=57,  forks=544,
        engagement_rate=14.1, quality_score=60.0, visualization_count=6,
        markdown_ratio=0.40,  code_lines=160,     exec_time=50,
        author_followers=220, author_tier="Expert",
        programming_language="Python", primary_topic="Deep Learning",
    ),
    "gold": dict(
        views=136000, upvotes=1936, comments=165, forks=2602,
        engagement_rate=23.8, quality_score=73.0, visualization_count=8,
        markdown_ratio=0.40,  code_lines=210,     exec_time=43,
        author_followers=300, author_tier="Master",
        programming_language="Python", primary_topic="Deep Learning",
    ),
}

# Medal-level thresholds for smart hints
MEDAL_THRESHOLDS = {
    "bronze": {"views": 10000, "upvotes": 80, "forks": 80, "quality_score": 45, "engagement_rate": 8.0},
    "silver": {"views": 35000, "upvotes": 400, "forks": 400, "quality_score": 58, "engagement_rate": 13.0},
    "gold":   {"views": 100000, "upvotes": 1500, "forks": 2000, "quality_score": 70, "engagement_rate": 22.0},
}

def _apply_preset(key: str):
    p = PRESETS[key]
    for k, v in p.items():
        st.session_state[f"inp_{k}"] = v

def _init_defaults():
    """Initialise session_state keys only on first load — start at Bronze level."""
    if "initialised" not in st.session_state:
        _apply_preset("bronze")        # start with Bronze-level defaults so model shows a medal
        st.session_state["initialised"] = True
        st.session_state["predicted"]  = False

_init_defaults()

# ── Model loading ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_model_bundle():
    return KaggleSuccessModel.load(MODEL_PATH)

def _load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

def _load_fi():
    return pd.read_csv(IMPORTANCE_PATH) if os.path.exists(IMPORTANCE_PATH) else None

# ── Hero banner ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <h1>🏅 Kaggle Success Factor Predictor</h1>
    <p>Predict whether your Kaggle notebook will earn a <b>Bronze</b>, <b>Silver</b>,
    or <b>Gold</b> medal using a Random Forest trained on 100,000 real Kaggle notebooks.</p>
</div>
""", unsafe_allow_html=True)

# ── Guard: model must exist ───────────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    st.error("⚠️ No model found. Run: `python -m src.model_engine`", icon="🚨")
    st.stop()

bundle   = load_model_bundle()
model    = bundle["model"]
encoders = bundle["encoders"]

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div class="section-header">🎯 Quick Medal Presets</div>',
                unsafe_allow_html=True)
    st.caption("Load real median values for each medal tier instantly:")

    pc1, pc2, pc3, pc4 = st.columns(4)
    if pc1.button("⬜\nNone",   use_container_width=True, help="Typical unmedalled notebook"):
        _apply_preset("none");   st.session_state["predicted"] = False; st.rerun()
    if pc2.button("🥉\nBronze", use_container_width=True, help="Median Bronze notebook values"):
        _apply_preset("bronze"); st.session_state["auto_predict"] = True; st.rerun()
    if pc3.button("🥈\nSilver", use_container_width=True, help="Median Silver notebook values"):
        _apply_preset("silver"); st.session_state["auto_predict"] = True; st.rerun()
    if pc4.button("🥇\nGold",   use_container_width=True, help="Median Gold notebook values"):
        _apply_preset("gold");   st.session_state["auto_predict"] = True; st.rerun()

    st.markdown("---")
    st.markdown("**📊 Engagement & Reach**")

    views = st.number_input(
        "👁️  Views", min_value=0, max_value=500_000, step=500,
        key="inp_views",
    )
    upvotes = st.number_input(
        "👍  Upvotes", min_value=0, max_value=10_000, step=10,
        key="inp_upvotes",
    )
    comments = st.number_input(
        "💬  Comments", min_value=0, max_value=2_000, step=5,
        key="inp_comments",
    )
    forks = st.number_input(
        "🍴  Forks", min_value=0, max_value=10_000, step=10,
        key="inp_forks",
    )
    engagement_rate = st.slider(
        "📈  Engagement Rate", 0.0, 100.0, step=0.1,
        key="inp_engagement_rate",
        help="(upvotes + comments) / views × 100",
    )

    st.markdown("---")
    st.markdown("**🎨 Content Quality**")

    quality_score = st.slider(
        "⭐  Quality Score", 0.0, 100.0, step=0.5,
        key="inp_quality_score",
    )
    visualization_count = st.slider(
        "📉  Visualisation Count", 0, 50, step=1,
        key="inp_visualization_count",
    )
    markdown_ratio = st.slider(
        "📝  Markdown Ratio", 0.0, 1.0, step=0.01,
        key="inp_markdown_ratio",
        help="Fraction of cells that are Markdown",
    )
    code_lines = st.number_input(
        "🖥️  Lines of Code", 0, 5000, step=10,
        key="inp_code_lines",
    )

    st.markdown("---")
    st.markdown("**⚡ Technical & Author**")

    exec_time = st.number_input(
        "⏱️  Execution Time (s)", 0, 100_000, step=10,
        key="inp_exec_time",
    )
    author_followers = st.number_input(
        "👥  Author Followers", 0, 100_000, step=50,
        key="inp_author_followers",
    )
    author_tier = st.selectbox(
        "🎖️  Author Tier", AUTHOR_TIER_OPTIONS,
        key="inp_author_tier",
    )

    st.markdown("---")
    st.markdown("**📚 Notebook Metadata**")

    programming_language = st.selectbox(
        "💻  Language", LANGUAGE_OPTIONS,
        key="inp_programming_language",
    )
    primary_topic = st.selectbox(
        "🏷️  Primary Topic", TOPIC_OPTIONS,
        key="inp_primary_topic",
    )

    st.markdown("---")
    predict_btn = st.button(
        "🔮  Predict Medal", use_container_width=True, type="primary",
    )

# ── Build input dict ──────────────────────────────────────────────────────────
user_input = {
    "quality_score":          quality_score,
    "engagement_rate":        engagement_rate,
    "visualization_count":    float(visualization_count),
    "views":                  float(views),
    "upvotes":                float(upvotes),
    "comments_count":         float(comments),
    "fork_count":             float(forks),
    "code_lines":             float(code_lines),
    "markdown_ratio":         markdown_ratio,
    "execution_time_seconds": float(exec_time),
    "author_followers":       float(author_followers),
    "author_tier":            author_tier,
    "programming_language":   programming_language,
    "primary_topic":          primary_topic,
}

# ── Run inference ─────────────────────────────────────────────────────────────
# Trigger prediction on button click OR on auto_predict flag (set by presets)
_should_predict = predict_btn or st.session_state.pop("auto_predict", False)

if _should_predict:
    with st.spinner("Running model inference …"):
        X_input     = prepare_single_input(user_input, encoders)
        pred_class  = model.predict(X_input)
        class_probs = model.predict_proba(X_input)[0]
        medal_label = get_medal_label(int(pred_class[0]))

    st.session_state["last_input"]       = user_input
    st.session_state["last_class_probs"] = class_probs
    st.session_state["last_medal"]       = medal_label
    st.session_state["predicted"]        = True

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN LAYOUT
# ═══════════════════════════════════════════════════════════════════════════════
tab_predict, tab_guide, tab_metrics = st.tabs([
    "🔮 Prediction Result",
    "📖 Medal Guide — What values work?",
    "📐 Model Performance",
])

# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 — Prediction Result
# ──────────────────────────────────────────────────────────────────────────────
with tab_predict:
    col_left, col_right = st.columns([1.1, 1], gap="large")

    with col_left:
        if st.session_state.get("predicted"):
            medal_label = st.session_state["last_medal"]
            medal_color = MEDAL_COLORS[medal_label]
            medal_emoji = MEDAL_EMOJIS[medal_label]
            class_probs = st.session_state["last_class_probs"]
            # Confidence = probability of the predicted class
            pred_idx    = ["None", "Bronze", "Silver", "Gold"].index(medal_label)
            medal_prob  = float(class_probs[pred_idx])
            conf_pct    = round(medal_prob * 100, 1)

            # Show all 4 medal probabilities as a quick summary strip
            prob_labels  = ["⬜ None", "🥉 Bronze", "🥈 Silver", "🥇 Gold"]
            prob_colors  = ["#6B7280", "#CD7F32", "#C0C0C0", "#FFD700"]
            prob_strip   = " &nbsp; ".join(
                f'<span style="color:{prob_colors[i]};font-size:0.82rem;font-weight:600;">{prob_labels[i]}: {class_probs[i]*100:.1f}%</span>'
                for i in range(4)
            )

            st.markdown(f"""
            <div class="glass-card" style="text-align:center;border-color:{medal_color}60;">
                <div style="font-size:4.5rem;margin-bottom:0.4rem;">{medal_emoji}</div>
                <div class="medal-badge" style="background:{medal_color}22;color:{medal_color};
                     border:2px solid {medal_color};font-size:1.3rem;padding:0.5rem 2rem;">
                    {medal_label} Medal
                </div>
                <p style="color:#94a3b8;margin-top:1rem;font-size:0.92rem;max-width:480px;margin-inline:auto;">
                    {MEDAL_DESCRIPTIONS[medal_label]}
                </p>
                <div style="margin-top:1rem;padding:0.5rem 1.2rem;display:inline-block;
                     background:rgba(255,255,255,0.06);border-radius:8px;">
                    <span style="color:#94a3b8;font-size:0.8rem;">Model Confidence: </span>
                    <span style="color:{medal_color};font-weight:700;font-size:1.1rem;">{conf_pct}%</span>
                </div>
                <div style="margin-top:0.9rem;">{prob_strip}</div>
            </div>
            """, unsafe_allow_html=True)

            st.plotly_chart(
                make_gauge_chart(medal_prob, medal_label),
                width="stretch", config={"displayModeBar": False},
            )

            if medal_label == "None":
                st.warning(
                    "**Predicted: No Medal** — Your current values resemble an unmedalled notebook.\n\n"
                    "👇 Click one of the **Quick Preset** buttons in the sidebar to instantly load "
                    "Bronze / Silver / Gold values and see those medals.",
                    icon="⚠️",
                )
                st.markdown("**Or boost these key values to reach Bronze:**")
                _inp = st.session_state.get("last_input", {})
                hints = []
                t = MEDAL_THRESHOLDS["bronze"]
                if _inp.get("views", 0) < t["views"]:       hints.append(f"• Views ≥ **{t['views']:,}** (yours: {int(_inp.get('views',0)):,})")
                if _inp.get("upvotes", 0) < t["upvotes"]:   hints.append(f"• Upvotes ≥ **{t['upvotes']}** (yours: {int(_inp.get('upvotes',0))})")
                if _inp.get("quality_score", 0) < t["quality_score"]: hints.append(f"• Quality Score ≥ **{t['quality_score']}** (yours: {_inp.get('quality_score',0):.0f})")
                if _inp.get("engagement_rate", 0) < t["engagement_rate"]: hints.append(f"• Engagement Rate ≥ **{t['engagement_rate']}%** (yours: {_inp.get('engagement_rate',0):.1f}%)")
                if hints:
                    st.markdown("\n".join(hints))
        else:
            st.markdown("""
            <div class="glass-card" style="text-align:center;padding:3.5rem 2rem;">
                <div style="font-size:3.5rem;">🔮</div>
                <p style="color:#94a3b8;font-size:1.05rem;margin-top:1rem;">
                    Press <strong style="color:#a78bfa;">🔮 Predict Medal</strong> in the sidebar,<br>
                    or click a <strong style="color:#a78bfa;">Quick Preset</strong> button above to auto-predict.
                </p>
            </div>
            """, unsafe_allow_html=True)

    with col_right:
        if st.session_state.get("predicted"):
            class_probs = st.session_state["last_class_probs"]
            st.plotly_chart(
                make_probability_bar(class_probs, ["None", "Bronze", "Silver", "Gold"]),
                width="stretch", config={"displayModeBar": False},
            )
            st.plotly_chart(
                make_radar_chart(st.session_state["last_input"], FEATURE_COLUMNS),
                width="stretch", config={"displayModeBar": False},
            )
        else:
            st.markdown("""
            <div class="glass-card" style="text-align:center;padding:3.5rem 2rem;">
                <div style="font-size:3rem;">📊</div>
                <p style="color:#94a3b8;margin-top:1rem;">
                    Probability & radar charts appear after your first prediction.
                </p>
            </div>
            """, unsafe_allow_html=True)

    # Feature importance below columns
    st.markdown("---")
    fi_df = _load_fi()
    if fi_df is not None:
        st.markdown('<div class="section-header">🔬 Feature Importance</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(
            make_feature_importance_chart(fi_df),
            width="stretch", config={"displayModeBar": False},
        )

# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 — Medal Guide
# ──────────────────────────────────────────────────────────────────────────────
with tab_guide:
    st.markdown("""
    <div class="section-header">📖 What values does each medal tier require?</div>
    """, unsafe_allow_html=True)

    st.info(
        "These are **real median values** calculated from the 69,704 notebooks in the dataset. "
        "Use the **Quick Presets** buttons to auto-fill these into the sidebar.",
        icon="📊",
    )

    st.markdown("""
    <style>
    .guide-table { width:100%; border-collapse:collapse; font-size:0.9rem; }
    .guide-table th { background:rgba(124,58,237,0.3); color:#e2e8f0;
        padding:0.7rem 1rem; text-align:left; border-bottom:1px solid rgba(255,255,255,0.1); }
    .guide-table td { padding:0.6rem 1rem; border-bottom:1px solid rgba(255,255,255,0.06);
        color:#cbd5e1; }
    .guide-table tr:hover td { background:rgba(255,255,255,0.04); }
    .tag-none   { color:#6B7280; font-weight:700; }
    .tag-bronze { color:#CD7F32; font-weight:700; }
    .tag-silver { color:#C0C0C0; font-weight:700; }
    .tag-gold   { color:#FFD700; font-weight:700; }
    </style>
    <table class="guide-table">
      <tr>
        <th>Feature</th>
        <th class="tag-none">⬜ None</th>
        <th class="tag-bronze">🥉 Bronze</th>
        <th class="tag-silver">🥈 Silver</th>
        <th class="tag-gold">🥇 Gold</th>
      </tr>
      <tr><td>Quality Score ⭐</td>
          <td class="tag-none">~25</td>
          <td class="tag-bronze">~47</td>
          <td class="tag-silver">~60</td>
          <td class="tag-gold">~73</td></tr>
      <tr><td>Views 👁️</td>
          <td class="tag-none">~500</td>
          <td class="tag-bronze">~14,500</td>
          <td class="tag-silver">~44,800</td>
          <td class="tag-gold">~135,000</td></tr>
      <tr><td>Upvotes 👍</td>
          <td class="tag-none">~1</td>
          <td class="tag-bronze">~121</td>
          <td class="tag-silver">~542</td>
          <td class="tag-gold">~1,936</td></tr>
      <tr><td>Forks 🍴</td>
          <td class="tag-none">~1</td>
          <td class="tag-bronze">~114</td>
          <td class="tag-silver">~543</td>
          <td class="tag-gold">~2,602</td></tr>
      <tr><td>Comments 💬</td>
          <td class="tag-none">~0</td>
          <td class="tag-bronze">~12</td>
          <td class="tag-silver">~57</td>
          <td class="tag-gold">~165</td></tr>
      <tr><td>Engagement Rate 📈</td>
          <td class="tag-none">~1.0%</td>
          <td class="tag-bronze">~9.2%</td>
          <td class="tag-silver">~14.1%</td>
          <td class="tag-gold">~23.8%</td></tr>
      <tr><td>Visualisations 📉</td>
          <td class="tag-none">~2</td>
          <td class="tag-bronze">~5</td>
          <td class="tag-silver">~6</td>
          <td class="tag-gold">~8</td></tr>
      <tr><td>Author Followers 👥</td>
          <td class="tag-none">~141</td>
          <td class="tag-bronze">~187</td>
          <td class="tag-silver">~211</td>
          <td class="tag-gold">~295</td></tr>
      <tr><td>Author Tier 🎖️</td>
          <td class="tag-none">Novice</td>
          <td class="tag-bronze">Contributor</td>
          <td class="tag-silver">Expert</td>
          <td class="tag-gold">Master</td></tr>
      <tr><td>Execution Time (s) ⏱️</td>
          <td class="tag-none">~54</td>
          <td class="tag-bronze">~55</td>
          <td class="tag-silver">~49</td>
          <td class="tag-gold">~43</td></tr>
    </table>
    """, unsafe_allow_html=True)

    st.markdown("")
    st.warning(
        "**Why does it keep predicting None?**\n\n"
        "93.5% of Kaggle notebooks have **no medal** — the model learned this distribution "
        "from real data. Default slider values (low views, few upvotes) look exactly like "
        "a typical unmedalled notebook. You need to enter **significantly higher** engagement "
        "numbers to reach medal territory.",
        icon="⚠️",
    )

    st.markdown("### 🚀 Quick Tips to Get a Bronze or Higher")
    c1, c2, c3 = st.columns(3)
    c1.markdown("""
    **🥉 Bronze Target**
    - Views ≥ 10,000
    - Upvotes ≥ 80
    - Forks ≥ 80
    - Quality Score ≥ 45
    - Engagement ≥ 8%
    """)
    c2.markdown("""
    **🥈 Silver Target**
    - Views ≥ 35,000
    - Upvotes ≥ 400
    - Forks ≥ 400
    - Quality Score ≥ 58
    - Engagement ≥ 13%
    """)
    c3.markdown("""
    **🥇 Gold Target**
    - Views ≥ 100,000
    - Upvotes ≥ 1,500
    - Forks ≥ 2,000
    - Quality Score ≥ 70
    - Engagement ≥ 22%
    """)

# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 — Model Performance (static training metrics)
# ──────────────────────────────────────────────────────────────────────────────
with tab_metrics:
    st.markdown('<div class="section-header">📐 Model Training Metrics</div>',
                unsafe_allow_html=True)
    st.info(
        "These numbers are **fixed** — they reflect how accurately the Random Forest was "
        "trained on 55,763 notebooks and tested on 13,941 held-out notebooks. "
        "They do **not** change with your input (that would be the Confidence % shown in the "
        "Prediction Result tab).",
        icon="ℹ️",
    )

    metrics = _load_json(METRICS_PATH)
    if metrics:
        m1, m2, m3 = st.columns(3)
        m1.markdown(f"""<div class="metric-tile">
            <div class="value">{metrics.get('test_accuracy',0)*100:.2f}%</div>
            <div class="label">Test Accuracy</div></div>""", unsafe_allow_html=True)
        m2.markdown(f"""<div class="metric-tile">
            <div class="value">{metrics.get('cv_mean',0)*100:.2f}%</div>
            <div class="label">5-Fold CV Mean</div></div>""", unsafe_allow_html=True)
        m3.markdown(f"""<div class="metric-tile">
            <div class="value">±{metrics.get('cv_std',0)*100:.3f}%</div>
            <div class="label">CV Std Dev</div></div>""", unsafe_allow_html=True)

        st.markdown("")
        st.markdown("### Per-Class Performance")
        report = metrics.get("report", {})
        rows = []
        for cls in ["None", "Bronze", "Silver", "Gold"]:
            r = report.get(cls, {})
            rows.append({
                "Medal":     cls,
                "Precision": f"{r.get('precision',0):.3f}",
                "Recall":    f"{r.get('recall',0):.3f}",
                "F1-Score":  f"{r.get('f1-score',0):.3f}",
                "Support":   int(r.get('support',0)),
            })
        st.dataframe(
            pd.DataFrame(rows).set_index("Medal"),
            use_container_width=True,
        )

        st.markdown("### Confusion Matrix")
        cm = metrics.get("confusion_matrix", [])
        if cm:
            labels = ["None","Bronze","Silver","Gold"]
            st.dataframe(
                pd.DataFrame(cm, index=[f"True {l}" for l in labels],
                             columns=[f"Pred {l}" for l in labels]),
                use_container_width=True,
            )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;color:#475569;font-size:0.8rem;padding:2rem 0 1rem;">
    🏅 Kaggle Success Factor Predictor · ADS Project 2 · Random Forest v1 · Streamlit + Plotly
</div>
""", unsafe_allow_html=True)
