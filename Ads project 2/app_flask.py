"""
=============================================================================
app_flask.py  ·  Kaggle Success Factor Predictor — ADS Project 2
=============================================================================
Role:
    A lightweight Flask web application providing an HTML form-based interface
    to the pre-trained Random Forest model. Acts as an alternative to the
    Streamlit dashboard when a traditional web server is preferred.

    Routes:
      GET  /          → Renders the input form (index.html template rendered
                        inline via render_template_string for portability).
      POST /predict   → Accepts form submission, runs inference, returns result.
      GET  /api/predict → JSON endpoint for programmatic access.
      GET  /health    → Health-check endpoint.

Separation of Concerns:
    ✅  Only HTTP routing and HTML rendering.
    ❌  No model training, no raw data loading.

Run:
    python app_flask.py
=============================================================================
"""

import os
import sys
import json
import numpy as np
from flask import Flask, request, jsonify, render_template_string

sys.path.insert(0, os.path.dirname(__file__))

from src.model_engine  import KaggleSuccessModel, MODEL_PATH
from src.data_pipeline import prepare_single_input, get_medal_label
from src.utils         import MEDAL_COLORS, MEDAL_EMOJIS, MEDAL_DESCRIPTIONS, AUTHOR_TIER_OPTIONS, LANGUAGE_OPTIONS, TOPIC_OPTIONS

# ---------------------------------------------------------------------------
# App initialisation
# ---------------------------------------------------------------------------
app = Flask(__name__)

# Load model bundle once at startup
print("[app_flask] Loading model bundle …")
try:
    _bundle   = KaggleSuccessModel.load(MODEL_PATH)
    _model    = _bundle["model"]
    _encoders = _bundle["encoders"]
    print("[app_flask] Model ready ✓")
except FileNotFoundError as e:
    print(f"[app_flask] WARNING: {e}")
    _model    = None
    _encoders = {}


# ---------------------------------------------------------------------------
# Inline HTML templates (no templates/ folder required)
# ---------------------------------------------------------------------------

_BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
    font-family: 'Inter', sans-serif;
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh; color: #e2e8f0; padding: 2rem 1rem;
}
.container { max-width: 860px; margin: 0 auto; }
.hero {
    background: linear-gradient(90deg,#7c3aed,#4f46e5,#0ea5e9);
    border-radius:16px; padding:2rem; text-align:center; margin-bottom:2rem;
    box-shadow:0 8px 32px rgba(79,70,229,0.4);
}
.hero h1 { font-size:2rem; font-weight:800; color:white; }
.hero p  { color:rgba(255,255,255,0.85); margin-top:.5rem; }
.card {
    background:rgba(255,255,255,0.05);
    border:1px solid rgba(255,255,255,0.12);
    border-radius:14px; padding:1.8rem; margin-bottom:1.5rem;
}
.section-title { color:#a78bfa; font-weight:700; font-size:.85rem;
    text-transform:uppercase; letter-spacing:.5px; margin-bottom:1rem; }
.form-grid { display:grid; grid-template-columns:1fr 1fr; gap:1rem; }
label { font-size:.85rem; color:#94a3b8; display:block; margin-bottom:.3rem; }
input[type=number], select {
    width:100%; background:rgba(255,255,255,0.07);
    border:1px solid rgba(255,255,255,0.15); border-radius:8px;
    color:#e2e8f0; padding:.65rem .9rem; font-size:.95rem; outline:none;
    transition:border-color .2s;
}
input[type=number]:focus, select:focus { border-color:#7c3aed; }
input[type=range] { width:100%; accent-color:#7c3aed; }
.btn {
    width:100%; background:linear-gradient(90deg,#7c3aed,#4f46e5);
    color:white; border:none; border-radius:10px; padding:.85rem;
    font-size:1rem; font-weight:700; cursor:pointer; margin-top:1rem;
    transition:all .2s;
}
.btn:hover { background:linear-gradient(90deg,#6d28d9,#4338ca);
    box-shadow:0 6px 20px rgba(124,58,237,.45); transform:translateY(-1px); }
.result-badge {
    display:inline-block; padding:.6rem 2rem; border-radius:50px;
    font-size:1.4rem; font-weight:800; letter-spacing:1px;
    text-transform:uppercase;
}
.prob-bar-wrap { margin:.4rem 0; }
.prob-label { font-size:.82rem; color:#94a3b8; margin-bottom:.2rem; }
.prob-bar-bg { background:rgba(255,255,255,0.08); border-radius:8px; height:24px; }
.prob-bar-fill { border-radius:8px; height:24px; transition:width .8s ease; display:flex;
    align-items:center; padding-left:.5rem; font-size:.78rem; font-weight:600; color:white; }
a.back { display:inline-block; margin-top:1.5rem; color:#a78bfa;
    text-decoration:none; font-size:.9rem; }
a.back:hover { text-decoration:underline; }
</style>
"""

INDEX_HTML = _BASE_CSS + """
<div class="container">
  <div class="hero">
    <h1>🏅 Kaggle Success Factor Predictor</h1>
    <p>Fill in your notebook's 14 parameters and predict its medal outcome.</p>
  </div>

  <form method="POST" action="/predict">
    <div class="card">
      <div class="section-title">📊 Engagement & Reach</div>
      <div class="form-grid">
        <div>
          <label for="views">👁️ Views</label>
          <input id="views" name="views" type="number" min="0" value="5000" required>
        </div>
        <div>
          <label for="upvotes">👍 Upvotes</label>
          <input id="upvotes" name="upvotes" type="number" min="0" value="25" required>
        </div>
        <div>
          <label for="comments_count">💬 Comments</label>
          <input id="comments_count" name="comments_count" type="number" min="0" value="5" required>
        </div>
        <div>
          <label for="fork_count">🍴 Forks</label>
          <input id="fork_count" name="fork_count" type="number" min="0" value="10" required>
        </div>
        <div>
          <label for="engagement_rate">📈 Engagement Rate</label>
          <input id="engagement_rate" name="engagement_rate" type="number" step="0.1" min="0" max="100" value="5.0" required>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="section-title">🎨 Content Quality</div>
      <div class="form-grid">
        <div>
          <label for="quality_score">⭐ Quality Score (0–100)</label>
          <input id="quality_score" name="quality_score" type="number" step="0.5" min="0" max="100" value="50" required>
        </div>
        <div>
          <label for="visualization_count">📉 Visualisation Count</label>
          <input id="visualization_count" name="visualization_count" type="number" min="0" max="50" value="5" required>
        </div>
        <div>
          <label for="markdown_ratio">📝 Markdown Ratio (0–1)</label>
          <input id="markdown_ratio" name="markdown_ratio" type="number" step="0.01" min="0" max="1" value="0.4" required>
        </div>
        <div>
          <label for="code_lines">🖥️ Lines of Code</label>
          <input id="code_lines" name="code_lines" type="number" min="0" value="150" required>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="section-title">⚡ Technical & Author</div>
      <div class="form-grid">
        <div>
          <label for="execution_time_seconds">⏱️ Execution Time (s)</label>
          <input id="execution_time_seconds" name="execution_time_seconds" type="number" min="0" value="500" required>
        </div>
        <div>
          <label for="author_followers">👥 Author Followers</label>
          <input id="author_followers" name="author_followers" type="number" min="0" value="300" required>
        </div>
        <div>
          <label for="author_tier">🎖️ Author Tier</label>
          <select id="author_tier" name="author_tier">
            {% for t in tiers %}<option value="{{ t }}">{{ t }}</option>{% endfor %}
          </select>
        </div>
        <div>
          <label for="programming_language">💻 Language</label>
          <select id="programming_language" name="programming_language">
            {% for l in languages %}<option value="{{ l }}">{{ l }}</option>{% endfor %}
          </select>
        </div>
        <div>
          <label for="primary_topic">🏷️ Primary Topic</label>
          <select id="primary_topic" name="primary_topic">
            {% for tp in topics %}<option value="{{ tp }}">{{ tp }}</option>{% endfor %}
          </select>
        </div>
      </div>
    </div>

    <button class="btn" type="submit">🔮 Predict Medal</button>
  </form>
</div>
"""

RESULT_HTML = _BASE_CSS + """
<div class="container">
  <div class="hero">
    <h1>🏅 Prediction Result</h1>
    <p>Your notebook's predicted medal outcome based on the Random Forest model.</p>
  </div>

  <div class="card" style="text-align:center;border-color:{{ color }}40;">
    <div style="font-size:4rem;">{{ emoji }}</div>
    <div class="result-badge" style="background:{{ color }}22;color:{{ color }};
         border:2px solid {{ color }};margin:1rem 0;">
      {{ medal }} Medal
    </div>
    <p style="color:#94a3b8;margin-top:.8rem;max-width:520px;margin-inline:auto;">
      {{ description }}
    </p>
  </div>

  <div class="card">
    <div class="section-title">📊 Probability Distribution</div>
    {% for name, prob, clr in bars %}
    <div class="prob-bar-wrap">
      <div class="prob-label">{{ name }}</div>
      <div class="prob-bar-bg">
        <div class="prob-bar-fill" style="width:{{ prob }}%;background:{{ clr }};">
          {{ "%.1f"|format(prob) }}%
        </div>
      </div>
    </div>
    {% endfor %}
  </div>

  <a class="back" href="/">← Make another prediction</a>
</div>
"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    """Render the main input form."""
    return render_template_string(
        INDEX_HTML,
        tiers    =AUTHOR_TIER_OPTIONS,
        languages=LANGUAGE_OPTIONS,
        topics   =TOPIC_OPTIONS,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Process form submission and return the prediction result page."""
    if _model is None:
        return "<h2>Model not loaded. Run <code>python -m src.model_engine</code> first.</h2>", 503

    user_input = _parse_form(request.form)
    X = prepare_single_input(user_input, _encoders)

    pred_class  = _model.predict(X)[0]
    class_probs = _model.predict_proba(X)[0]
    medal       = get_medal_label(int(pred_class))
    color       = MEDAL_COLORS[medal]

    bars = [
        (name, round(class_probs[i] * 100, 2), MEDAL_COLORS[name])
        for i, name in enumerate(["None", "Bronze", "Silver", "Gold"])
    ]

    return render_template_string(
        RESULT_HTML,
        medal      =medal,
        emoji      =MEDAL_EMOJIS[medal],
        color      =color,
        description=MEDAL_DESCRIPTIONS[medal],
        bars       =bars,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    JSON prediction endpoint.

    Request body (JSON):
        { "quality_score": 75, "engagement_rate": 8.5, ... (all 14 features) }

    Response:
        { "medal": "Gold", "probabilities": { "None": 0.02, "Bronze": 0.08,
          "Silver": 0.25, "Gold": 0.65 }, "confidence": 0.65 }
    """
    if _model is None:
        return jsonify({"error": "Model not loaded"}), 503

    data = request.get_json(force=True)
    try:
        user_input = {
            "quality_score":          float(data.get("quality_score", 50)),
            "engagement_rate":        float(data.get("engagement_rate", 5)),
            "visualization_count":    float(data.get("visualization_count", 5)),
            "views":                  float(data.get("views", 5000)),
            "upvotes":                float(data.get("upvotes", 25)),
            "comments_count":         float(data.get("comments_count", 5)),
            "fork_count":             float(data.get("fork_count", 10)),
            "code_lines":             float(data.get("code_lines", 150)),
            "markdown_ratio":         float(data.get("markdown_ratio", 0.4)),
            "execution_time_seconds": float(data.get("execution_time_seconds", 500)),
            "author_followers":       float(data.get("author_followers", 300)),
            "author_tier":            str(data.get("author_tier", "Contributor")),
            "programming_language":   str(data.get("programming_language", "Python")),
            "primary_topic":          str(data.get("primary_topic", "Data Visualization")),
        }
        X           = prepare_single_input(user_input, _encoders)
        pred_class  = _model.predict(X)[0]
        class_probs = _model.predict_proba(X)[0]
        medal       = get_medal_label(int(pred_class))

        return jsonify({
            "medal": medal,
            "probabilities": {
                "None":   round(float(class_probs[0]), 4),
                "Bronze": round(float(class_probs[1]), 4),
                "Silver": round(float(class_probs[2]), 4),
                "Gold":   round(float(class_probs[3]), 4),
            },
            "confidence": round(float(class_probs.max()), 4),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/health", methods=["GET"])
def health():
    """Health-check endpoint for deployment monitoring."""
    return jsonify({
        "status":       "ok",
        "model_loaded": _model is not None,
    })


# ---------------------------------------------------------------------------
# Form parsing helper
# ---------------------------------------------------------------------------

def _parse_form(form) -> dict:
    return {
        "quality_score":          float(form.get("quality_score", 50)),
        "engagement_rate":        float(form.get("engagement_rate", 5)),
        "visualization_count":    float(form.get("visualization_count", 5)),
        "views":                  float(form.get("views", 5000)),
        "upvotes":                float(form.get("upvotes", 25)),
        "comments_count":         float(form.get("comments_count", 5)),
        "fork_count":             float(form.get("fork_count", 10)),
        "code_lines":             float(form.get("code_lines", 150)),
        "markdown_ratio":         float(form.get("markdown_ratio", 0.4)),
        "execution_time_seconds": float(form.get("execution_time_seconds", 500)),
        "author_followers":       float(form.get("author_followers", 300)),
        "author_tier":            str(form.get("author_tier", "Contributor")),
        "programming_language":   str(form.get("programming_language", "Python")),
        "primary_topic":          str(form.get("primary_topic", "Data Visualization")),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n🚀 Flask app running at http://127.0.0.1:{port}")
    app.run(debug=True, host="0.0.0.0", port=port)
