"""
=============================================================================
model_engine.py  ·  Kaggle Success Factor Predictor — ADS Project 2
=============================================================================
Role:
    Houses the KaggleSuccessModel class which is responsible for:
      1. Training a Random Forest classifier on the 14 engineered features.
      2. Evaluating accuracy, classification report, and confusion matrix.
      3. Serialising the trained model + encoders to 'models/random_forest_v1.pkl'
         using joblib so the Streamlit UI can load it without retraining.
      4. Exporting a feature-importance CSV for visualisation.

Usage (standalone training script):
    python -m src.model_engine

Separation of Concerns:
    This file contains ONLY model training & evaluation logic.
    No UI code, no raw I/O beyond loading the pipeline output.
=============================================================================
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# Internal imports
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_pipeline import load_and_prepare_data, FEATURE_COLUMNS, MEDAL_REVERSE

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_DIR  = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "random_forest_v1.pkl")
IMPORTANCE_PATH = os.path.join(MODEL_DIR, "feature_importance.csv")
METRICS_PATH    = os.path.join(MODEL_DIR, "metrics.json")

RANDOM_STATE = 42
TEST_SIZE    = 0.20
N_ESTIMATORS = 300
MAX_DEPTH    = 20
CLASS_NAMES  = ["None", "Bronze", "Silver", "Gold"]


# ---------------------------------------------------------------------------
# Model Class
# ---------------------------------------------------------------------------

class KaggleSuccessModel:
    """
    Wrapper around a scikit-learn RandomForestClassifier tailored for the
    Kaggle Success Factor Predictor.

    Attributes
    ----------
    model : RandomForestClassifier | None
        The trained model. None until .train() is called.
    encoders : dict
        Label encoders returned by data_pipeline.
    metrics : dict
        Evaluation metrics populated after .evaluate().
    """

    def __init__(self):
        self.model    = None
        self.encoders = {}
        self.metrics  = {}
        self._X_train = None
        self._X_test  = None
        self._y_train = None
        self._y_test  = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self):
        """
        Full training pipeline:
          1. Load & prepare data via data_pipeline.
          2. Train/test split (80/20, stratified).
          3. Fit RandomForestClassifier.
          4. Evaluate and print results.
          5. Save model + encoders to disk.
          6. Export feature importance CSV.
        """
        print("\n" + "="*60)
        print("  Kaggle Success Factor Predictor — Training Run")
        print("="*60)

        # Step 1 — Data
        X, y, encoders, _ = load_and_prepare_data()
        self.encoders = encoders

        # Step 2 — Split
        self._X_train, self._X_test, self._y_train, self._y_test = (
            train_test_split(X, y, test_size=TEST_SIZE,
                             stratify=y, random_state=RANDOM_STATE)
        )
        print(f"\n[model_engine] Train: {len(self._X_train):,}  |  Test: {len(self._X_test):,}")

        # Step 3 — Fit
        print("[model_engine] Fitting RandomForestClassifier …")
        self.model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",  # handles None-heavy imbalance
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        self.model.fit(self._X_train, self._y_train)
        print("[model_engine] Training complete ✓")

        # Step 4 — Evaluate
        self.evaluate()

        # Step 5 — Save
        self.save()

        # Step 6 — Feature importance
        self.export_feature_importance()

        print("\n[model_engine] All artifacts saved to models/")
        return self

    def evaluate(self):
        """
        Compute and print accuracy, classification report, and confusion matrix.
        Also runs 5-fold cross-validation on the training set.

        Returns
        -------
        dict
            Dictionary containing accuracy, cv_mean, cv_std, report.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call .train() first.")

        y_pred = self.model.predict(self._X_test)

        acc = accuracy_score(self._y_test, y_pred)
        report = classification_report(
            self._y_test, y_pred,
            target_names=CLASS_NAMES,
            output_dict=True,
        )
        cm = confusion_matrix(self._y_test, y_pred)

        # Cross-validation
        cv_scores = cross_val_score(
            self.model, self._X_train, self._y_train,
            cv=5, scoring="accuracy", n_jobs=-1
        )

        self.metrics = {
            "test_accuracy": round(float(acc), 4),
            "cv_mean":  round(float(cv_scores.mean()), 4),
            "cv_std":   round(float(cv_scores.std()),  4),
            "report":   report,
            "confusion_matrix": cm.tolist(),
        }

        # Pretty print
        print(f"\n{'─'*50}")
        print(f"  Test Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
        print(f"  CV Accuracy   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"{'─'*50}")
        print(classification_report(self._y_test, y_pred, target_names=CLASS_NAMES))

        # Save metrics JSON
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(METRICS_PATH, "w") as f:
            json.dump(self.metrics, f, indent=2)
        print(f"[model_engine] Metrics saved → {METRICS_PATH}")

        return self.metrics

    def predict(self, X: pd.DataFrame):
        """
        Generate class prediction and probability array for input X.

        Parameters
        ----------
        X : pd.DataFrame
            Single or multi-row feature DataFrame (14 columns).

        Returns
        -------
        predicted_class : np.ndarray   e.g. [1]
        probabilities   : np.ndarray   shape (n_samples, 4)
        """
        if self.model is None:
            raise RuntimeError("Model not trained or loaded. Call .train() or .load() first.")
        predicted_class = self.model.predict(X)
        probabilities   = self.model.predict_proba(X)
        return predicted_class, probabilities

    def save(self, path: str = MODEL_PATH):
        """Serialise model + encoders to a single .pkl via joblib."""
        os.makedirs(MODEL_DIR, exist_ok=True)
        payload = {
            "model":    self.model,
            "encoders": self.encoders,
            "feature_columns": FEATURE_COLUMNS,
            "medal_map": MEDAL_REVERSE,
        }
        joblib.dump(payload, path)
        print(f"[model_engine] Model saved → {path}")

    @staticmethod
    def load(path: str = MODEL_PATH) -> dict:
        """
        Load the serialised model bundle from disk.

        Returns
        -------
        dict with keys: 'model', 'encoders', 'feature_columns', 'medal_map'
        """
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No model found at '{path}'.\n"
                "Run 'python -m src.model_engine' to train and save the model first."
            )
        bundle = joblib.load(path)
        print(f"[model_engine] Model loaded from → {path}")
        return bundle

    def export_feature_importance(self, path: str = IMPORTANCE_PATH):
        """Export a sorted feature-importance CSV for dashboard visualisation."""
        if self.model is None:
            raise RuntimeError("Model not trained.")
        importances = self.model.feature_importances_
        fi_df = pd.DataFrame({
            "feature":   FEATURE_COLUMNS,
            "importance": importances,
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        fi_df.to_csv(path, index=False)
        print(f"[model_engine] Feature importance saved → {path}")
        return fi_df


# ---------------------------------------------------------------------------
# Standalone entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    engine = KaggleSuccessModel()
    engine.train()
    print("\n✅ Model training pipeline complete. Ready for deployment.")
