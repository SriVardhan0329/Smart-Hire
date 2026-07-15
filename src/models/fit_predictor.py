"""
Supervised model: predicts shortlist probability from match features
(skill overlap, experience match, text similarity). Training labels are
synthesized from those same features with noise, standing in for real
recruiter shortlist/reject history — swap `synthesize_labels` for real
outcome data when available.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src import config

FEATURE_COLUMNS = ["skill_overlap", "experience_match", "text_similarity"]


class FitPredictor:
    def __init__(self):
        self.model: LogisticRegression | None = None

    def fit(self, features: pd.DataFrame, labels: pd.Series):
        self.model = LogisticRegression(random_state=config.RANDOM_STATE)
        self.model.fit(features[FEATURE_COLUMNS], labels)
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(features[FEATURE_COLUMNS])[:, 1]

    def save(self, path=config.FIT_PREDICTOR_PATH):
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path=config.FIT_PREDICTOR_PATH):
        obj = cls()
        obj.model = joblib.load(path)
        return obj


def synthesize_labels(features: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """
    Weighted combination of the match features + noise, thresholded at 0.6.
    Placeholder for real recruiter shortlist outcomes.
    """
    score = (
        0.5 * features["skill_overlap"]
        + 0.3 * features["experience_match"]
        + 0.2 * features["text_similarity"]
        + rng.normal(0, 0.08, size=len(features))
    )
    return (score >= 0.6).astype(int)


def train_and_evaluate(features: pd.DataFrame) -> tuple["FitPredictor", dict]:
    rng = np.random.default_rng(config.RANDOM_STATE)
    labels = synthesize_labels(features, rng)

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )

    predictor = FitPredictor().fit(X_train, y_train)
    probs = predictor.predict_proba(X_test)
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, probs) if y_test.nunique() > 1 else float("nan"),
    }
    return predictor, metrics


if __name__ == "__main__":
    # Build a synthetic feature table for demo training. Real usage: compute
    # build_match_feature_row() for every (resume, job) pair you have labels for.
    rng = np.random.default_rng(config.RANDOM_STATE)
    n = 5000
    demo_features = pd.DataFrame({
        "skill_overlap": rng.uniform(0, 1, n),
        "experience_match": rng.uniform(0, 1, n),
        "text_similarity": rng.uniform(0, 1, n),
    })

    predictor, metrics = train_and_evaluate(demo_features)
    predictor.save()
    print(f"Accuracy: {metrics['accuracy']:.3f} | ROC-AUC: {metrics['roc_auc']:.3f}")
    print(f"Saved model -> {config.FIT_PREDICTOR_PATH}")
