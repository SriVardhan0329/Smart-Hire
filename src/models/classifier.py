"""
Supervised model: predicts a resume's job category from its text.
TF-IDF features -> multinomial Logistic Regression.
"""
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src import config
from src.features.text_features import fit_vectorizer, save_vectorizer


class ResumeClassifier:
    def __init__(self):
        self.vectorizer = None
        self.model: LogisticRegression | None = None
        self.classes_: list[str] = []

    def fit(self, texts: pd.Series, labels: pd.Series):
        self.vectorizer, X = fit_vectorizer(texts)
        self.model = LogisticRegression(
            max_iter=1000, random_state=config.RANDOM_STATE, class_weight="balanced"
        )
        self.model.fit(X, labels)
        self.classes_ = list(self.model.classes_)
        return self

    def predict(self, texts) -> list[str]:
        X = self.vectorizer.transform(texts)
        return list(self.model.predict(X))

    def predict_proba(self, texts):
        X = self.vectorizer.transform(texts)
        return self.model.predict_proba(X)

    def save(self, model_path=config.CLASSIFIER_PATH, vectorizer_path=config.TFIDF_VECTORIZER_PATH):
        joblib.dump(self.model, model_path)
        save_vectorizer(self.vectorizer, vectorizer_path)

    @classmethod
    def load(cls, model_path=config.CLASSIFIER_PATH, vectorizer_path=config.TFIDF_VECTORIZER_PATH):
        obj = cls()
        obj.model = joblib.load(model_path)
        obj.vectorizer = joblib.load(vectorizer_path)
        obj.classes_ = list(obj.model.classes_)
        return obj


def train_and_evaluate(resumes: pd.DataFrame) -> dict:
    """Train on resumes[['text', 'category']], return held-out metrics."""
    X_train, X_test, y_train, y_test = train_test_split(
        resumes["text"], resumes["category"],
        test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE,
        stratify=resumes["category"] if resumes["category"].nunique() > 1 else None,
    )

    clf = ResumeClassifier().fit(X_train, y_train)
    preds = clf.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "report": classification_report(y_test, preds, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, preds, labels=clf.classes_),
        "labels": clf.classes_,
    }
    return clf, metrics


if __name__ == "__main__":
    resumes = pd.read_parquet(config.RESUMES_PROCESSED)
    clf, metrics = train_and_evaluate(resumes)
    clf.save()
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(metrics["report"])
    print(f"Saved model -> {config.CLASSIFIER_PATH}")
    print(f"Saved vectorizer -> {config.TFIDF_VECTORIZER_PATH}")
