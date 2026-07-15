"""
TF-IDF vectorization shared by the classifier, recommender, and clustering
models. Centralizing this means every model tokenizes text the same way.
"""
import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from src import config

CUSTOM_STOP_WORDS = list(ENGLISH_STOP_WORDS.union(config.STOP_WORDS_EXTRA))


def build_vectorizer(max_features: int = config.TFIDF_MAX_FEATURES) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=max_features,
        stop_words=CUSTOM_STOP_WORDS,
        ngram_range=(1, 2),
        min_df=2,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9+#\.]{1,}\b",
    )


def fit_vectorizer(texts, max_features: int = config.TFIDF_MAX_FEATURES):
    vectorizer = build_vectorizer(max_features=max_features)
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def save_vectorizer(vectorizer, path=config.TFIDF_VECTORIZER_PATH) -> None:
    joblib.dump(vectorizer, path)


def load_vectorizer(path=config.TFIDF_VECTORIZER_PATH):
    return joblib.load(path)
