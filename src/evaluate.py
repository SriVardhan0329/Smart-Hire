"""
Metric helpers shared by every model's notebook/training script, so
accuracy/precision/recall/F1/confusion-matrix reporting looks the same
everywhere in the project.
"""
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)


def classification_metrics(y_true, y_pred, labels=None) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
    }


def clustering_metrics(X, cluster_labels) -> dict:
    return {
        "silhouette_score": silhouette_score(X, cluster_labels)
        if len(set(cluster_labels)) > 1 else float("nan"),
        "cluster_sizes": pd.Series(cluster_labels).value_counts().sort_index().to_dict(),
    }
