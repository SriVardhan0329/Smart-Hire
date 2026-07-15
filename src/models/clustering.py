"""
Unsupervised model: KMeans clustering over TF-IDF resume vectors, plus
NMF topic modeling to label each cluster with its top terms. Used by the
04_clustering_topics notebook and the Model Explorer tab in the app.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, NMF

from src import config
from src.features.text_features import fit_vectorizer


class ResumeClusterer:
    def __init__(self, n_clusters: int = config.N_CLUSTERS):
        self.n_clusters = n_clusters
        self.vectorizer = None
        self.kmeans: KMeans | None = None
        self.pca = PCA(n_components=2, random_state=config.RANDOM_STATE)

    def fit(self, texts: pd.Series) -> pd.DataFrame:
        self.vectorizer, X = fit_vectorizer(texts, max_features=2000)

        self.kmeans = KMeans(
            n_clusters=self.n_clusters, random_state=config.RANDOM_STATE, n_init=10
        )
        labels = self.kmeans.fit_predict(X)

        coords = self.pca.fit_transform(X.toarray())

        return pd.DataFrame({
            "cluster": labels,
            "x": coords[:, 0],
            "y": coords[:, 1],
        })

    def top_terms_per_cluster(self, texts: pd.Series, n_terms: int = 8) -> dict[int, list[str]]:
        """NMF topic model run per-cluster to surface descriptive keywords."""
        vectorizer, X = fit_vectorizer(texts, max_features=2000)
        feature_names = np.array(vectorizer.get_feature_names_out())

        terms_by_cluster = {}
        labels = self.kmeans.labels_
        for cluster_id in range(self.n_clusters):
            mask = labels == cluster_id
            if mask.sum() < 2:
                terms_by_cluster[cluster_id] = []
                continue
            n_components = min(1, mask.sum() - 1) or 1
            nmf = NMF(n_components=n_components, random_state=config.RANDOM_STATE, max_iter=300)
            nmf.fit(X[mask])
            top_idx = nmf.components_[0].argsort()[::-1][:n_terms]
            terms_by_cluster[cluster_id] = list(feature_names[top_idx])

        return terms_by_cluster


if __name__ == "__main__":
    resumes = pd.read_parquet(config.RESUMES_PROCESSED)
    clusterer = ResumeClusterer(n_clusters=8)
    cluster_df = clusterer.fit(resumes["text"])
    terms = clusterer.top_terms_per_cluster(resumes["text"])

    cluster_df["category"] = resumes["category"].values
    print(cluster_df["cluster"].value_counts().sort_index())
    for cid, words in terms.items():
        print(f"cluster {cid}: {', '.join(words)}")
