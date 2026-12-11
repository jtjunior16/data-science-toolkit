"""Unsupervised models: clustering, PCA and anomaly detection, plus their null models.

All are fitted on preprocessed training rows only and applied to held-out rows:
- clustering models have predict (a cluster per row);
- PCA models have transform and inverse_transform (reconstruction);
- anomaly models have score_samples (higher = more normal, scikit-learn's convention).

`n_clusters: null` (the default) picks the number of clusters on the training rows: k-means
by silhouette, the Gaussian mixture by BIC, trying 2 to max_clusters.
"""

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor

SILHOUETTE_SAMPLE = 2000  # rows used to choose k (silhouette is quadratic in rows)


class AutoKMeans(BaseEstimator):
    def __init__(self, n_clusters=None, max_clusters=8, random_state=None):
        self.n_clusters = n_clusters
        self.max_clusters = max_clusters
        self.random_state = random_state

    def _fit_k(self, X, k):
        return KMeans(n_clusters=k, n_init=10, random_state=self.random_state).fit(X)

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.n_clusters:
            self.model_ = self._fit_k(X, self.n_clusters)
        else:
            rng = np.random.default_rng(self.random_state)
            sample = X[rng.choice(len(X), min(len(X), SILHOUETTE_SAMPLE), replace=False)]
            best = None
            for k in range(2, min(self.max_clusters, len(X) - 1) + 1):
                m = self._fit_k(X, k)
                s = silhouette_score(sample, m.predict(sample))
                if best is None or s > best[0]:
                    best = (s, m)
            self.model_ = best[1]
        self.n_clusters_ = int(self.model_.n_clusters)
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=float))


class AutoGaussianMixture(BaseEstimator):
    def __init__(self, n_clusters=None, max_clusters=8, covariance_type="full", random_state=None):
        self.n_clusters = n_clusters
        self.max_clusters = max_clusters
        self.covariance_type = covariance_type
        self.random_state = random_state

    def _fit_k(self, X, k):
        return GaussianMixture(
            n_components=k,
            covariance_type=self.covariance_type,
            n_init=3,
            reg_covar=1e-4,
            random_state=self.random_state,
        ).fit(X)

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        ks = [self.n_clusters] if self.n_clusters else range(2, self.max_clusters + 1)
        fits = [self._fit_k(X, k) for k in ks if k < len(X)]
        self.model_ = min(fits, key=lambda m: m.bic(X))
        self.n_clusters_ = int(self.model_.n_components)
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=float))


class OneCluster(BaseEstimator):
    """Every row in one cluster: the clustering null model (silhouette 0 by convention)."""

    def fit(self, X, y=None):
        self.n_clusters_ = 1
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


class MeanOnly(BaseEstimator):
    """No components: every row is reconstructed as the training mean (the PCA null model)."""

    def fit(self, X, y=None):
        self.mean_ = np.asarray(X, dtype=float).mean(axis=0)
        self.n_components_ = 0
        return self

    def transform(self, X):
        return np.zeros((len(X), 0))

    def inverse_transform(self, Z):
        return np.tile(self.mean_, (len(Z), 1))


class ConstantScore(BaseEstimator):
    """The same anomaly score for every row: the anomaly null model."""

    def fit(self, X, y=None):
        return self

    def score_samples(self, X):
        return np.zeros(len(X))


class ArrayLOF(LocalOutlierFactor):
    """Local outlier factor that fits and scores plain arrays: scikit-learn's version drops
    column names inside score_samples and then warns that they are missing."""

    def fit(self, X, y=None):
        return super().fit(np.asarray(X, dtype=float), y)

    def score_samples(self, X):
        return super().score_samples(np.asarray(X, dtype=float))
