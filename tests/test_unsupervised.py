"""Clustering, PCA and anomaly detection: held-out scoring against null models, end to end."""

import numpy as np
import pytest
import yaml

from dstk.config import load_config
from dstk.demo import anomaly_config, iris_config, make_anomalies, make_iris
from dstk.metrics import METRICS, metrics_for, primary_metric
from dstk.models import NULL_MODEL, default_models, make_estimator
from dstk.problem import ProblemType
from dstk.run import prepare, reproduce, run_models
from dstk.scoring import score_new, score_test
from dstk.unsupervised import task_metrics

C, P, A = ProblemType.CLUSTERING, ProblemType.PCA, ProblemType.ANOMALY


def _cfg(tmp_path, raw, df):
    df.to_parquet(tmp_path / "data.parquet", index=False)
    raw = raw | {"run": {"bootstrap": 50}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw))
    return load_config(tmp_path / "config.yaml")


def test_registry_and_primaries():
    assert NULL_MODEL[C] == "one_cluster" and NULL_MODEL[P] == "no_components"
    assert NULL_MODEL[A] == "constant_score"
    assert default_models(C) == ["one_cluster", "kmeans", "gaussian_mixture"]
    assert primary_metric(C).name == "silhouette" and primary_metric(P).name == "recon_error"
    assert [m.name for m in metrics_for(A)] == ["score_gap", "anomaly_auc", "anomaly_pr_auc"]


def test_kmeans_picks_k_by_silhouette():
    from sklearn.datasets import make_blobs

    X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.5, random_state=1)
    km = make_estimator("kmeans", C, seed=0).fit(X)
    assert km.n_clusters_ == 4
    gm = make_estimator("gaussian_mixture", C, seed=0).fit(X)
    assert gm.n_clusters_ == 4
    assert make_estimator("kmeans", C, {"n_clusters": 2}).fit(X).n_clusters_ == 2


def test_label_metrics_are_computed_within_folds():
    # the same grouping with different cluster numbers in each fold: perfect agreement
    y = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=float)
    clusters = np.array([0, 0, 1, 1, 1, 1, 0, 0])
    p = np.c_[clusters, np.zeros(8)]
    folds = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    assert METRICS["ari"](y, p, folds) == pytest.approx(1)
    assert METRICS["ari"](y, p, np.ones(8)) < 0.5  # pooled, the numbering clashes


def test_score_gap_and_anomaly_auc():
    p = np.r_[np.zeros(95), np.full(5, 10.0)]
    y = np.r_[np.zeros(95), np.ones(5)]
    g = np.ones(100)
    assert METRICS["score_gap"](y, p, g) > 3
    assert METRICS["anomaly_auc"](y, p, g) == 1
    assert METRICS["score_gap"](y, np.zeros(100), g) == 0  # the null: nothing stands out


def test_clustering_run_on_iris(tmp_path):
    cfg = _cfg(
        tmp_path, iris_config("data.parquet") | {"models": ["one_cluster", "kmeans"]}, make_iris()
    )
    prep = prepare(cfg)
    assert prep.reference is not None and "species" not in prep.features
    null, km = run_models(cfg)
    assert km.metrics["primary"] == "silhouette" and km.metrics["skill"]["z"] > 3
    assert null.metrics["scores"]["silhouette"]["value"] == 0
    assert km.metrics["scores"]["ari"]["value"] > 0.4  # two of the three species separate
    assert {"cluster", "silhouette", "y"} <= set(km.oof.columns)
    assert reproduce(cfg, km.run_id)["matches"]
    new = score_new(cfg, km.run_id, make_iris().head(5), check=False).predictions
    assert "cluster" in new.columns
    assert score_test(cfg, km.run_id)["primary"] == "silhouette"


def test_pca_run(tmp_path):
    cfg = _cfg(
        tmp_path,
        iris_config("data.parquet", "pca") | {"models": ["no_components", "pca"]},
        make_iris(),
    )
    null, pca = run_models(cfg)
    assert pca.metrics["scores"]["explained"]["value"] > 0.9
    assert null.metrics["scores"]["explained"]["value"] == pytest.approx(0)
    assert pca.metrics["skill"]["improvement"] > 0
    new = score_new(cfg, pca.run_id, make_iris().head(3), check=False).predictions
    assert "pc1" in new.columns
    assert score_test(cfg, pca.run_id)["primary"] == "recon_error"


def test_anomaly_run_with_and_without_labels(tmp_path):
    raw = anomaly_config("data.parquet") | {"models": ["constant_score", "isolation_forest"]}
    cfg = _cfg(tmp_path, raw, make_anomalies(n=300))
    _, forest = run_models(cfg)
    assert forest.metrics["primary"] == "anomaly_auc"  # labels present: AUC leads
    assert forest.metrics["scores"]["anomaly_auc"]["value"] > 0.9
    unlabeled = dict(raw)
    unlabeled["dataset"] = {"row_id": "id"}
    (tmp_path / "u").mkdir()
    cfg2 = _cfg(tmp_path / "u", unlabeled, make_anomalies(n=300).drop(columns="is_anomaly"))
    metrics, primary = task_metrics(prepare(cfg2))
    assert primary.name == "score_gap" and [m.name for m in metrics] == ["score_gap"]
    _, f2 = run_models(cfg2)
    assert f2.metrics["scores"]["score_gap"]["value"] > 1
