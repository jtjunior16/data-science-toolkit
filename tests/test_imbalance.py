import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from dstk.models.imbalance import ImbalancedClassifier, balanced_weights, resample_rows


@pytest.fixture(scope="module")
def rare():
    X, y = make_classification(3000, 6, n_informative=3, weights=[0.93], random_state=1)
    return X[:2000], y[:2000], X[2000:], y[2000:]


def test_balanced_weights_make_classes_count_equally():
    y = np.array([0] * 90 + [1] * 10)
    w = balanced_weights(y)
    assert w[y == 0].sum() == pytest.approx(w[y == 1].sum())
    assert w.sum() == pytest.approx(len(y))


def test_resample_rows():
    y = np.array([0] * 90 + [1] * 10)
    rng = np.random.default_rng(0)
    over = resample_rows(y, "over", rng)
    assert np.bincount(y[over]).tolist() == [90, 90]
    under = resample_rows(y, "under", rng)
    assert np.bincount(y[under]).tolist() == [10, 10] and len(set(under)) == 20
    assert resample_rows(y, "none", rng).tolist() == list(range(100))


def test_weights_shift_probabilities_and_calibration_brings_them_back(rare):
    X, y, Xt, yt = rare
    plain = ImbalancedClassifier(LogisticRegression()).fit(X, y)
    weighted = ImbalancedClassifier(LogisticRegression(), class_weight="balanced").fit(X, y)
    calibrated = ImbalancedClassifier(
        LogisticRegression(), class_weight="balanced", calibrate="sigmoid"
    ).fit(X, y)
    rate = yt.mean()
    assert weighted.predict_proba(Xt)[:, 1].mean() > 3 * rate  # pushed toward 50/50
    assert calibrated.predict_proba(Xt)[:, 1].mean() == pytest.approx(rate, abs=0.03)
    assert plain.predict_proba(Xt)[:, 1].mean() == pytest.approx(rate, abs=0.03)
    # weighting changes what the model learns: it flags more of the rare class at 0.5
    assert weighted.predict(Xt).sum() > plain.predict(Xt).sum()


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrated_probabilities_are_valid(rare, method):
    X, y, Xt, _ = rare
    m = ImbalancedClassifier(LogisticRegression(), resample="over", calibrate=method).fit(X, y)
    p = m.predict_proba(Xt)
    assert np.allclose(p.sum(axis=1), 1) and (p > 0).all() and (p < 1).all()


def test_multiclass_calibration_rows_sum_to_one():
    X, y = make_classification(900, 6, n_informative=4, n_classes=3, random_state=2)
    m = ImbalancedClassifier(LogisticRegression(), calibrate="isotonic").fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (900, 3) and np.allclose(p.sum(axis=1), 1)


def test_models_without_weights_say_so(rare):
    X, y, _, _ = rare
    with pytest.raises(ValueError, match="use classification.resample"):
        ImbalancedClassifier(KNeighborsClassifier(), class_weight="balanced").fit(X, y)
    ImbalancedClassifier(KNeighborsClassifier(), resample="under").fit(X, y)


def test_calibration_needs_two_rows_per_class():
    X = np.arange(10.0)[:, None]
    y = np.array([0] * 9 + [1])
    with pytest.raises(ValueError, match="at least 2 rows"):
        ImbalancedClassifier(LogisticRegression(), calibrate="sigmoid").fit(X, y)
