"""Unsupervised runs: clustering, PCA and anomaly detection, scored on held-out rows.

There is no target to predict, so each fold fits Pipeline([preprocess, model]) on its training
rows and measures, on its held-out rows, a per-row quantity the null model can be compared
with row by row (so the usual bootstrap intervals, skill z and luck hurdle apply):
- clustering: each held-out row's silhouette under the clusters the model assigns (null: one
  cluster, silhouette 0); with reference labels, ARI and NMI within each fold;
- PCA: each held-out row's reconstruction error (null: no components, the training mean);
- anomaly: each held-out row's anomaly score; the score gap (top 5% against the rest), and
  with reference labels (1 = anomaly) ROC and PR AUC within each fold.

`dataset.target`, if given, holds reference labels used only for scoring, never for fitting.
Cluster numbers and component signs are arbitrary per fold, so label-based metrics are
computed within folds and averaged.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_samples

from dstk.metrics import metrics_for, primary_metric, score, skill_vs_null
from dstk.problem import ProblemType

C, P, A = ProblemType.CLUSTERING, ProblemType.PCA, ProblemType.ANOMALY
OUTPUTS = {C: ["cluster", "silhouette"], P: ["recon_error"], A: ["score"]}
TRUTH = {C: "y", P: "baseline_error", A: "y"}
N_SHOWN_COMPONENTS = 2


def output_columns(task: ProblemType) -> list[str]:
    return OUTPUTS[task]


def _split(model):
    return model[:-1], model.steps[-1][1]


def row_outputs(task: ProblemType, model, X: pd.DataFrame) -> pd.DataFrame:
    """Per-row outputs of a fitted pipeline on rows X (index kept)."""
    front, est = _split(model)
    Zin = front.transform(X)  # keeps column names when the preprocessor gives a frame
    Z = np.asarray(Zin, dtype=float)
    out = pd.DataFrame(index=X.index)
    if task is C:
        lab = np.asarray(est.predict(Zin), dtype=int)
        k = len(np.unique(lab))
        sil = silhouette_samples(Z, lab) if 1 < k < len(Z) else np.zeros(len(Z))
        out["cluster"], out["silhouette"] = lab, sil
    elif task is P:
        T = np.asarray(est.transform(Zin), dtype=float)
        R = np.asarray(est.inverse_transform(T), dtype=float)
        out["recon_error"] = np.mean((Z - R) ** 2, axis=1)
        out["baseline_error"] = np.mean((Z - est.mean_) ** 2, axis=1)
        for j in range(min(N_SHOWN_COMPONENTS, T.shape[1])):
            out[f"pc{j + 1}"] = T[:, j]
    else:
        out["score"] = -np.asarray(est.score_samples(Zin), dtype=float)  # higher = more unusual
    return out


def cross_validate(prep, entry) -> tuple[pd.DataFrame, None]:
    from dstk import run as R

    d = prep.cfg.dataset
    task = prep.cfg.task
    parts = []
    for fold in prep.folds:
        model = R.fit_pipeline(prep, entry, fold.train)
        X_va = prep.df.iloc[fold.valid]
        part = pd.DataFrame({"row_id": X_va[d.row_id].to_numpy(), "fold": fold.name})
        for role in (d.time, d.group):
            if role:
                part[role] = X_va[role].to_numpy()
        if task is not P:
            part["y"] = prep.reference[fold.valid] if prep.reference is not None else np.nan
        outs = row_outputs(task, model, X_va[prep.features])
        for c in outs.columns:
            part[c] = outs[c].to_numpy()
        part["_pos"] = fold.valid
        parts.append(part)
    oof = pd.concat(parts, ignore_index=True)
    oof.attrs["chosen"] = []
    return oof, None


def task_metrics(prep):
    has_ref = prep.reference is not None
    metrics = [m for m in metrics_for(prep.cfg.task) if has_ref or not m.needs_reference]
    override = prep.cfg.run.metric
    if override is None and prep.cfg.task is A and has_ref:
        override = "anomaly_auc"
    return metrics, primary_metric(prep.cfg.task, override)


def arrays(task: ProblemType, frame: pd.DataFrame):
    cols = OUTPUTS[task]
    p = frame[cols[0]].to_numpy() if len(cols) == 1 else frame[cols].to_numpy(dtype=float)
    return frame[TRUTH[task]].to_numpy(dtype=float), p


def scores_block(prep, y, p, p_null, groups, clusters, metrics, primary) -> dict:
    cfg = prep.cfg
    kw = {"samples": cfg.run.bootstrap, "seed": cfg.seed, "groups": groups}
    pooled = score(y, p, metrics, clusters, alpha=cfg.run.alpha, **kw)
    skill = skill_vs_null(y, p, p_null, primary, clusters, **kw)
    return {"scores": {k: vars(v) for k, v in pooled.items()}, "skill": vars(skill)}


def evaluate(prep, oof: pd.DataFrame) -> dict:
    from dstk import run as R

    task = prep.cfg.task
    metrics, primary = task_metrics(prep)
    y, p = arrays(task, oof)
    groups = oof["fold"].to_numpy()
    clusters = prep.clusters[oof["_pos"].to_numpy()] if prep.clusters is not None else None
    keys = ["_pos", "fold"]
    null = R.null_predictions(prep)[[*keys, *OUTPUTS[task]]]
    _, p_null = arrays(task, oof[[*keys, TRUTH[task]]].merge(null, on=keys, how="left"))
    out = {"primary": primary.name}
    out |= scores_block(prep, y, p, p_null, groups, clusters, metrics, primary)
    out["by_fold"] = {
        name: {m.name: m(*arrays(task, g), g["fold"].to_numpy()) for m in metrics}
        for name, g in oof.groupby("fold", sort=False)
    }
    out["n_rows"] = len(oof)
    out["bootstrap"] = {
        "samples": prep.cfg.run.bootstrap,
        "alpha": prep.cfg.run.alpha,
        "clusters": prep.cfg.dataset.time or prep.cfg.dataset.group,
    }
    if task is C:
        sizes = oof.groupby("fold")["cluster"].nunique()
        out["clusters_per_fold"] = {str(k): int(v) for k, v in sizes.items()}
    return out


def explain(prep, bundle: dict) -> dict:
    """The final model (fitted on every train row) applied to the train rows: a 2-D map of
    the rows (first two principal components of the preprocessed features) with each row's
    cluster or score, and for PCA the explained variance and loadings."""
    from sklearn.decomposition import PCA

    from dstk.sealed import TRAIN

    task = prep.cfg.task
    rows = np.flatnonzero(prep.labels.to_numpy() == TRAIN)
    X = prep.df.iloc[rows][prep.features]
    pipe = bundle["pipeline"]
    front, est = _split(pipe)
    Z = np.asarray(front.transform(X), dtype=float)
    k = min(2, Z.shape[1])
    xy = PCA(n_components=k, random_state=prep.cfg.seed).fit_transform(Z)
    emb = pd.DataFrame({"row_id": prep.df.iloc[rows][prep.cfg.dataset.row_id].to_numpy()})
    emb["map_x"] = xy[:, 0]
    emb["map_y"] = xy[:, 1] if k > 1 else 0.0
    outs = row_outputs(task, pipe, X)
    if task is C:
        emb["cluster"] = outs["cluster"].to_numpy()
    elif task is A:
        emb["score"] = outs["score"].to_numpy()
    if prep.reference is not None:
        emb["reference"] = prep.reference_labels[rows]
    result: dict = {"meta": {"permutation": False, "shap": None}, "embedding": emb}
    if task is P and hasattr(est, "components_"):
        names = list(front.get_feature_names_out())
        result["explained"] = pd.DataFrame(
            {
                "component": [f"pc{i + 1}" for i in range(len(est.explained_variance_ratio_))],
                "share": est.explained_variance_ratio_,
            }
        )
        load = pd.DataFrame(est.components_, columns=names)
        load.insert(0, "component", [f"pc{i + 1}" for i in range(len(load))])
        result["loadings"] = load
    return result


def prepare(cfg, df=None):
    """Prepared data for an unsupervised run (see dstk.run.prepare)."""
    import hashlib

    from dstk import run as R
    from dstk.features import build_features, model_feature_columns
    from dstk.loaders import load_data
    from dstk.sealed import TRAIN, assign_split
    from dstk.splits import make_splits, validate_folds

    raw = load_data(cfg) if df is None else df
    built, new = build_features(raw, cfg)
    features = model_feature_columns(cfg, built, new)
    labels = assign_split(built, cfg)
    folds = make_splits(built, cfg, labels)
    if not folds:
        raise ValueError("no cross-validation folds: check the validation settings (dstk folds)")
    validate_folds(built, cfg, folds, labels)
    d = cfg.dataset
    cluster_col = d.time if d.time else d.group
    clusters = built[cluster_col].to_numpy() if cluster_col else None
    digest = pd.util.hash_pandas_object(raw, index=False).to_numpy()
    data_hash = hashlib.sha256(digest.tobytes()).hexdigest()[:12]
    ref = d.targets[0] if d.targets else None
    prep = R.Prepared(cfg, built, features, labels, folds, ref, data_hash, clusters)
    if ref:
        values = built[ref]
        prep.reference_labels = values.to_numpy()
        if cfg.task is A:
            prep.reference = values.to_numpy(dtype=float)  # 1 = anomaly
        else:
            train = values[(labels == TRAIN).to_numpy()]
            classes = R.class_order(cfg, train)
            prep.reference = R.encode(values, classes)
    return prep


def new_outputs(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Outputs for new rows: cluster, components, or anomaly score."""
    task = ProblemType(bundle["task"])
    pipe = bundle["pipeline"]
    if task is P:
        front, est = _split(pipe)
        T = np.asarray(est.transform(front.transform(X)), dtype=float)
        return pd.DataFrame({f"pc{j + 1}": T[:, j] for j in range(T.shape[1])}, index=X.index)
    out = row_outputs(task, pipe, X)
    return out[["cluster"]] if task is C else out[["score"]]


def test_block(prep, model, null_model, rows: np.ndarray) -> dict:
    """Scores of a fitted model on the sealed test rows, against the null fitted on the train
    rows (the whole test set is one group for the per-fold metrics)."""
    task = prep.cfg.task
    X = prep.df.iloc[rows][prep.features]
    frame = row_outputs(task, model, X)
    null = row_outputs(task, null_model, X)
    if task is not P:
        ref = prep.reference[rows] if prep.reference is not None else np.full(len(rows), np.nan)
        frame["y"] = null["y"] = ref
    else:
        null["baseline_error"] = frame["baseline_error"]
    y, p = arrays(task, frame)
    _, p_null = arrays(task, null)
    metrics, primary = task_metrics(prep)
    t = prep.cfg.dataset.time or prep.cfg.dataset.group
    clusters = prep.df[t].iloc[rows].to_numpy() if t else None
    groups = np.zeros(len(rows))
    return {"primary": primary.name} | scores_block(
        prep, y, p, p_null, groups, clusters, metrics, primary
    )
