"""A larger hyperparameter search with Optuna, kept honest.

Built-in tuning (`tune: true`) searches a small grid inside every fold. When a project wants a
bigger search, this is the pattern: every Optuna trial is scored by cross-validation AND saved
as a run, so the trials ledger counts the whole search and the luck hurdle rises with it. The
best of many trials is optimistic by construction; `dstk runs` shows whether it still beats
luck, and the sealed test set (`dstk test`, once) gives the unbiased number.

Run (needs the `tune` extra):
    uv run python examples/optuna_search.py demo/diabetes.yaml --trials 30
"""

import argparse

import optuna

from dstk import load_config
from dstk.config import ModelEntry
from dstk.metrics import hurdle_z, primary_metric
from dstk.run import prepare, run_one
from dstk.store import RunStore


def search_space(trial: optuna.Trial) -> dict:
    """Gradient-boosting settings to search (scikit-learn's hist_gb: no extra library)."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 4, 63, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100, log=True),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
    }


def main(argv: list[str] | None = None) -> optuna.Study:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--trials", type=int, default=30)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    # A search writes one run per trial: keep them light (no SHAP, no saved model).
    cfg.explain.shap = "off"
    cfg.explain.permutation = False
    cfg.run.save_model = False
    prep = prepare(cfg)  # data, features and folds once for the whole search
    store = RunStore.for_config(cfg)
    metric = primary_metric(cfg.task, cfg.run.metric)

    def objective(trial: optuna.Trial) -> float:
        entry = ModelEntry(
            model="hist_gb", name=f"hgb_optuna_{trial.number}", params=search_space(trial)
        )
        result = run_one(prep, entry, store)  # saved, and counted as a trial
        trial.set_user_attr("run", result.run_id)
        return result.metrics["scores"][metric.name]["value"]

    direction = "maximize" if metric.greater_is_better else "minimize"
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction=direction, sampler=sampler)
    study.optimize(objective, n_trials=args.trials)

    n = store.n_trials()
    print(f"best {metric.name} {study.best_value:.4g} in run {study.best_trial.user_attrs['run']}")
    print(f"  params: {study.best_params}")
    print(
        f"  {n} trials in the ledger: a run now needs skill z > {hurdle_z(n):.2f} to beat "
        "luck (see `dstk runs` or the dashboard's Integrity page)"
    )
    return study


if __name__ == "__main__":
    main()
