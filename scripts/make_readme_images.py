"""Render the README's dashboard charts from fast demo runs.

    uv run --with "kaleido>=1" python scripts/make_readme_images.py

Runs each demo in a temporary folder (100 bootstrap samples, no SHAP) and writes PNGs of the
dashboard's own charts to docs/images/.
"""

import tempfile
from pathlib import Path

import yaml

from dstk.config import load_config
from dstk.dashboard import charts
from dstk.dashboard import data as d
from dstk.metrics import METRICS
from dstk.run import run_models
from dstk.template import new_project

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"


def project(root: Path, task: str, models: list | None = None) -> d.Project:
    new_project(root, task, demo=True)
    path = root / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["run"] = {"bootstrap": 100}
    cfg["explain"] = {"shap": "off", "repeats": 1}
    if models:
        cfg["models"] = models
    path.write_text(yaml.safe_dump(cfg))
    run_models(load_config(path))
    return d.Project.load(path)


def save(fig, name: str, width: int = 900) -> None:
    fig.write_image(OUT / f"{name}.png", width=width, scale=1)
    print("wrote", name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        reg = project(base / "regression", "regression")
        board = d.leaderboard(reg)
        metric = reg.primary
        save(
            charts.leaderboard_chart(board, metric, METRICS[metric].greater_is_better),
            "leaderboard",
        )
        best = d.run_detail(reg, board["run"].iloc[0])
        save(charts.pred_vs_actual(d.residuals(best.oof)), "pred_vs_actual", 600)

        q = project(base / "quantile", "quantile", ["marginal", "ridge"])
        det = d.run_detail(q, d.leaderboard(q)["run"].iloc[0])
        qm = det.metrics["quantile"]
        save(
            charts.interval_chart(d.interval_rows(det.oof, qm["levels"]), qm["nominal"], "q50"),
            "intervals",
        )

        s = project(base / "survival", "survival", ["kaplan_meier", "cox"])
        sb = d.leaderboard(s)
        det = d.run_detail(s, sb[sb["model"] == "cox"]["run"].iloc[0])
        save(charts.risk_group_chart(d.risk_groups(det.oof)), "survival_risk_groups", 700)

        f = project(base / "forecast", "forecast", ["naive", "hist_gb"])
        fb = d.leaderboard(f)
        det = d.run_detail(f, fb[fb["model"] == "hist_gb"]["run"].iloc[0])
        save(charts.forecast_chart(d.forecast_series(det.oof, "store", "s0"), "s0"), "forecast")


if __name__ == "__main__":
    main()
