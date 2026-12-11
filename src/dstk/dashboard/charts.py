"""Plotly figures for the dashboard. Pure functions: data in, figure out.

Colour follows a fixed role, the same in every view:
- a run (one series): blue. Comparing runs uses the categorical slots in a fixed order
  (blue, orange, aqua, yellow), at most four, assigned by the order the runs were picked.
  Colour follows the run, never its rank.
- references (null model, the diagonal of a perfect model, the luck hurdle, zero): grey.
- magnitude (confusion shares, importance): one blue ramp, light to dark.
- signed values (signal, correlation, SHAP contributions): diverging blue (positive) and red
  (negative) with a grey midpoint at zero.

Palette: the data-viz skill's validated reference instance (its light and dark steps, slots
1-4). Scatter-type charts show at most three series (the all-pairs limit). Marks are thin
(2px lines, 8px markers), gridlines quiet, titles say what the chart shows, every chart has
hover values, and identity is never colour alone: run names sit on the axis or in a legend.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dstk.glossary import label

LIGHT = {
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600"],
    "reference": "#8a8a8a",
    "ramp": ["#f2f7fd", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96"],
    "positive": "#257de0",
    "negative": "#ec4647",
    "neutral": "#efefef",
    "grid": "#e7e7e7",
    "axis": "#c2c2c2",
    "text": "#191919",
    "muted": "#666666",
    "hover_bg": "#ffffff",
    "hover_border": "#c2c2c2",
}
DARK = {
    "series": ["#338ced", "#e76624", "#00a888", "#d28e05"],
    "reference": "#9c9c9c",
    "ramp": ["#1f2633", "#0e3d7e", "#1757ac", "#2370cd", "#519ced", "#9dc8f7"],
    "positive": "#338ced",
    "negative": "#eb6263",
    "neutral": "#383838",
    "grid": "#303030",
    "axis": "#474747",
    "text": "#efefef",
    "muted": "#9c9c9c",
    "hover_bg": "#262626",
    "hover_border": "#474747",
}
MAX_COMPARE = 4
MARGIN = {"l": 64, "r": 24, "t": 72, "b": 48}


def palette(dark: bool = False) -> dict:
    return DARK if dark else LIGHT


def _layout(fig: go.Figure, title: str, p: dict, x_title="", y_title="", height=380):
    fig.update_layout(
        title={"text": title, "x": 0, "xref": "paper", "xanchor": "left", "font": {"size": 15}},
        margin=MARGIN,
        height=height,
        hoverlabel={
            "bgcolor": p["hover_bg"],
            "bordercolor": p["hover_border"],
            "font": {"color": p["text"], "size": 13},
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "title": None},
        font={"color": p["text"]},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    axis = {
        "gridcolor": p["grid"],
        "linecolor": p["axis"],
        "zerolinecolor": p["axis"],
        "tickfont": {"color": p["muted"]},
        "title": {"font": {"color": p["muted"]}},
        "automargin": True,
    }
    fig.update_xaxes(title_text=x_title, showgrid=False, **axis)
    fig.update_yaxes(title_text=y_title, showgrid=True, **axis)
    return fig


def _interval_dots(df: pd.DataFrame, colors: list[str], p: dict) -> list[go.Scatter]:
    """One horizontal dot + 95% interval per row of df (model, value, low, high)."""
    traces = []
    for (_, r), color in zip(df.iterrows(), colors, strict=True):
        traces.append(
            go.Scatter(
                x=[r["value"]],
                y=[r["model"]],
                mode="markers",
                marker={"size": 10, "color": color, "line": {"width": 2, "color": p["hover_bg"]}},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [r["high"] - r["value"]],
                    "arrayminus": [r["value"] - r["low"]],
                    "color": color,
                    "thickness": 2,
                    "width": 0,
                },
                name=r["model"],
                showlegend=False,
                customdata=[[r["low"], r["high"], r.get("extra", "")]],
                hovertemplate=(
                    f"<b>{r['model']}</b><br>{r.get('metric_label', '')} %{{x:.4g}}"
                    "<br>95% interval %{customdata[0]:.4g} to %{customdata[1]:.4g}"
                    "%{customdata[2]}<extra></extra>"
                ),
            )
        )
    return traces


def _reference_vline(fig: go.Figure, x: float, text: str, p: dict) -> None:
    fig.add_vline(x=x, line={"color": p["reference"], "width": 1.5, "dash": "dot"})
    fig.add_annotation(
        x=x,
        y=1,
        yref="paper",
        text=text,
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        font={"color": p["muted"], "size": 12},
    )


# --- leaderboard ------------------------------------------------------------------------------
def leaderboard_chart(board: pd.DataFrame, metric: str, higher_better: bool, dark=False):
    """Each run's primary metric with its 95% interval, best at the top; null model as a line."""
    p = palette(dark)
    df = board.sort_values(metric, ascending=higher_better)  # plotted bottom-up
    plot = pd.DataFrame(
        {
            "model": df["model"],
            "value": df[metric],
            "low": df[f"{metric}_low"],
            "high": df[f"{metric}_high"],
            "metric_label": label(metric),
            "extra": [
                f"<br>skill z {z:.2f} · beats luck: {'yes' if b else 'no'}"
                if pd.notna(z)
                else "<br>null model"
                for z, b in zip(df["skill_z"], df["beats_luck"], strict=True)
            ],
        }
    )
    fig = go.Figure(_interval_dots(plot, [p["series"][0]] * len(plot), p))
    null = board["null"].dropna()
    if len(null):
        _reference_vline(fig, float(null.iloc[0]), "null model", p)
    better = "higher is better" if higher_better else "lower is better"
    title = f"{label(metric)} by run, with 95% intervals ({better})"
    return _layout(fig, title, p, x_title=label(metric), height=max(260, 40 * len(df) + 120))


# --- one run -------------------------------------------------------------------------------------
def fold_chart(folds: pd.DataFrame, metric: str, dark=False):
    p = palette(dark)
    fig = go.Figure(
        go.Scatter(
            x=folds["fold"].astype(str),
            y=folds[metric],
            mode="lines+markers",
            line={"color": p["series"][0], "width": 2},
            marker={"size": 8},
            hovertemplate=f"Fold %{{x}}<br>{label(metric)} %{{y:.4g}}<extra></extra>",
        )
    )
    return _layout(fig, f"{label(metric)} by fold", p, "Fold", label(metric))


def pred_vs_actual(res: pd.DataFrame, dark=False):
    p = palette(dark)
    lo = float(min(res["y"].min(), res["pred"].min()))
    hi = float(max(res["y"].max(), res["pred"].max()))
    fig = go.Figure(
        [
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                name="perfect",
                line={"color": p["reference"], "width": 1.5, "dash": "dot"},
                hoverinfo="skip",
            ),
            go.Scatter(
                x=res["pred"],
                y=res["y"],
                mode="markers",
                name="rows",
                marker={
                    "size": 8,
                    "color": p["series"][0],
                    "opacity": 0.55,
                    "line": {"width": 1, "color": p["hover_bg"]},
                },
                customdata=np.c_[res["row_id"].astype(str), res["fold"].astype(str)],
                hovertemplate=(
                    "Row %{customdata[0]} (fold %{customdata[1]})<br>"
                    "Predicted %{x:.4g}<br>Actual %{y:.4g}<extra></extra>"
                ),
            ),
        ]
    )
    pad = (hi - lo) * 0.04
    fig.update_layout(showlegend=False)
    fig.update_xaxes(range=[lo - pad, hi + pad])
    fig.update_yaxes(range=[lo - pad, hi + pad])  # same range on both: the diagonal is "perfect"
    return _layout(
        fig,
        "Actual against out-of-fold prediction (dotted line: perfect)",
        p,
        "Predicted",
        "Actual",
        height=440,
    )


def residual_hist(res: pd.DataFrame, dark=False):
    p = palette(dark)
    fig = go.Figure(
        go.Histogram(
            x=res["residual"],
            marker={"color": p["series"][0], "line": {"width": 1, "color": p["hover_bg"]}},
            hovertemplate="Residual %{x}<br>Rows %{y}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line={"color": p["reference"], "width": 1.5, "dash": "dot"})
    return _layout(fig, "Residuals (actual minus predicted)", p, "Residual", "Rows")


def reliability_chart(table: pd.DataFrame, multiclass: bool, dark=False):
    """Marker area grows with the bin's rows, so sparse, noisy bins look as light as they are."""
    p = palette(dark)
    counts = table["count"].to_numpy(dtype=float)
    sizes = 8 + 14 * np.sqrt(counts / counts.max()) if len(counts) else []
    fig = go.Figure(
        [
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="perfectly calibrated",
                line={"color": p["reference"], "width": 1.5, "dash": "dot"},
                hoverinfo="skip",
            ),
            go.Scatter(
                x=table["predicted"],
                y=table["observed"],
                mode="lines+markers",
                name="model",
                line={"color": p["series"][0], "width": 2},
                marker={"size": sizes, "line": {"width": 2, "color": p["hover_bg"]}},
                customdata=np.c_[table["count"], table["bin"]],
                hovertemplate=(
                    "Bin %{customdata[1]}<br>Mean predicted %{x:.3f}<br>"
                    "Observed %{y:.3f}<br>Rows %{customdata[0]}<extra></extra>"
                ),
            ),
        ]
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(range=[-0.02, 1.02])
    fig.update_yaxes(range=[-0.02, 1.02])
    what = "confidence vs accuracy" if multiclass else "predicted vs observed"
    return _layout(
        fig,
        f"Calibration: {what} (dot size = rows; dotted = perfect)",
        p,
        "Mean predicted",
        "Observed rate",
        height=420,
    )


def roc_chart(points: pd.DataFrame, auc: float, dark=False):
    p = palette(dark)
    fig = go.Figure(
        [
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line={"color": p["reference"], "width": 1.5, "dash": "dot"},
                hoverinfo="skip",
            ),
            go.Scatter(
                x=points["fpr"],
                y=points["tpr"],
                mode="lines",
                line={"color": p["series"][0], "width": 2, "shape": "hv"},
                customdata=points["threshold"],
                hovertemplate=(
                    "Threshold %{customdata:.3f}<br>False positive rate %{x:.3f}"
                    "<br>True positive rate %{y:.3f}<extra></extra>"
                ),
            ),
        ]
    )
    fig.update_layout(showlegend=False)
    return _layout(
        fig,
        f"ROC curve (AUC {auc:.3f}; dotted line: no skill)",
        p,
        "False positive rate",
        "True positive rate",
        height=420,
    )


def score_distribution(oof: pd.DataFrame, classes: list, dark=False):
    """Binary: P(positive) for rows of each actual class."""
    p = palette(dark)
    fig = go.Figure()
    for i, cls in enumerate(classes):
        rows = oof[oof["y"] == i]
        fig.add_trace(
            go.Histogram(
                x=rows["pred"],
                name=f"actual {cls}",
                opacity=0.7,
                xbins={"start": 0, "end": 1, "size": 0.05},
                marker={"color": p["series"][i], "line": {"width": 1, "color": p["hover_bg"]}},
                hovertemplate=f"Actual {cls}<br>P %{{x}}<br>Rows %{{y}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="overlay")
    return _layout(
        fig,
        f"Predicted probability of {classes[1]}, by actual class",
        p,
        f"P({classes[1]})",
        "Rows",
    )


def confusion_chart(long: pd.DataFrame, dark=False):
    p = palette(dark)
    wide = long.pivot(index="actual_class", columns="predicted_class", values="share")
    counts = long.pivot(index="actual_class", columns="predicted_class", values="count")
    ramp = p["ramp"]
    fig = go.Figure(
        go.Heatmap(
            z=wide.to_numpy(),
            x=list(wide.columns),
            y=list(wide.index),
            customdata=counts.to_numpy(),
            zmin=0,
            zmax=1,
            colorscale=[[i / (len(ramp) - 1), c] for i, c in enumerate(ramp)],
            xgap=2,
            ygap=2,
            colorbar={"title": {"text": "Share"}, "tickformat": ".0%"},
            hovertemplate=(
                "Actual %{y}<br>Predicted %{x}<br>Share of actual %{z:.1%}"
                "<br>Rows %{customdata}<extra></extra>"
            ),
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _layout(
        fig,
        "Confusion: share of each actual class by predicted class",
        p,
        "Predicted class",
        "Actual class",
        height=420,
    )


def metric_time_chart(df: pd.DataFrame, time_col: str, metric: str, dark=False):
    p = palette(dark)
    fig = go.Figure(
        go.Scatter(
            x=df[time_col],
            y=df[metric],
            mode="lines+markers",
            line={"color": p["series"][0], "width": 2},
            marker={"size": 6},
            customdata=df["count"],
            hovertemplate=(
                f"%{{x|%Y-%m-%d}}<br>{label(metric)} %{{y:.4g}}"
                "<br>Rows %{customdata}<extra></extra>"
            ),
        )
    )
    return _layout(fig, f"{label(metric)} by validation date", p, "Date", label(metric))


# --- compare ------------------------------------------------------------------------------------
def compare_dots(long: pd.DataFrame, metric: str, order: list[str], dark=False):
    """One metric for 2-4 runs, each in its slot colour (the order they were picked)."""
    p = palette(dark)
    df = long[long["metric"] == metric].set_index("run").loc[order].reset_index()
    df["metric_label"] = label(metric)
    colors = p["series"][: len(df)]
    fig = go.Figure(_interval_dots(df.iloc[::-1], colors[::-1], p))
    return _layout(
        fig,
        f"{label(metric)} with 95% intervals",
        p,
        label(metric),
        height=max(240, 50 * len(df) + 120),
    )


def compare_folds_chart(df: pd.DataFrame, metric: str, order: list[str], dark=False):
    p = palette(dark)
    fig = go.Figure()
    for i, run in enumerate(order):
        rows = df[df["run"] == run]
        name = rows["model"].iloc[0]
        fig.add_trace(
            go.Scatter(
                x=rows["fold"].astype(str),
                y=rows[metric],
                mode="lines+markers",
                name=name,
                line={"color": p["series"][i], "width": 2},
                marker={"size": 8},
                hovertemplate=f"{name}<br>Fold %{{x}}<br>{label(metric)} %{{y:.4g}}<extra></extra>",
            )
        )
    return _layout(fig, f"{label(metric)} by fold", p, "Fold", label(metric))


def difference_chart(d: dict, name_a: str, name_b: str, dark=False):
    p = palette(dark)
    row = pd.DataFrame(
        [
            {
                "model": f"{name_a} − {name_b}",
                "value": d["difference"],
                "low": d["low"],
                "high": d["high"],
                "metric_label": "Difference",
                "extra": f"<br>{d['rows']} shared rows",
            }
        ]
    )
    fig = go.Figure(_interval_dots(row, [p["series"][0]], p))
    _reference_vline(fig, 0.0, "no difference", p)
    better = "higher" if d["greater_is_better"] else "lower"
    return _layout(
        fig,
        f"{label(d['metric'])}: paired difference with 95% interval ({better} is better)",
        p,
        "Difference",
        height=220,
    )


# --- integrity ----------------------------------------------------------------------------------
def trials_chart(trials: pd.DataFrame, dark=False):
    """Every trial's skill z in order, with the luck hurdle as it rose."""
    p = palette(dark)
    fig = go.Figure(
        [
            go.Scatter(
                x=trials["trial"],
                y=trials["hurdle_z"],
                mode="lines",
                name="luck hurdle",
                line={"color": p["reference"], "width": 2, "shape": "hv", "dash": "dot"},
                hovertemplate="After %{x} trials<br>Hurdle z %{y:.2f}<extra></extra>",
            ),
            go.Scatter(
                x=trials["trial"],
                y=trials["z"],
                mode="markers",
                name="skill z",
                marker={
                    "size": 9,
                    "color": p["series"][0],
                    "line": {"width": 2, "color": p["hover_bg"]},
                },
                customdata=np.c_[trials["model"], trials["run"]],
                hovertemplate=(
                    "Trial %{x}: %{customdata[0]}<br>Skill z %{y:.2f}"
                    "<br>%{customdata[1]}<extra></extra>"
                ),
            ),
        ]
    )
    return _layout(fig, "Skill z of every trial, and the luck hurdle after each", p, "Trial", "z")


# --- features and explanations ------------------------------------------------------------------
def _diverging(p: dict) -> list:
    return [[0, p["negative"]], [0.5, p["neutral"]], [1, p["positive"]]]


def importance_bars(
    df: pd.DataFrame,
    value: str,
    title: str,
    error: str | None = None,
    signed: bool = False,
    top: int = 20,
    dark=False,
):
    """Horizontal bars, biggest at the top. Signed values: blue positive, red negative."""
    p = palette(dark)
    d = df.head(top).iloc[::-1]
    vals = d[value].to_numpy(dtype=float)
    colors = (
        [p["positive"] if v >= 0 else p["negative"] for v in np.nan_to_num(vals)]
        if signed
        else p["series"][0]
    )
    err = (
        {
            "type": "data",
            "array": d[error].fillna(0).to_numpy(),
            "color": p["muted"],
            "thickness": 1.5,
            "width": 0,
        }
        if error
        else None
    )
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=d["feature"],
            orientation="h",
            marker={"color": colors},
            error_x=err,
            hovertemplate=(
                f"%{{y}}<br>{label(value)} %{{x:.4g}}"
                + (f"<br>{label(error)} %{{error_x.array:.3g}}" if error else "")
                + "<extra></extra>"
            ),
        )
    )
    fig.update_layout(bargap=0.25)
    fig.add_vline(x=0, line={"color": p["axis"], "width": 1})
    return _layout(fig, title, p, label(value), height=max(260, 24 * len(d) + 130))


def signal_heatmap(
    long: pd.DataFrame, column: str, features: list[str], signed: bool, title: str, dark=False
):
    """Features (rows) by fold or period (columns)."""
    p = palette(dark)
    wide = long.pivot(index="feature", columns=column, values="signal").reindex(features)
    z = wide.to_numpy(dtype=float)
    if signed:
        lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
        scale, zmin, zmax = _diverging(p), -lim, lim
    else:
        ramp = p["ramp"]
        scale = [[i / (len(ramp) - 1), c] for i, c in enumerate(ramp)]
        zmin, zmax = 0.0, float(np.nanmax(z)) if np.isfinite(z).any() else 1.0
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[str(c) for c in wide.columns],
            y=list(wide.index),
            colorscale=scale,
            zmin=zmin,
            zmax=zmax,
            xgap=2,
            ygap=2,
            colorbar={"title": {"text": "Signal"}},
            hovertemplate=f"%{{y}}<br>{label(column)} %{{x}}<br>Signal %{{z:.3f}}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _layout(fig, title, p, label(column), height=max(260, 22 * len(features) + 140))


def period_lines(long: pd.DataFrame, features: list[str], dark=False):
    p = palette(dark)
    fig = go.Figure()
    for i, f in enumerate(features[:MAX_COMPARE]):
        d = long[long["feature"] == f]
        fig.add_trace(
            go.Scatter(
                x=d["period"],
                y=d["signal"],
                mode="lines+markers",
                name=f,
                line={"color": p["series"][i], "width": 2},
                marker={"size": 8},
                hovertemplate=f"{f}<br>%{{x}}<br>Signal %{{y:.3f}}<extra></extra>",
            )
        )
    fig.add_hline(y=0, line={"color": p["reference"], "width": 1.5, "dash": "dot"})
    return _layout(fig, "Signal by period (dotted: none)", p, "Period", "Signal")


def correlation_heatmap(long: pd.DataFrame, dark=False):
    p = palette(dark)
    feats = list(dict.fromkeys(long["feature_a"]))
    wide = long.pivot(index="feature_a", columns="feature_b", values="correlation")
    wide = wide.reindex(index=feats, columns=feats)
    fig = go.Figure(
        go.Heatmap(
            z=wide.to_numpy(dtype=float),
            x=feats,
            y=feats,
            colorscale=_diverging(p),
            zmin=-1,
            zmax=1,
            xgap=1,
            ygap=1,
            colorbar={"title": {"text": "Spearman"}},
            hovertemplate="%{y} / %{x}<br>Spearman %{z:.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(tickangle=-45)
    return _layout(
        fig, "Rank correlation between numeric features", p, height=max(360, 18 * len(feats) + 200)
    )


def dependence_chart(
    values: pd.Series, feature_values: pd.Series, feature: str, units: str, dark=False
):
    """SHAP value of one feature against its value: how the feature moves predictions."""
    p = palette(dark)
    numeric = pd.api.types.is_numeric_dtype(feature_values)
    x = feature_values if numeric else feature_values.astype(str)
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=values,
            mode="markers",
            marker={
                "size": 8,
                "color": p["series"][0],
                "opacity": 0.6,
                "line": {"width": 1, "color": p["hover_bg"]},
            },
            hovertemplate=f"{feature} %{{x}}<br>SHAP %{{y:.4g}}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line={"color": p["reference"], "width": 1.5, "dash": "dot"})
    if not numeric:
        fig.update_xaxes(type="category")
    return _layout(
        fig, f"How {feature} moves the prediction (SHAP, {units})", p, feature, "SHAP value"
    )


def contributions_chart(rows: pd.DataFrame, base: float, prediction: float, units: str, dark=False):
    """One row's SHAP contributions: blue pushes the prediction up, red pushes it down."""
    p = palette(dark)
    d = rows.iloc[::-1]
    colors = [p["positive"] if v >= 0 else p["negative"] for v in d["contribution"]]
    names = [
        f"{f} = {v}" if v else f for f, v in zip(d["feature"], d["feature_value"], strict=True)
    ]
    fig = go.Figure(
        go.Bar(
            x=d["contribution"],
            y=names,
            orientation="h",
            marker={"color": colors},
            hovertemplate="%{y}<br>Contribution %{x:+.4g}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line={"color": p["axis"], "width": 1})
    fig.update_layout(bargap=0.25)
    title = f"This row: average {base:.3g} + contributions = prediction {prediction:.3g}"
    return _layout(fig, title, p, f"Contribution ({units})", height=max(260, 26 * len(d) + 130))


# --- ranking ------------------------------------------------------------------------------------
def ic_chart(df: pd.DataFrame, group_col: str, dark=False):
    """IC of every group: blue above zero, red below."""
    p = palette(dark)
    colors = [p["positive"] if v >= 0 else p["negative"] for v in df["ic"].fillna(0)]
    fig = go.Figure(
        go.Bar(
            x=df[group_col],
            y=df["ic"],
            marker={"color": colors},
            hovertemplate=f"%{{x}}<br>{label('ic')} %{{y:.3f}}<extra></extra>",
        )
    )
    mean = float(df["ic"].mean())
    fig.add_hline(y=mean, line={"color": p["reference"], "width": 1.5, "dash": "dot"})
    fig.update_layout(bargap=0.15)
    title = f"{label('ic')} in each {label(group_col).lower()} (dotted line: mean {mean:.3f})"
    return _layout(fig, title, p, label(group_col), label("ic"))


def bucket_chart(df: pd.DataFrame, dark=False):
    """Mean outcome by score bucket: rising bars mean the ranking sorts outcomes."""
    p = palette(dark)
    n = int(df["bucket"].max())
    ramp = p["ramp"][1:]
    colors = [ramp[min(int(i * (len(ramp) - 1) / max(n - 1, 1)), len(ramp) - 1)] for i in range(n)]
    fig = go.Figure(
        go.Bar(
            x=df["bucket"].astype(str),
            y=df["mean_outcome"],
            marker={"color": colors},
            customdata=df["count"],
            hovertemplate=(
                "Bucket %{x}<br>Mean outcome %{y:.4g}<br>Rows %{customdata}<extra></extra>"
            ),
        )
    )
    fig.update_layout(bargap=0.25)
    return _layout(
        fig,
        f"Mean outcome by score bucket within each group (1 = lowest of {n})",
        p,
        "Score bucket",
        "Mean outcome",
    )


# --- quantile -----------------------------------------------------------------------------------
def quantile_calibration_chart(table: pd.DataFrame, dark=False):
    """Observed share at or below each predicted quantile against the level (ideal: equal)."""
    p = palette(dark)
    fig = go.Figure(
        [
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="perfectly calibrated",
                line={"color": p["reference"], "width": 1.5, "dash": "dot"},
                hoverinfo="skip",
            ),
            go.Scatter(
                x=table["level"],
                y=table["observed"],
                mode="lines+markers",
                name="model",
                line={"color": p["series"][0], "width": 2},
                marker={"size": 10, "line": {"width": 2, "color": p["hover_bg"]}},
                customdata=table["count"],
                hovertemplate=(
                    "Level %{x:.3g}<br>Outcomes at or below: %{y:.1%}"
                    "<br>Rows %{customdata}<extra></extra>"
                ),
            ),
        ]
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(range=[-0.02, 1.02], tickformat=".0%")
    fig.update_yaxes(range=[-0.02, 1.02], tickformat=".0%")
    return _layout(
        fig,
        "Quantile calibration: share of outcomes below each predicted level (dotted = perfect)",
        p,
        "Quantile level",
        "Outcomes at or below",
        height=420,
    )


def interval_chart(rows: pd.DataFrame, nominal: float, middle: str, dark=False):
    """Every row's prediction interval (band) and middle prediction (line), rows sorted by
    the middle prediction; outcomes as dots, those outside the interval highlighted."""
    p = palette(dark)
    band = "rgba(132, 185, 243, 0.45)" if not dark else "rgba(35, 112, 205, 0.35)"  # ramp blue
    inside = rows[rows["where"] == "inside"]
    outside = rows[rows["where"] != "inside"]
    hover = (
        "Row %{customdata[0]} (fold %{customdata[1]})<br>Actual %{y:.4g}<br>"
        "Interval %{customdata[2]:.4g} to %{customdata[3]:.4g}<br>%{customdata[4]}<extra></extra>"
    )

    def custom(df):
        where = np.where(df["where"] == "inside", "inside the interval", "outside: " + df["where"])
        return np.c_[
            df["row_id"].astype(str),
            df["fold"].astype(str),
            df["interval_low"],
            df["interval_high"],
            where,
        ]

    fig = go.Figure(
        [
            go.Scatter(
                x=rows["order"],
                y=rows["interval_high"],
                mode="lines",
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
            ),
            go.Scatter(
                x=rows["order"],
                y=rows["interval_low"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=band,
                name=f"{nominal:.0%} interval",
                hoverinfo="skip",
            ),
            go.Scatter(
                x=rows["order"],
                y=rows["middle"],
                mode="lines",
                name=f"{middle} prediction",
                line={"color": p["series"][0], "width": 2},
                hoverinfo="skip",
            ),
            go.Scatter(
                x=inside["order"],
                y=inside["y"],
                mode="markers",
                name="actual, inside",
                marker={"size": 6, "color": p["reference"], "opacity": 0.7},
                customdata=custom(inside),
                hovertemplate=hover,
            ),
            go.Scatter(
                x=outside["order"],
                y=outside["y"],
                mode="markers",
                name="actual, outside",
                marker={
                    "size": 8,
                    "color": p["series"][1],
                    "line": {"width": 1, "color": p["hover_bg"]},
                },
                customdata=custom(outside),
                hovertemplate=hover,
            ),
        ]
    )
    share = float((rows["where"] == "inside").mean()) if len(rows) else float("nan")
    fig.update_layout(legend={"traceorder": "normal"})
    fig.update_xaxes(zeroline=False)
    return _layout(
        fig,
        f"Prediction intervals, rows sorted by prediction ({share:.1%} of outcomes inside; "
        f"aim {nominal:.0%})",
        p,
        f"Rows, by {middle} prediction",
        "Target",
        height=440,
    )


# --- multi-label --------------------------------------------------------------------------------
def label_chart(df: pd.DataFrame, dark=False):
    """Each label's ROC AUC (bars) against the no-skill 0.5 line, labels in config order."""
    p = palette(dark)
    fig = go.Figure(
        go.Bar(
            x=df["label"],
            y=df["roc_auc"],
            marker={"color": p["series"][0]},
            customdata=np.c_[df["prevalence"], df["pr_auc"], df["log_loss"]],
            hovertemplate=(
                "%{x}<br>ROC AUC %{y:.3f}<br>Prevalence %{customdata[0]:.1%}"
                "<br>PR AUC %{customdata[1]:.3f}<br>Log loss %{customdata[2]:.3f}<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0.5, line={"color": p["reference"], "width": 1.5, "dash": "dot"})
    fig.update_layout(bargap=0.35)
    fig.update_yaxes(range=[0, 1.02])
    return _layout(fig, "ROC AUC for each label (dotted line: no skill)", p, "Label", "ROC AUC")


# --- survival -----------------------------------------------------------------------------------
def survival_calibration_chart(table: pd.DataFrame, dark=False):
    """Mean predicted survival (line) against the observed Kaplan-Meier survival (dots)."""
    p = palette(dark)
    fig = go.Figure(
        [
            go.Scatter(
                x=table["time"],
                y=table["observed"],
                mode="lines+markers",
                name="observed (Kaplan-Meier)",
                line={"color": p["reference"], "width": 2, "dash": "dot"},
                marker={"size": 8, "color": p["reference"]},
                hovertemplate="Time %{x:.4g}<br>Observed %{y:.1%}<extra></extra>",
            ),
            go.Scatter(
                x=table["time"],
                y=table["predicted"],
                mode="lines+markers",
                name="mean predicted",
                line={"color": p["series"][0], "width": 2},
                marker={"size": 8, "line": {"width": 2, "color": p["hover_bg"]}},
                hovertemplate="Time %{x:.4g}<br>Mean predicted %{y:.1%}<extra></extra>",
            ),
        ]
    )
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
    fig.update_layout(legend={"traceorder": "normal"})
    return _layout(
        fig,
        "Calibration: mean predicted survival against observed (dotted)",
        p,
        "Time",
        "Share with no event yet",
        height=400,
    )


def risk_group_chart(long: pd.DataFrame, dark=False):
    """Observed survival of each third of predicted risk: well-separated curves, in order,
    mean the model sorts rows by risk."""
    p = palette(dark)
    traces = []
    for g, color in zip(dict.fromkeys(long["group"]), p["series"][:3], strict=False):  # noqa: B905
        part = long[long["group"] == g]
        traces.append(
            go.Scatter(
                x=part["time"],
                y=part["survival"],
                mode="lines",
                line={"color": color, "width": 2, "shape": "hv"},
                name=f"{g} ({int(part['count'].iloc[0])} rows)",
                hovertemplate=f"{g}<br>Time %{{x:.4g}}<br>Observed %{{y:.1%}}<extra></extra>",
            )
        )
    fig = go.Figure(traces)
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
    fig.update_layout(legend={"traceorder": "normal"})
    return _layout(
        fig,
        "Observed survival by predicted risk group (thirds of the out-of-fold risk)",
        p,
        "Time",
        "Share with no event yet",
        height=400,
    )


# --- forecasting --------------------------------------------------------------------------------
def forecast_chart(rows: pd.DataFrame, title_series: str, dark=False):
    """Actual values (grey) and the out-of-fold forecasts made h steps earlier (blue)."""
    p = palette(dark)
    custom = np.c_[rows["row_id"].astype(str), rows["fold"].astype(str)]
    fig = go.Figure(
        [
            go.Scatter(
                x=rows["target_time"],
                y=rows["y"],
                mode="lines",
                name="actual",
                line={"color": p["reference"], "width": 2},
                hovertemplate="%{x|%Y-%m-%d}<br>Actual %{y:.4g}<extra></extra>",
            ),
            go.Scatter(
                x=rows["target_time"],
                y=rows["pred"],
                mode="lines+markers",
                name="forecast",
                line={"color": p["series"][0], "width": 2},
                marker={"size": 5},
                customdata=custom,
                hovertemplate=(
                    "%{x|%Y-%m-%d}<br>Forecast %{y:.4g}<br>Row %{customdata[0]} "
                    "(fold %{customdata[1]})<extra></extra>"
                ),
            ),
        ]
    )
    fig.update_layout(legend={"traceorder": "normal"})
    return _layout(
        fig,
        f"Out-of-fold forecasts against actual values: {title_series}",
        p,
        "Target time",
        "Value",
        height=400,
    )


def series_error_chart(df: pd.DataFrame, group_col: str, dark=False):
    """Mean absolute error of each series (bars, largest first)."""
    p = palette(dark)
    fig = go.Figure(
        go.Bar(
            x=df[group_col].astype(str),
            y=df["mae"],
            marker={"color": p["series"][0]},
            customdata=df["count"],
            hovertemplate="%{x}<br>MAE %{y:.4g}<br>Forecasts %{customdata}<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.3)
    return _layout(fig, "Forecast error by series (MAE)", p, label(group_col), "MAE")


# --- unsupervised -------------------------------------------------------------------------------
_SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "star", "cross", "hexagon"]


def embedding_chart(emb: pd.DataFrame, color: str | None, title: str, dark=False):
    """Training rows on their first two principal components. color: a categorical column
    (cluster, reference; four colours, then shapes) or `score` (one blue ramp)."""
    p = palette(dark)
    hover = "Row %{customdata}<br>x %{x:.3g}, y %{y:.3g}"
    if color == "score":
        fig = go.Figure(
            go.Scatter(
                x=emb["map_x"],
                y=emb["map_y"],
                mode="markers",
                marker={
                    "size": 8,
                    "color": emb["score"],
                    "colorscale": [[i / (len(p["ramp"]) - 1), c] for i, c in enumerate(p["ramp"])],
                    "colorbar": {"title": {"text": "Score"}},
                    "line": {"width": 1, "color": p["hover_bg"]},
                },
                customdata=emb["row_id"],
                hovertemplate=hover + "<br>Score %{marker.color:.3g}<extra></extra>",
                showlegend=False,
            )
        )
    else:
        traces = []
        groups = sorted(emb[color].astype(str).unique()) if color else ["rows"]
        for i, g in enumerate(groups):
            part = emb if not color else emb[emb[color].astype(str) == g]
            traces.append(
                go.Scatter(
                    x=part["map_x"],
                    y=part["map_y"],
                    mode="markers",
                    name=f"{label(color) if color else ''} {g}".strip(),
                    marker={
                        "size": 8,
                        "color": p["series"][i % 4],
                        "symbol": _SYMBOLS[(i // 4) % len(_SYMBOLS)],
                        "opacity": 0.8,
                        "line": {"width": 1, "color": p["hover_bg"]},
                    },
                    customdata=part["row_id"],
                    hovertemplate=hover + f"<br>{g}<extra></extra>",
                )
            )
        fig = go.Figure(traces)
    return _layout(fig, title, p, "Component 1", "Component 2", height=420)


def cluster_size_chart(df: pd.DataFrame, dark=False):
    p = palette(dark)
    fig = go.Figure(
        go.Bar(
            x=df["cluster"],
            y=df["count"],
            marker={"color": p["series"][0]},
            hovertemplate="Cluster %{x}<br>Rows %{y}<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.3)
    return _layout(fig, "Rows per cluster (final model, training rows)", p, "Cluster", "Rows")


def explained_chart(df: pd.DataFrame, dark=False):
    p = palette(dark)
    fig = go.Figure(
        go.Bar(
            x=df["component"],
            y=df["share"],
            marker={"color": p["series"][0]},
            hovertemplate="%{x}<br>Share of variance %{y:.1%}<extra></extra>",
        )
    )
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(bargap=0.3)
    return _layout(fig, "Share of variance each kept component explains", p, "Component", "Share")


def loadings_chart(load: pd.DataFrame, dark=False):
    """How much each feature weighs in each component (diverging: sign matters)."""
    p = palette(dark)
    feats = [c for c in load.columns if c != "component"]
    z = load[feats].to_numpy(dtype=float)
    top = float(np.abs(z).max()) or 1.0
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=feats,
            y=load["component"],
            colorscale=_diverging(p),
            zmin=-top,
            zmax=top,
            xgap=1,
            ygap=1,
            colorbar={"title": {"text": "Loading"}},
            hovertemplate="%{y} / %{x}<br>Loading %{z:.2f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(tickangle=-45)
    return _layout(fig, "Loadings: each feature's weight in each component", p, height=360)


def anomaly_score_chart(df: pd.DataFrame, dark=False):
    """Out-of-fold anomaly scores; split by the reference labels when there are any."""
    p = palette(dark)
    lo, hi = float(df["score"].min()), float(df["score"].max())
    bins = {"start": lo, "end": hi, "size": (hi - lo) / 40 or 1.0}  # shared by both groups
    if "reference" in df.columns:
        traces = [
            go.Histogram(
                x=df.loc[df["reference"] == name, "score"],
                xbins=bins,
                name=name,
                marker={"color": color, "line": {"width": 1, "color": p["hover_bg"]}},
                opacity=0.75,
                hovertemplate=f"{name}<br>Score %{{x}}<br>Rows %{{y}}<extra></extra>",
            )
            for name, color in (("normal", p["series"][0]), ("anomaly", p["series"][1]))
        ]
        fig = go.Figure(traces)
        fig.update_layout(barmode="overlay")
    else:
        fig = go.Figure(
            go.Histogram(
                x=df["score"],
                xbins=bins,
                marker={"color": p["series"][0], "line": {"width": 1, "color": p["hover_bg"]}},
                hovertemplate="Score %{x}<br>Rows %{y}<extra></extra>",
            )
        )
    fig.update_yaxes(type="log")  # a few anomalies next to many normal rows: both readable
    title = "Out-of-fold anomaly scores (higher = more unusual; rows on a log scale)"
    return _layout(fig, title, p, "Score", "Rows")
