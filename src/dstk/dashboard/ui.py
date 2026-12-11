"""Shared Streamlit pieces: self-explaining tables and tiles, charts with their data."""

import pandas as pd
import streamlit as st

from dstk.dashboard.data import Project
from dstk.glossary import label, tip

MISSING = "-"
INTEGER = {"trials_at_run", "n_folds", "n_train", "n_valid", "count", "trial", "rows"}


def is_dark() -> bool:
    theme = getattr(getattr(st, "context", None), "theme", None)
    return getattr(theme, "type", None) == "dark"


def _format(col: str, s: pd.Series):
    if col in INTEGER:
        return "{:,.0f}"
    if pd.api.types.is_bool_dtype(s):
        return lambda v: "yes" if v else "no"
    if pd.api.types.is_float_dtype(s):
        return "{:.4g}"
    return None


def styled(df: pd.DataFrame):
    fmt = {c: f for c in df.columns if (f := _format(c, df[c])) is not None}
    return df.style.format(fmt, na_rep=MISSING)


def column_config(columns, extra_help: dict[str, str] | None = None) -> dict:
    """Header label and hover definition for every column (from the glossary)."""
    extra = extra_help or {}
    return {
        c: st.column_config.Column(label(c), help=extra.get(c) or tip(c) or None) for c in columns
    }


def table(df: pd.DataFrame, extra_help: dict[str, str] | None = None, **kw) -> None:
    st.dataframe(
        styled(df), column_config=column_config(df.columns, extra_help), hide_index=True, **kw
    )


def tile(col, key: str, value, fmt: str = "{:.4g}") -> None:
    """A metric tile whose title shows its glossary definition on hover."""
    missing = value is None or (isinstance(value, float) and pd.isna(value))
    col.metric(label(key), MISSING if missing else fmt.format(value), help=tip(key) or None)


def chart(fig, data: pd.DataFrame | None = None, data_label: str = "Data behind this chart"):
    """A chart plus a collapsed table of its numbers, so no value is hover-only."""
    st.plotly_chart(fig, width="stretch", theme=None)
    if data is not None:
        with st.expander(data_label):
            table(data, width="stretch")


def run_label(project: Project, run_id: str) -> str:
    meta = project.store.meta(run_id)
    return f"{meta['label']} · {run_id}"
