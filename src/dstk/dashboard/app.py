"""The dashboard app. Start it with `dstk dashboard config.yaml` (local only).

Streamlit runs this file as a script; the config path comes after `--` on the command line
(`streamlit run app.py -- --config path`) or from the DSTK_CONFIG environment variable.
"""

import argparse
import os
import sys

import streamlit as st

from dstk.dashboard.data import Project
from dstk.dashboard.pages import PAGES


def config_path() -> str:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--config")
    args, _ = ap.parse_known_args(sys.argv[1:])
    path = args.config or os.environ.get("DSTK_CONFIG")
    if not path:
        raise SystemExit("no config: start with `dstk dashboard config.yaml`")
    return path


def run_page(name: str) -> None:
    """Render one page directly (used by tests)."""
    project = Project.load(config_path())
    PAGES[name][1](project)


def main() -> None:
    st.set_page_config(page_title="dstk dashboard", layout="wide")
    project = Project.load(config_path())

    def page(render):
        def show():
            render(project)

        return show

    nav = st.navigation(
        [
            st.Page(page(render), title=title, url_path=key, default=(key == "leaderboard"))
            for key, (title, render) in PAGES.items()
        ]
    )
    nav.run()


if __name__ == "__main__":
    main()
