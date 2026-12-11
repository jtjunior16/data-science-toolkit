"""The installed package version (kept apart from __init__ to avoid import cycles)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("data-science-toolkit")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "0.0.0"
