"""Optional dependencies: import lazily, fail with an install hint."""

import importlib
from types import ModuleType


def require(module: str, extra: str) -> ModuleType:
    """Import `module`, or explain which extra installs it."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(
            f"{module} is needed for this feature. Install it with the `{extra}` extra: "
            f'uv add "data-science-toolkit[{extra}] @ git+https://github.com/'
            f'jtjunior16/data-science-toolkit"'
        ) from e
