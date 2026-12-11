"""The version provider of pantr-mpi's build: one version for pantr and pantr-mpi.

scikit-build-core loads this module through ``[[tool.dynamic-metadata]]`` in this directory's
``pyproject.toml``. It is a build-time helper and is not installed into the wheel.

The version has one source, ``__version__`` in pantr's ``src/pantr/__init__.py``. A build from
pantr's source tree reads it there. A build from pantr-mpi's sdist cannot, because the sdist holds
this directory alone, so it reads the version the sdist recorded in its ``PKG-INFO``. ``PKG-INFO``
being present is the test scikit-build-core itself uses for "built from an sdist".
"""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_INIT_VERSION = re.compile(r'^__version__[^=]*=\s*"(?P<value>[^"]+)"', re.MULTILINE)
_PKG_INFO_VERSION = re.compile(r"^Version:\s*(?P<value>\S+)", re.MULTILINE)


def _read(path: Path, pattern: re.Pattern[str]) -> str:
    """Return the version ``pattern`` finds in the file at ``path``.

    Args:
        path (Path): The file to read.
        pattern (re.Pattern[str]): A pattern with a ``value`` group.

    Returns:
        str: The matched version.

    Raises:
        RuntimeError: If the file holds no match.
    """
    match = pattern.search(path.read_text(encoding="utf-8"))
    if match is None:
        msg = f"no version matching {pattern.pattern!r} in {path}"
        raise RuntimeError(msg)
    return match["value"]


def project_version(project_dir: Path = _HERE) -> str:
    """Return pantr-mpi's version, read from the sdist's PKG-INFO or from pantr's source tree.

    Args:
        project_dir (Path): The directory holding pantr-mpi's ``pyproject.toml``. Defaults to
            this module's directory.

    Returns:
        str: The version.

    Raises:
        RuntimeError: If ``project_dir`` holds no ``PKG-INFO`` and pantr's ``__init__.py`` is not
            two levels above it, or if the file read holds no version.
    """
    pkg_info = project_dir / "PKG-INFO"
    if pkg_info.is_file():
        return _read(pkg_info, _PKG_INFO_VERSION)
    tree_init = project_dir.parent.parent / "src" / "pantr" / "__init__.py"
    if tree_init.is_file():
        return _read(tree_init, _INIT_VERSION)
    msg = (
        f"cannot find pantr-mpi's version: no {pkg_info} (a build from the sdist) and no "
        f"{tree_init} (a build from pantr's source tree)"
    )
    raise RuntimeError(msg)


def dynamic_metadata(settings: Mapping[str, Any], _project: Mapping[str, Any]) -> dict[str, str]:
    """Return the version field, the hook scikit-build-core calls on a dynamic-metadata provider.

    Args:
        settings (Mapping[str, Any]): The provider's entry in ``[[tool.dynamic-metadata]]``,
            less ``provider``: ``field`` alone, naming ``version``.
        _project (Mapping[str, Any]): The ``[project]`` table, unused.

    Returns:
        dict[str, str]: ``{"version": <the version>}``.

    Raises:
        RuntimeError: If ``settings`` names a field other than ``version`` or carries other keys,
            or if no version can be read.
    """
    if dict(settings) != {"field": "version"}:
        msg = f"pantr_mpi_version provides the version alone; got settings {dict(settings)!r}"
        raise RuntimeError(msg)
    return {"version": project_version()}
