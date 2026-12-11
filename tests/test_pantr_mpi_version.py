"""Tests for pantr-mpi's build-time version provider, ``bindings/mpi/pantr_mpi_version.py``."""

import importlib.util
import shutil
from pathlib import Path
from types import ModuleType

import pytest

import pantr

_ROOT = Path(__file__).resolve().parents[1]
_PROVIDER = _ROOT / "bindings" / "mpi" / "pantr_mpi_version.py"


def _load(path: Path) -> ModuleType:
    """Import the provider module at ``path`` under a private name.

    Args:
        path (Path): The provider file.

    Returns:
        ModuleType: The imported module.
    """
    spec = importlib.util.spec_from_file_location(f"_provider_{abs(hash(path))}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def provider() -> ModuleType:
    """Return the provider module of this source tree, skipping outside one."""
    if not _PROVIDER.is_file():
        pytest.skip("not run from a source tree")
    return _load(_PROVIDER)


def test_tree_build_reads_pantr_version(provider: ModuleType) -> None:
    """A tree build reports pantr's own ``__version__`` through the scikit-build-core hook."""
    assert provider.dynamic_metadata({"field": "version"}, {}) == {"version": pantr.__version__}


def test_sdist_build_reads_pkg_info(provider: ModuleType, tmp_path: Path) -> None:
    """A directory holding PKG-INFO (an unpacked sdist) reads the version recorded there."""
    (tmp_path / "PKG-INFO").write_text("Metadata-Version: 2.4\nName: pantr-mpi\nVersion: 9.8.7\n")
    assert provider.project_version(tmp_path) == "9.8.7"


def test_sdist_copy_of_the_module_reads_its_own_pkg_info(tmp_path: Path) -> None:
    """The module's default directory is its own, so an sdist's copy reads the sdist's PKG-INFO."""
    if not _PROVIDER.is_file():
        pytest.skip("not run from a source tree")
    shutil.copy(_PROVIDER, tmp_path / "pantr_mpi_version.py")
    (tmp_path / "PKG-INFO").write_text("Version: 1.2.3\n")
    copy = _load(tmp_path / "pantr_mpi_version.py")
    assert copy.dynamic_metadata({"field": "version"}, {}) == {"version": "1.2.3"}


def test_no_source_refuses(provider: ModuleType, tmp_path: Path) -> None:
    """With neither PKG-INFO nor pantr's tree, the provider raises rather than guess."""
    with pytest.raises(RuntimeError, match="cannot find pantr-mpi's version"):
        provider.project_version(tmp_path)


def test_pkg_info_without_version_refuses(provider: ModuleType, tmp_path: Path) -> None:
    """A PKG-INFO holding no Version line raises, naming the file."""
    (tmp_path / "PKG-INFO").write_text("Name: pantr-mpi\n")
    with pytest.raises(RuntimeError, match="no version matching"):
        provider.project_version(tmp_path)


@pytest.mark.parametrize(
    "settings",
    [{"field": "description"}, {"field": "version", "input": "x"}, {}],
    ids=["other-field", "extra-key", "no-field"],
)
def test_settings_other_than_version_refuse(provider: ModuleType, settings: dict[str, str]) -> None:
    """The provider serves the version field alone and refuses any other configuration."""
    with pytest.raises(RuntimeError, match="provides the version alone"):
        provider.dynamic_metadata(settings, {})
