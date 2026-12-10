"""Tests for ``tools/msvc_runtime.py``, the Windows wheel's repair command and runtime check.

The tool runs only on the Windows wheel job, where ``pefile`` and Visual Studio are present.
Here ``file_version`` is replaced by a reader of planted DLLs whose bytes are their dotted version,
so the tests check which entries of a wheel are taken for the runtime, what they are compared with,
and which verdict comes back. The real PE parsing and the toolset lookup run only on that job.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import zipfile
from types import ModuleType

import pytest

_TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "msvc_runtime.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("msvc_runtime", _TOOL)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


msvc_runtime = _load()

_HASH = "0123456789abcdef0123456789abcdef"
"""A name-mangling hash of delvewheel's length."""

_WHEEL = "pantr-0.7.0-cp312-abi3-win_amd64.whl"


def _planted_version(data: bytes) -> tuple[int, ...]:
    """Read a planted DLL, whose contents are its dotted version.

    Args:
        data (bytes): The planted DLL.

    Returns:
        tuple[int, ...]: The version.
    """
    return tuple(int(field) for field in data.decode().split("."))


def _plant(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    bundled: dict[str, str],
    toolset: dict[str, str],
) -> tuple[pathlib.Path, pathlib.Path]:
    """Write a wheel bundling ``bundled`` and a toolset directory holding ``toolset``.

    Args:
        tmp_path (pathlib.Path): Where to write them.
        monkeypatch (pytest.MonkeyPatch): Replaces the tool's PE reader with ``_planted_version``.
        bundled (dict[str, str]): The wheel's entries and the version each holds.
        toolset (dict[str, str]): The toolset directory's file names and their versions.

    Returns:
        tuple[pathlib.Path, pathlib.Path]: The wheel and the toolset directory.
    """
    monkeypatch.setattr(msvc_runtime, "file_version", _planted_version)
    wheel = tmp_path / _WHEEL
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("pantr/__init__.py", "")
        for entry, version in bundled.items():
            archive.writestr(entry, version)
    crt = tmp_path / "Microsoft.VC143.CRT"
    crt.mkdir()
    for name, version in toolset.items():
        (crt / name).write_text(version)
    return wheel, crt


def test_a_bundled_runtime_as_new_as_the_toolsets_passes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each bundled DLL, its mangled name undone, is compared with the toolset's of that name."""
    wheel, crt = _plant(
        tmp_path,
        monkeypatch,
        {
            f"pantr.libs/msvcp140-{_HASH}.dll": "14.44.35211.0",
            f"pantr.libs/msvcp140_1-{_HASH}.dll": "14.44.35211.0",
        },
        {"msvcp140.dll": "14.44.35211.0", "msvcp140_1.dll": "14.40.33810.0"},
    )
    assert msvc_runtime.check(wheel, crt) == []


def test_a_bundled_runtime_older_than_the_toolsets_fails(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A copy older in any field than the toolset's fails, by its name and both versions."""
    wheel, crt = _plant(
        tmp_path,
        monkeypatch,
        {f"pantr.libs/msvcp140-{_HASH}.dll": "14.44.35211.0"},
        {"msvcp140.dll": "14.44.35211.1"},
    )
    assert msvc_runtime.check(wheel, crt) == [
        f"{_WHEEL}: msvcp140.dll: bundled 14.44.35211.0 is older than the toolset's 14.44.35211.1"
    ]


def test_versions_compare_as_numbers_not_text(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """14.9 is older than 14.10, though it sorts after it as text."""
    wheel, crt = _plant(
        tmp_path,
        monkeypatch,
        {f"pantr.libs/msvcp140-{_HASH}.dll": "14.9.0.0"},
        {"msvcp140.dll": "14.10.0.0"},
    )
    assert len(msvc_runtime.check(wheel, crt)) == 1


def test_an_unmangled_upper_case_name_is_still_the_runtime(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A copy delvewheel did not rename, in another case, is found and compared all the same."""
    wheel, crt = _plant(
        tmp_path,
        monkeypatch,
        {"pantr.libs/MSVCP140.dll": "14.16.27033.0"},
        {"msvcp140.dll": "14.44.35211.0"},
    )
    assert len(msvc_runtime.check(wheel, crt)) == 1


def test_a_wheel_bundling_no_runtime_fails(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another DLL in ``pantr.libs`` is not the runtime, so the check reports none bundled."""
    wheel, crt = _plant(
        tmp_path,
        monkeypatch,
        {f"pantr.libs/concrt140-{_HASH}.dll": "14.44.35211.0"},
        {"msvcp140.dll": "14.44.35211.0"},
    )
    assert msvc_runtime.check(wheel, crt) == [f"{_WHEEL}: the wheel bundles no msvcp140*.dll"]


def test_a_bundled_dll_the_toolset_lacks_fails(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing to compare it with, a bundled DLL cannot pass."""
    wheel, crt = _plant(
        tmp_path,
        monkeypatch,
        {f"pantr.libs/msvcp140_2-{_HASH}.dll": "14.44.35211.0"},
        {"msvcp140.dll": "14.44.35211.0"},
    )
    assert msvc_runtime.check(wheel, crt) == [
        f"{_WHEEL}: msvcp140_2.dll: the toolset redistributes no such DLL to compare with"
    ]


def test_a_platform_pantr_does_not_build_is_refused() -> None:
    """Only the platform tags with a known redistributable architecture are looked up."""
    with pytest.raises(RuntimeError, match="no redistributable architecture for win32"):
        msvc_runtime.wheel_crt_dir(pathlib.Path("pantr-0.7.0-cp312-abi3-win32.whl"))
