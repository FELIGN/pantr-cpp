"""Tests for ``tools/msvc_runtime.py``, the Windows wheel's repair command and runtime check.

The tool runs only on the Windows wheel job, where ``pefile`` and Visual Studio are present.
Here ``file_version`` is replaced by a reader of planted DLLs whose bytes are their dotted version,
so the tests check which entries of a wheel are taken for the runtime, what they are compared with,
and which verdict comes back. The real PE parsing and the toolset lookup run only on that job.
"""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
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
    (problem,) = msvc_runtime.check(wheel, crt)
    assert "bundled 14.16.27033.0 is older than the toolset's 14.44.35211.0" in problem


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


def _plant_visual_studio(root: pathlib.Path, crt_dirs: list[str]) -> pathlib.Path:
    """Plant the parts of a Visual Studio installation the tool reads.

    Args:
        root (pathlib.Path): The installation path vswhere is made to print.
        crt_dirs (list[str]): The ``Microsoft.VC*.CRT`` directories to create under ``x64``.

    Returns:
        pathlib.Path: The redistributable's ``x64`` directory.
    """
    build = root / "VC" / "Auxiliary" / "Build"
    build.mkdir(parents=True)
    (build / "Microsoft.VCToolsVersion.default.txt").write_text("14.44.35207\n")
    (build / "Microsoft.VCRedistVersion.default.txt").write_text("14.44.35112\n")
    x64 = root / "VC" / "Redist" / "MSVC" / "14.44.35112" / "x64"
    for name in crt_dirs:
        (x64 / name).mkdir(parents=True)
    return x64


def _stub_vswhere(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, printed: str
) -> list[list[str]]:
    """Make ``subprocess.run`` answer as vswhere printing ``printed``, recording each command.

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the replacement.
        tmp_path (pathlib.Path): Stands in for ``PROGRAMFILES(X86)``.
        printed (str): What the stub vswhere prints.

    Returns:
        list[list[str]]: The commands run, in order.
    """
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=printed)

    monkeypatch.setenv("PROGRAMFILES(X86)", str(tmp_path))
    monkeypatch.setattr(msvc_runtime.subprocess, "run", run)
    return calls


def test_the_toolset_runtime_is_the_default_redistributable_of_the_latest_install(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The install vswhere names, and its default redistributable version, give the directory."""
    install = tmp_path / "VS"
    x64 = _plant_visual_studio(install, ["Microsoft.VC143.CRT", "Microsoft.VC143.OpenMP"])
    calls = _stub_vswhere(monkeypatch, tmp_path, f"{install}\r\n")
    assert msvc_runtime.toolset_crt_dir("x64") == x64 / "Microsoft.VC143.CRT"
    assert "build tools 14.44.35207, redistributable 14.44.35112" in capsys.readouterr().out
    (command,) = calls
    assert pathlib.Path(command[0]).parts[-3:] == (
        "Microsoft Visual Studio",
        "Installer",
        "vswhere.exe",
    )
    assert command[command.index("-requires") + 1] == msvc_runtime.VC_TOOLS
    assert "-latest" in command


@pytest.mark.parametrize(
    ("printed", "crt_dirs", "message"),
    [
        pytest.param("", [], "no Visual Studio installation", id="no-install"),
        pytest.param(None, [], "expected one", id="no-crt-dir"),
        pytest.param(
            None, ["Microsoft.VC142.CRT", "Microsoft.VC143.CRT"], "expected one", id="two"
        ),
    ],
)
def test_an_ambiguous_or_missing_toolset_is_refused(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    printed: str | None,
    crt_dirs: list[str],
    message: str,
) -> None:
    """No installation, or not exactly one runtime directory, raises rather than guessing."""
    install = tmp_path / "VS"
    _plant_visual_studio(install, crt_dirs)
    _stub_vswhere(monkeypatch, tmp_path, str(install) if printed is None else printed)
    with pytest.raises(RuntimeError, match=message):
        msvc_runtime.toolset_crt_dir("x64")


def test_repair_puts_the_toolset_runtime_first_then_checks_the_repaired_wheel(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``repair`` runs delvewheel with ``--add-path`` the toolset's directory, then the check."""
    wheel, crt = _plant(
        tmp_path,
        monkeypatch,
        {f"pantr.libs/msvcp140-{_HASH}.dll": "14.40.0.0"},
        {"msvcp140.dll": "14.44.35211.0"},
    )
    dest = tmp_path / "repaired"
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        dest.mkdir()
        (dest / wheel.name).write_bytes(wheel.read_bytes())
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(msvc_runtime.subprocess, "run", run)
    monkeypatch.setattr(msvc_runtime, "wheel_crt_dir", lambda _: crt)
    monkeypatch.setattr(sys, "argv", ["msvc_runtime.py", "repair", "-w", str(dest), str(wheel)])
    assert msvc_runtime.main() == 1
    (command,) = calls
    assert command[1:4] == ["-m", "delvewheel", "repair"]
    assert command[command.index("--add-path") + 1] == str(crt)
    assert command[command.index("-w") + 1] == str(dest)
    assert command[-1] == str(wheel)


def test_a_failed_delvewheel_is_the_status(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed delvewheel's code comes back, and no check runs on a wheel it did not write."""
    crt = tmp_path / "crt"

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 3)

    monkeypatch.setattr(msvc_runtime.subprocess, "run", run)
    monkeypatch.setattr(msvc_runtime, "wheel_crt_dir", lambda _: crt)
    monkeypatch.setattr(sys, "argv", ["msvc_runtime.py", "repair", "-w", str(tmp_path), _WHEEL])
    assert msvc_runtime.main() == 3


def test_check_passes_a_directory_of_conforming_wheels(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``check`` exits 0 and says so when every bundled runtime is as new as the toolset's."""
    wheel, crt = _plant(
        tmp_path,
        monkeypatch,
        {f"pantr.libs/msvcp140-{_HASH}.dll": "14.44.35211.0"},
        {"msvcp140.dll": "14.44.35211.0"},
    )
    monkeypatch.setattr(msvc_runtime, "wheel_crt_dir", lambda _: crt)
    monkeypatch.setattr(sys, "argv", ["msvc_runtime.py", "check", str(wheel.parent)])
    assert msvc_runtime.main() == 0
    out, err = capsys.readouterr()
    assert "== msvc runtime: every bundled msvcp140*.dll is at least as new" in out
    assert err == ""


def test_check_fails_a_directory_holding_an_older_runtime(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``check`` exits 1 and names the problem on stderr when a bundled runtime is older."""
    wheel, crt = _plant(
        tmp_path,
        monkeypatch,
        {f"pantr.libs/msvcp140-{_HASH}.dll": "14.40.0.0"},
        {"msvcp140.dll": "14.44.35211.0"},
    )
    monkeypatch.setattr(msvc_runtime, "wheel_crt_dir", lambda _: crt)
    monkeypatch.setattr(sys, "argv", ["msvc_runtime.py", "check", str(wheel.parent)])
    assert msvc_runtime.main() == 1
    assert "msvc runtime: " in capsys.readouterr().err


def test_check_of_an_empty_directory_fails(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory holding no wheel is a failure, not a pass over nothing."""
    monkeypatch.setattr(sys, "argv", ["msvc_runtime.py", "check", str(tmp_path)])
    assert msvc_runtime.main() == 1
