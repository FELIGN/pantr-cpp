"""Tests for the suite runner of ``tools/wheel_test.py``, the wheel job's test command.

``run_suites`` runs pytest in subprocesses; these tests replace ``subprocess.run`` with a stub that
records each command and returns a chosen exit code, so they check which runs go out and what status
comes back without running a suite. One test runs a real collection over a small planted tree to
show that the parallel run's ``--deselect`` drops the serial test's cases and nothing beside them.
"""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
from collections.abc import Callable
from types import ModuleType
from typing import Any

import pytest

_TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "wheel_test.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("wheel_test", _TOOL)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


wheel_test = _load()

_ROOT = pathlib.Path("/checkout")
"""A checkout path the stubbed runs never touch."""


def _stub(
    monkeypatch: pytest.MonkeyPatch, code: Callable[[str, bool], int]
) -> list[tuple[str, list[str]]]:
    """Replace ``subprocess.run`` for ``run_suites``, returning the commands it is given.

    Args:
        monkeypatch (pytest.MonkeyPatch): The fixture that undoes the replacement.
        code (Callable[[str, bool], int]): The exit code of a run, from its rung and whether it is
            the serial run.

    Returns:
        list[tuple[str, list[str]]]: Each run's rung and command, in the order they ran.
    """
    calls: list[tuple[str, list[str]]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        rung = kwargs["env"]["PANTR_ISA"]
        calls.append((rung, command))
        return subprocess.CompletedProcess(command, code(rung, "no:xdist" in command))

    monkeypatch.setattr(wheel_test.subprocess, "run", run)
    return calls


def test_each_rung_runs_the_suite_then_the_serial_test_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rung gets a parallel run without the serial test, then a serial run of it alone."""
    calls = _stub(monkeypatch, lambda rung, serial: 0)
    status = wheel_test.run_suites(_ROOT, ["v3", "generic"], "4", ["-rfEs"])
    assert status == 0
    assert [rung for rung, _ in calls] == ["v3", "v3", "generic", "generic"]
    for index, (_, command) in enumerate(calls):
        assert command[-1] == "-rfEs"
        if index % 2 == 0:
            assert command[command.index("-n") + 1] == "4"
            assert str(_ROOT / "tests") in command
            assert command[command.index("--deselect") + 1] == f"{wheel_test.SERIAL_TEST}["
            assert "no:xdist" not in command
        else:
            assert command[command.index("-p", command.index("no:cacheprovider")) + 1] == "no:xdist"
            assert str(_ROOT / wheel_test.SERIAL_TEST) in command
            assert "-n" not in command


@pytest.mark.parametrize(
    ("failing", "expected"),
    [(("generic", True), 1), (("v3", False), 2), (("generic", False), 2)],
)
def test_a_failing_run_fails_the_whole(
    monkeypatch: pytest.MonkeyPatch, failing: tuple[str, bool], expected: int
) -> None:
    """A failure in any run, of either rung, is the status, and later runs still go out."""
    calls = _stub(monkeypatch, lambda rung, serial: expected if (rung, serial) == failing else 0)
    assert wheel_test.run_suites(_ROOT, ["v3", "generic"], "4", []) == expected
    assert len(calls) == 4


def test_the_first_failure_is_the_status(monkeypatch: pytest.MonkeyPatch) -> None:
    """With several runs failing, the first failure's code is returned."""
    _stub(monkeypatch, lambda rung, serial: {"v3": 3, "generic": 1}[rung])
    assert wheel_test.run_suites(_ROOT, ["v3", "generic"], "4", []) == 3


@pytest.mark.parametrize("serial_empty", [True, False])
def test_extra_arguments_may_leave_one_run_empty(
    monkeypatch: pytest.MonkeyPatch, serial_empty: bool
) -> None:
    """With extra arguments, one run of a rung collecting nothing counts as passed."""
    nothing = wheel_test.NOTHING_COLLECTED
    _stub(monkeypatch, lambda rung, serial: nothing if serial == serial_empty else 0)
    assert wheel_test.run_suites(_ROOT, ["v3"], "4", ["-k", "split"]) == 0


def test_extra_arguments_that_select_nothing_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """With extra arguments, both runs of a rung collecting nothing is a failure."""
    nothing = wheel_test.NOTHING_COLLECTED
    _stub(monkeypatch, lambda rung, serial: nothing)
    assert wheel_test.run_suites(_ROOT, ["v3"], "4", ["-k", "nomatch"]) == nothing


def test_an_empty_run_without_extra_arguments_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without extra arguments, a run collecting nothing is a failure: the test is gone."""
    nothing = wheel_test.NOTHING_COLLECTED
    _stub(monkeypatch, lambda rung, serial: nothing if serial else 0)
    assert wheel_test.run_suites(_ROOT, ["v3"], "4", []) == nothing


def test_the_deselect_drops_only_the_serial_tests_cases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The parallel run deselects the serial test's cases, not a test extending its name.

    A real collection over a planted tree: the serial test, parametrized, and a sibling whose name
    starts with the serial test's. ``--deselect`` matches node id prefixes, so the bare name would
    drop the sibling from the parallel run while the serial run would not select it.
    """
    calls = _stub(monkeypatch, lambda rung, serial: 0)
    wheel_test.run_suites(_ROOT, ["v3"], "4", [])
    parallel = calls[0][1]
    deselect = parallel[parallel.index("--deselect") + 1]
    monkeypatch.undo()

    module, name = wheel_test.SERIAL_TEST.split("::")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / module).parent.mkdir(parents=True)
    (tmp_path / module).write_text(
        "import pytest\n\n\n"
        f"@pytest.mark.parametrize('case', ['a', 'b'])\ndef {name}(case):\n    pass\n\n\n"
        f"def {name}_sibling():\n    pass\n"
    )
    collected = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:xdist",
            "-c",
            str(tmp_path / "pytest.ini"),
            "--rootdir",
            str(tmp_path),
            "--collect-only",
            "-q",
            str(tmp_path / "tests"),
            "--deselect",
            deselect,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert collected.returncode == 0, collected.stdout + collected.stderr
    selected = [line for line in collected.stdout.splitlines() if "::" in line]
    assert selected == [f"{module}::{name}_sibling"]
