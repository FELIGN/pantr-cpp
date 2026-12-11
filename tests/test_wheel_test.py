"""Tests for the suite runner of ``tools/wheel_test.py``, the wheel job's test command.

Most tests replace ``subprocess.run`` with a stub that records each run and returns the exit code a
table gives it, so they check which runs go out and what status comes back without running a suite.
Three oracles come from another route than the code: a real pytest run of ``run_suites`` over a
small planted suite, which logs where and how each test ran; the short summary pytest itself prints
for another planted suite; and the syntax tree of the real ``tests/test_gil_release.py``, which must
define the test ``SERIAL_TEST`` names.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import re
import shutil
import subprocess
import sys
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

_EMPTY = int(pytest.ExitCode.NO_TESTS_COLLECTED)
"""pytest's exit code for a run that collected nothing, taken from pytest rather than the tool."""

Codes = dict[tuple[str, bool], int]
"""Exit codes by rung and whether the run is the serial one; a run not listed passes."""


def _stub(monkeypatch: pytest.MonkeyPatch, codes: Codes) -> list[tuple[list[str], dict[str, Any]]]:
    """Replace ``subprocess.run`` for ``run_suites``, returning the runs it is given.

    Args:
        monkeypatch (pytest.MonkeyPatch): The fixture that undoes the replacement.
        codes (Codes): The exit code of each run, by its rung and whether it is the serial run.

    Returns:
        list[tuple[list[str], dict[str, Any]]]: Each run's command and keyword arguments, in order.
    """
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(
            command, codes.get((kwargs["env"]["PANTR_ISA"], "no:xdist" in command), 0)
        )

    monkeypatch.setattr(wheel_test.subprocess, "run", run)
    return calls


def test_each_rung_runs_the_suite_then_the_serial_test_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rung gets a parallel run without the serial test, then a serial run of it alone."""
    calls = _stub(monkeypatch, {})
    assert wheel_test.run_suites(_ROOT, ["v3", "generic"], "4", ["-x"]) == 0
    assert [kwargs["env"]["PANTR_ISA"] for _, kwargs in calls] == ["v3", "v3", "generic", "generic"]
    parallel, serial = calls[0][0], calls[1][0]
    assert parallel[parallel.index("-n") + 1] == "4"
    assert str(_ROOT / "tests") in parallel
    assert parallel[parallel.index("--deselect") + 1] == f"{wheel_test.SERIAL_TEST}["
    assert "no:xdist" not in parallel
    assert "no:xdist" in serial
    assert str(_ROOT / wheel_test.SERIAL_TEST) in serial
    assert "-n" not in serial
    assert "--deselect" not in serial
    assert parallel[-1] == serial[-1] == "-x"


def test_every_run_gets_the_installed_mode_environment_and_the_checkout_as_cwd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each run is pytest in installed mode, from the checkout, keeping the caller's environment."""
    monkeypatch.setenv("PANTR_WHEEL_TEST_SENTINEL", "kept")
    calls = _stub(monkeypatch, {})
    wheel_test.run_suites(_ROOT, ["v3"], "4", [])
    assert len(calls) == 2
    for command, kwargs in calls:
        assert command[:3] == [sys.executable, "-m", "pytest"]
        assert command[command.index("-o") + 1] == "pythonpath="
        assert kwargs["cwd"] == _ROOT
        assert kwargs["env"]["PANTR_TEST_INSTALLED"] == "1"
        assert kwargs["env"]["PANTR_WHEEL_TEST_SENTINEL"] == "kept"
        assert kwargs["check"] is False


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        pytest.param({("generic", True): 1}, 1, id="last-run-fails"),
        pytest.param({("v3", False): 2}, 2, id="first-run-fails"),
        pytest.param({("v3", False): 2, ("v3", True): 3}, 2, id="parallel-before-serial"),
        pytest.param({("v3", False): 1, ("generic", False): 3}, 1, id="first-rung-smaller"),
        pytest.param({("v3", True): 3, ("generic", False): 1}, 3, id="first-rung-larger"),
    ],
)
def test_status_is_the_first_failure_in_run_order(
    monkeypatch: pytest.MonkeyPatch, codes: Codes, expected: int
) -> None:
    """The status is the first nonzero code in run order, and every run still goes out."""
    calls = _stub(monkeypatch, codes)
    assert wheel_test.run_suites(_ROOT, ["v3", "generic"], "4", []) == expected
    assert len(calls) == 4


@pytest.mark.parametrize("serial", [True, False], ids=["serial-empty", "parallel-empty"])
def test_extra_arguments_may_leave_one_run_empty(
    monkeypatch: pytest.MonkeyPatch, serial: bool
) -> None:
    """With extra arguments, one run of a rung collecting nothing counts as passed."""
    _stub(monkeypatch, {("v3", serial): _EMPTY})
    assert wheel_test.run_suites(_ROOT, ["v3"], "4", ["-k", "split"]) == 0


@pytest.mark.parametrize("serial", [True, False], ids=["serial-empty", "parallel-empty"])
def test_an_empty_run_does_not_forgive_the_other_runs_failure(
    monkeypatch: pytest.MonkeyPatch, serial: bool
) -> None:
    """A forgiven empty run leaves the other run's failure as the status."""
    _stub(monkeypatch, {("v3", serial): _EMPTY, ("v3", not serial): 1})
    assert wheel_test.run_suites(_ROOT, ["v3"], "4", ["-k", "split"]) == 1


def test_extra_arguments_that_select_nothing_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """With extra arguments, both runs of a rung collecting nothing is a failure."""
    _stub(monkeypatch, {("v3", False): _EMPTY, ("v3", True): _EMPTY})
    assert wheel_test.run_suites(_ROOT, ["v3"], "4", ["-k", "nomatch"]) == _EMPTY


def test_forgiveness_is_judged_per_rung(monkeypatch: pytest.MonkeyPatch) -> None:
    """One empty run in a rung is forgiven; both empty in the next rung still fails."""
    _stub(
        monkeypatch, {("v3", False): _EMPTY, ("generic", False): _EMPTY, ("generic", True): _EMPTY}
    )
    assert wheel_test.run_suites(_ROOT, ["v3", "generic"], "4", ["-k", "split"]) == _EMPTY


@pytest.mark.parametrize("serial", [True, False], ids=["serial-empty", "parallel-empty"])
def test_an_empty_run_without_extra_arguments_fails(
    monkeypatch: pytest.MonkeyPatch, serial: bool
) -> None:
    """Without extra arguments, a run collecting nothing is a failure: a test is gone."""
    _stub(monkeypatch, {("v3", serial): _EMPTY})
    assert wheel_test.run_suites(_ROOT, ["v3"], "4", []) == _EMPTY


def test_the_serial_test_names_a_parametrized_test_of_the_suite() -> None:
    """``SERIAL_TEST`` names one parametrized test of the real suite, so its ``[`` cases exist."""
    module, name = wheel_test.SERIAL_TEST.split("::")
    path = _TOOL.parents[1] / module
    assert path.is_file(), path
    functions = [
        node
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(functions) == 1
    assert any("parametrize" in ast.unparse(d) for d in functions[0].decorator_list)


_PLANTED_LOGGER = """\
import os
import pathlib
import sys

import pytest


def _log(request):
    root = pathlib.Path(__file__).resolve().parents[1]
    mode = "workers" if hasattr(request.config, "workerinput") else "alone"
    row = [
        os.environ.get("PANTR_ISA"),
        os.environ.get("PANTR_TEST_INSTALLED"),
        mode,
        pathlib.Path.cwd().resolve() == root,
        str(root / "src") in sys.path,
        request.node.name,
    ]
    (root / "ran" / request.node.name).write_text(" ".join(map(str, row)))
"""
"""The head of each planted test module: a helper logging how and where a test ran.

Each test writes a file of its own: two workers appending to one file can lose a line on Windows,
where an append is a seek to the end and a write rather than one atomic step.
"""


def test_run_suites_runs_a_planted_suite_as_the_wheel_job_needs(tmp_path: pathlib.Path) -> None:
    """A real run over a planted suite: the serial test's cases alone, the rest on the workers.

    The planted suite holds the serial test, parametrized, a sibling whose name extends it (which
    ``--deselect`` with the bare name would drop from the parallel run), and one other test; its
    ``pytest.ini`` puts ``src`` on the path, which the runs must empty. Each test logs its rung, the
    installed-mode variable, whether it ran on an xdist worker, the working directory and the path.
    """
    root = tmp_path.resolve()
    (root / "src").mkdir()
    (root / "tests").mkdir()
    (root / "ran").mkdir()
    (root / "pytest.ini").write_text("[pytest]\npythonpath = src\n")
    module, name = wheel_test.SERIAL_TEST.split("::")
    (root / module).write_text(
        f"{_PLANTED_LOGGER}\n\n@pytest.mark.parametrize('case', ['a', 'b'])\n"
        f"def {name}(request, case):\n    _log(request)\n\n\n"
        f"def {name}_sibling(request):\n    _log(request)\n"
    )
    (root / "tests" / "test_other.py").write_text(
        f"{_PLANTED_LOGGER}\n\ndef test_other(request):\n    _log(request)\n"
    )
    assert wheel_test.run_suites(root, ["generic"], "2", []) == 0
    rows = sorted(path.read_text().split() for path in (root / "ran").iterdir())
    head = ["generic", "1"]
    assert rows == [
        [*head, "alone", "True", "False", f"{name}[a]"],
        [*head, "alone", "True", "False", f"{name}[b]"],
        [*head, "workers", "True", "False", f"{name}_sibling"],
        [*head, "workers", "True", "False", "test_other"],
    ]


def _skip_line(module: str, reason: str) -> str:
    """Return a pattern for pytest's short-summary line of one skip in ``module``.

    Args:
        module (str): The skipping test's module, relative to the root, with ``/`` separators.
        reason (str): The reason the test gave.

    Returns:
        str: A regular expression; pytest prints the path with the platform's separator.
    """
    path = r"[\\/]".join(re.escape(part) for part in module.split("/"))
    return rf"SKIPPED \[1\] {path}:\d+: {re.escape(reason)}"


def test_both_runs_name_each_skipped_failed_and_errored_test(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real run over a planted suite: each run's log names its skips with their reasons.

    A case of the serial test skips, as does a test of the parallel run; one more test fails and
    one errors in its fixture. The wheel job's log is the only record of a run on its runner, so
    each skip must appear there by its test and its reason, and the failure and the error must
    still be listed beside them (#148). Colour is turned off so the summary is plain text.
    """
    monkeypatch.setenv("PY_COLORS", "0")
    root = tmp_path.resolve()
    (root / "tests").mkdir()
    (root / "pytest.ini").write_text("[pytest]\n")
    module, name = wheel_test.SERIAL_TEST.split("::")
    (root / module).write_text(
        "import pytest\n\n\n@pytest.mark.parametrize('case', ['a', 'b'])\n"
        f"def {name}(case):\n"
        "    if case == 'b':\n        pytest.skip('planted serial skip')\n"
    )
    (root / "tests" / "test_other.py").write_text(
        "import pytest\n\n\n@pytest.fixture\ndef broken():\n    raise RuntimeError\n\n\n"
        "def test_skipped():\n    pytest.skip('planted parallel skip')\n\n\n"
        "def test_failed():\n    assert False\n\n\n"
        "def test_errored(broken):\n    pass\n"
    )
    assert wheel_test.run_suites(root, ["generic"], "2", []) == 1
    out = capfd.readouterr().out
    assert re.search(_skip_line("tests/test_other.py", "planted parallel skip"), out), out
    assert re.search(_skip_line(module, "planted serial skip"), out), out
    assert "FAILED tests/test_other.py::test_failed" in out
    assert "ERROR tests/test_other.py::test_errored" in out


def test_contents_only_checks_the_contents_and_runs_no_suite(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--contents-only`` returns after a clean contents check, and fails on a problem."""

    def no_suite(*args: Any) -> int:
        raise AssertionError("the suite ran")

    monkeypatch.setattr(wheel_test, "run_suites", no_suite)
    monkeypatch.setattr(wheel_test, "installed_modules", lambda: {"_pantr"})
    monkeypatch.setattr(sys, "argv", ["wheel_test.py", str(_ROOT), "--contents-only"])
    monkeypatch.setattr(wheel_test, "content_problems", lambda root: [])
    assert wheel_test.main() == 0
    assert "== wheel contents: modules ['_pantr']" in capsys.readouterr().out
    monkeypatch.setattr(wheel_test, "content_problems", lambda root: ["planted problem"])
    assert wheel_test.main() == 1
    assert "wheel contents: planted problem" in capsys.readouterr().err


_FAKE_MPIEXEC = """\
import os
import subprocess
import sys

if sys.argv[1:] == ["--version"]:
    print("fake mpiexec 1.0")
    sys.exit(0)
ranks = int(sys.argv[2])
codes = [
    subprocess.run(sys.argv[3:], env=dict(os.environ, FAKE_RANK=str(rank))).returncode
    for rank in range(ranks)
]
sys.exit(max(codes))
"""
"""A stand-in for ``mpiexec -n N``: runs the command N times in turn, each with its rank."""

_PLANTED_MPI = """\
import os
import pathlib
import sys

import pytest


def test_logs(request):
    root = pathlib.Path(__file__).resolve().parents[2]
    rank = os.environ["FAKE_RANK"]
    row = [
        os.environ.get("PANTR_RUN_MPI"),
        os.environ.get("PANTR_TEST_INSTALLED"),
        os.environ.get("PYTHONUNBUFFERED"),
        pathlib.Path.cwd().resolve() == root,
        str(root / "src") in sys.path,
    ]
    (root / "ran" / rank).write_text(" ".join(map(str, row)))


def test_planted():
    rank = int(os.environ["FAKE_RANK"])
    if os.environ.get("PLANTED_SKIP_RANK") == str(rank):
        pytest.skip("planted skip on one rank")
    assert os.environ.get("PLANTED_FAIL_RANK") != str(rank)
"""
"""A planted ``tests/mpi`` module: one test logs how each rank ran, the other skips or fails on the
rank the environment names."""


def _plant_mpi(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Plant ``tests/mpi`` and a ``pytest.ini`` that puts ``src`` on the path under ``root``.

    Args:
        root (pathlib.Path): The planted checkout.
        monkeypatch (pytest.MonkeyPatch): Replaces the tool's launcher with the fake one.
    """
    (root / "src").mkdir()
    (root / "ran").mkdir()
    (root / "tests" / "mpi").mkdir(parents=True)
    (root / "pytest.ini").write_text("[pytest]\npythonpath = src\n")
    (root / "tests" / "mpi" / "test_planted_mpi.py").write_text(_PLANTED_MPI)
    launcher = root / "fake_mpiexec.py"
    launcher.write_text(_FAKE_MPIEXEC)
    monkeypatch.setattr(wheel_test, "MPIEXEC", (sys.executable, str(launcher)))
    monkeypatch.setenv("PY_COLORS", "0")


def test_run_mpi_tests_runs_every_rank_as_the_wheel_job_needs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A real run over a planted ``tests/mpi``: each rank in installed mode, MPI tests enabled.

    The log names the launcher and its version before the run.
    """
    root = tmp_path.resolve()
    _plant_mpi(root, monkeypatch)
    assert wheel_test.run_mpi_tests(root, 2) == 0
    out = capfd.readouterr().out
    assert f"== MPI launcher: {shutil.which(sys.executable)}" in out
    assert "fake mpiexec 1.0" in out
    rows = {path.name: path.read_text().split() for path in (root / "ran").iterdir()}
    assert rows == {"0": ["1", "1", "1", "True", "False"], "1": ["1", "1", "1", "True", "False"]}


def test_a_skip_on_one_rank_fails_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A rank's skip fails the run, though pytest exits 0 there: its ``-rs`` summary names it."""
    root = tmp_path.resolve()
    _plant_mpi(root, monkeypatch)
    monkeypatch.setenv("PLANTED_SKIP_RANK", "1")
    assert wheel_test.run_mpi_tests(root, 2) == 1
    out = capfd.readouterr().out
    assert re.search(
        _skip_line("tests/mpi/test_planted_mpi.py", "planted skip on one rank"), out
    ), out
    assert "1 skip lines across the ranks" in out


def test_a_failure_on_one_rank_fails_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank's failing test makes the launcher's nonzero code the run's status."""
    root = tmp_path.resolve()
    _plant_mpi(root, monkeypatch)
    monkeypatch.setenv("PLANTED_FAIL_RANK", "0")
    assert wheel_test.run_mpi_tests(root, 2) == int(pytest.ExitCode.TESTS_FAILED)


def test_mpiexec_needs_the_mpi_wheel_mode() -> None:
    """``--mpiexec`` alone is refused before any check runs."""
    result = subprocess.run(
        [sys.executable, str(_TOOL), str(_ROOT), "--mpiexec", "2"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "--mpiexec needs --mpi-wheel" in result.stderr


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        pytest.param(["--contents-only", "--mpi-wheel"], "not allowed with", id="two-modes"),
        pytest.param(["--mpi-wheel", "--mpiexec", "1"], "at least 2 ranks", id="one-rank"),
    ],
)
def test_conflicting_or_useless_modes_are_refused(arguments: list[str], message: str) -> None:
    """The modes exclude each other, and a single rank would skip the multi-rank tests."""
    result = subprocess.run(
        [sys.executable, str(_TOOL), str(_ROOT), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert message in result.stderr


@pytest.mark.parametrize("variable", ["PY_COLORS", "FORCE_COLOR"])
def test_a_skip_still_fails_the_run_when_colour_is_forced(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    """Forced colour would wrap ``SKIPPED`` in escape codes and hide it from the count."""
    root = tmp_path.resolve()
    _plant_mpi(root, monkeypatch)
    monkeypatch.delenv("PY_COLORS")
    monkeypatch.setenv(variable, "1")
    monkeypatch.setenv("PLANTED_SKIP_RANK", "1")
    assert wheel_test.run_mpi_tests(root, 2) == 1
