"""The session refuses a test whose parameters, marks or class reach a compiled object.

Such an object can outlive nanobind's leak check at interpreter exit, so the run ends with a
``nanobind: leaked`` report (issues #160 and #172). The end-to-end tests run pytest in a
subprocess on a throwaway test file, with and without this suite's ``conftest.py`` loaded as a
plugin, under an ini that turns warnings into errors as the suite's own ``pytest.ini`` does.
"""

from __future__ import annotations

import functools
import os
import re
import subprocess
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from pantr._ext import ext
from pantr.bspline import BsplineSpace1D
from pantr.geometry import AABB
from tests import _compiled_params
from tests._compiled_params import is_compiled, reaches_compiled_value
from tests._tree_env import subprocess_env

_REPO_ROOT = Path(__file__).resolve().parents[1]

_INI = """\
[pytest]
filterwarnings =
    error
markers =
    custom: a mark carrying an argument
"""
"""The subprocess's own ini: it keeps an enclosing ``pytest.ini`` out, and errors on warnings."""

_PARAMETRIZED_SPACE = """\
import pytest
from pantr.bspline import BsplineSpace1D
@pytest.mark.parametrize("space", [BsplineSpace1D([0, 0, 1, 1], 1)])
def test_x(space): assert space.degree == 1
"""
"""The reproduction from issue #160: a space built in a parametrize list at import."""

_CLASS_ATTRIBUTE_SPACE = """\
from pantr.bspline import BsplineSpace1D
class TestHolder:
    space = BsplineSpace1D([0, 0, 1, 1], 1)
    def test_degree(self): assert self.space.degree == 1
"""
"""The reproduction from issue #172: a space held as a test class's attribute."""

_NON_TEST_CLASS_SPACE = """\
from pantr.bspline import BsplineSpace1D
class Holder:
    space = BsplineSpace1D([0, 0, 1, 1], 1)
def test_degree(): assert Holder.space.degree == 1
"""
"""The control from issue #172: the same space held by a class pytest does not collect."""

_PARAMETRIZED_FACTORY = """\
import pytest
from pantr.bspline import BsplineSpace1D
@pytest.mark.parametrize("make_space", [lambda: BsplineSpace1D([0, 0, 1, 1], 1)], ids=["space0"])
def test_x(make_space): assert make_space().degree == 1
"""
"""The remedy: the same test, the space built inside it from a factory."""

_SEVERAL_OFFENDERS = """\
import pytest
from pantr.bspline import BsplineSpace1D
def _space(): return BsplineSpace1D([0, 0, 1, 1], 1)
@pytest.mark.skip(reason="collected first, never run")
def test_skipped(): pass
@pytest.mark.parametrize(("n", "space"), [(1, _space()), (2, _space())])
def test_pair(n, space): pass
@pytest.mark.parametrize("b", [_space()])
@pytest.mark.parametrize("a", [_space()])
def test_two(a, b): pass
@pytest.mark.custom(_space())
def test_mark(): pass
def test_plain(): pass
@pytest.mark.parametrize(("a", "b"), [(_space(), 0), (0, _space())])
def test_union(a, b): pass
@pytest.mark.custom(x=_space())
def test_mark_kwarg(): pass
class TestHeld:
    pytestmark = pytest.mark.custom(_space())
    def test_inherited(self): pass
@pytest.mark.parametrize("n", [1, 2])
def test_ints(n): pass
_SHARED = _space()
@pytest.mark.parametrize("s", [_SHARED])
def test_shared_a(s): pass
@pytest.mark.parametrize("s", [_SHARED])
def test_shared_b(s): pass
@pytest.mark.parametrize("x", [[1], [_space()]])
def test_same_type(x): pass
class _Base:
    space = _space()
class TestAttr(_Base):
    @pytest.mark.parametrize("n", [1, 2])
    def test_attr_pair(self, n): pass
    def test_attr_plain(self): pass
class TestShadow(_Base):
    __slots__ = ("slot",)
    space = None
    def helper(self): return super().__repr__()
    def test_shadow(self): pass
class TestOuter:
    space = _space()
    class TestInner:
        inner = _space()
        def test_nested(self): pass
class TestRebound(_Base):
    space = _space()
    def test_rebound(self): pass
class _Grand:
    _grand = _space()
class _Parent(_Grand): pass
class _Mixin:
    mixed = _space()
class TestDeep(_Parent, _Mixin):
    space = _space()
    other = _space()
    def test_deep(self): pass
"""
"""Fifteen offending test functions and three innocent ones, the first collected a skipped one.

``test_union`` offends through a different argument in each case, ``test_shared_a`` and
``test_shared_b`` hold one object, and ``test_same_type`` has one innocent list and one not.
``TestHeld`` holds its object in its ``pytestmark``, which is named as the mark alone, and
``TestAttr`` inherits its object from a base that is not a test class. ``TestShadow`` shadows
that attribute, which its base still holds, and has a slot and a ``super()`` method, each of which
leads back to the class: only the attribute holding the object is named. ``TestInner`` is
named for the attribute of the class enclosing it, then its own, outermost first. ``TestRebound``
rebinds a name its base holds, named once. ``TestDeep`` holds two objects itself and reaches
others through a grandparent and a second base, named in resolution order, an underscore name
among them.
"""

_REFUSED_LINES = [
    "test_param.py::test_pair (space)",
    "test_param.py::test_two (a, b)",
    "test_param.py::test_mark (mark custom)",
    "test_param.py::test_union (a, b)",
    "test_param.py::test_mark_kwarg (mark custom)",
    "test_param.py::TestHeld::test_inherited (mark custom)",
    "test_param.py::test_shared_a (s)",
    "test_param.py::test_shared_b (s)",
    "test_param.py::test_same_type (x)",
    "test_param.py::TestAttr::test_attr_pair (class attribute space)",
    "test_param.py::TestAttr::test_attr_plain (class attribute space)",
    "test_param.py::TestShadow::test_shadow (class attribute space)",
    "test_param.py::TestOuter::TestInner::test_nested "
    "(class attribute space, class attribute inner)",
    "test_param.py::TestRebound::test_rebound (class attribute space)",
    "test_param.py::TestDeep::test_deep "
    "(class attribute space, class attribute other, class attribute _grand, class attribute mixed)",
]
"""How the guard names the offenders of :data:`_SEVERAL_OFFENDERS`, in collection order."""


@dataclass
class _Case:
    """A user-defined holder, as a test might parametrize over.

    Attributes:
        space (object): The held value.
    """

    space: object


def _run_pytest(tmp_path: Path, source: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Run pytest in a subprocess on one test file holding ``source``, under :data:`_INI`.

    Args:
        tmp_path (Path): Directory for the test file and the ini; also the working directory.
        source (str): The test file's text.
        *args (str): Extra pytest arguments, ``-p tests.conftest`` among them to load the guard.

    Returns:
        subprocess.CompletedProcess[str]: The finished run, stdout and stderr captured.
    """
    (tmp_path / "pytest.ini").write_text(_INI)
    test_file = tmp_path / "test_param.py"
    test_file.write_text(source)
    env = subprocess_env()
    inherited = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT), *([inherited] if inherited else [])])
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args, str(test_file)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.fixture(scope="module")
def reproduces_the_report(tmp_path_factory: pytest.TempPathFactory) -> bool:
    """Return whether this interpreter prints the leak report for the unguarded reproduction.

    It does on Python 3.14 with pytest 8; Python 3.12 and 3.13 free the object before nanobind's
    check, and print nothing.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Source of the run's directory.

    Returns:
        bool: True if the run printed ``nanobind: leaked``.
    """
    proc = _run_pytest(tmp_path_factory.mktemp("unguarded"), _PARAMETRIZED_SPACE)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return "nanobind: leaked" in proc.stdout + proc.stderr


def _self_referencing_list_with_space() -> object:
    """Return a list that holds itself and a space."""
    cycle: list[object] = [BsplineSpace1D([0, 0, 1, 1], 1)]
    cycle.append(cycle)
    return cycle


def _function_with_space_in_globals() -> object:
    """Return a function whose globals, and nothing else, hold a space."""
    namespace: dict[str, object] = {"space": BsplineSpace1D([0, 0, 1, 1], 1)}
    # A fixed source, so that the function's globals are this namespace and not the module's.
    exec("def f():\n    return space\n", namespace)
    return namespace["f"]


def _module_holding_space() -> object:
    """Return a module whose globals hold a space."""
    module = types.ModuleType("holder")
    module.space = BsplineSpace1D([0, 0, 1, 1], 1)  # type: ignore[attr-defined]
    return module


def _frame_holding_space() -> object:
    """Return a finished frame whose locals held a space."""
    space = BsplineSpace1D([0, 0, 1, 1], 1)
    assert space.degree == 1
    return sys._getframe()


def _class_holding_space() -> object:
    """Return a class with a space as a class attribute."""
    return type("Holder", (), {"space": BsplineSpace1D([0, 0, 1, 1], 1)})


def _default_argument_space() -> object:
    """Return a function holding a space as its default argument."""

    def held(s: object = BsplineSpace1D([0, 0, 1, 1], 1)) -> object:
        return s

    return held


def _kwonly_default_space() -> object:
    """Return a function holding a space as its keyword-only default."""

    def held(*, s: object = BsplineSpace1D([0, 0, 1, 1], 1)) -> object:
        return s

    return held


def _function_with_empty_cell() -> object:
    """Return a function whose one closure cell is empty, as when its variable is not bound yet."""
    x = None

    def held() -> object:
        return x

    return types.FunctionType(held.__code__, held.__globals__, closure=(types.CellType(),))


def _closure_over_space() -> object:
    """Return a closure over a space."""
    space = BsplineSpace1D([0, 0, 1, 1], 1)
    return lambda: space


@pytest.mark.parametrize(
    "make_value",
    [
        lambda: BsplineSpace1D([0, 0, 1, 1], 1)._h,
        lambda: BsplineSpace1D([0, 0, 1, 1], 1),
        lambda: AABB([0.0], [1.0]),
        lambda: (1, BsplineSpace1D([0, 0, 1, 1], 1)),
        lambda: [AABB([0.0], [1.0])],
        lambda: {BsplineSpace1D([0, 0, 1, 1], 1)},
        lambda: frozenset({BsplineSpace1D([0, 0, 1, 1], 1)}),
        lambda: {"k": BsplineSpace1D([0, 0, 1, 1], 1)},
        lambda: {AABB([0.0], [1.0]): 1},
        lambda: {"outer": {"inner": [BsplineSpace1D([0, 0, 1, 1], 1)]}},
        lambda: _Case(space=BsplineSpace1D([0, 0, 1, 1], 1)),
        lambda: np.array([BsplineSpace1D([0, 0, 1, 1], 1)], dtype=object),
        lambda: functools.partial(print, BsplineSpace1D([0, 0, 1, 1], 1)),
        lambda: BsplineSpace1D([0, 0, 1, 1], 1).tabulate_basis,
        _class_holding_space,
        _default_argument_space,
        _kwonly_default_space,
        _closure_over_space,
        _self_referencing_list_with_space,
    ],
    ids=[
        "bound-object",
        "wrapper",
        "aabb",
        "tuple",
        "list",
        "set",
        "frozenset",
        "dict-value",
        "dict-key",
        "nested-dict",
        "dataclass",
        "object-array",
        "partial",
        "bound-method",
        "class-attribute",
        "default-argument",
        "kwonly-default",
        "closure",
        "cycle",
    ],
)
def test_a_reachable_compiled_object_is_found(make_value: Callable[[], object]) -> None:
    """Bare, wrapped, in containers, instances, classes, partials, defaults and closures."""
    assert reaches_compiled_value(make_value())


@pytest.mark.parametrize(
    "make_value",
    [
        lambda: None,
        lambda: 1.0,
        lambda: "space",
        lambda: np.zeros(3),
        lambda: BsplineSpace1D,
        lambda: type(BsplineSpace1D([0, 0, 1, 1], 1)._h),
        lambda: next(iter(ext.grid.PartitionBackend)),
        lambda: lambda: None,
        _function_with_space_in_globals,
        _function_with_empty_cell,
        _module_holding_space,
        _frame_holding_space,
        lambda: {"k": [0, (1, 2.0)]},
    ],
    ids=[
        "none",
        "float",
        "str",
        "ndarray",
        "wrapper-class",
        "bound-class",
        "bound-enum",
        "lambda",
        "function-globals",
        "empty-cell",
        "module",
        "frame",
        "nested-plain",
    ],
)
def test_a_value_reaching_no_compiled_object_passes(make_value: Callable[[], object]) -> None:
    """Plain values, classes, an enum member, a function's globals, a module and a frame."""
    assert not reaches_compiled_value(make_value())


def _self_referencing_list() -> object:
    """Return a list that holds itself and nothing compiled."""
    ring: list[object] = [1]
    ring.append(ring)
    return ring


def _recursive_closure() -> object:
    """Return a function that closes over itself."""

    def again() -> object:
        return again

    return again


@pytest.mark.parametrize("make_value", [_self_referencing_list, _recursive_closure])
def test_a_cycle_reaching_no_compiled_object_is_searched_once(
    make_value: Callable[[], object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search that revisits objects never ends here; the bound turns that hang into a failure."""
    visited: list[object] = []
    children = _compiled_params._children

    def bounded(value: object) -> list[object]:
        visited.append(value)
        assert len(visited) < 50, "the search revisits objects of a cycle"
        return children(value)

    monkeypatch.setattr(_compiled_params, "_children", bounded)
    assert not reaches_compiled_value(make_value())


def test_is_compiled_holds_for_the_bound_object_alone() -> None:
    """The public wrapper is not itself compiled; the object it holds in ``_h`` is."""
    space = BsplineSpace1D([0, 0, 1, 1], 1)
    assert is_compiled(space._h)
    assert not is_compiled(space)


def test_the_guard_refuses_a_compiled_parametrize_value(tmp_path: Path) -> None:
    """With the guard, the issue's file stops the session at collection, naming the test."""
    proc = _run_pytest(tmp_path, _PARAMETRIZED_SPACE, "-p", "tests.conftest")
    assert proc.returncode == pytest.ExitCode.USAGE_ERROR, proc.stdout + proc.stderr
    assert "INTERNALERROR" not in proc.stdout + proc.stderr
    assert "test_param.py::test_x (space)" in proc.stderr


def test_the_guard_refuses_a_compiled_class_attribute(tmp_path: Path) -> None:
    """With the guard, a test class holding a space stops the session, naming the attribute."""
    proc = _run_pytest(tmp_path, _CLASS_ATTRIBUTE_SPACE, "-p", "tests.conftest")
    assert proc.returncode == pytest.ExitCode.USAGE_ERROR, proc.stdout + proc.stderr
    assert "INTERNALERROR" not in proc.stdout + proc.stderr
    assert "test_param.py::TestHolder::test_degree (class attribute space)" in proc.stderr


def test_the_guard_passes_a_class_pytest_does_not_collect(tmp_path: Path) -> None:
    """A non-test class holding a space, read by a module-level test, is not refused."""
    proc = _run_pytest(tmp_path, _NON_TEST_CLASS_SPACE, "-p", "tests.conftest")
    output = proc.stdout + proc.stderr
    assert proc.returncode == pytest.ExitCode.OK, output
    assert "1 passed" in output


def test_the_guard_names_each_offending_function_once(tmp_path: Path) -> None:
    """Several offenders: each function once, with exactly its offending sources."""
    proc = _run_pytest(tmp_path, _SEVERAL_OFFENDERS, "-p", "tests.conftest")
    assert proc.returncode == pytest.ExitCode.USAGE_ERROR, proc.stdout + proc.stderr
    listed = [line.strip() for line in proc.stderr.splitlines() if "test_param.py::" in line]
    assert listed == _REFUSED_LINES


def test_the_guard_refuses_a_run_that_deselects_the_offenders(tmp_path: Path) -> None:
    """Selecting only an innocent test still refuses: the objects were built at import."""
    proc = _run_pytest(tmp_path, _SEVERAL_OFFENDERS, "-p", "tests.conftest", "-k", "test_plain")
    assert proc.returncode == pytest.ExitCode.USAGE_ERROR, proc.stdout + proc.stderr
    assert "test_param.py::test_pair (space)" in proc.stderr


@pytest.mark.parametrize("first_mark", ["skip", "xfail"])
def test_the_guard_reports_through_xdist_workers(tmp_path: Path, first_mark: str) -> None:
    """Under ``-n``, the first selected test errors with the message, whatever its own mark."""
    pytest.importorskip("xdist")
    source = _SEVERAL_OFFENDERS.replace("@pytest.mark.skip(", f"@pytest.mark.{first_mark}(")
    proc = _run_pytest(tmp_path, source, "-p", "tests.conftest", "-n", "2")
    output = proc.stdout + proc.stderr
    assert proc.returncode == pytest.ExitCode.TESTS_FAILED, output
    assert "INTERNALERROR" not in output
    assert re.search(r"\b1 error\b", output), output
    assert "ERROR test_param.py::test_skipped" in output
    for line in _REFUSED_LINES:
        assert line in output


def test_the_guard_under_xdist_survives_an_empty_selection(tmp_path: Path) -> None:
    """Under ``-n``, a selection of nothing leaves no test to report the refusal, and no crash."""
    pytest.importorskip("xdist")
    proc = _run_pytest(
        tmp_path, _SEVERAL_OFFENDERS, "-p", "tests.conftest", "-n", "2", "-k", "nomatch"
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == pytest.ExitCode.NO_TESTS_COLLECTED, output
    assert "INTERNALERROR" not in output


def test_the_guard_passes_a_factory(tmp_path: Path) -> None:
    """The remedy collects and passes under the guard."""
    proc = _run_pytest(tmp_path, _PARAMETRIZED_FACTORY, "-p", "tests.conftest")
    output = proc.stdout + proc.stderr
    assert proc.returncode == pytest.ExitCode.OK, output
    assert "1 passed" in output


def test_the_factory_leaves_no_leak_report(tmp_path: Path, reproduces_the_report: bool) -> None:
    """Where the issue's file prints the report, the remedy does not."""
    if not reproduces_the_report:
        pytest.skip("this Python and pytest print no report for the issue's file either")
    proc = _run_pytest(tmp_path, _PARAMETRIZED_FACTORY)
    output = proc.stdout + proc.stderr
    assert proc.returncode == pytest.ExitCode.OK, output
    assert "nanobind: leaked" not in output
