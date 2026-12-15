"""Pytest configuration: choose which ``pantr`` the suite tests, refuse a stale build or a test.

A test is refused when its parametrize values, mark arguments or class attributes reach a compiled
object built at import, which can outlive nanobind's leak check at exit
(:mod:`tests._compiled_params`).

By default the suite tests this tree: `src` is prepended to ``sys.path`` so the package resolves
without installation, with the extension modules ``make ext`` installed into ``src/pantr``. With
``PANTR_TEST_INSTALLED=1`` (and ``-o pythonpath=``, which empties ``pytest.ini``'s), it tests the
installed ``pantr`` instead, a wheel: `src` is not added, and the session refuses to start if
``pantr`` still resolves to this tree.

The repository root is added so test modules can import shared, non-collected helpers from the
regular ``tests`` package (e.g. ``from tests._thb_assembly import ...``); under pytest this
already resolves via ``rootdir``, so the addition is a belt-and-suspenders guard for direct
(non-pytest) invocation.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests._compiled_params import tests_holding_compiled_values
from tests._tree_env import TESTING_INSTALLED, TREE_SRC


def _ensure_on_sys_path() -> None:
    """Prepend the repository `src` directory (unless testing the installed package) and root."""
    repo_root: Path = Path(__file__).resolve().parents[1]
    paths = [str(repo_root)] if TESTING_INSTALLED else [str(TREE_SRC), str(repo_root)]
    for path in paths:
        if path not in sys.path:
            sys.path.insert(0, path)


_ensure_on_sys_path()


def pytest_sessionstart(session: pytest.Session) -> None:
    """Refuse to run against the wrong ``pantr`` or a stale extension build.

    Args:
        session (pytest.Session): The test session (unused).

    Raises:
        pytest.UsageError: In installed mode, ``pantr`` resolves to this tree; in tree mode, a
            C++ source under ``include/``, ``bindings/`` or ``providers/*/include`` is newer than
            the compiled module (rebuild with ``make ext``).
    """
    import pantr  # noqa: PLC0415
    from pantr._ext import ext, source_root, stale_sources  # noqa: PLC0415

    if TESTING_INSTALLED:
        if Path(pantr.__file__).resolve().is_relative_to(TREE_SRC):
            raise pytest.UsageError(
                f"PANTR_TEST_INSTALLED=1, but pantr resolves to this tree ({pantr.__file__}); "
                "run pytest with `-o pythonpath=` from an environment where pantr is installed"
            )
        return
    root = source_root(ext.__file__)
    if root is None:
        return
    stale = stale_sources(ext.__file__, root)
    if stale:
        listed = ", ".join(str(p.relative_to(root)) for p in stale[:5])
        more = f" and {len(stale) - 5} more" if len(stale) > 5 else ""
        raise pytest.UsageError(
            f"the compiled module {ext.__file__} is older than {listed}{more}; "
            "rebuild it with `make ext`"
        )


_REFUSAL = pytest.StashKey[str]()
"""On an xdist worker: the guard's message, until a selected test carries it."""

_CARRIER = pytest.StashKey[str]()
"""On an xdist worker: the node id of the selected test that reports the guard's message."""


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Refuse tests whose parameters, marks or class attributes reach a compiled (nanobind) object.

    Such an object can outlive nanobind's leak check at exit, and the run then ends with a
    ``nanobind: leaked`` report that would hide a real leak (see :mod:`tests._compiled_params`).
    The hook runs first, so ``-k`` and ``-m`` have deselected nothing yet: the objects were built
    at import whichever tests run. A selection by node id, or ``--lf``, collects only what it
    names, and an offender outside it is then not seen.

    An xdist worker cannot raise here without losing the message, so there the first selected
    test reports it instead (:func:`pytest_collection_finish`); a worker with no test selected
    reports nothing.

    Args:
        config (pytest.Config): The pytest configuration.
        items (list[pytest.Item]): The collected items.

    Raises:
        pytest.UsageError: A test's parameters, marks or class attributes reach a compiled object.
    """
    found = tests_holding_compiled_values(items)
    if not found:
        return
    listed = "\n  ".join(found)
    message = (
        "parametrize values, mark arguments or class attributes reach a compiled pantr object, "
        "which can outlive nanobind's leak check at exit; build the object in the test, "
        "parametrizing over a factory or the constructor's arguments where it is a parameter:\n  "
        f"{listed}"
    )
    if hasattr(config, "workerinput"):  # set by pytest-xdist on its workers
        config.stash[_REFUSAL] = message
        return
    raise pytest.UsageError(message)


def pytest_collection_finish(session: pytest.Session) -> None:
    """On an xdist worker holding a refusal, choose the first selected test to report it.

    Args:
        session (pytest.Session): The session, its items already deselected.
    """
    if _REFUSAL in session.config.stash and session.items:
        session.config.stash[_CARRIER] = session.items[0].nodeid


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Error the test an xdist worker chose to report the collection refusal.

    It runs first, so a skip or an xfail mark on that test cannot hide the refusal.

    Args:
        item (pytest.Item): The test about to run.

    Raises:
        pytest.fail.Exception: ``item`` is the test chosen to report the refusal.
    """
    stash = item.config.stash
    if stash.get(_CARRIER, None) == item.nodeid:
        pytest.fail(stash[_REFUSAL], pytrace=False)


@pytest.fixture(autouse=True)
def _isolate_thread_state() -> Iterator[None]:
    """Keep the thread count and the thread policy test-local.

    MPI-engaging entry points (:mod:`pantr.mpi`) apply a sticky process-level default
    of one thread per rank; without isolation, a single such test would
    serialize every later parallel-kernel test in the session.

    Yields:
        None
    """
    from pantr._ext import ext  # noqa: PLC0415

    prev = ext.get_num_threads()
    yield
    from pantr.mpi import _thread_policy  # noqa: PLC0415

    try:
        _thread_policy._reset_policy_for_testing()
    finally:
        ext.set_num_threads(prev)
