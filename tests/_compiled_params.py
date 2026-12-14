"""Find tests whose parametrize values or mark arguments reach a compiled (nanobind) object.

Such an object is built when the test module is imported and stays reachable from the module's
marks and from every collected item. With Python 3.14 and pytest 8 it is still alive when nanobind
checks for leaks at interpreter exit, so the run ends with a ``nanobind: leaked`` report that would
hide a real reference leak (issue #160); why it outlives that check is not established, and Python
3.12 and 3.13 free it first. Build the object inside the test instead: parametrize over a factory,
or over the arguments that build it.

The search covers parametrize values (fixture ``params`` included) and mark arguments, nothing
else: a compiled object held as a test class's attribute, say, is not found.

The test suite's ``conftest.py`` calls :func:`tests_holding_compiled_values` after collection.
"""

from __future__ import annotations

import gc
import types
from collections.abc import Iterable

import numpy as np
import pytest

_OPAQUE = (types.ModuleType, types.FrameType)
"""Objects the search never enters. A module's globals do not outlive nanobind's check (measured:
a module-level object prints no report), and a frame reaches its module's globals."""


def is_compiled(value: object) -> bool:
    """Return whether ``value`` is an instance of a nanobind-bound class.

    nanobind gives every bound class the metaclass ``nanobind.nb_type``; its enums are Python
    enums instead, and are not counted.

    Args:
        value (object): The object to test.

    Returns:
        bool: True for an instance of a nanobind-bound class.
    """
    return any(
        meta.__module__ == "nanobind" and meta.__name__ == "nb_type"
        for meta in type(type(value)).__mro__
    )


def _children(value: object) -> list[object]:
    """Return the objects ``value`` holds that the search continues into.

    A function contributes its defaults and its closure cells, never its globals, which hold the
    whole module; an object array its elements, which the garbage collector does not see; anything
    else what the garbage collector sees it reference.

    Args:
        value (object): An object reached by the search.

    Returns:
        list[object]: The objects to visit next.
    """
    if isinstance(value, types.FunctionType):
        held: list[object] = [*(value.__defaults__ or ()), *(value.__kwdefaults__ or {}).values()]
        for cell in value.__closure__ or ():
            try:
                held.append(cell.cell_contents)
            except ValueError:  # an empty cell: its variable was deleted, or is not bound yet
                continue
        return held
    if isinstance(value, np.ndarray) and value.dtype == object:
        return list(value.flat)
    return list(gc.get_referents(value))


def reaches_compiled_value(value: object) -> bool:
    """Return whether a compiled object is reachable from ``value``.

    The search visits each object once, enters neither modules nor frames, and follows functions
    through their defaults and closures only.

    Args:
        value (object): A parametrize value or a mark argument.

    Returns:
        bool: True if a compiled object is reachable from ``value``.
    """
    seen: set[int] = set()
    stack: list[object] = [value]
    while stack:
        current = stack.pop()
        if id(current) in seen or isinstance(current, _OPAQUE):
            continue
        seen.add(id(current))
        if is_compiled(current):
            return True
        stack.extend(_children(current))
    return False


def tests_holding_compiled_values(items: Iterable[pytest.Item]) -> list[str]:
    """Return one line per test function whose parametrize values or marks reach a compiled object.

    Args:
        items (Iterable[pytest.Item]): The collected items.

    Returns:
        list[str]: ``"<node id without parameters> (<sources>)"`` per offending function, in
        collection order, its sources the argument names and ``mark <name>`` entries involved.
    """
    sources: dict[str, list[str]] = {}
    for item in items:
        held: list[str] = []
        # Only a parametrized function carries a callspec.
        if isinstance(item, pytest.Function) and hasattr(item, "callspec"):
            params = item.callspec.params
            held += [name for name, v in params.items() if reaches_compiled_value(v)]
        for mark in item.iter_markers():
            if mark.name == "parametrize":  # its values are the callspec's, checked above
                continue
            if any(reaches_compiled_value(a) for a in (*mark.args, *mark.kwargs.values())):
                held.append(f"mark {mark.name}")
        if held:
            entry = sources.setdefault(item.nodeid.split("[", 1)[0], [])
            entry += [name for name in held if name not in entry]
    return [f"{test} ({', '.join(names)})" for test, names in sources.items()]
