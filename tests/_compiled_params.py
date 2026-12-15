"""Find tests whose parameters, marks or class attributes reach a compiled (nanobind) object.

Such an object is built when the test module is imported and stays reachable from the module's
marks, from the test class and from every collected item. With Python 3.14 and pytest 8 it is
still alive when nanobind checks for leaks at interpreter exit, so the run ends with a
``nanobind: leaked`` report that would hide a real reference leak (issues #160 and #172); why it
outlives that check is not established, and Python 3.12 and 3.13 free it first. Build the object
inside the test instead: parametrize over a factory, or over the arguments that build it.

The search covers parametrize values (fixture ``params`` included), mark arguments and the
attributes of a test's class, its bases' included, nothing else. It enters no module and follows a
function into its defaults and closure, never its globals: a module-level object does not outlive
the check (measured), so a compiled object reachable from a test only through a module's globals
is not found.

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


def _class_attributes_holding_compiled_values(cls: type) -> list[str]:
    """Return the attributes of a test class, its bases' included, that reach a compiled object.

    Each name is read from the first class of the method resolution order that defines it, as
    attribute lookup reads it. Dunder names are skipped: they are Python's own machinery, and the
    ``__dict__`` descriptor reaches the class itself, so it would report every attribute again.
    ``pytestmark`` is skipped too: it holds the class's marks, which are searched as marks.

    Args:
        cls (type): The class a collected test is defined in.

    Returns:
        list[str]: ``"class attribute <name>"`` per such attribute, in resolution order.
    """
    seen: set[str] = set()
    held: list[str] = []
    for klass in cls.__mro__:
        for name, value in vars(klass).items():
            if name in seen:
                continue
            seen.add(name)
            if (name.startswith("__") and name.endswith("__")) or name == "pytestmark":
                continue
            if reaches_compiled_value(value):
                held.append(f"class attribute {name}")
    return held


def tests_holding_compiled_values(items: Iterable[pytest.Item]) -> list[str]:
    """Return one line per test function whose parameters, marks or class reach a compiled object.

    Args:
        items (Iterable[pytest.Item]): The collected items.

    Returns:
        list[str]: ``"<node id without parameters> (<sources>)"`` per offending function, in
        collection order, its sources the argument names, ``mark <name>`` and
        ``class attribute <name>`` entries involved.
    """
    sources: dict[str, list[str]] = {}
    by_class: dict[type, list[str]] = {}  # a class's tests share its search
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
        cls = item.cls if isinstance(item, pytest.Function) else None
        if cls is not None:
            if cls not in by_class:
                by_class[cls] = _class_attributes_holding_compiled_values(cls)
            held += by_class[cls]
        if held:
            entry = sources.setdefault(item.nodeid.split("[", 1)[0], [])
            entry += [name for name in held if name not in entry]
    return [f"{test} ({', '.join(names)})" for test, names in sources.items()]
