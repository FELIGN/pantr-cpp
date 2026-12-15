"""Find tests whose parameters, marks or class attributes reach a compiled (nanobind) object.

Such an object is built when the test module is imported and stays reachable from the module's
marks, from the test class and from every collected item. With Python 3.14 and pytest 8 it is
still alive when nanobind checks for leaks at interpreter exit, so the run ends with a
``nanobind: leaked`` report that would hide a real reference leak (issues #160 and #172); why it
outlives that check is not established, and Python 3.12 and 3.13 free it first. Build the object
inside the test instead: parametrize over a factory, or over the arguments that build it.

The search covers parametrize values (fixture ``params`` included), mark arguments and the
attributes a test's class and the test classes enclosing it hold after import, their bases'
included, nothing else: an attribute set while tests run (in ``setup_class``, say) is not found,
nor is a test class pytest collects no test from. It enters no module and follows a function into
its defaults and closure, never its globals: a module-level object does not outlive the check
(measured), so a compiled object reachable from a test only through a module's globals is not
found.

The test suite's ``conftest.py`` calls :func:`tests_holding_compiled_values` after collection.
"""

from __future__ import annotations

import gc
import types
from collections.abc import Collection, Iterable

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


def reaches_compiled_value(value: object, *, opaque: Collection[object] = ()) -> bool:
    """Return whether a compiled object is reachable from ``value``.

    The search visits each object once, enters neither modules, frames nor the objects in
    ``opaque``, and follows functions through their defaults and closures only.

    Args:
        value (object): A parametrize value, a mark argument or a class attribute.
        opaque (Collection[object]): Further objects the search never enters. Defaults to none.

    Returns:
        bool: True if a compiled object is reachable from ``value``.
    """
    seen: set[int] = {id(o) for o in opaque}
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


def _class_attributes_holding_compiled_values(classes: tuple[type, ...]) -> list[str]:
    """Return the attributes of the classes of a test, bases included, that reach a compiled object.

    ``classes`` are the test classes a test is collected through, an enclosing one first: an
    attribute of an enclosing class prints the report too (measured on Python 3.14 with pytest 8).
    Every class of each method resolution order is searched, an attribute a subclass shadows
    included, since the base still holds it. The search from an attribute never enters those
    classes: each is searched here already, and many attributes lead back to their class (the
    ``__dict__``, ``__weakref__`` and slot descriptors, a method's ``__class__`` cell for
    ``super()``) or are one of them (a nested test class), which would name them all for the one
    attribute that holds the object. ``pytestmark`` is skipped: it holds the class's marks, which
    are searched as marks.

    Args:
        classes (tuple[type, ...]): The test classes a collected test sits in, outermost first.

    Returns:
        list[str]: ``"class attribute <name>"`` per such name, once, in resolution order.
    """
    searched = [klass for cls in classes for klass in cls.__mro__]
    held: list[str] = []
    for klass in searched:
        for name, value in vars(klass).items():
            source = f"class attribute {name}"
            if name == "pytestmark" or source in held:
                continue
            if reaches_compiled_value(value, opaque=searched):
                held.append(source)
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
    by_classes: dict[tuple[type, ...], list[str]] = {}  # a class's tests share its search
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
        classes = tuple(node.obj for node in item.listchain() if isinstance(node, pytest.Class))
        if classes:
            if classes not in by_classes:
                by_classes[classes] = _class_attributes_holding_compiled_values(classes)
            held += by_classes[classes]
        if held:
            entry = sources.setdefault(item.nodeid.split("[", 1)[0], [])
            entry += [name for name in held if name not in entry]
    return [f"{test} ({', '.join(names)})" for test, names in sources.items()]
