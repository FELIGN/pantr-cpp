"""Probe for issue #173: leaks one reference to a bound object, so nanobind reports it at exit.

Not to be merged: the pull request reverts it once CI has shown the leak check fail on it.
"""

import ctypes

from pantr.bspline import BsplineSpace1D


def test_leaks_a_space() -> None:
    """A linear space gets an extra reference nothing releases, as a binding bug would give it."""
    space = BsplineSpace1D([0.0, 0.0, 1.0, 1.0], 1)
    ctypes.pythonapi.Py_IncRef(ctypes.py_object(space))
    assert space.degree == 1
