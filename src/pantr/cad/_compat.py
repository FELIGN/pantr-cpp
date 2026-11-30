"""B-spline compatibility: match degrees and knot vectors across objects.

Provides :func:`make_compat`, which takes N B-splines and returns new objects
that share the same degree along each specified axis, and the same number of
knots per interior knot class there.
This is the prerequisite for operations like ``create_ruled``,
``create_coons_surface``, and ``join`` that combine control points from
different B-splines.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .._ext import ext
from ..bspline import Bspline
from ..bspline._bspline import _index


def make_compat(
    *bsplines: Bspline,
    axes: int | Sequence[int] | None = None,
) -> list[Bspline]:
    """Make B-splines compatible along specified parametric axes.

    Returns new B-splines that share the same polynomial degree along
    the given axes and the same number of knots in each interior knot
    class there. Breakpoints within the first B-spline's knot tolerance
    of each other (``0.1 * 3`` against ``0.3``) are one class, as a space
    groups its own knots; the results then have equal numbers of knots
    there, whose values can differ within the class. Interior
    breakpoints that agree exactly give identical interior knots. The
    end classes are not matched: a B-spline whose end class holds more
    knots than another's keeps its extra basis functions. The geometric
    mapping of each B-spline is preserved up to the rounding of the
    knot insertion and degree elevation.

    The algorithm proceeds in three stages:

    1. **Same domain** -- remap knot vectors to the common envelope
       ``[min(starts), max(ends)]`` per axis.
    2. **Same degree** -- elevate each B-spline to the maximum degree
       per axis.
    3. **Merge knots** -- insert knots so all B-splines share the
       same interior knot classes with the maximum multiplicity; a
       B-spline lacking knots in a class gets them at its own knot
       there, or at the class's smallest breakpoint where it has none.

    Periodic B-splines are converted to open form before processing.

    Args:
        *bsplines: One or more B-splines to make compatible.
            All must have the same parametric dimension.
            If fewer than two are provided, returns them unchanged.
        axes: Parametric axes along which to operate.  ``None``
            (default) means all axes.  A single ``int`` or a sequence
            of ``int`` selects specific axes.

    Returns:
        list[Bspline]: New B-splines of equal degrees and equal numbers
        of knots per interior knot class along the specified axes, with
        identical interior knots there when the breakpoints agree
        exactly.

    Raises:
        ValueError: If B-splines have different parametric dimensions.
        ValueError: If any axis index is out of range.
        ValueError: If merging the knots would give a B-spline a class
            of more than ``degree + 1`` knots. At degree 0, which a space
            does not limit, a knot one input repeats is inserted as often
            into another, and the insertion refuses ("Inserting these
            knots would exceed the maximum multiplicity"); so, at positive
            degree too, are breakpoints of another input that chain into
            one class under the first B-spline's larger tolerance; with
            inputs of mixed precision, two merged knots that round to one
            ``float32`` value are refused the same way at degree 0, and
            by the ``float32`` space, naming the knot, at positive degree.
        ValueError: If a B-spline of degree 0 that repeats a knot is to
            be elevated to a higher degree of another input: the
            elevation refuses the repeat ("cannot walk a knot vector").
    """
    if axes is None:
        axis_list = None
    elif isinstance(axes, int):
        axis_list = [_index(axes)]
    else:
        axis_list = [_index(a) for a in axes]
    handles: list[Any] = [b._h for b in bsplines]
    made: list[Any] = ext.cad.make_compat(handles, axis_list)
    # An input the compatibility left as it was comes back as the same object, as before the port.
    return [
        b if type(h) is type(src) and h.same_rep(src) else Bspline._from_handle(h)
        for b, src, h in zip(bsplines, handles, made, strict=True)
    ]
