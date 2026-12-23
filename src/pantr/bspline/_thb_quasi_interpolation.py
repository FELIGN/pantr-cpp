r"""Quasi-interpolation onto THB spline spaces (Speleers-Manni, effortless).

This module provides :func:`quasi_interpolate_thb_spline`, the hierarchical
counterpart of :func:`~pantr.bspline.quasi_interpolate_bspline`.  Following
Speleers-Manni (2016), the hierarchical quasi-interpolant is assembled with no
inter-level coupling: each active hierarchical dof receives the coefficient of a
per-level tensor-product quasi-interpolant,

.. math::
    Q_H f = \sum_{\ell} \sum_{\beta \in A_\ell} \lambda^\ell_\beta(f)\,
            \operatorname{trunc}(B^\ell_\beta),

so ``c[d] = λ^{l}_β(f)`` for the active function ``(l, β)`` of global dof ``d``
(truncation already lives in the basis).  The per-level functional is the
Lee-Lyche-Mørken local projector, evaluated on **level-l active leaf cells** inside
``supp(B^l_β)``: one, or a box of them where one alone would round too much.  On such cells,
truncation zeros every coarser active function's component on the active ``B^l_β``, so
``λ^l_β(s) = c_β`` for any THB spline ``s`` and ``Q_H`` reproduces the THB space, up to
rounding.

The points to sample and the contraction of the samples with the weights are the C++ library's
(``pantr::thb::THBQuasiInterpolation``, ``include/pantr/thb/quasi_interpolate.hpp``); this module
calls ``func`` on the points in between.

Main exports:

- :func:`quasi_interpolate_thb_spline`: quasi-interpolate a callable onto a
  :class:`~pantr.bspline.THBSplineSpace`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, get_args

import numpy as np
from numpy import typing as npt

from .._ext import ext
from ._bspline_quasi_interpolation import QIKind, _evaluate_func
from ._thb_spline import THBSpline
from ._thb_spline_space import THBSplineSpace

if TYPE_CHECKING:
    from collections.abc import Callable

_cpp: Any = ext.bspline
"""The compiled THB quasi-interpolants (private; untyped: one class per dtype)."""

_F32 = np.dtype(np.float32)


def _functionals(
    space: THBSplineSpace,
    whole: Any = None,  # noqa: ANN401
) -> Any:  # noqa: ANN401
    """Build the compiled local functionals of a THB space.

    Args:
        space (THBSplineSpace): The space.
        whole (Any): The functionals of the space that ``space`` is a rank's window of.  A
            function on the window's border has lost part of its support, so a window is not
            refused.  Defaults to None: ``space`` is no window.

    Returns:
        Any: The compiled object (untyped: one class per dtype).

    Raises:
        ValueError: As :func:`quasi_interpolate_thb_spline`.
        RuntimeError: As :func:`quasi_interpolate_thb_spline`.
    """
    space._check_not_stale()
    f32 = space._root_space.dtype == _F32
    cls = _cpp.THBQuasiInterpolationF32 if f32 else _cpp.THBQuasiInterpolationF64
    return cls(space._h) if whole is None else cls.of_window(space._h, whole)


def _interpolate(
    func: Callable[[npt.NDArray[np.float64]], npt.ArrayLike],
    space: THBSplineSpace,
    functionals: Any,  # noqa: ANN401
) -> THBSpline:
    """Sample a callable at the functionals' points and assemble its quasi-interpolant.

    Args:
        func (Callable): As :func:`quasi_interpolate_thb_spline`.
        space (THBSplineSpace): The space.
        functionals (Any): :func:`_functionals` of it.

    Returns:
        THBSpline: The quasi-interpolant, scalar when ``func`` is.

    Raises:
        ValueError: If ``func`` returns an output with an invalid shape.
    """
    values, _rank, scalar = _evaluate_func(func, functionals.points())
    coeffs = np.asarray(functionals.coefficients(np.ascontiguousarray(values)))
    return THBSpline(space, coeffs[:, 0] if scalar else coeffs)


def quasi_interpolate_thb_spline(
    func: Callable[[npt.NDArray[np.float64]], npt.ArrayLike],
    space: THBSplineSpace,
    *,
    kind: QIKind = "llm",
) -> THBSpline:
    """Quasi-interpolate a callable onto a THB spline space.

    Assembles the Speleers-Manni hierarchical quasi-interpolant: every active dof gets
    the coefficient of the per-level Lee-Lyche-Mørken local projector, sampled on
    level-``l`` active leaf cells inside the function's support.  For the truncated
    (THB) basis this reproduces any THB spline, up to rounding; for the non-truncated (HB)
    basis it remains a valid local approximant but is not a projector.

    In floating point, each coefficient of a THB spline of the space comes back to within
    ``2**-17`` (``get_default(np.float32)`` of :mod:`pantr.tolerance`) times the spline's
    largest coefficient, when ``func`` returns its values accurate to double precision; the
    coefficients stay in double precision, also on a ``float32`` space. At low degree the error
    is far smaller. The rounding of the functionals grows with the degree, though not at every
    step, and faster for a function with few leaf cells of its own level in its support. A space
    for which the bound on it exceeds that accuracy is refused; the degree where that starts
    depends on the knots, the refinement and the number of directions. An error in the values
    themselves can be amplified, by orders of magnitude at high degree, and is not covered: sample
    in double precision, also onto a ``float32`` space, whose own splines evaluate in single
    precision.

    The accuracy holds barring overflow and underflow: coefficients near the ends of the double
    range can come back less accurate, infinite or NaN.

    Args:
        func (Callable): Function to quasi-interpolate.  Called once on an
            ``(M, dim)`` point array and must return ``(M,)`` (scalar) or
            ``(M, rank)`` (vector-valued).
        space (THBSplineSpace): The target hierarchical space.
        kind (QIKind): Quasi-interpolant kind.  Only ``"llm"`` (Lee-Lyche-Mørken) is
            currently supported.  Defaults to ``"llm"``.

    Returns:
        THBSpline: A THB spline whose evaluation quasi-interpolates ``func``.

    Raises:
        TypeError: If ``space`` is not a :class:`~pantr.bspline.THBSplineSpace`.
        ValueError: If ``kind`` is not recognized, if the degree of ``space`` is too high for
            the accuracy above (the message names the highest lower degree accepted on the same
            knots and grid, approximately: near it the verdict depends on rounding), or if
            ``func`` returns an output with an invalid shape (0-D, more than 2-D, or wrong
            leading dimension).
        RuntimeError: If the grid has been modified since ``space`` was constructed,
            or an active dof has no leaf cell at its level (inconsistent space).

    References:
        Hierarchical quasi-interpolation in truncated hierarchical spaces
        :cite:p:`speleers2016quasi`.
    """
    if not isinstance(space, THBSplineSpace):
        raise TypeError(f"space must be a THBSplineSpace; got {type(space).__name__!r}.")
    if kind not in get_args(QIKind):
        valid = ", ".join(repr(v) for v in get_args(QIKind))
        raise ValueError(f"Unknown kind {kind!r}; expected one of {valid}.")
    return _interpolate(func, space, _functionals(space))
