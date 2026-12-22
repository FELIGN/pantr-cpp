"""Quasi-interpolation onto tensor-product B-spline spaces (Lee-Lyche-Mørken).

This module provides :func:`quasi_interpolate_bspline`, a local quasi-interpolant
that maps a callable ``f`` to a :class:`~pantr.bspline.Bspline`.  It uses the
Lee-Lyche-Mørken local-spline-interpolation construction: for each basis function
``B_β`` the coefficient is a local, point-value functional
``λ_β(f) = Σ_k a_{β,k} f(x_{β,k})`` obtained by inverting a small collocation
matrix on a run of knot intervals inside ``supp(B_β)``.  The B-splines nonzero on the
run are linearly independent there, so the local interpolation recovers their exact
coefficients and the operator is a projector onto the spline space (``Q B_β = B_β``).

The run is one interval where the rounding of that functional is small enough, and wider
where it is not: from one interval the coefficient is an extrapolation, whose rounding
grows quickly with the degree (on uniform knots, faster than exponentially).  Where that
is not enough for the space as a whole, every run is widened.  A space for
which no run tried is accurate enough is refused
(``include/pantr/bspline/detail/llm_functional.hpp`` derives the bound).

The tensor-product operator is built and applied in C++
(``include/pantr/bspline/quasi_interpolate.hpp``): it lists the points to sample, this module
calls ``f`` on them, and C++ contracts the samples with the weights. :data:`QIKind` and
:func:`_evaluate_func` are shared with the hierarchical quasi-interpolant in
``_thb_quasi_interpolation``, which is staged the same way; :func:`_functionals` and
:func:`_interpolate` with ``pantr.mpi``.

Main exports:

- :func:`quasi_interpolate_bspline`: quasi-interpolate a callable onto a
  tensor-product :class:`~pantr.bspline.BsplineSpace`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
from numpy import typing as npt

from .._ext import ext
from ._bspline import Bspline
from ._bspline_space_nd import BsplineSpace

_cpp: Any = ext.bspline
"""The compiled quasi-interpolants (private; untyped: one class per dtype)."""

if TYPE_CHECKING:
    from collections.abc import Callable

QIKind = Literal["llm"]
"""Supported quasi-interpolation kinds (Lee-Lyche-Mørken local projector)."""


# ---------------------------------------------------------------------------
# Batched evaluation helper
# ---------------------------------------------------------------------------


def _evaluate_func(
    func: Callable[[npt.NDArray[np.float64]], npt.ArrayLike],
    points: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], int, bool]:
    """Evaluate ``func`` on a point array and normalize the output.

    Args:
        func (Callable): Called on ``(M, dim)`` points; returns ``(M,)`` or
            ``(M, rank)``.
        points (npt.NDArray[np.float64]): Points of shape ``(M, dim)``.

    Returns:
        tuple[npt.NDArray[np.float64], int, bool]: ``(values, rank, scalar)`` with
        ``values`` of shape ``(M, rank)``.

    Raises:
        ValueError: If the output is 0-D, has more than 2 dimensions, or its leading
            dimension does not match ``M``.
    """
    values = np.asarray(func(np.ascontiguousarray(points, dtype=np.float64)), dtype=np.float64)
    if values.ndim == 0:
        raise ValueError(
            f"func returned a 0-D scalar; expected shape ({points.shape[0]},) "
            f"or ({points.shape[0]}, rank)."
        )
    if values.ndim > 2:  # noqa: PLR2004
        raise ValueError(
            f"func returned a {values.ndim}-D array of shape {values.shape!r}; "
            f"expected shape ({points.shape[0]},) or ({points.shape[0]}, rank)."
        )
    if values.shape[0] != points.shape[0]:
        raise ValueError(f"func returned {values.shape[0]} values for {points.shape[0]} points.")
    if values.ndim == 1:
        return values.reshape(-1, 1), 1, True
    return values, int(values.shape[1]), False


# ---------------------------------------------------------------------------
# The two stages, shared with the distributed quasi-interpolant
# ---------------------------------------------------------------------------


def _functionals(
    space: BsplineSpace,
    whole: Any = None,  # noqa: ANN401
) -> Any:  # noqa: ANN401
    """Build the compiled local functionals of a space.

    Args:
        space (BsplineSpace): The space.
        whole (Any): The functionals of the space that ``space`` is a rank's window of.  A
            function on the window's border has lost part of its support, so a window is not
            refused.  Defaults to None: ``space`` is no window.

    Returns:
        Any: The compiled object (untyped: one class per dtype).

    Raises:
        ValueError: As :func:`quasi_interpolate_bspline`.
    """
    if space.dim == 0:
        # The previous release's message (NumPy's, from stacking no direction's points).
        raise ValueError("need at least one array to stack")
    cls = _cpp.QuasiInterpolationF32 if space.dtype == np.float32 else _cpp.QuasiInterpolationF64
    return cls(space._h) if whole is None else cls.of_window(space._h, whole)


def _interpolate(
    func: Callable[[npt.NDArray[np.float64]], npt.ArrayLike],
    space: BsplineSpace,
    functionals: Any,  # noqa: ANN401
) -> Bspline:
    """Sample a callable at the functionals' points and assemble its quasi-interpolant.

    Args:
        func (Callable): As :func:`quasi_interpolate_bspline`.
        space (BsplineSpace): The space.
        functionals (Any): :func:`_functionals` of it.

    Returns:
        Bspline: The quasi-interpolant.

    Raises:
        ValueError: If ``func`` returns an output with an invalid shape.
    """
    values, _rank, _scalar = _evaluate_func(func, functionals.points())
    coeffs = np.asarray(functionals.coefficients(np.ascontiguousarray(values)))
    return Bspline(space, coeffs.astype(space.dtype, copy=False))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def quasi_interpolate_bspline(
    func: Callable[[npt.NDArray[np.float64]], npt.ArrayLike],
    space: BsplineSpace,
    *,
    kind: QIKind = "llm",
) -> Bspline:
    """Quasi-interpolate a callable onto a tensor-product B-spline space.

    Builds the Lee-Lyche-Mørken local projector: a local, point-value functional per
    basis function whose weights come from inverting a small collocation block.  The
    operator reproduces the spline space (``Q B_β = B_β``) and is local.

    In floating point, each coefficient of a spline of the space comes back to within ``2**-17``
    (``get_default(np.float32)`` of :mod:`pantr.tolerance`) times the spline's largest
    coefficient, plus the cast to ``space.dtype``, when ``func`` returns its values accurate to
    double precision. At low degree the error is far smaller. The rounding of the functionals
    grows with the degree, though not at every step, and a space for which the bound on it
    exceeds that accuracy is refused. The degree where that starts depends on the knots and
    falls with the number of directions. An error in the values themselves can be amplified,
    by orders of magnitude at high degree, and is not covered: sample in double precision, also
    onto a ``float32`` space, whose own splines evaluate in single precision.

    The accuracy holds barring overflow and underflow: coefficients near the ends of the double
    range can come back less accurate, infinite or NaN.

    Args:
        func (Callable): Function to quasi-interpolate.  Called once on an
            ``(M, dim)`` point array and must return ``(M,)`` (scalar) or
            ``(M, rank)`` (vector-valued).  Unlike the lattice-based
            :func:`interpolate_bspline` / :func:`l2_project_bspline`, ``func``
            receives a flat point array because the QI samples scattered local points.
        space (BsplineSpace): The target tensor-product B-spline space.
        kind (QIKind): Quasi-interpolant kind.  Only ``"llm"`` (Lee-Lyche-Mørken) is
            currently supported.  Defaults to ``"llm"``.

    Returns:
        Bspline: A non-rational B-spline whose evaluation quasi-interpolates ``func``.

    Raises:
        TypeError: If ``space`` is not a :class:`~pantr.bspline.BsplineSpace`.
        ValueError: If ``kind`` is not recognized, ``space`` has no direction, a basis
            function of ``space`` has no knot interval of the domain in its support, the
            degree of ``space`` is too high for the accuracy above (the message names the
            highest lower degree accepted on the same knots, approximately: near it the
            verdict depends on rounding), or ``func`` returns an output with an invalid
            shape (0-D, more than 2-D, or wrong leading dimension).

    Note:
        The functionals are solved and applied in ``float64``; the Greville abscissae that
        choose where each is sampled are computed in ``space.dtype``.  The returned control
        points are cast to ``space.dtype`` at the end, so a ``float32`` space incurs a precision
        loss on the final cast.

    Example:
        >>> import numpy as np
        >>> from pantr.bspline import create_uniform_space, quasi_interpolate_bspline
        >>> space = create_uniform_space([2], [4])
        >>> qi = quasi_interpolate_bspline(lambda p: p[:, 0] ** 2, space)
        >>> bool(np.isclose(qi.evaluate(np.array([[0.3]])), 0.09))
        True
    """
    if not isinstance(space, BsplineSpace):
        raise TypeError(f"space must be a BsplineSpace; got {type(space).__name__!r}.")
    if kind not in get_args(QIKind):
        valid = ", ".join(repr(v) for v in get_args(QIKind))
        raise ValueError(f"Unknown kind {kind!r}; expected one of {valid}.")
    return _interpolate(func, space, _functionals(space))
