"""B-spline geometric objects: the Bspline class and evaluation helpers.

This module provides :class:`Bspline`, which pairs a
:class:`~pantr.bspline.BsplineSpace` with control points to represent a
parametric B-spline curve, surface, or volume. The value lives in the C++ library
(``pantr::bspline::Bspline``); evaluation at arbitrary points is done there too.
"""

from __future__ import annotations

import copy as _copy
import functools
import operator
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
from numpy import typing as npt

from .._bounds import _real, _restrict_bounds
from .._ext import ext
from ._bspline_derivative import _derivative_bspline
from ._bspline_eval import _evaluate_Bspline, _evaluate_Bspline_deriv
from ._bspline_locate import _locate_impl

_cpp: Any = ext.bspline
"""The compiled B-splines (private; untyped: one class per dtype)."""

_F32: np.dtype[np.float32] = np.dtype(np.float32)
_F64: np.dtype[np.float64] = np.dtype(np.float64)

if TYPE_CHECKING:
    from ..bezier import Bezier
    from ..quad import PointsLattice
    from ..transform import AffineTransform
    from ._bspline_space_1d import BsplineSpace1D
    from ._bspline_space_nd import BsplineSpace


class Bspline:
    """A parametric B-spline curve/surface defined by a space and control points.

    Combines a :class:`~pantr.bspline.BsplineSpace` (knot vectors, degrees)
    with a set of control points to represent a B-spline mapping.

    The value is immutable: the control points are copied in at construction and read-only, and
    the operations that take ``in_place=True`` replace the compiled value this object holds rather
    than writing into it. An array obtained from :attr:`control_points` before such an operation
    keeps the values it showed.

    Attributes:
        _h (Any): The compiled value (``BsplineF64`` or ``BsplineF32``): the space and the
            control points.
        _space (pantr.bspline.BsplineSpace): The multi-dimensional B-spline space, the object the
            B-spline was built from (so ``spline.space is`` that object).
        _shape (tuple[int, ...]): Control point shape ``(*num_basis, cp_size)``, where the last
            axis includes the homogeneous weight for rational.
        _is_rational (bool): Whether the B-spline is rational (NURBS).
        _dtype (np.dtype): ``float32`` or ``float64``.
        _beziers_cache (``npt.NDArray[np.object_] | None``): Cached Bézier
            decomposition, or ``None`` if not yet computed.
        _locate_cache (``Any``): The compiled point-inversion context (see :meth:`locate`),
            or ``None`` if not yet computed. Invalidated
            alongside ``_beziers_cache`` by the in-place mutators.

    The read-only control point view is read from ``_h`` on first use and kept in the instance
    (``control_points`` is a cached property that refuses assignment).
    """

    _h: Any
    _space: BsplineSpace
    _shape: tuple[int, ...]
    _is_rational: bool
    _dtype: np.dtype[np.float32] | np.dtype[np.float64]
    _beziers_cache: npt.NDArray[np.object_] | None
    _locate_cache: Any

    def __init__(
        self, space: BsplineSpace, control_points: npt.ArrayLike, is_rational: bool = False
    ) -> None:
        """Initialize a B-spline.

        Args:
            space (~pantr.bspline.BsplineSpace): The B-spline space.
            control_points (npt.ArrayLike): The control points: ``num_total_basis * cp_size``
                values, in any shape that flattens to ``(*num_basis, cp_size)`` in C order. They
                are copied, and must have the dtype of the space.
            is_rational (bool): Whether the B-spline is rational.

        Raises:
            ValueError: If the number of control points is not a multiple
                of the number of basis functions.
            ValueError: If the control points dtype does not match the
                B-spline space dtype.
            ValueError: If the B-spline has rank smaller than 1.
        """
        arr = np.asarray(control_points)
        dtype = space.dtype  # IndexError for a space with no direction, as before
        # The count is checked before the dtype, as before, with the compiled constructor's
        # message (the constructor checks it again, and the rank). It is checked here, and the
        # shape and flags below are set without a binding call, so that constructing costs
        # little more than the previous pure-Python constructor (design/python_wrappers.md).
        num_total = space.num_total_basis
        size = arr.size
        if size % num_total != 0:
            raise ValueError(
                "The number of control points must be a multiple of the number of basis "
                f"functions.Got {size} control points and {num_total} basis functions."
            )
        if arr.dtype != dtype:
            raise ValueError(
                f"The control points must have the same dtype as the B-spline space."
                f"Got {arr.dtype} control points and {dtype} B-spline space."
            )
        rational = bool(is_rational)
        f32 = dtype == _F32
        h = (_cpp.BsplineF32 if f32 else _cpp.BsplineF64)(
            space._h, arr if arr.flags.c_contiguous else np.ascontiguousarray(arr), rational
        )
        d = self.__dict__
        d["_h"] = h
        d["_space"] = space
        d["_shape"] = (*space.num_basis, size // num_total)
        d["_is_rational"] = rational
        d["_dtype"] = _F32 if f32 else _F64
        d["_beziers_cache"] = None
        d["_locate_cache"] = None

    def _set_handle(
        self,
        h: Any,  # noqa: ANN401
        space: BsplineSpace,
    ) -> None:
        """Hold a compiled value and cache what the properties return (DR-25).

        Args:
            h (Any): The compiled value.
            space (BsplineSpace): The space object it was built from.
        """
        d = self.__dict__
        d["_h"] = h
        d["_space"] = space
        d["_shape"] = tuple(h.shape)
        d["_is_rational"] = bool(h.is_rational)
        d["_dtype"] = _F32 if isinstance(h, _cpp.BsplineF32) else _F64
        d["_beziers_cache"] = None
        d["_locate_cache"] = None
        # Drop the control-point view of the previous value; the next read takes the new one.
        d.pop("control_points", None)

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle through the space and control points, with a subclass's attributes as state.

        Returns:
            tuple[Any, ...]: The rebuilding function, its arguments and the extra attributes.
        """
        return (
            _rebuild_bspline,
            (type(self), self._space, self.control_points, self._is_rational),
            _extra_state(self),
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore extra attributes, or rebuild from a previous release's pickle.

        A previous release pickled the plain attributes ``_space``, ``_control_points`` and
        ``_is_rational`` (and the caches); such a state rebuilds the compiled value from them and
        drops the caches.

        Args:
            state (dict[str, Any]): The pickled state.
        """
        state = dict(state)
        if "_control_points" in state:
            cp = state.pop("_control_points")
            space = state.pop("_space")
            Bspline.__init__(self, space, cp, bool(state.pop("_is_rational")))
            state.pop("_beziers_cache", None)
            state.pop("_locate_cache", None)
        self.__dict__.update(state)

    def __copy__(self) -> Bspline:
        """Copy: the new object shares the immutable compiled value and the space.

        Returns:
            Bspline: The copy, of the same class, with the same attributes.
        """
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        return new

    def __deepcopy__(self, memo: dict[int, Any]) -> Bspline:
        """Deep copy: shares the immutable compiled value and deep-copies the rest.

        The caches are not copied; the copy rebuilds them on demand.

        Args:
            memo (dict[int, Any]): The deep-copy memo.

        Returns:
            Bspline: The copy.
        """
        new = object.__new__(type(self))
        memo[id(self)] = new
        for key, value in self.__dict__.items():
            if key in _VALUE_ATTRS:
                new.__dict__[key] = value
            elif key in _CACHE_ATTRS:
                new.__dict__[key] = None
            else:
                new.__dict__[key] = _copy.deepcopy(value, memo)
        return new

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse assigning ``control_points``, a read-only property.

        Args:
            name (str): The attribute.
            value (object): The value.

        Raises:
            AttributeError: For ``control_points``.
        """
        if name == "control_points":
            raise AttributeError(
                f"property 'control_points' of {type(self).__name__!r} object has no setter"
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        """Refuse deleting ``control_points``, a read-only property.

        Args:
            name (str): The attribute.

        Raises:
            AttributeError: For ``control_points``.
        """
        if name == "control_points":
            raise AttributeError(
                f"property 'control_points' of {type(self).__name__!r} object has no deleter"
            )
        object.__delattr__(self, name)

    @property
    def dim(self) -> int:
        """Get the parametric dimension of the B-spline.

        Returns:
            int: Number of parametric dimensions (equals the dimension of the
            underlying B-spline space).
        """
        return len(self._shape) - 1

    @property
    def degree(self) -> tuple[int, ...]:
        """Get the B-spline degrees per parametric direction.

        Returns:
            tuple[int, ...]: Polynomial degree for each parametric dimension.
        """
        return self._space.degrees

    @property
    def space(self) -> BsplineSpace:
        """Get the underlying B-spline space.

        Returns:
            ~pantr.bspline.BsplineSpace: The multi-dimensional
            B-spline space defining the knot vectors and polynomial degrees.
        """
        return self._space

    @functools.cached_property
    def control_points(self) -> npt.NDArray[np.float32 | np.float64]:
        """Get the control points of the B-spline.

        Returns:
            npt.NDArray[np.float32 | np.float64]: Control point array with
            shape ``(*num_basis, rank)``, read-only: a view of the immutable value, which keeps
            the values it showed when it was read even after an in-place operation on this
            object.
        """
        # Read once and kept in the instance dict, so later reads cost no call; `__setattr__` and
        # `__delattr__` refuse the name, as they did for the plain property it replaces.
        cp: npt.NDArray[np.float32 | np.float64] = self._h.control_points
        return cp

    @property
    def is_rational(self) -> bool:
        """Check whether the B-spline is rational (NURBS).

        Returns:
            bool: True if the B-spline is rational (i.e., the last control point
            coordinate is a homogeneous weight), False otherwise.
        """
        return self._is_rational

    @property
    def rank(self) -> int:
        """Get the output rank of the B-spline.

        The rank is the number of value dimensions produced by the mapping.
        For a scalar field it is 1; for a 3D curve it is 3.  For rational
        B-splines the weight coordinate is excluded.

        Returns:
            int: Output rank of the B-spline.
        """
        rk = self._shape[-1]
        return rk - 1 if self._is_rational else rk

    @property
    def dtype(self) -> npt.DTypeLike:
        """Get the floating-point dtype of the B-spline.

        Returns:
            npt.DTypeLike: The numpy dtype (float32 or float64) of the control
            point array.
        """
        return self._dtype

    def _adopt(self, other: Bspline) -> None:
        """Replace the compiled value (and space) this object holds by another's.

        The in-place operations build the new B-spline and swap it in, so an array read from
        :attr:`control_points` earlier keeps the old values.

        Args:
            other (Bspline): The B-spline whose value is taken.
        """
        self._set_handle(other._h, other._space)

    @classmethod
    def _from_handle(
        cls,
        h: Any,  # noqa: ANN401
    ) -> Bspline:
        """Wrap a compiled B-spline that no Python B-spline stands behind.

        Used by the functions of :mod:`pantr.cad`, whose results are built in the compiled
        library: every direction gets a new Python space, built from the handle's direction.

        Args:
            h (Any): The compiled B-spline (``BsplineF64`` or ``BsplineF32``).

        Returns:
            Bspline: A plain ``Bspline`` over the value, whose space is built from the handle's
            directions.
        """
        from ._bspline_space_1d import BsplineSpace1D  # noqa: PLC0415
        from ._bspline_space_nd import BsplineSpace  # noqa: PLC0415

        spaces = [BsplineSpace1D._from_handle(n) for n in h.directions]
        result = object.__new__(cls)
        result._set_handle(h, BsplineSpace(spaces))
        return result

    def _from_result(
        self,
        h: Any,  # noqa: ANN401
        old: Sequence[BsplineSpace1D] | None = None,
    ) -> Bspline:
        """Wrap a compiled value an operation returned as a new B-spline.

        The directions the operation left alone keep their Python space objects.

        Args:
            h (Any): The compiled B-spline (of this B-spline's dtype).
            old (Sequence[BsplineSpace1D] | None): The Python space of each direction of ``h``
                that the operation may have left alone, in the order of ``h``'s directions
                (this B-spline's own, by default).

        Returns:
            Bspline: A plain ``Bspline`` over the value, whose space is built from the
            returned directions.
        """
        from ._bspline_space_1d import BsplineSpace1D  # noqa: PLC0415
        from ._bspline_space_nd import BsplineSpace  # noqa: PLC0415

        if old is None:
            old = self._space.spaces
        spaces = [
            o if n.same_rep(o._h) else BsplineSpace1D._from_handle(n)
            for n, o in zip(h.directions, old, strict=True)
        ]
        result = object.__new__(Bspline)
        result._set_handle(h, BsplineSpace(spaces))
        return result

    def evaluate(
        self,
        pts: npt.ArrayLike | PointsLattice,
        out: npt.NDArray[np.float32 | np.float64] | None = None,
    ) -> npt.NDArray[np.float32 | np.float64]:
        """Evaluate the B-spline at the given points.

        Args:
            pts (npt.ArrayLike | PointsLattice): The
                parametric points at which to evaluate the B-spline, shaped
                ``(n_pts, dim)`` or, for a 1D B-spline, either ``(n_pts,)`` or
                ``(n_pts, 1)``. Array-likes are converted; the dtype must match
                the B-spline's.
            out (npt.NDArray[np.float32 | np.float64] | None): Optional output
                array where the result will be stored. If None, a new array is
                allocated. This follows NumPy's style for output arrays.
                Defaults to None.

        Returns:
            npt.NDArray[np.float32 | np.float64]: B-spline values at the given
            points.

        Raises:
            ValueError: If the points have an unusable shape, if their dtype does
                not match the B-spline dtype, or if `out` has incorrect shape or
                dtype.

        Note:
            Special values are not guarded. A rational B-spline divides by the
            interpolated weight: a zero weight gives ``inf`` or ``nan`` and a ``nan``
            weight gives ``nan``, in the affected values only, with no error or
            warning. A ``nan`` control point reaches every value whose supporting
            functions include it, a zero basis value there included. A ``nan`` point
            is outside the domain and raises.
        """
        return _evaluate_Bspline(self, pts, out)

    def evaluate_derivatives(
        self,
        pts: npt.ArrayLike | PointsLattice,
        orders: int | Sequence[int],
        out: npt.NDArray[np.float32 | np.float64] | None = None,
    ) -> npt.NDArray[np.float32 | np.float64]:
        """Evaluate a specific partial derivative of the B-spline.

        Computes the single partial derivative specified by ``orders``,
        where ``orders[d]`` is the derivative order in parametric direction ``d``.
        For rational B-splines the generalised quotient rule is applied so that
        the returned values are derivatives of the projected mapping.

        Args:
            pts (npt.ArrayLike | PointsLattice): The
                parametric points at which to evaluate. For 1D B-splines, an
                array of shape ``(n_pts,)`` or ``(n_pts, 1)``, or a 1D
                :class:`~pantr.quad.PointsLattice`. For multi-dimensional
                B-splines, a 2D array of shape ``(n_pts, dim)`` or a
                :class:`~pantr.quad.PointsLattice` with matching dimension.
                Array-likes are converted; the dtype must match the B-spline's.
            orders (int | Sequence[int]): Derivative order(s). A single
                ``int`` is broadcast to all ``self.dim`` directions. A sequence
                must contain one non-negative integer per parametric direction
                (``len(orders) == self.dim``). Pass ``0`` (or ``[0, ..., 0]``)
                to obtain the function value (equivalent to :meth:`evaluate`).
            out (npt.NDArray[np.float32 | np.float64] | None): Optional
                pre-allocated output array with the same shape and dtype as the
                returned array (see below). Filled in-place and returned.
                Defaults to None.

        Returns:
            npt.NDArray[np.float32 | np.float64]: Mixed partial derivative
            values. Shape is ``(*pts_base_shape,)`` for scalar output or
            ``(*pts_base_shape, rank)`` for vector-valued output, where
            ``pts_base_shape`` is ``(n_pts,)`` for a points array or
            ``(*pts_grid_shape,)`` for a :class:`~pantr.quad.PointsLattice`.
            For rational B-splines the weight column is divided out and not
            included in the output.

        Raises:
            ValueError: If ``len(orders) != self.dim``, if any order is
                negative, if the points dtype does not match the B-spline dtype,
                or if ``out`` has incorrect shape or dtype. The orders are checked
                before the points.
            TypeError: If an order is not an integer (anything without
                ``__index__``).
            ZeroDivisionError: If the basis derivative recurrence divides by zero;
                ``out`` is then unwritten. No divisor is zero inside the domain. A
                point of the tolerance band outside it can meet one beside a span
                shorter than the rounding of its offset, as ``-1e-15`` on the
                unsnapped knots ``[0, 0, 0, 1e-32, 1, 1, 1]``.

        Note:
            Special values are not guarded. The quotient rule of a rational B-spline
            divides by the interpolated weight: a zero weight gives ``inf`` or
            ``nan`` and a ``nan`` weight gives ``nan``, in the affected values only,
            with no error or warning. A ``nan`` control point reaches every value
            whose supporting functions include it. A ``nan`` point is outside the
            domain and raises.

        Example:
            >>> import numpy as np
            >>> from pantr.bspline import create_uniform_space
            >>> spline = Bspline(create_uniform_space(2, 1), np.array([[0.0], [0.0], [1.0]]))
            >>> pts = np.array([[0.25], [0.75]])
            >>> np.allclose(spline.evaluate_derivatives(pts, 2), [2.0, 2.0])  # f(t) = t**2
            True
            >>> np.allclose(spline.evaluate_derivatives(pts, [2]), [2.0, 2.0])  # sequence form
            True
            >>> u_cp, v_cp = np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.0, 1.0])
            >>> srf = Bspline(create_uniform_space(2, [1, 1]), np.outer(u_cp, v_cp)[..., None])
            >>> uv = np.array([[0.3, 0.4]])
            >>> np.allclose(srf.evaluate_derivatives(uv, [1, 2]), [2.0])  # f = u*v**2, d3f/du dv2
            True
        """
        orders_seq: Sequence[int] = [orders] * self.dim if isinstance(orders, int) else orders
        return _evaluate_Bspline_deriv(self, pts, orders_seq, out)

    def locate(
        self,
        points: npt.ArrayLike,
        *,
        tol: float | None = None,
        max_iter: int = 30,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
        """Invert the mapping: find the parametric coordinates of physical points.

        The inverse of :meth:`evaluate`. Candidate knot-span cells come from a cached
        hierarchy over the per-cell control-point boxes (the convex-hull property), and
        each candidate is refined by Newton's method on ``F(xi) - x = 0``. The
        hierarchy is built on the first call and reused afterwards.

        Only square mappings are inverted (``rank == dim``), which covers planar and
        volumetric geometry maps. For a rational B-spline every weight must be
        strictly positive: the candidate search relies on the projected control points
        bounding the cell's image, which is false for a non-positive weight.

        Args:
            points (npt.ArrayLike): Physical points, shape ``(n, rank)``. A 1-D input is
                one point of ``rank`` coordinates, except when ``rank == 1``, where it is
                ``n`` scalar coordinates.
            tol (float | None): Convergence threshold on ``||F(xi) - x||_2``, as an
                absolute distance in physical units, governing where the iteration stops
                as well as what counts as found. ``None`` (default) separates the two:
                :func:`pantr.tolerance.get_default` for this B-spline's dtype times the
                larger of the control-point bounding-box diagonal and the largest
                coordinate magnitude is where the iteration stops, and the same tier
                times that length maximised against the physical length one ulp of a
                parametric coordinate spans is what counts as found. The second is what
                keeps the verdict reachable for a knot vector far from the parametric
                origin, whose coordinates a float64 resolves only to ``eps * |xi|``; the
                first is what keeps the answer as accurate as the geometry allows anyway.
                They are equal for a knot vector spanning ``[0, L]``. Defaults to None.
            max_iter (int): Maximum number of Newton steps per candidate cell.
                Defaults to 30.

        Returns:
            tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]: ``(cell_ids,
            ref_coords)``, both read-only. ``cell_ids`` has shape ``(n,)`` and holds
            flat knot-span cell ids in C-order over ``space.num_intervals`` -- the
            convention of :func:`pantr.grid.tensor_product_grid` and
            :class:`SpanwiseElementExtraction`. ``ref_coords`` has shape ``(n, dim)``
            and holds *parametric* (not cell-local) coordinates satisfying
            ``evaluate(ref_coords[i]) == points[i]`` within ``tol``, or -- when ``tol`` is
            ``None`` -- within the acceptance threshold described under ``tol`` above. That
            is the bar a coordinate is certified against and not usually the accuracy it
            carries, which is the tighter of the two thresholds wherever the map can deliver
            it. A point not on the mapping's image gets ``cell_ids[i] = -1`` and
            ``ref_coords[i] = nan``.

        Raises:
            NotImplementedError: If ``rank > dim`` (an embedded curve or surface, which
                needs a Gauss-Newton closest-point solve).
            ValueError: If ``rank < dim``, any direction is periodic, a rational
                B-spline has a non-positive weight, ``points`` has the wrong shape or a
                non-finite entry, ``max_iter < 1``, or ``tol`` is not positive and
                finite. Also when ``tol`` is ``None`` and the knot vector sits so far
                from the parametric origin that one ulp of a coordinate moves the image
                by more than the geometry's own size, since no default threshold can
                mean anything there; pass an explicit ``tol`` to ask anyway.

        Note:
            What is guaranteed is that ``evaluate(ref_coords[i])`` reproduces
            ``points[i]``, not that ``ref_coords[i]`` is a particular preimage. A
            mapping that folds (its Jacobian determinant changes sign) sends several
            parametric points to the same physical point, and any of them is a correct
            answer; only for an injective mapping does :meth:`locate` invert
            :meth:`evaluate` back to the coordinates it was called with.

            A point on an interior knot line legitimately belongs to either adjacent
            cell; ``ref_coords`` is unique but the reported ``cell_ids`` entry is
            whichever cell :meth:`pantr.grid.TensorProductGrid.locate_many` assigns.

            The inversion always runs in ``float64``: a ``float32`` B-spline is promoted
            to an exact ``float64`` copy, since a ``float32`` residual cannot be resolved
            below the ``float32`` tolerance preset. Evaluating the returned coordinates
            on the original ``float32`` B-spline therefore reproduces the query point to
            ``float32`` accuracy only.

            The default *acceptance* threshold grows with how far the knot vector sits
            from the parametric origin, because that is how far one ulp of a coordinate
            moves the image. A "found" verdict on such a geometry therefore asserts less
            than the same verdict on one parametrized from the origin, though the
            coordinate itself is still refined as far as the map allows. It stays a small
            fraction of the geometry for any ordinary knot vector; at a reach of ``1e13`` -- a knot
            span ten trillion times further from the origin than it is wide -- it reaches
            ``0.14`` of the bounding-box diagonal, and a point ten percent outside the
            image is reported found. Past ``1 / (64 * eps)`` the default is refused
            outright rather than served. Pass an explicit ``tol`` wherever the distance
            matters more than the default's derivation.

        Example:
            >>> import numpy as np
            >>> from pantr.bspline import create_uniform_space
            >>> u, v = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], indexing="ij")
            >>> surface = Bspline(create_uniform_space(1, [2, 2]), np.stack([u, v], axis=-1))
            >>> pts = np.array([[0.25, 0.75], [0.6, 0.3]])
            >>> cell_ids, ref_coords = surface.locate(surface.evaluate(pts))
            >>> cell_ids.tolist()
            [1, 2]
            >>> np.allclose(ref_coords, pts)
            True
        """
        return _locate_impl(self, points, tol, max_iter)

    def derivative(self, direction: int = 0, *, keep_degree: bool = False) -> Bspline:
        """Return a B-spline representing the first derivative in the given direction.

        Computes the hodograph: a new B-spline whose value at every parametric
        point equals the partial derivative of this B-spline with respect to
        parametric direction ``direction``.

        For non-rational B-splines of degree ``p`` in direction ``d``, the
        result has degree ``p - 1`` in direction ``d`` and the same degree in
        all other directions (or ``p`` when ``keep_degree=True``). For ``p >= 2``,
        a knot that repeats ``p + 1`` times in direction ``d`` would repeat one
        time too many at degree ``p - 1``, so one copy of it is dropped together with its basis
        function, which is identically zero there: the result has one control
        point fewer per such knot, and its values are unchanged.

        For rational B-splines (NURBS), the quotient rule is applied, producing
        a rational B-spline of degree ``2p`` in direction ``d``. That already
        exceeds ``p``, so ``keep_degree`` has no effect on a rational B-spline:
        both settings return degree ``2p``.

        Args:
            direction (int): Parametric direction for differentiation.
                Must be in ``[0, dim)``. Defaults to 0.
            keep_degree (bool): If ``True``, a non-rational result preserves the
                degree of the original B-spline by applying degree elevation after
                differentiation. This is useful, for instance, when computing
                derivatives of rational polynomials (in the numerator). It is
                ignored for a rational B-spline, whose derivative is already of
                higher degree than the original. Defaults to ``False``.

        Returns:
            Bspline: A new B-spline representing the derivative. A periodic direction's
                space keeps the ``tolerance`` its knots are grouped at: the input's, or for a
                rational B-spline that of the direction's open form.

        Raises:
            ValueError: If ``direction`` is out of range ``[0, dim)``.
            ValueError: If the degree in the given direction is 0.
            ValueError: If the call re-elevates and the differentiated direction's
                knot vector is not clamped, meaning a run of ``degree + 1`` equal
                knots at each end. Re-elevating is ``keep_degree=True`` and any
                rational field; elevation raises every knot's multiplicity, the end
                knots included, and needs those runs for every new control point to
                have a piece of the domain under it. Two things stay
                available on an unclamped direction: a non-rational
                ``keep_degree=False``, which asks nothing of the ends, and a
                direction of degree 1, whose hodograph is degree 0 and so has no
                end runs to lack.
            OverflowError: For a rational B-spline of degree above 514 in some
                direction: the quotient rule multiplies operands of its degrees, and
                :meth:`multiply` raises past a product degree of 1029. Or, as
                :meth:`multiply`, if finite control points give a non-finite product.
            ValueError: If the call re-elevates and the differentiated direction has
                an interior knot of multiplicity ``degree + 1`` (a ``C^-1`` knot): the
                hodograph then repeats that knot more than its own degree allows, and
                the elevation refuses it.
            ValueError: If the B-spline is rational and the differentiated direction
                is periodic with a seam that is not C^1 (seam multiplicity at least
                the degree). The derivative is discontinuous at the seam, so it has
                no periodic form.
            ValueError: If the B-spline is not rational, ``keep_degree=False``, and the
                differentiated direction is periodic of degree 2 or more with a C^0
                seam (seam multiplicity equal to the degree). The derivative would be
                discontinuous at the seam, which no periodic space of positive degree
                holds, so the call refuses before it builds one; differentiate
                :meth:`to_open_bspline` instead.

        Example:
            >>> import numpy as np
            >>> from pantr.bspline import create_uniform_space
            >>> f = Bspline(create_uniform_space(2, 1), np.array([[0.0], [0.0], [1.0]]))
            >>> fp = f.derivative()  # first derivative of a 1D curve; f(t) = t**2
            >>> fp.degree
            (1,)
            >>> np.allclose(fp.evaluate(np.array([[0.3]])), [0.6])  # f'(t) = 2t
            True
            >>> f.derivative().derivative().degree  # second derivative (composable)
            (0,)
            >>> f.derivative(keep_degree=True).degree  # derivative preserving degree
            (2,)
            >>> u_cp, v_cp = np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.0, 1.0])
            >>> srf = Bspline(create_uniform_space(2, [1, 1]), np.outer(u_cp, v_cp)[..., None])
            >>> srf.derivative(direction=1).degree  # partial derivative along direction 1
            (2, 1)
        """
        if direction < 0 or direction >= self.dim:
            raise ValueError(f"direction must be in [0, {self.dim}), got {direction}.")
        if self.space.spaces[direction].degree < 1:
            raise ValueError("Derivative of a degree-0 B-spline is not defined.")
        return _derivative_bspline(self, direction, keep_degree=keep_degree)

    def elevate_degree(self, degree_increments: int | Sequence[int]) -> Bspline:
        """Elevate the polynomial degree of the B-spline.

        Creates a new B-spline that represents the same mapping as the original
        one but with higher-order polynomial basis functions. This is achieved
        by increasing the degree in each parametric direction and adjusting the
        control points and knot vectors accordingly.

        Along a non-periodic direction every knot keeps its value bit for bit, its multiplicity
        raised by the increment, also in a space built with ``snap_knots=False``; the knots of a
        periodic direction outside its domain are rebuilt by the conversion back to periodic form.

        Accuracy (derived): along a direction of degree ``p`` elevated by ``t``, each coordinate of
        each new control point is within ``gamma_K * M`` of the exact elevation of the stored
        control points, with ``M`` the largest magnitude of that coordinate among them,
        ``gamma_K = K u / (1 - K u)``, ``u = 2**-53`` and ``K = 6 p t + 3 t**2 - t`` (about
        ``3 p + 1`` binary64 machine epsilons of ``M`` for ``t = 1``), on every knot vector
        accepted. A ``float32`` result adds ``2**-24 (1 + gamma_K) M + 2**-150``, the second term
        for a subnormal result. The stored control points of a rational B-spline are homogeneous,
        and the bound is on those. Elevating several directions composes the bounds, the exact
        elevation being an average with nonnegative weights; a ``float32`` result pays its rounding
        once per direction elevated. A periodic direction is elevated through its open form, whose
        conversions are outside this bound; the section "Periodic directions" of
        ``design/degree_elevation_error_bound.md`` bounds the three steps together, assuming among
        other things periodic knots that repeat exactly.

        The bound assumes finite data, ``(1 + gamma_K) M`` finite, ``M >= 2**(k - 1022)`` with
        ``k`` the least integer such that ``2**k >= p + t``, and gradual underflow. The last is an
        assumption on the floating-point environment that nothing checks: a library built with
        fast-math can set flush-to-zero or denormals-are-zero for the whole process, and the bound
        then fails at small ``M`` without any error. Measured under either mode, no excess appeared
        at ``M >= 2**-964`` in ``float64`` and ``M >= 2**-100`` in ``float32``; that floor is
        observed on a sample of cases, not derived.

        Special values: a NaN or infinite control point can make non-finite only the new control
        points whose closed support meets its own, and the others are computed without it; a
        coordinate that is ``-0.0`` at every control point stays ``-0.0``.

        Each new control point is an average of blossom values of one polynomial piece, formed by
        knot insertions whose weights lie in ``[0, 1]``, so no knot spacing amplifies rounding.

        Args:
            degree_increments (int | Sequence[int]): Number of degrees to
                increase. If an integer, the same increment is applied to all
                parametric directions. If a sequence, must have length equal
                to the B-spline dimension.

        Returns:
            Bspline: A new B-spline with elevated degrees. Each direction's space keeps
                that direction's ``tolerance``.

        Raises:
            ValueError: If any degree increment is negative.
            ValueError: If all degree increments are zero.
            ValueError: If the number of increments does not match the dimension.
            ValueError: If an elevated degree would exceed the largest degree
                B-spline elevation accepts, 54794158: the largest at which its
                rounding bound holds from any starting degree. The limit is nominal:
                the bound grows quadratically with the degree, and the cost grows as
                ``p**2 log p`` in the degree ``p`` per new control point and degree step.
            ValueError: If a direction to be elevated is not periodic and its knot
                vector is not clamped, meaning a run of ``degree + 1`` equal knots
                at each end. Elevation raises the multiplicity of every knot, the end
                knots included, and computes each new control point from a piece of
                the domain under it, which the first and last ones have only with
                those runs. A periodic direction is converted to its open form first,
                which refuses what :meth:`to_open_bspline` refuses, and is not held
                to clamped runs.
            ValueError: If a direction to be elevated is periodic of degree 0. Its
                elevated form repeats the seam ``increment + 1`` times, above the new
                degree, a discontinuous seam that no periodic space holds, so closing
                it again refuses it; elevate :meth:`to_open_bspline` instead.
            ValueError: If a knot of a direction to be elevated repeats more than
                ``degree + 1`` times (a space of degree 0 accepts one; its elevated
                form would repeat it more than the new degree allows).
            ValueError: As :meth:`to_periodic`, for a periodic direction to be elevated,
                whose elevated form is closed again. A valid spline meets this over
                distinct knots within the tolerance of each other, as only
                ``snap_knots=False`` keeps, over a ghost knot that rounds into the class
                of a domain end, and with knots or control points so small or so large
                that they, or a product of the two, leave the range of normal numbers.
            ValueError: If such distinct knots, grouped as one, repeat too often for the
                elevated degree.
        """
        if isinstance(degree_increments, int):
            increments = (degree_increments,) * self.dim
        else:
            increments = tuple(degree_increments)

        if len(increments) != self.dim:
            raise ValueError(
                f"Number of degree increments ({len(increments)}) "
                f"must match dimension ({self.dim})."
            )

        if any(inc < 0 for inc in increments):
            raise ValueError("Degree increments must be non-negative.")

        if all(inc == 0 for inc in increments):
            raise ValueError("At least one degree increment must be positive.")

        return self._from_result(self._h.elevate_degree([_index(inc) for inc in increments]))

    def reduce_degree(self, degree_decrements: int | Sequence[int]) -> Bspline:
        r"""Reduce the polynomial degree of the B-spline.

        Decomposes to Bézier segments, reduces each segment, and coarsens the
        knot vector to restore the original continuity structure.

        Unlike :meth:`elevate_degree`, this operation is **not exact** in
        general: the result is an approximation of the original mapping.

        Each Bézier segment is reduced on its own, to the closest lower-degree
        polynomial in :math:`L^2` among those reproducing the segment's endpoint
        values.  Adjacent segments therefore agree at every breakpoint bit for
        bit and the stitch is exactly C0, with neither side moved off its own
        optimum.  Knots are then removed to restore the original continuity
        structure, and that step, not the reduction, is what sets the final
        error on an open direction: it is a forced removal with no deviation
        bound, so the exact per-segment figure
        :meth:`~pantr.bezier.Bezier.degree_reduction_error` reports does not
        carry over to the assembled spline.

        A **periodic** direction has a second such step. The reduction runs on
        the open form and the periodic seam is then closed by a least-squares
        projection, also with no deviation bound, because the reduced spline no
        longer lies in the periodic subspace exactly -- for a smooth periodic
        spline that projection is percent-level, not round-off. So on a periodic
        direction neither of the two unbounded steps dominates by construction,
        and the error has to be measured rather than attributed.

        Args:
            degree_decrements (int | Sequence[int]): Number of degrees to
                reduce. If an integer, the same decrement is applied to all
                parametric directions. If a sequence, must have length equal
                to the B-spline dimension.

        Returns:
            Bspline: A new B-spline with reduced degrees. Each direction's space keeps
                that direction's ``tolerance``.

        Raises:
            ValueError: If any degree decrement is negative.
            ValueError: If all degree decrements are zero.
            ValueError: If the number of decrements does not match the dimension.
            ValueError: If any decrement exceeds the current degree in that
                direction.
            ValueError: If the object is rational and the reduction drives a
                control weight to zero or below.
            ValueError: If a direction to be reduced is not periodic and its knot
                vector is not clamped.
            ValueError: As :meth:`to_open_bspline`, for a periodic direction to be
                reduced, which is converted to open form first.
            ValueError: If a direction to be reduced is periodic and the reduction
                reaches degree 0, where a periodic knot vector has no ghost knots and
                the periodic form is the open one; reduce :meth:`to_open_bspline`
                instead.
            ValueError: If a direction to be reduced is periodic and the reduced
                space would have fewer than ``degree + 1`` basis functions
                (``degree`` the reduced one), which a periodic space needs: its seam
                and each interior breakpoint of multiplicity ``m`` count
                ``max(1, m - decrement)`` each. The call refuses before building the
                space, naming the count; reduce :meth:`to_open_bspline` instead.
            ValueError: As :meth:`to_periodic`, for a periodic direction to be reduced,
                whose reduced form is closed again. A valid spline meets this over a
                ghost knot that rounds into the class of a domain end, and with knots or
                control points so small or so large that they, or a product of the two,
                leave the range of normal numbers.
            ValueError: If distinct knots within the tolerance of each other, as only
                ``snap_knots=False`` keeps, grouped as one, repeat too often for the
                reduced degree.
        """
        if isinstance(degree_decrements, int):
            decrements = (degree_decrements,) * self.dim
        else:
            decrements = tuple(degree_decrements)

        if len(decrements) != self.dim:
            raise ValueError(
                f"Number of degree decrements ({len(decrements)}) "
                f"must match dimension ({self.dim})."
            )

        if any(dec < 0 for dec in decrements):
            raise ValueError("Degree decrements must be non-negative.")

        if all(dec == 0 for dec in decrements):
            raise ValueError("At least one degree decrement must be positive.")

        for d, dec in enumerate(decrements):
            if dec > self.degree[d]:
                raise ValueError(
                    f"Degree decrement ({dec}) in direction {d} exceeds "
                    f"current degree ({self.degree[d]})."
                )

        return self._from_result(self._h.reduce_degree([_index(dec) for dec in decrements]))

    def insert_knots(
        self,
        new_knots: npt.ArrayLike | Sequence[npt.ArrayLike | None],
    ) -> Bspline:
        """Return a geometrically equivalent B-spline with additional knots inserted.

        Args:
            new_knots (npt.ArrayLike | Sequence[npt.ArrayLike | None]):
                For a 1D B-spline, a flat non-empty 1D array-like of knot values
                to insert.  For multi-dimensional B-splines, a sequence of length
                ``dim`` where each element is a 1D array-like of knots to insert
                in that direction, or ``None`` to skip that direction.  At least
                one direction must have a non-empty array of knots to insert.
                Repeated values in an array insert the same knot multiple times.
                A value within the direction's tolerance of an existing knot is
                that knot: its multiplicity is raised and its value kept. In a
                non-periodic direction built with ``snap_knots=False``, which can
                hold several knots within the tolerance of each other, it is the
                nearest one.

        Returns:
            Bspline: New B-spline with the same geometry and refined knot vectors. Each
                direction's space keeps its ``tolerance``. The geometry can change in
                a periodic direction whose space, built with ``snap_knots=False``,
                holds distinct knots within the tolerance of each other: refining it,
                at any value, stores them all as the first of them, and the values of
                the spline at those knots can change by much more than rounding.

        Raises:
            ValueError: If the sequence length does not match ``dim`` (multi-dim case).
            ValueError: If all directions have empty or ``None`` knot arrays.
            ValueError: If any knot lies outside its direction's domain.
            ValueError: If any insertion would exceed maximum multiplicity.
            ValueError: If an inserted knot would join two knots into one: knots
                each within the direction's tolerance of the next group into one
                knot, so a knot within the tolerance of two neighbours that are not
                within it of each other would move one of them by more than the
                tolerance.
            ValueError: If a direction's space, built with ``snap_knots=False``,
                already holds such a run of knots: every insertion into it is refused.
            ValueError: If a periodic direction of positive degree gets values at its
                domain ends (the seam) that raise the seam multiplicity above the
                degree. Each such value, at either end, adds one copy of the seam, and
                a seam of more than ``degree`` copies is discontinuous, which no
                periodic space holds; the call refuses with the seam rule's message.
                Below that limit a seam knot is inserted, in a space whose seam is one
                copy less smooth, with the same values.
            ValueError: As :meth:`to_open_bspline`, for a periodic direction with knots
                to insert, which is converted to open form first.
            ValueError: If a direction with knots to insert is periodic of degree 0,
                where a periodic knot vector has no ghost knots, so the refined
                direction cannot be closed again; insert into
                :meth:`to_open_bspline` instead.
            ValueError: As :meth:`to_periodic`, for a periodic direction to be refined,
                whose refined form is closed again. A valid spline meets this over
                distinct knots within the tolerance of each other, as only
                ``snap_knots=False`` keeps, over a ghost knot that rounds into the class
                of a domain end, and with knots or control points so small or so large
                that they, or a product of the two, leave the range of normal numbers.

        References:
            Knot insertion and refinement :cite:p:`piegl1997nurbs`.
        """
        dtype = self.dtype

        if self.dim == 1:
            arr = np.asarray(new_knots, dtype=dtype)
            new_knots_per_dim: list[npt.NDArray[np.float32 | np.float64] | None] = [arr]
        else:
            seq = list(new_knots)  # type: ignore[arg-type]
            if len(seq) != self.dim:
                raise ValueError(
                    f"new_knots sequence length ({len(seq)}) must match dim ({self.dim})."
                )
            new_knots_per_dim = [None if nk is None else np.asarray(nk, dtype=dtype) for nk in seq]

        # Require at least one non-empty direction.
        if all(nk is None or nk.size == 0 for nk in new_knots_per_dim):
            raise ValueError(
                "At least one direction must have a non-empty array of knots to insert."
            )

        return self._insert_knots_per_direction(new_knots_per_dim)

    def _insert_knots_per_direction(
        self, new_knots_per_dim: list[npt.NDArray[np.float32 | np.float64] | None]
    ) -> Bspline:
        """Insert knots given per direction (``None`` or an empty array skips a direction).

        Args:
            new_knots_per_dim (list[npt.NDArray | None]): One array of the B-spline's dtype, or
                ``None``, per direction.

        Returns:
            Bspline: The refined B-spline.

        Raises:
            ValueError: If an array to insert is not 1D.
        """
        per_dim: list[npt.NDArray[np.float32 | np.float64] | None] = []
        for nk in new_knots_per_dim:
            if nk is None or nk.size == 0:
                per_dim.append(None)
                continue
            if nk.ndim != 1:
                raise ValueError(f"new_knots must be a 1D array-like, got shape {nk.shape}")
            per_dim.append(np.ascontiguousarray(nk))
        return self._from_result(self._h.insert_knots(per_dim))

    def remove_knots(
        self,
        knot_values: float | npt.ArrayLike | Sequence[npt.ArrayLike | None],
        *,
        num: int | None = None,
        tol: float | None = None,
    ) -> Bspline:
        """Return a B-spline with specified interior knots removed.

        Each listed knot value is removed up to *num* times (or as many as
        possible when ``num=None``), provided the geometric deviation stays
        within *tol*.

        With no ``tol`` the operation is **lossless**: only knots the spline does not
        actually need are removed, to within round-off (for a later copy of a knot,
        round-off amplified by the reconstruction, at most the conservative tier).
        For a rational B-spline that is the guarantee for its **homogeneous** form, the
        weighted points and the weights ``[w x, w]`` the floor and the deviation are
        taken on, and not for the projected curve: the weight column is graded against
        the same absolute floor as the coordinate columns, so the projected curve can
        move by more than round-off, by an amount that grows linearly with the
        coordinate scale over the weight. For a projected bound, pass a ``tol``.
        Not every such knot is removed: the test can overstate how far a removal moves
        the curve, and a copy it overstates past the floor stays.
        Removing a knot at the cost of a geometric error is a trade only the caller can
        price, so it has to be asked for by passing a ``tol``.

        Each removal reads and writes only the knots and control points near its knot (with
        no ``tol``, the first that needs the scale of the net reads all of it), so removing
        many values from a direction costs time linear in its number of knots (at a fixed
        degree) when the values are in increasing or decreasing order; out of order, each
        value also costs the control points between it and the one before.

        Args:
            knot_values (float | npt.ArrayLike | Sequence[npt.ArrayLike | None]):
                For a 1D B-spline, a single float or a 1D array-like of
                distinct interior knot values to remove. For multi-dimensional
                B-splines, a sequence of length ``dim`` where each element is a
                1D array-like of knot values to remove in that direction, or
                ``None`` to skip that direction. At least one direction must
                have a non-empty array of knot values.
            num (int | None): Maximum number of removals per distinct knot
                value. ``None`` (default) removes as many as possible (up to
                the current multiplicity, capped at the degree).
            tol (float | None): Largest change one removal may make, as a distance in
                the B-spline's own physical units (projected coordinates, for a rational
                B-spline). The first copy of a knot removed in a call changes the control
                net (the knot inserted back), and so the B-spline, by at most ``tol``, up
                to round-off and any difference between the value in ``knot_values`` and
                the stored knot. It goes whenever the removal that leaves one control point
                unmatched changes the net by at most ``tol - floor``: the change is the root
                sum of squares over the ``n`` control points tested at once, and ``floor``
                is that of ``None`` below, its ``scale`` the larger of the nets' with and
                without the knot. A smaller ``tol`` may remove the copy or keep it. A later
                copy in the same call has neither guarantee; remove one per call (``num=1``)
                to have both for each. Both need the copies of the knot stored equal and
                values far from the dtype's overflow and underflow limits. For a rational
                B-spline both are about the homogeneous form, at ``tol * min w_i / (1 + max
                ||P_i||)`` (``P_i`` the projected points, both taken before the direction's
                removals), so the projected B-spline can move by more. ``None`` (default)
                derives the round-off floor ``8 * (degree + 1) * eps * scale *
                sqrt(n)``, with ``scale = max(control-net bounding-box diagonal, largest
                ||P_i||)`` taken on the control net the removal runs on (the homogeneous
                one, for a rational B-spline, so the floor bounds its homogeneous form and
                not the projected curve, which can move by more) and ``n`` the number of
                control points the removal test spans at once (one for a curve, the
                product of the other directions' basis counts for a surface or a
                volume), so a knot is removed only when doing so is exact to the
                arithmetic. That is the floor for the first copy of a
                knot; each later copy removed in the same call amplifies the net's
                rounding by a factor fixed by the knots, and its floor is the first
                copy's times the ratio of that factor to the first copy's, never less
                than the first copy's and capped at the conservative tier ``4096 * eps *
                scale * sqrt(n)`` (below degree 512). A copy whose deviation exceeds its
                floor stays, except a first copy whose removal moves the control net, and
                so the B-spline (its homogeneous form, for a rational B-spline, not the
                projected curve), by no more than the first-copy floor, up to the
                rounding of one re-insertion, once the knot is inserted back: close to the
                start of a clamped domain the deviation is the net's rounding amplified
                far beyond that move. At a high degree ``None`` can keep a first copy that
                an explicit ``tol`` of the same size removes.

        Returns:
            Bspline: New B-spline with the same geometry (within tolerance)
            and reduced knot vectors. Each direction's space keeps its ``tolerance``.

        Raises:
            ValueError: If the B-spline is periodic in any direction.
            ValueError: If the sequence length does not match ``dim``
                (multi-dim case).
            ValueError: If all directions have empty or ``None`` knot arrays.
            ValueError: If any knot value is not found, is a boundary knot, or is
                not an interior knot of the domain (a ghost knot of an unclamped
                knot vector).
            ValueError: If a knot to remove is repeated more than ``degree + 1``
                times in the knot vector (a space of degree 0 accepts such a vector).
            TypeError: If ``num`` is not an integer.
        """
        # Periodic splines are not supported.
        for i, sp in enumerate(self._space.spaces):
            if sp.periodic:
                raise ValueError(
                    f"Knot removal is not supported for periodic B-splines "
                    f"(direction {i} is periodic)."
                )

        dtype = self.dtype

        if self.dim == 1:
            arr = np.atleast_1d(np.asarray(knot_values, dtype=dtype)).ravel()
            kv_per_dim: list[npt.NDArray[np.float32 | np.float64] | None] = [arr]
        else:
            seq = list(knot_values)  # type: ignore[arg-type]
            if len(seq) != self.dim:
                raise ValueError(
                    f"knot_values sequence length ({len(seq)}) must match dim ({self.dim})."
                )
            kv_per_dim = [
                None if kv is None else np.atleast_1d(np.asarray(kv, dtype=dtype)).ravel()
                for kv in seq
            ]

        # Require at least one non-empty direction.
        if all(kv is None or kv.size == 0 for kv in kv_per_dim):
            raise ValueError(
                "At least one direction must have a non-empty array of knot values to remove."
            )

        return self._from_result(
            self._h.remove_knots(
                [
                    None if kv is None or kv.size == 0 else np.ascontiguousarray(kv)
                    for kv in kv_per_dim
                ],
                None if num is None else _index(num),
                None if tol is None else _real(tol),
            )
        )

    def to_open_bspline(self) -> Bspline:
        """Return an open (clamped) non-periodic B-spline equivalent to this one.

        Converts each parametric direction to an open representation by inserting knots
        at the domain boundaries until each has multiplicity ``degree + 1``, then
        trimming any ghost knots outside the domain.  Works for 1D and multi-dimensional
        B-splines, and handles periodic, unclamped non-periodic, and mixed cases.

        For periodic splines the ``n_full = len(knots) - degree - 1`` control points are
        reconstructed by modulo-wrapping the ``n_periodic`` stored control points
        (``ctrl_full[i] = ctrl[i % n_periodic]``), and the Oslo algorithm is applied to
        this full set. The resulting open B-spline represents the mathematical periodic
        function defined by the periodic knot vector and the wrapped control points.

        Returns:
            Bspline: Open, non-periodic B-spline with clamped knot vectors.

        Raises:
            ValueError: If the B-spline is already open in every direction.
            ValueError: If a converted direction's space was built with ``snap_knots=False`` and
                holds a knot distinct from a domain end (the seam, for a periodic direction),
                within ``tolerance`` of it and inside the domain, which the result would hold
                beside its clamped end.
            ValueError: If a converted direction has more than ``degree + 1`` knots equal to a
                domain end (only a periodic space of degree 0 holds one: a space of positive degree
                refuses such a class).
        """
        return self._from_result(self._h.to_open())

    def restrict(
        self,
        bounds: tuple[float, float] | Sequence[tuple[float, float] | None],
    ) -> Bspline:
        """Return a B-spline restricted to a sub-region of the parametric domain.

        Extracts the portion of the B-spline defined on the given sub-domain by
        inserting knots at the new boundaries until they reach multiplicity
        ``degree + 1``, then extracting the relevant knot sub-vector and control
        points.  Skips insertion when a bound already coincides with a clamped
        domain endpoint.  Periodic directions are automatically converted to
        open form before restricting.  A bound in the domain (compared with its
        ends in ``float64``) and within the space's ``tolerance`` of a knot (the
        difference formed in the storage dtype) is taken as that knot.

        Args:
            bounds (tuple[float, float] | Sequence[tuple[float, float] | None]):
                For a 1D B-spline, a ``(lower, upper)`` tuple defining the new
                domain.  For multi-dimensional B-splines, a sequence of length
                ``dim`` where each element is a ``(lower, upper)`` tuple for
                that direction, or ``None`` to keep the full domain in that
                direction.  At least one direction must have non-``None`` bounds
                that actually restrict the domain.

        Returns:
            Bspline: New B-spline defined on the restricted domain. Each restricted
            direction's space keeps the parent direction's ``tolerance`` (as
            :meth:`BsplineSpace1D.restrict` does), so knots that are one knot of the
            parent stay one knot of the result.

        Raises:
            TypeError: If ``bounds`` (1D), or an element of it other than ``None`` (multi-dim),
                is not a sequence (a list, a tuple, a 1D array), holds a ``None``, or is a pair
                with an entry that is not a real number, a NumPy complex number included.
            TypeError: If ``bounds`` is not iterable (multi-dim).
            ValueError: If ``bounds`` (1D), or an element of it (multi-dim), is a sequence
                without a ``None`` that has other than two entries, such as the multi-dimensional
                form ``[(lower, upper)]`` given to a 1D B-spline.
            ValueError: If the sequence length does not match ``dim`` (multi-dim).
            ValueError: If all directions are ``None`` or match the full domain.
            ValueError: If any bound lies outside its direction's domain, an integer too large
                for a float included.
            ValueError: If ``lower >= upper`` in any direction.
            ValueError: If ``lower`` and ``upper``, taken as knots, are within ``tolerance``
                of each other.
            ValueError: If the space was built with ``snap_knots=False`` and a knot distinct
                from a bound, within ``tolerance`` of it, would lie inside the result beside its
                clamped end.
            ValueError: As :meth:`to_open_bspline`, for a periodic direction, which is converted
                to open form first.
        """
        return self._from_result(self._h.restrict(_restrict_bounds(bounds, self.dim)))

    def split(self, direction: int, value: float) -> tuple[Bspline, Bspline]:
        """Split the B-spline into two at a parameter value in one direction.

        Inserts knots at ``value`` until the multiplicity reaches
        ``degree + 1``, then extracts the left and right sub-splines.
        Periodic directions are automatically converted to open form before
        splitting.  A ``value`` within the space's ``tolerance`` of a knot (the
        difference formed in the storage dtype) is taken as that knot.

        Args:
            direction (int): Parametric direction along which to split.
                Must be in ``[0, dim)``.
            value (float): Parameter value at which to split.  Must lie
                strictly inside the domain of the specified direction (further
                than its ``tolerance`` from both ends), both as given and as
                taken onto a knot.

        Returns:
            tuple[Bspline, Bspline]: A pair ``(left, right)`` of B-splines.
            The left sub-spline has domain ``[domain_start, value]`` and
            the right has domain ``[value, domain_end]`` in the split
            direction, ``value`` as taken onto a knot, and both keep the parent
            direction's ``tolerance``. Other directions are unchanged.

        Raises:
            ValueError: If ``direction`` is out of range ``[0, dim)``.
            ValueError: If ``value`` is not strictly inside the domain.
            ValueError: If the space was built with ``snap_knots=False`` and a knot distinct
                from ``value``, within ``tolerance`` of it, would lie inside a half beside its
                clamped end.
            ValueError: As :meth:`to_open_bspline`, for a periodic direction, which is converted
                to open form first.

        Example:
            >>> import numpy as np
            >>> from pantr.bspline import create_uniform_space
            >>> spline = Bspline(create_uniform_space(2, 3), np.arange(5.0).reshape(5, 1))
            >>> left, right = spline.split(0, 0.5)
            >>> np.allclose(left.space.spaces[0].domain, [0.0, 0.5])
            True
            >>> np.allclose(right.space.spaces[0].domain, [0.5, 1.0])
            True
        """
        left, right = self._h.split(_index(direction), _real(value))
        return self._from_result(left), self._from_result(right)

    def to_periodic(self, continuity: int | tuple[int | None, ...] | None = None) -> Bspline:
        """Return a periodic B-spline equivalent to this one.

        Converts each non-periodic parametric direction to a periodic
        representation with the requested continuity at the seam (the domain
        boundary where the periodic function wraps around).  Directions that
        are already periodic are left unchanged.

        The conversion performs an exact change of basis: the Oslo algorithm
        defines the linear map from periodic control points (with modulo
        wrapping) to open control points, and inverting this map via QR
        factorization recovers the periodic representation.

        Warning:
            This method assumes the B-spline represents an inherently periodic
            function — i.e., the function values and derivatives match at the
            domain boundaries up to the requested continuity order.  If the
            function is not periodic, the result will **not** represent the
            same geometry.  Gross violations raise ``ValueError`` (via a
            residual check), but small deviations may pass silently.  Use
            :meth:`to_open_bspline` on the result to verify round-trip
            fidelity if in doubt.

        Args:
            continuity (int | tuple[int | None, ...] | None): Target continuity
                at the seam per direction.  ``None`` (default) requests maximum
                regularity ``C^{p-1}`` in every non-periodic direction.  An
                integer applies to all non-periodic directions; a tuple specifies
                per-direction values where ``None`` entries skip that direction
                (leave it unchanged).  Integer values must satisfy
                ``0 <= continuity <= degree - 1``.

        Returns:
            Bspline: B-spline with the requested directions made periodic. Each
                converted direction's space keeps that direction's ``tolerance``.

        Raises:
            ValueError: If no direction would be converted (all already periodic
                or all skipped via ``None`` in the tuple).
            ValueError: If ``continuity`` is a tuple whose length is not the dimension.
            ValueError: If the function is not periodic (endpoint mismatch
                or residual exceeds tolerance).
            ValueError: If ``continuity`` is out of range.
            ValueError: If a converted direction would hold fewer than ``degree + 1``
                periodic basis functions, that is, if the seam multiplicity
                ``degree - continuity`` and the multiplicities of the interior knots add up
                to less than ``degree + 1`` ("Not enough knots for the specified degree").
            ValueError: If a direction's space, built with ``snap_knots=False``,
                holds in its domain a run of knots each within the tolerance of the
                next but not of each other, which no periodic knot vector holds as
                one knot.
            ValueError: If a converted direction's space was built with
                ``snap_knots=False`` and holds a knot distinct from a domain end,
                within ``tolerance`` of it and inside the domain, which the clamped
                form would hold beside its clamped end.
            ValueError: If a ghost knot of the periodic knot vector rounds to within
                ``tolerance`` of the domain start, or joins the class of the domain end
                (knots each within ``tolerance`` of the next) where that class then holds
                more than ``degree`` knots, which no periodic space holds.
            ValueError: If the domain's length overflows the knot type, which leaves the
                ghost knots of the periodic knot vector infinite.
            ValueError: If a coordinate's periodic control points would exceed
                the largest finite value of the control points' type.
        """
        cont: list[int | None]
        if continuity is None:
            cont = [_CONVERT_DEFAULT] * self.dim
        elif isinstance(continuity, int):
            cont = [_index(continuity)] * self.dim
        else:
            cont = [None if c is None else _index(c) for c in continuity]
        return self._from_result(self._h.to_periodic(cont))

    def to_bezier(self, *, copy: bool = True) -> Bezier:
        """Convert to an equivalent Bézier.

        Extracts a :class:`~pantr.bezier.Bezier` from this B-spline when
        it represents a single polynomial patch (one element per direction).
        Periodic and non-open B-splines are automatically converted to open
        form before the check.

        Args:
            copy (bool): If ``True`` (default), the control points are
                deep-copied into the new Bézier.  If ``False``, the Bézier
                shares this B-spline's own read-only control point array and keeps it
                alive (a B-spline with Bézier-like knots), or owns the freshly allocated
                array produced by the open-form conversion.

        Returns:
            ~pantr.bezier.Bezier: Equivalent Bézier representation.

        Raises:
            ValueError: If the B-spline has more than one element per
                direction and cannot be represented as a single Bézier.
        """
        from ..bezier import Bezier as BezierCls  # noqa: PLC0415

        return BezierCls._from_handle(self._h.to_bezier(bool(copy)))

    def to_beziers(self) -> npt.NDArray[np.object_]:
        """Decompose into Bézier patches.

        Decomposes the B-spline into its constituent Bézier patches by applying
        Bézier extraction operators direction by direction.  Periodic directions
        are automatically converted to open form first.

        The result is cached: the first call computes and stores the
        decomposition; subsequent calls return the cached array.  In-place
        mutations (``reverse``, ``permute_directions``, ``transform`` with
        ``in_place=True``) invalidate the cache.

        Returns:
            ``npt.NDArray[np.object_]``: Array of :class:`~pantr.bezier.Bezier`
            objects with shape ``(*num_intervals)`` following the tensor-product
            interval structure.  For a 1D B-spline with 3 intervals the shape
            is ``(3,)``.  For a 2D surface with 3x2 intervals the shape is
            ``(3, 2)``.  The Bézier control points are read-only.

        Example:
            >>> import numpy as np
            >>> from pantr.bspline import create_uniform_space
            >>> spline = Bspline(create_uniform_space(2, 3), np.arange(5.0).reshape(5, 1))
            >>> beziers = spline.to_beziers()
            >>> beziers.shape
            (3,)
            >>> beziers[0].degree
            (2,)

        References:
            Bézier extraction of NURBS :cite:p:`borden2011bezier` (and its
            T-spline generalization :cite:p:`scott2011tsplines`).
        """
        if self._beziers_cache is None:
            self._beziers_cache = self._decompose()
        return self._beziers_cache

    def _decompose(self) -> npt.NDArray[np.object_]:
        """Build the object array of the Bézier patches of every element.

        Returns:
            ``npt.NDArray[np.object_]``: The patches, shaped as the elements per direction.
        """
        from ..bezier import Bezier as BezierCls  # noqa: PLC0415

        extents, handles = self._h.to_beziers()
        # Every patch has the same shape: `degree + 1` per direction, then the coordinates.
        shape = (*(d + 1 for d in self._space.degrees), self._shape[-1])
        flat = np.empty(len(handles), dtype=object)
        for i, h in enumerate(handles):
            patch = object.__new__(BezierCls)
            patch._set_handle(h, shape, self._dtype)
            flat[i] = patch
        result: npt.NDArray[np.object_] = flat.reshape(tuple(extents))
        return result

    def multiply(self, other: Bspline) -> Bspline:
        """Return the exact pointwise product of this B-spline and another.

        Given B-splines ``self`` and ``other`` over the same parametric
        domain, returns a new B-spline ``h`` such that ``h(t) = self(t) *
        other(t)`` for all ``t`` in the domain.  The result lives in the product
        space of degree ``p_d + q_d`` per direction where ``p_d`` and ``q_d``
        are the degrees of the two operands in direction *d*.

        Both non-rational and rational (NURBS) operands are supported.  A
        non-rational operand is promoted to rational (unit weights) when the
        other is rational.

        Where a degree-0 operand's repeated knot makes a breakpoint of a
        product of positive degree repeat more than ``degree + 1`` times (the
        product's degree), the extra copies are dropped with their identically
        zero basis functions: the product has fewer control points and the same
        values.

        The product degree ``r_d = p_d + q_d`` of each direction is limited to 1029:
        the Bernstein product needs the binomial coefficients of degree ``r_d`` as
        floats, and past that they overflow (``OverflowError``). No size limit is
        imposed. The projection below holds its matrix by its banded rows, so its
        memory grows as ``m_d (r_d + c_d)`` where its QR answers, and as ``m_d n_d``
        where it falls back to the dense SVD; the conversion of a periodic direction
        holds its system by banded rows and ``k_d`` dense columns (symbols below), so
        its memory grows as ``n_d (w_d + k_d + c_d)``, and that of an unclamped one
        by banded rows alone, ``n_d (w_d + c_d)``. The cost is that of three steps. Each
        element's Bernstein product multiplies every coefficient of one operand by
        every coefficient of the other: ``prod_d (p_d + 1) (q_d + 1)`` products per
        element and component. Each direction whose minimal knots differ from the
        Bezier ones is then projected onto them by a banded least-squares solve.
        With ``m_d`` the number of Bezier coefficients in the direction, ``n_d`` the
        product's control points there and ``c_d`` the number of coefficients of the
        other directions times the components, it costs ``O(m_d r_d (r_d + c_d))``
        to build the matrix's banded rows and factor it by a QR. A solution that is
        not finite makes the QR decline, and the projection is then solved by a dense
        SVD costing ``O(m_d n_d (n_d + c_d))``, its matrix formed dense. Last, a
        direction that is not open is converted to its periodic or unclamped form.
        Its system is formed as the product of two refinement matrices' banded
        rows, ``O(n_d r_d^2)``, its rows the open product's coefficients in the
        direction, about ``n_d``. A periodic direction solves it by a banded QR
        costing ``O(n_d (w_d + k_d) (w_d + k_d + c_d))``, with ``w_d`` the band width
        of the system's rows and ``k_d`` the columns the periodic wrap makes dense:
        the system has full column rank, so no rank test is needed. A product of
        degree 0 whose knots give a basis function of empty support makes it
        rank-deficient, and it is then solved by a dense SVD costing ``O(n_d^3)``.
        An unclamped direction's system is the identity but for a block of at most
        ``e_d = min(p_d, q_d)`` rows and columns at each end, so its solve copies the
        other coefficients and solves those two blocks by a truncated SVD, costing
        ``O(e_d^3 + e_d w_d + (e_d^2 + n_d) c_d)``, the ``e_d w_d`` reading the blocks
        from the rows: while ``(e_d^2 + n_d) c_d`` stays below ``n_d r_d^2``, the
        conversion costs about what forming its system does. As observed, the
        truncation keeps ``float32`` coefficients small on uniform operands of high
        degree; on an operand whose exterior knots cluster at an end of its domain
        it drops coefficients the values need, and the product's ``float32`` values
        lose accuracy.

        NaN and infinite control points (weights included) are not refused. The
        Bernstein product carries a non-finite coefficient of an operand's Bézier
        form to the control points whose formula reads it; an operand brought to
        that form by knot insertion, or from periodic to open form, can spread one
        non-finite control point to Bézier coefficients that do not depend on it,
        so the product's non-finite entries can reach beyond those depending on
        the point. In each least-squares step above (the projection, the conversion)
        a column of control points along the direction, at one coordinate and one
        index of the other directions, whose right-hand side holds a NaN or an
        infinity is NaN throughout and is not solved; the other columns are solved
        as for finite data. So where every direction is re-expressed, a coordinate
        holding a non-finite control point of a function of non-empty support is
        NaN in every control point. Where some direction is re-expressed, every
        column along it that holds the point is NaN, so no infinity is left in
        that coordinate; an infinity stays infinite only where no direction is
        re-expressed. The coefficient of a function of empty support (a degree-0
        operand's repeated knot) is not read, whatever its value.

        Args:
            other (Bspline): The second B-spline operand. Must have the
                same dimension, dtype, rank, and parametric domain as ``self``.

        Returns:
            Bspline: A new B-spline representing ``self * other``. A periodic direction's
                space has the ``tolerance`` of the open product's space, at which its knots
                are grouped.

        Raises:
            ValueError: If the operands have different dimensions.
            ValueError: If the operands have different dtypes.
            ValueError: If the operands have different ranks.
            ValueError: If the operands have different parametric domains.
            ValueError: If knots of the operands, separate classes of each, chain
                within the tolerance into one class of more than ``degree + 1``
                knots: refused by the product's space, naming the first class of
                its knot vector above the product's ``degree + 1``, or earlier by
                the knot insertion that brings an operand to Bezier form
                ("Inserting these knots would exceed the maximum multiplicity",
                the operand's ``degree + 1``).
            ValueError: If a direction is periodic in both operands, of degree 0 in
                one and positive in the other. The product's seam would be
                discontinuous, which no periodic space of positive degree holds, so
                the call refuses before it builds one, naming the direction and the
                operand degrees; multiply the :meth:`to_open_bspline` forms instead.
            OverflowError: If finite control points give a non-finite product
                control point: in the Bernstein product (see
                :meth:`pantr.bezier.Bezier.multiply`), or in a least-squares step (the
                projection onto the minimal knots, the conversion to periodic or
                unclamped form), whose ``float32`` solution at high degree can be larger
                than the values. A NaN or an infinity in the control points spreads as
                NaN through the solutions that read it, without raising; the step's
                other solutions are still checked.
            OverflowError: If a direction's product degree exceeds 1029, past which
                its binomial coefficients overflow a float.

        Note:
            The boundary structure of the operands is preserved per direction:
            both periodic → periodic, both non-open → non-open, either open → open.

        Example:
            >>> import numpy as np
            >>> from pantr.bspline import create_uniform_space
            >>> f = Bspline(create_uniform_space(1, 1), np.array([[0.0], [1.0]]))  # f(t) = t
            >>> g = Bspline(create_uniform_space(1, 1), np.array([[0.0], [1.0]]))  # g(t) = t
            >>> h = f.multiply(g)
            >>> h.degree
            (2,)
            >>> np.allclose(h.evaluate(np.array([[0.5]])), [0.25])  # (f g)(t) = t**2
            True
            >>> np.allclose((f * g).evaluate(np.array([[0.5]])), [0.25])  # same via __mul__
            True
        """
        # The checks whose messages spell a NumPy dtype stay here, in the previous release's
        # order and words (its one-direction and multi-direction paths worded them differently);
        # the compiled product repeats the dimension and rank checks and checks the domains.
        if self.dim == 1:
            if other.dim != 1:
                raise ValueError(f"g must be a 1D B-spline, got dim={other.dim}")
            if np.dtype(self.dtype) != np.dtype(other.dtype):
                raise ValueError(
                    f"f and g must have the same dtype, got {self.dtype} and {other.dtype}"
                )
            if self.rank != other.rank:
                raise ValueError(
                    f"f and g must have the same rank, got {self.rank} and {other.rank}"
                )
        else:
            if other.dim != self.dim:
                raise ValueError(
                    "f and g must have the same parametric dimension. "
                    f"Got f.dim={self.dim} and g.dim={other.dim}."
                )
            if self.dtype != other.dtype:
                raise ValueError(
                    f"f and g must have the same dtype. Got {self.dtype} and {other.dtype}."
                )
            if self.rank != other.rank:
                raise ValueError(
                    f"f and g must have the same rank. Got {self.rank} and {other.rank}."
                )
        return self._from_result(self._h.multiply(other._h))

    __mul__ = multiply

    # ------------------------------------------------------------------
    # Reverse and permute
    # ------------------------------------------------------------------

    @overload
    def reverse(self, direction: int = ..., *, in_place: Literal[False] = ...) -> Bspline: ...

    @overload
    def reverse(self, direction: int = ..., *, in_place: Literal[True]) -> None: ...

    def reverse(self, direction: int = 0, *, in_place: bool = False) -> Bspline | None:
        """Reverse the orientation of one parametric direction.

        Flips the control points along the given parametric axis and reflects
        the corresponding knot vector so that the mapping is reparametrised in
        the opposite sense along that direction.

        Args:
            direction (int): Parametric direction to reverse. Must be in
                ``[0, dim)``. Defaults to 0.
            in_place (bool): If ``True``, modify this B-spline in place and
                return ``None``. If ``False`` (default), return a new B-spline.

        Returns:
            Bspline | None: The reversed B-spline, or ``None`` when
            ``in_place=True``. The reversed direction keeps its ``tolerance``.

        Raises:
            ValueError: If ``direction`` is out of range ``[0, dim)``.

        Example:
            >>> import numpy as np
            >>> from pantr.bspline import create_uniform_space
            >>> srf = Bspline(create_uniform_space(1, [1, 1]), np.arange(8.0).reshape(2, 2, 2))
            >>> rev = srf.reverse(direction=0)
            >>> rev.control_points[:, 0, 0].tolist()
            [4.0, 0.0]
            >>> srf.reverse(direction=1, in_place=True)  # mutates in place, returns None
            >>> srf.control_points[0, :, 0].tolist()
            [2.0, 0.0]
        """
        result = self._from_result(self._h.reversed(_index(direction)))
        if in_place:
            self._adopt(result)
            return None
        return result

    @overload
    def permute_directions(
        self, permutation: Sequence[int], *, in_place: Literal[False] = ...
    ) -> Bspline: ...

    @overload
    def permute_directions(
        self, permutation: Sequence[int], *, in_place: Literal[True]
    ) -> None: ...

    def permute_directions(
        self, permutation: Sequence[int], *, in_place: bool = False
    ) -> Bspline | None:
        """Reorder the parametric directions according to a permutation.

        Given a permutation ``[i_0, i_1, …]``, the new direction ``k`` is
        the old direction ``permutation[k]``. For example, ``[1, 2, 0]`` on
        a 3D volume maps old direction 1 → new 0, old 2 → new 1, old 0 → new 2.

        Args:
            permutation (Sequence[int]): A permutation of ``range(dim)``.
            in_place (bool): If ``True``, modify this B-spline in place and
                return ``None``. If ``False`` (default), return a new B-spline.

        Returns:
            Bspline | None: The permuted B-spline, or ``None`` when
            ``in_place=True``.

        Raises:
            ValueError: If ``permutation`` is not a valid permutation of
                ``range(dim)``.

        Example:
            >>> import numpy as np
            >>> from pantr.bspline import create_uniform_space
            >>> space = create_uniform_space([2, 1], [1, 1])
            >>> surface = Bspline(space, np.arange(6.0).reshape(3, 2, 1))
            >>> surface.degree
            (2, 1)
            >>> swapped = surface.permute_directions([1, 0])  # swap u <-> v
            >>> swapped.degree
            (1, 2)
            >>> swapped.control_points[0, 2].tolist()  # was control_points[2, 0]
            [4.0]
        """
        from ._bspline_space_nd import BsplineSpace  # noqa: PLC0415

        perm = list(permutation)
        # Checked here for the message, which spells the Python list; the compiled call checks it
        # again.
        if sorted(perm) != list(range(self.dim)):
            raise ValueError(f"permutation must be a permutation of range({self.dim}), got {perm}.")

        h = self._h.permuted([_index(i) for i in perm])
        # The directions keep their Python space objects, in the new order.
        result = object.__new__(Bspline)
        result._set_handle(h, BsplineSpace(tuple(self._space.spaces[i] for i in perm)))
        if in_place:
            self._adopt(result)
            return None
        return result

    # ------------------------------------------------------------------
    # Affine transformation
    # ------------------------------------------------------------------

    @overload
    def transform(self, affine: AffineTransform, *, in_place: Literal[False] = ...) -> Bspline: ...

    @overload
    def transform(self, affine: AffineTransform, *, in_place: Literal[True]) -> None: ...

    def transform(
        self,
        affine: AffineTransform,
        *,
        in_place: bool = False,
    ) -> Bspline | None:
        """Apply an affine transformation to the control points.

        For non-rational B-splines, every control point ``P`` is mapped to
        ``A @ P + b``.  For rational B-splines (NURBS) the weighted
        homogeneous coordinates are updated so that the projected geometry
        undergoes the same affine map while the weights are preserved.

        Args:
            affine (~pantr.transform.AffineTransform): The affine
                transformation to apply.
            in_place (bool): If ``True``, the control points are modified in
                place and ``None`` is returned.  If ``False`` (default), a
                new :class:`Bspline` is returned.

        Returns:
            Bspline | None: The transformed B-spline, or ``None`` when
            ``in_place=True``.

        Raises:
            ValueError: If the transform dimension does not match the
                geometric rank of the B-spline.

        Example:
            >>> import numpy as np
            >>> from pantr.bspline import create_uniform_space
            >>> from pantr.transform import AffineTransform
            >>> spline = Bspline(create_uniform_space(1, 1), np.array([[0.0, 0.0], [1.0, 1.0]]))
            >>> T = AffineTransform.translation([1.0, 2.0])
            >>> shifted = spline.transform(T)
            >>> np.allclose(shifted.control_points, [[1.0, 2.0], [2.0, 3.0]])
            True
        """
        h = self._h.transformed(
            np.ascontiguousarray(affine.matrix, dtype=np.float64),
            np.ascontiguousarray(affine.offset, dtype=np.float64),
        )
        # The space is the same object.
        result = object.__new__(Bspline)
        result._set_handle(h, self._space)
        if in_place:
            self._adopt(result)
            return None
        return result

    def subdivide(
        self,
        n_subdivisions: int | Sequence[int | None],
        regularity: int | None = None,
    ) -> Bspline:
        """Return a geometrically equivalent B-spline with uniformly refined knot vectors.

        For every non-zero knot span in each active parametric direction,
        inserts ``n_subdivisions - 1`` uniformly spaced knot values.  Each
        value is repeated ``degree - regularity`` times so that the B-spline
        has ``C^regularity`` continuity at every inserted knot.

        Args:
            n_subdivisions (int | Sequence[int | None]): Number of equal
                sub-spans per existing interval.  A single ``int`` is applied
                to all directions; must be >= 2.  A sequence of length ``dim``
                provides per-direction counts; use ``None`` to skip a direction.
                At least one direction must have a count >= 2.
            regularity (int | None): Continuity order at every inserted knot.
                Applied uniformly across all active directions.  Must be in
                ``[-1, degree - 1]`` for each active direction.  ``None``
                (default) uses ``degree - 1`` per direction.

        Returns:
            Bspline: New B-spline with refined knot vectors and same geometry.

        Raises:
            ValueError: If the sequence length does not match ``dim``.
            ValueError: If any subdivision count is < 1.
            ValueError: If no direction has a count >= 2.
            ValueError: If ``regularity`` is outside the valid range for any
                active direction.
            ValueError: As :meth:`insert_knots`, for the knots a direction's
                subdivision inserts: one within the direction's tolerance of
                two knots that are not within it of each other is refused.
        """
        counts: list[int | None]
        if isinstance(n_subdivisions, int):
            counts = [n_subdivisions] * self.dim
        else:
            counts = list(n_subdivisions)
        # None skips a direction, as a count of 1 does.
        return self._from_result(
            self._h.subdivide(
                [1 if c is None else _index(c) for c in counts],
                None if regularity is None else _index(regularity),
            )
        )

    def slice(self, axis: int, value: float) -> Bspline | npt.NDArray[np.float32 | np.float64]:
        """Slice the B-spline by fixing one parametric direction at a given value.

        Reduces the parametric dimension by one using de Boor corner cutting
        on the control points.  A volume becomes a surface, a surface becomes
        a curve, and a curve becomes a point (returned as a NumPy array).

        When the parameter value coincides with a knot of multiplicity ``s``,
        only ``p - s`` de Boor iterations are needed.  At a C0 knot
        (``s >= p``) the result is obtained in O(1) by direct control point
        lookup.

        Args:
            axis (int): Parametric direction to fix (0-indexed).
                Must be in ``[0, dim)``.
            value (float): Parameter value at which to slice.  Must lie
                within the domain of the specified direction.

        Returns:
            Bspline | npt.NDArray[np.float32 | np.float64]:
            A B-spline with ``dim - 1`` dimensions when ``dim >= 2``,
            or a NumPy array of shape ``(rank,)`` when ``dim == 1``.
            Rational B-splines preserve the NURBS structure when ``dim >= 2``;
            for ``dim == 1`` the result is projected to physical coordinates.

        Raises:
            TypeError: If ``axis`` is not an integer (a float, for instance) or
                ``value`` is not a real number (a string, for instance).
            ValueError: If ``axis`` is out of range ``[0, dim)``.
            ValueError: If ``value`` is outside the domain of the specified
                direction.

        Example:
            >>> import numpy as np
            >>> from pantr.bspline import create_uniform_space
            >>> space = create_uniform_space(1, [2, 2, 2])
            >>> volume = Bspline(space, np.arange(81.0).reshape(3, 3, 3, 3))
            >>> volume.slice(2, 0.3).dim  # slice a volume at w=0.3 to get a surface
            2
            >>> volume.slice(2, 0.3).slice(1, 0.5).dim  # and again at v=0.5 to get a curve
            1
            >>> pt = volume.slice(2, 0.3).slice(1, 0.5).slice(0, 0.2)  # composable down to a point
            >>> np.allclose(pt, volume.evaluate(np.array([[0.2, 0.5, 0.3]])))
            True
        """
        ax = _index(axis)
        if self.dim == 1:
            point: npt.NDArray[np.float32 | np.float64] = self._h.slice_point(ax, _real(value))
            return point
        h = self._h.slice(ax, _real(value))
        return self._from_result(h, self._other_spaces(ax))

    def boundary(self, axis: int, side: int) -> Bspline | npt.NDArray[np.float32 | np.float64]:
        """Extract the boundary of the B-spline along one parametric direction.

        Returns the restriction of the B-spline to one end of the domain
        in the given direction.

        Args:
            axis (int): Parametric direction (0-indexed).
                Must be in ``[0, dim)``.
            side (int): Which end of the domain: ``0`` for the start,
                ``1`` for the end.

        Returns:
            Bspline | npt.NDArray[np.float32 | np.float64]:
            A B-spline with ``dim - 1`` dimensions when ``dim >= 2``,
            or a NumPy array of shape ``(rank,)`` when ``dim == 1``.

        Raises:
            TypeError: If ``axis`` is not an integer (a float, for instance).
            ValueError: If ``axis`` is out of range ``[0, dim)``.
            ValueError: If ``side`` is not 0 or 1.

        Example:
            >>> import numpy as np
            >>> from pantr.bspline import create_uniform_space
            >>> space = create_uniform_space([2, 1], [1, 1])
            >>> surface = Bspline(space, np.arange(6.0).reshape(3, 2, 1))
            >>> left = surface.boundary(0, 0)  # left boundary along direction 0
            >>> left.degree, left.control_points.ravel().tolist()
            ((1,), [0.0, 1.0])
            >>> right = surface.boundary(1, 1)  # right boundary along direction 1
            >>> right.degree, right.control_points.ravel().tolist()
            ((2,), [1.0, 3.0, 5.0])
        """
        if side not in (0, 1):
            raise ValueError(f"side must be 0 or 1, got {side}.")
        ax = _index(axis)
        end = 0 if side == 0 else 1
        if self.dim == 1:
            point: npt.NDArray[np.float32 | np.float64] = self._h.boundary_point(ax, end)
            return point
        h = self._h.boundary(ax, end)
        return self._from_result(h, self._other_spaces(ax))

    def _other_spaces(self, axis: int) -> list[BsplineSpace1D]:
        """Get the Python spaces of the directions other than one.

        Args:
            axis (int): The direction left out, in range.

        Returns:
            list[BsplineSpace1D]: The other directions' spaces, in order.
        """
        return [s for i, s in enumerate(self._space.spaces) if i != axis]

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plot(
        self,
        *,
        color: str | None = None,
        show_control_polygon: bool = False,
        show_knot_lines: bool = False,
        **plotter_kwargs: Any,  # noqa: ANN401
    ) -> object:
        """Quick interactive visualization of this B-spline (requires pyvista).

        For finer control, use ``pantr.viz.Scene`` directly.

        Args:
            color: Surface color.
            show_control_polygon: Render control polygon (points and wireframe).
            show_knot_lines: Render knot lines.
            **plotter_kwargs: Additional keyword arguments for ``pv.Plotter()``.

        Returns:
            object: The pyvista ``Plotter`` after showing.

        Raises:
            ImportError: If pyvista is not installed.
        """
        from ..viz import plot as _plot  # noqa: PLC0415

        return _plot(
            self,
            color=color,
            show_control_polygon=show_control_polygon,
            show_knot_lines=show_knot_lines,
            **plotter_kwargs,
        )


def create_from_bezier(bezier: Bezier, *, copy: bool = True) -> Bspline:
    """Create a B-spline from a Bézier.

    Builds a :class:`Bspline` with Bézier-like knot vectors
    (``[0]*(p+1) + [1]*(p+1)`` per direction) whose control points
    are taken from the given Bézier.

    Args:
        bezier (~pantr.bezier.Bezier): The source Bézier.
        copy (bool): If ``True`` (default), the control points are
            deep-copied before they reach the B-spline.  If ``False``, they
            are passed on as they are.  Either way the B-spline constructor
            copies them into its own immutable buffer, so the result shares
            no memory with the Bézier.

    Returns:
        Bspline: Equivalent B-spline with Bézier-like knots.
    """
    return bezier.to_bspline(copy=copy)


_I64_MAX = 2**63 - 1
"""The largest integer the compiled library takes as an index or a count."""


def _index(x: Any) -> int:  # noqa: ANN401
    """Get an integer argument as the compiled library takes it.

    A Python integer beyond 64 bits is saturated: it is out of every range the library checks, so
    it is refused there, and only the number in the message is the saturated one.

    Args:
        x (Any): An ``int``, ``bool`` or NumPy integer (anything with ``__index__``).

    Returns:
        int: ``x``, limited to the 64-bit range.

    Raises:
        TypeError: If ``x`` has no ``__index__`` (a float, for instance).
    """
    return max(-_I64_MAX - 1, min(operator.index(x), _I64_MAX))


_CONVERT_DEFAULT = -1
"""The continuity that ``to_periodic`` reads as "the maximum regularity, ``degree - 1``"."""

_VALUE_ATTRS = frozenset({"_h", "_shape", "_is_rational", "_dtype", "control_points"})
"""The attributes that hold the immutable value and what is cached from it (shared by copies)."""

_CACHE_ATTRS = frozenset({"_beziers_cache", "_locate_cache"})
"""The caches derived from the value (not copied by a deep copy, dropped from a pickle)."""


def _extra_state(b: Bspline) -> dict[str, Any]:
    """Get a B-spline's attributes other than its value, for pickling a subclass.

    Args:
        b (Bspline): The B-spline.

    Returns:
        dict[str, Any]: The other attributes (empty for a plain B-spline).
    """
    skip = _VALUE_ATTRS | _CACHE_ATTRS | {"_space"}
    return {k: v for k, v in b.__dict__.items() if k not in skip}


def _rebuild_bspline(
    cls: type[Bspline],
    space: BsplineSpace,
    control_points: npt.NDArray[np.float32 | np.float64],
    is_rational: bool,
) -> Bspline:
    """Rebuild a pickled B-spline of class ``cls``, bypassing ``cls.__init__``.

    A subclass's constructor may take other arguments; the previous release's pickles did not
    call it either.

    Args:
        cls (type[Bspline]): The class of the pickled B-spline.
        space (BsplineSpace): Its space.
        control_points (npt.NDArray[np.float32 | np.float64]): Its control points.
        is_rational (bool): Whether it is rational.

    Returns:
        Bspline: The B-spline (its extra attributes are restored by ``__setstate__``).
    """
    b = cls.__new__(cls)
    Bspline.__init__(b, space, control_points, is_rational)
    return b
