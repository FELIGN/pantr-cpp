"""Degree elevation of a B-spline: structure, refusals, special values, and the same mapping.

A "same mapping" check evaluates the original and the elevated spline exactly
(:func:`tests.oracles.bspline_exact.homogeneous`) and holds their difference to the derived
rounding bound of the elevation (``design/degree_elevation_error_bound.md``): exact evaluation
leaves the elevation's own rounding as the only error, which the bound covers at every point. A
periodic direction is held to the bound of its elevation through the open form, and each such
assertion is also shown to fail on a shifted net.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

import numpy as np
import numpy.typing as npt
import pytest

from pantr._testing import degree_elevate_1d
from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D, create_uniform_periodic_knots
from tests._degree_elevation_support import (
    SEAM_S_SQUARED,
    _gamma,
    _periodic_bound,
    _roundings,
)
from tests.oracles.bspline_exact import exact, homogeneous
from tests.oracles.knot_insertion_exact import oslo_matrix


def _elevation_factor(degrees: Sequence[int], increments: Sequence[int]) -> Fraction:
    """Get ``E``: every stored coordinate of the elevation is within ``E M`` of the exact one.

    ``E = prod_d (1 + gamma_{K_d}) - 1``, ``K_d = 6 p_d t_d + 3 t_d**2 - t_d``, for directions
    elevated one at a time (``design/degree_elevation_error_bound.md``). ``M`` is the largest
    magnitude of the coordinate among the original stored control points.

    Args:
        degrees (Sequence[int]): The degree of each direction before elevation.
        increments (Sequence[int]): The increment of each direction.

    Returns:
        Fraction: ``E``.
    """
    growth = Fraction(1)
    for degree, increment in zip(degrees, increments, strict=True):
        growth *= 1 + _gamma(_roundings(degree, increment))
    return growth - 1


def _coordinate_scales(spline: Bspline) -> list[Fraction]:
    """Get ``M`` of each coordinate: its largest magnitude among the stored control points.

    Args:
        spline (Bspline): The spline.

    Returns:
        list[Fraction]: One ``M`` per coordinate, the weight included for a rational spline.
    """
    ctrl = np.asarray(spline.control_points)
    return [max(abs(exact(v)) for v in ctrl[..., j].ravel()) for j in range(ctrl.shape[-1])]


def _assert_same_mapping(
    original: Bspline, elevated: Bspline, pts: npt.NDArray[np.float64], factor: Fraction
) -> None:
    """Assert that two splines differ by at most ``factor M`` per coordinate at ``pts``, exactly.

    Both are evaluated in exact arithmetic from their stored knots and control points (the
    homogeneous ones for a rational spline), so the difference is that of the control points alone.
    The elevated basis is a nonnegative partition of unity, so a control point error within
    ``factor M`` bounds the difference of the curves at every point.

    A periodic direction is evaluated as it is stored, its control points read modulo their number.

    Args:
        original (Bspline): The spline before elevation, open or periodic per direction.
        elevated (Bspline): Its elevation, open or periodic as ``original``.
        pts (npt.NDArray[np.float64]): The points, ``(n,)`` or ``(n, dim)``.
        factor (Fraction): The allowance in units of ``M``.
    """
    dim = len(original.degree)
    points = np.asarray(pts, dtype=np.float64).reshape(-1, dim)
    scales = _coordinate_scales(original)

    def at(spline: Bspline, x: Sequence[float]) -> list[Fraction]:
        knots = [space.knots for space in spline.space.spaces]
        net = np.asarray(spline.control_points)
        return homogeneous(knots, list(spline.degree), net, x, [0] * dim)

    for x in points.tolist():
        got, want = at(elevated, x), at(original, x)
        for j, (g, w) in enumerate(zip(got, want, strict=True)):
            assert abs(g - w) <= factor * scales[j], (
                f"coordinate {j} at {x}: exact difference {float(abs(g - w)):.3e} exceeds "
                f"{float(factor * scales[j]):.3e}"
            )


def _assert_periodic_mapping(
    original: Bspline, elevated: Bspline, pts: npt.NDArray[np.float64], factor: Fraction
) -> None:
    """Hold an elevation with a periodic direction to ``factor M``, and check that it bites.

    Every control point of ``elevated`` shifted by ``2 factor M`` shifts the curve by as much, its
    basis being a partition of unity, so the same assertion must fail on that net. One shifted
    control point need not show (``design/degree_elevation_error_bound.md``).

    Args:
        original (Bspline): The spline before elevation.
        elevated (Bspline): Its elevation.
        pts (npt.NDArray[np.float64]): The points, ``(n,)`` or ``(n, dim)``.
        factor (Fraction): The allowance in units of ``M``.
    """
    _assert_same_mapping(original, elevated, pts, factor)

    shift = np.array([float(2 * factor * scale) for scale in _coordinate_scales(original)])
    moved = Bspline(
        elevated.space,
        np.asarray(elevated.control_points) + shift,
        is_rational=elevated.is_rational,
    )
    with pytest.raises(AssertionError, match="exact difference"):
        _assert_same_mapping(original, moved, pts, factor)


def _exact_inverse(matrix: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """Get the inverse of a small nonsingular matrix by exact Gauss-Jordan elimination.

    Args:
        matrix (Sequence[Sequence[Fraction]]): A square matrix, by rows.

    Returns:
        list[list[Fraction]]: Its inverse, by rows.
    """
    n = len(matrix)
    work = [[*row, *(Fraction(int(i == j)) for j in range(n))] for i, row in enumerate(matrix)]
    for c in range(n):
        pivot = next(r for r in range(c, n) if work[r][c] != 0)
        work[c], work[pivot] = work[pivot], work[c]
        lead = work[c][c]
        work[c] = [x / lead for x in work[c]]
        for r in range(n):
            if r != c:
                factor = work[r][c]
                work[r] = [x - factor * y for x, y in zip(work[r], work[c], strict=True)]
    return [row[n:] for row in work]


@pytest.mark.parametrize(
    ("degree", "multiplicity", "increment"),
    [(2, 1, 1), (2, 1, 2), (2, 2, 1), (3, 1, 1), (3, 1, 2), (3, 2, 1), (3, 3, 1)],
)
def test_seam_block_table_is_that_of_the_exact_conversion(
    degree: int, multiplicity: int, increment: int
) -> None:
    """The tabled ``S**2`` is that of the exact matrix from the periodic net to the clamped one.

    The shifted nets scale with the bound, so they cannot see a table entry that is too large.
    Oracle: exact knot insertion at both ends of an elevated uniform periodic vector.
    """
    intervals = 4
    p, copies = degree + increment, multiplicity + increment
    g = p + 1 - copies
    repeated = [float(b) for b in range(-g, intervals + g + 1) for _ in range(copies)]
    first, last = repeated.index(0.0), repeated.index(float(intervals)) + copies
    clamping = [0.0] * g + [float(intervals)] * g
    matrix = oslo_matrix(repeated[first - g : last + g], p, clamping)

    # The clamped functions lie between the g rows at either end; columns repeat with period n.
    n = intervals * copies
    clamped = [[sum(row[j::n], Fraction(0)) for j in range(g)] for row in matrix[g:-g]]
    assert len(clamped) == n + g
    block = clamped[:g] + clamped[-g:]
    gram = [[sum((r[i] * r[j] for r in block), Fraction(0)) for j in range(g)] for i in range(g)]
    inverse = _exact_inverse(gram)
    assert max(inverse[i][i] for i in range(g)) == SEAM_S_SQUARED[g]


def test_degree_elevation_1d_linear_to_quadratic() -> None:
    """Test degree elevation of a 1D linear B-spline to quadratic."""
    knots = np.array([0.0, 0.0, 1.0, 1.0])
    ctrl = np.array([[0.0], [1.0]])
    space = BsplineSpace([BsplineSpace1D(knots, 1)])
    bspline = Bspline(space, ctrl)

    # Elevate by 1
    elevated = bspline.elevate_degree(1)

    assert elevated.degree == (2,)
    # New knot vector for p=2 should be [0,0,0,1,1,1] for a single segment
    expected_knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(elevated.space.spaces[0].knots, expected_knots)

    # Evaluate at some points
    pts = np.linspace(0, 1, 10)
    _assert_same_mapping(bspline, elevated, pts, _elevation_factor([1], [1]))


def test_degree_elevation_1d_quadratic_to_quartic() -> None:
    """Test degree elevation of a 1D quadratic B-spline by 2 degrees."""
    knots = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0])
    ctrl = np.array([[0.0], [1.0], [0.0], [1.0]])
    space = BsplineSpace([BsplineSpace1D(knots, 2)])
    bspline = Bspline(space, ctrl)

    # Elevate by 2
    elevated = bspline.elevate_degree(2)

    assert elevated.degree == (4,)

    # Evaluate at some points
    pts = np.linspace(0, 1, 20)
    _assert_same_mapping(bspline, elevated, pts, _elevation_factor([2], [2]))


def test_degree_elevation_2d() -> None:
    """Test degree elevation of a 2D B-spline surface."""
    knots1 = np.array([0.0, 0.0, 1.0, 1.0])
    knots2 = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    space = BsplineSpace([BsplineSpace1D(knots1, 1), BsplineSpace1D(knots2, 2)])

    rng = np.random.default_rng(42)
    ctrl = rng.random((2, 3, 2))
    bspline = Bspline(space, ctrl)

    # Elevate direction 0 by 2, direction 1 by 1
    elevated = bspline.elevate_degree([1, 1])

    assert elevated.degree == (2, 3)

    # Evaluate at random points
    n_pts = 10
    pts = rng.random((n_pts, 2))
    _assert_same_mapping(bspline, elevated, pts, _elevation_factor([1, 2], [1, 1]))


def test_degree_elevation_rational() -> None:
    """Test degree elevation of a rational B-spline (NURBS)."""
    # 1D rational curve (e.g. circle arc)
    knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    # Control points in homogeneous coordinates (x, y, w)
    ctrl_h = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0 / np.sqrt(2)], [0.0, 1.0, 1.0]])
    space = BsplineSpace([BsplineSpace1D(knots, 2)])
    bspline = Bspline(space, ctrl_h, is_rational=True)

    # Elevate by 1
    elevated = bspline.elevate_degree(1)

    assert elevated.degree == (3,)
    assert elevated.is_rational

    # Evaluate
    # The homogeneous net is what is elevated, so it is what the bound holds.
    pts = np.linspace(0, 1, 10)
    _assert_same_mapping(bspline, elevated, pts, _elevation_factor([2], [1]))


def test_degree_elevation_zero_increment_raises() -> None:
    """Test that zero increment raises ValueError."""
    knots = np.array([0.0, 0.0, 1.0, 1.0])
    ctrl = np.array([[0.0], [1.0]])
    space = BsplineSpace([BsplineSpace1D(knots, 1)])
    bspline = Bspline(space, ctrl)

    with pytest.raises(ValueError, match=r"(?i)at least one.*positive"):
        bspline.elevate_degree(0)

    with pytest.raises(ValueError, match=r"(?i)at least one.*positive"):
        bspline.elevate_degree((0,))


def test_degree_elevation_invalid_inputs() -> None:
    """Test invalid inputs for degree elevation."""
    knots = np.array([0.0, 0.0, 1.0, 1.0])
    ctrl = np.array([[0.0], [1.0]])
    space = BsplineSpace([BsplineSpace1D(knots, 1)])
    bspline = Bspline(space, ctrl)

    with pytest.raises(ValueError, match="match dimension"):
        bspline.elevate_degree((1, 1))

    with pytest.raises(ValueError, match="non-negative"):
        bspline.elevate_degree(-1)


def test_degree_elevation_kernel_refuses_a_knot_repeated_beyond_degree_plus_one() -> None:
    """Elevation refuses a knot of multiplicity ``degree + 2``.

    A space refuses such a vector at construction, so the kernel is called on the raw arrays. No
    space of the elevated degree holds the multiplicity the elevation would give that knot.
    """
    knots = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0])
    ctrl = np.arange(7, dtype=np.float64).reshape(-1, 1)

    with pytest.raises(ValueError, match="cannot walk a knot vector that repeats the knot 0.5"):
        degree_elevate_1d(2, ctrl, knots, 1)


def test_degree_elevation_kernel_refuses_a_decreasing_knot_vector() -> None:
    """The raw entry refuses knots out of order, which the kernel's searches assume sorted.

    The kernel locates each new control point's piece by binary search, so on a vector out of
    order it would read past the control points (here a fifth row of four).
    """
    knots = np.array([0.0, 0.0, 5.0, 3.0, 1.0, 1.0])
    ctrl = np.arange(4, dtype=np.float64).reshape(-1, 1)

    with pytest.raises(ValueError, match="knots must be non-decreasing"):
        degree_elevate_1d(1, ctrl, knots, 1)


def test_degree_elevation_kernel_accepts_a_net_with_no_columns() -> None:
    """A control net of shape ``(n, 0)`` elevates to one of shape ``(n_new, 0)``.

    The row count comes from the knots, not from the values (of which there are none).
    """
    knots = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0])
    ctrl = np.zeros((4, 0))

    new_ctrl, new_knots = degree_elevate_1d(2, ctrl, knots, 1)

    assert new_knots.shape == (10,)
    assert new_ctrl.shape == (6, 0)


def test_degree_elevation_unclamped_raises() -> None:
    """Test that an unclamped, non-periodic direction is refused.

    Elevation needs a clamped knot vector (``check_clamped_knots``).  This is the direct
    surface of the precondition that
    ``TestNonRationalNonOpen1D.test_the_unclamped_degree_preserving_derivative_is_refused``
    in ``tests/test_bspline_derivative.py`` reaches through the degree-preserving derivative.
    """
    knots = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    space = BsplineSpace([BsplineSpace1D(knots, 2)])
    bspline = Bspline(space, np.arange(space.num_total_basis, dtype=np.float64))

    with pytest.raises(ValueError, match="needs a clamped knot vector"):
        bspline.elevate_degree(1)


@pytest.mark.parametrize(
    "knots",
    [
        np.array([0.0, 0.1, 0.2, 0.4, 0.6, 1.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 0.0, 0.4, 0.6, 0.8, 1.0, 1.2]),
    ],
    ids=["opening run missing", "closing run missing"],
)
def test_degree_elevation_unclamped_at_a_single_end_raises(
    knots: npt.NDArray[np.float64],
) -> None:
    """Test that a direction clamped at only one end is refused as well, whichever end.

    Every new control point needs a piece of the domain under it, which the first and the last
    have only with a run of ``degree + 1`` equal knots at the opening and at the closing end.
    Without the **opening** run the first ``degree + 1`` control points are not the first Bézier
    segment, so an elevation that went on would give a different function over a domain widened
    to the whole knot vector, with nothing raised; without the **closing** run the last new
    control point has no piece under it.  A check written against one end alone would miss the
    other.

    Args:
        knots (npt.NDArray[np.float64]): A degree-2 vector clamped at one end only.
    """
    space = BsplineSpace([BsplineSpace1D(knots, 2)])
    bspline = Bspline(space, np.arange(space.num_total_basis, dtype=np.float64))

    with pytest.raises(ValueError, match="needs a clamped knot vector"):
        bspline.elevate_degree(1)


def test_degree_elevation_refuses_only_the_direction_that_is_unclamped() -> None:
    """Test that the refusal is per direction, not per field.

    Direction 0 is clamped and direction 1 is not.  Elevating direction 0 alone is
    served; elevating direction 1, alone or together with 0, is refused and names which
    direction failed.  The check runs inside the per-direction loop of the elevation, so a
    condition written over the whole field would get one of these two wrong.
    """
    clamped = BsplineSpace1D(np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]), 2)
    unclamped = BsplineSpace1D(np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), 2)
    space = BsplineSpace([clamped, unclamped])
    rng = np.random.default_rng(5)
    bspline = Bspline(space, rng.random((*space.num_basis, 1)))

    elevated = bspline.elevate_degree([1, 0])
    assert elevated.degree == (3, 2)

    for increments in ([0, 1], [1, 1]):
        with pytest.raises(ValueError, match="direction 1 needs a clamped knot vector"):
            bspline.elevate_degree(increments)


def test_degree_elevation_of_an_unclamped_rational_direction_raises() -> None:
    """Test that a rational field is refused on the same precondition.

    The weights ride in the control net and the kernel never sees them separately, so a
    rational field reaches the same kernel with the same knot vector and inherits the
    same refusal.  It earns its own case because the rational *derivative* routes through
    degree elevation for **both** values of ``keep_degree``, which
    ``TestKeepDegreeRational.test_an_unclamped_rational_direction_is_refused_either_way``
    in ``tests/test_bspline_derivative.py`` pins.
    """
    knots = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    space = BsplineSpace([BsplineSpace1D(knots, 2)])
    rng = np.random.default_rng(5)
    ctrl = rng.random((space.num_total_basis, 2))
    ctrl[:, -1] += 1.0  # positive, distinct weights
    bspline = Bspline(space, ctrl, is_rational=True)

    with pytest.raises(ValueError, match="needs a clamped knot vector"):
        bspline.elevate_degree(1)


# ---------------------------------------------------------------------------
# Periodic Bspline: degree elevation preserves periodicity
# ---------------------------------------------------------------------------


def _make_periodic_bspline(
    num_intervals: int,
    degree: int,
    continuity: int | None = None,
    rank: int = 2,
) -> Bspline:
    """Create a 1D periodic B-spline with random control points."""
    knots = create_uniform_periodic_knots(num_intervals, degree, continuity=continuity)
    space_1d = BsplineSpace1D(knots, degree, periodic=True)
    space = BsplineSpace([space_1d])
    rng = np.random.default_rng(42)
    ctrl = rng.random((space.num_total_basis, rank))
    return Bspline(space, ctrl)


class TestPeriodicBsplineElevateDegree:
    """Test that Bspline.elevate_degree preserves periodicity and geometry."""

    @pytest.mark.parametrize(
        "degree,continuity,inc",
        [
            (2, None, 1),
            (3, None, 1),
            (3, None, 2),
            (3, 1, 1),
            (3, 0, 1),
            (2, 0, 1),
        ],
    )
    def test_elevate_degree_preserves_periodic(
        self, degree: int, continuity: int | None, inc: int
    ) -> None:
        """elevate_degree on a periodic Bspline returns a periodic Bspline."""
        bsp = _make_periodic_bspline(4, degree, continuity)
        elevated = bsp.elevate_degree((inc,))

        assert elevated.space.spaces[0].periodic
        assert elevated.space.spaces[0].degree == degree + inc

    @pytest.mark.parametrize(
        "degree,continuity,inc",
        [
            (2, None, 1),
            (3, None, 1),
            (3, None, 2),
            (3, 1, 1),
            (3, 0, 1),
            (2, 0, 1),
        ],
    )
    def test_elevate_degree_preserves_geometry(
        self, degree: int, continuity: int | None, inc: int
    ) -> None:
        """elevate_degree on a periodic Bspline preserves geometry."""
        bsp = _make_periodic_bspline(4, degree, continuity)
        elevated = bsp.elevate_degree((inc,))

        multiplicity = 1 if continuity is None else degree - continuity
        pts = np.linspace(0.01, 0.99, 50)
        factor = _periodic_bound(degree, multiplicity, inc, np.float64)
        _assert_periodic_mapping(bsp, elevated, pts, factor)

    def test_elevate_degree_multidim_mixed_periodic_open(self) -> None:
        """elevate_degree preserves periodicity for mixed periodic/open 2D splines."""
        knots_per = create_uniform_periodic_knots(num_intervals=4, degree=2)
        knots_open = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0])
        space = BsplineSpace(
            [
                BsplineSpace1D(knots_per, 2, periodic=True),
                BsplineSpace1D(knots_open, 2),
            ]
        )
        rng = np.random.default_rng(42)
        ctrl = rng.random((*space.num_basis, 2))
        bsp = Bspline(space, ctrl)

        elevated = bsp.elevate_degree([1, 1])

        assert elevated.space.spaces[0].periodic
        assert not elevated.space.spaces[1].periodic
        assert elevated.degree == (3, 3)

        pts = rng.random((30, 2))
        pts[:, 0] = pts[:, 0] * 0.98 + 0.01
        # The periodic direction's bound composed with the open one's, as for two open directions.
        periodic = _periodic_bound(2, 1, 1, np.float64)
        factor = (1 + periodic) * (1 + _elevation_factor([2], [1])) - 1
        _assert_periodic_mapping(bsp, elevated, pts, factor)

    def test_elevate_degree_rational_periodic(self) -> None:
        """elevate_degree preserves periodic NURBS geometry."""
        knots = create_uniform_periodic_knots(num_intervals=4, degree=3)
        space_1d = BsplineSpace1D(knots, 3, periodic=True)
        space = BsplineSpace([space_1d])
        n = space.num_total_basis
        rng = np.random.default_rng(42)
        ctrl_h = rng.random((n, 3))  # (x, y, w) homogeneous
        ctrl_h[:, -1] = np.abs(ctrl_h[:, -1]) + 0.5  # positive weights
        bsp = Bspline(space, ctrl_h, is_rational=True)

        elevated = bsp.elevate_degree(1)

        assert elevated.space.spaces[0].periodic
        assert elevated.is_rational
        expected_degree = 3 + 1
        assert elevated.space.spaces[0].degree == expected_degree

        pts = np.linspace(0.01, 0.99, 50)
        _assert_periodic_mapping(bsp, elevated, pts, _periodic_bound(3, 1, 1, np.float64))


# ---------------------------------------------------------------------------
# Discontinuous (C^-1) knots: elevation preserves smoothness, so m -> m + t
# ---------------------------------------------------------------------------


def _open_knots(degree: int, interior: list[tuple[float, int]]) -> npt.NDArray[np.float64]:
    """Build a clamped knot vector on ``[0, 1]`` from interior (value, multiplicity) pairs."""
    parts = [np.zeros(degree + 1)]
    for xi, mult in interior:
        parts.append(np.full(mult, xi))
    parts.append(np.ones(degree + 1))
    return np.concatenate(parts)


def _random_bspline(degree: int, interior: list[tuple[float, int]], seed: int) -> Bspline:
    """Create an open 1D B-spline on the given breakpoint structure."""
    knots = _open_knots(degree, interior)
    space = BsplineSpace([BsplineSpace1D(knots, degree)])
    rng = np.random.default_rng(seed)
    return Bspline(space, rng.standard_normal((space.num_total_basis, 1)))


def _multiplicity(spline: Bspline, xi: float) -> int:
    """Multiplicity of the breakpoint ``xi`` in a 1D spline's knot vector."""
    knots = spline.space.spaces[0].knots
    return int(np.count_nonzero(np.abs(knots - xi) <= 1.0e-12))


class TestElevateDegreeDiscontinuous:
    """Elevation preserves smoothness, including where the spline has none.

    A breakpoint of multiplicity ``m`` carries smoothness ``C^{p-m}``, and the
    elevated spline is the same function, so its multiplicity must become
    ``m + t``.  At ``m = p + 1`` the two Bézier segments meeting there share no
    control point, so each side keeps its own coefficients; at degree 0 *every* interior
    breakpoint is of that kind.
    """

    @pytest.mark.parametrize("degree", [0, 1, 2, 3, 4])
    @pytest.mark.parametrize("increment", [1, 2])
    @pytest.mark.parametrize("n_jumps", [1, 2, 3])
    def test_multiplicity_and_geometry(self, degree: int, increment: int, n_jumps: int) -> None:
        """Every C^-1 breakpoint goes to ``degree + 1 + increment``, the curve is unchanged."""
        breaks = [(round(0.2 + 0.2 * k, 10), degree + 1) for k in range(n_jumps)]
        bsp = _random_bspline(degree, breaks, seed=11 * degree + increment + n_jumps)

        elevated = bsp.elevate_degree(increment)

        assert elevated.degree == (degree + increment,)
        for xi, mult in breaks:
            assert _multiplicity(elevated, xi) == mult + increment

        space_1d = elevated.space.spaces[0]
        assert elevated.control_points.shape[0] == space_1d.num_basis

        # Stay off the jumps: the value there is a one-sided convention.
        pts = np.linspace(0.0, 1.0, 97)[1:-1] + 1.0e-7
        _assert_same_mapping(bsp, elevated, pts, _elevation_factor([degree], [increment]))

    def test_degree_zero_keeps_its_domain(self) -> None:
        """A piecewise constant elevates to the same step function on the same domain."""
        knots = np.array([0.0, 0.25, 0.6, 1.0])
        space = BsplineSpace([BsplineSpace1D(knots, 0)])
        bsp = Bspline(space, np.array([[2.0], [-1.0], [3.0]]))

        elevated = bsp.elevate_degree(2)

        space_1d = elevated.space.spaces[0]
        assert elevated.degree == (2,)
        assert (float(space_1d.domain[0]), float(space_1d.domain[1])) == (0.0, 1.0)
        np.testing.assert_array_equal(
            space_1d.knots,
            [0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.6, 0.6, 0.6, 1.0, 1.0, 1.0],
        )
        # Elevating a constant repeats its value on every coefficient of the segment.
        np.testing.assert_array_equal(
            elevated.control_points,
            np.array([[2.0], [2.0], [2.0], [-1.0], [-1.0], [-1.0], [3.0], [3.0], [3.0]]),
        )

    def test_mixed_multiplicities(self) -> None:
        """Smooth, C^0 and C^-1 breakpoints in one spline all shift by the increment."""
        breaks = [(0.25, 1), (0.5, 4), (0.75, 3)]
        bsp = _random_bspline(3, breaks, seed=7)

        elevated = bsp.elevate_degree(2)

        for xi, mult in breaks:
            assert _multiplicity(elevated, xi) == mult + 2
        pts = np.linspace(0.0, 1.0, 97)[1:-1] + 1.0e-7
        _assert_same_mapping(bsp, elevated, pts, _elevation_factor([3], [2]))


# ---------------------------------------------------------------------------
# Special values: non-finite control points, non-finite knots, signed zero
# ---------------------------------------------------------------------------


def _rows_over_support(
    knots: npt.NDArray[np.float64],
    degree: int,
    new_knots: npt.NDArray[np.float64],
    new_degree: int,
    index: int,
) -> set[int]:
    """Get the new control points whose basis function shares support with an old one.

    The old function ``index`` of the vector ``knots`` is supported on
    ``[k_index, k_{index + degree + 1}]`` and the new function ``i`` on
    ``[e_i, e_{i + new_degree + 1}]``, ``e`` the elevated vector. Two supports are shared where
    they overlap in an interval of positive length.

    Args:
        knots (npt.NDArray[np.float64]): The knot vector before elevation.
        degree (int): The degree before elevation.
        new_knots (npt.NDArray[np.float64]): The knot vector after elevation.
        new_degree (int): The degree after elevation.
        index (int): The old control point.

    Returns:
        set[int]: The indices of the new control points whose support overlaps that of ``index``.
    """
    lo, hi = knots[index], knots[index + degree + 1]
    return {
        i
        for i in range(new_knots.size - new_degree - 1)
        if max(lo, new_knots[i]) < min(hi, new_knots[i + new_degree + 1])
    }


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("degree, index", [(3, 9), (7, 11)], ids=["degree3", "degree7"])
@pytest.mark.parametrize("special", [np.nan, np.inf, -np.inf], ids=["nan", "plus-inf", "minus-inf"])
def test_a_nonfinite_control_point_reaches_only_the_new_points_over_its_support(
    dtype: type[np.floating], degree: int, index: int, special: float
) -> None:
    """A NaN or infinite control point makes non-finite only the new points sharing its support.

    The policy for special values: the elevation never absorbs the value (some new point is
    non-finite) and never spreads it past the pieces it touches (every new point whose support
    does not overlap that of the old point is finite, and equal to what the same net gives with
    a finite value there).  The overlap is read off the knots, so the oracle is the geometry of
    the supports and no elevation: the old point ``j`` lives on ``[k_j, k_{j + p + 1}]`` and the
    new point ``i`` on ``[e_i, e_{i + p + 2}]``.  The last comparison is exact on purpose: those
    rows are computed from the same finite inputs in both runs, and what it holds is that they do
    not depend on the poisoned one.

    Sixteen equal intervals keep the supports local: the old support covers at most eight of
    them, so most new points lie outside it.

    Args:
        dtype (type[np.floating]): The storage type of the knots and the net.
        degree (int): The degree before elevation.
        index (int): The poisoned control point, interior to the net.
        special (float): The non-finite value.
    """
    knots = _open_knots(degree, [(k / 16, 1) for k in range(1, 16)]).astype(dtype)
    space = BsplineSpace([BsplineSpace1D(knots, degree)])
    finite = np.linspace(0.5, 1.5, space.num_total_basis).astype(dtype).reshape(-1, 1)
    poisoned = finite.copy()
    poisoned[index, 0] = special

    elevated = Bspline(space, poisoned).elevate_degree(1)
    reference = Bspline(space, finite).elevate_degree(1)

    rows = np.asarray(elevated.control_points)
    new_knots = np.asarray(elevated.space.spaces[0].knots, dtype=np.float64)
    over = _rows_over_support(
        np.asarray(knots, dtype=np.float64), degree, new_knots, degree + 1, index
    )
    outside = sorted(set(range(rows.shape[0])) - over)
    nonfinite = set(np.flatnonzero(~np.isfinite(rows[:, 0])).tolist())
    assert 0 < len(over) < rows.shape[0], "the overlap separates nothing: the case is vacuous"
    assert nonfinite, f"elevation absorbed the {special} at control point {index}"
    assert nonfinite <= over, (
        f"{special} at control point {index} reached rows {sorted(nonfinite - over)} outside "
        f"the rows {sorted(over)} that share its support"
    )
    np.testing.assert_array_equal(rows[outside], np.asarray(reference.control_points)[outside])


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("increment", [1, 3])
def test_a_net_of_negative_zeros_elevates_to_negative_zeros(
    dtype: type[np.floating], increment: int
) -> None:
    """Every coefficient of the elevation of an all ``-0.0`` net is ``-0.0``.

    Each new control point is a weighted sum of values that are all ``-0.0``, so the sum of two
    equal signed zeros keeps the sign in every IEEE 754 implementation; a sum started from
    ``+0.0`` would turn every coefficient into ``+0.0``.  Both operands of every sum carry the
    same zero, so no tie between a ``-0.0`` and a ``+0.0`` decides anything.  The knots hold
    simple, double and triple interior knots, so the branches that copy a control point and the
    ones that form weighted sums are both reached.

    Args:
        dtype (type[np.floating]): The storage type of the knots and the net.
        increment (int): The degree increment.
    """
    knots = _open_knots(3, [(0.25, 1), (0.5, 2), (0.75, 3)]).astype(dtype)
    space = BsplineSpace([BsplineSpace1D(knots, 3)])
    ctrl = np.full((space.num_total_basis, 2), -0.0, dtype=dtype)

    rows = np.asarray(Bspline(space, ctrl).elevate_degree(increment).control_points)

    assert rows.shape[0] > ctrl.shape[0]
    assert not np.any(rows), "a coefficient of the elevation of zeros is not zero"
    lost = int(np.count_nonzero(~np.signbit(rows)))
    assert lost == 0, f"{lost} of {rows.size} coefficients lost the sign of the zero"


@pytest.mark.parametrize("degree", [3, 4])
def test_negative_zeros_keep_their_sign_over_a_knot_run_of_both_zeros(degree: int) -> None:
    """An all ``-0.0`` net stays ``-0.0`` when one run of equal knots holds ``0.0`` and ``-0.0``.

    The two zeros are one knot value, so a run may hold both (a raw vector, or a space built with
    ``snap_knots=False``). A weight formed from the run's copy of opposite sign is ``-0.0``, and
    ``-0.0 * -0.0`` is ``+0.0``: the kernel must form the weights of one insertion from one copy.

    Args:
        degree (int): The degree.
    """
    knots = np.array([-1.0] * (degree + 1) + [0.0, -0.0] + [1.0] * (degree + 1))
    ctrl = np.full((knots.size - degree - 1, 1), -0.0)

    rows, _ = degree_elevate_1d(degree, ctrl, knots, 1)

    lost = int(np.count_nonzero(~np.signbit(rows)))
    assert lost == 0, f"{lost} of {rows.size} coefficients lost the sign of the zero"


@pytest.mark.parametrize(
    ("knots", "degree", "message"),
    [
        ([0.0, 0.0, 0.0, np.nan, 1.0, 1.0, 1.0], 2, "knots must be non-decreasing"),
        ([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, np.inf], 2, "knot snapping collapsed every knot"),
        (
            [-1.5e308] * 4 + [5e307, 1e308] + [1.5e308] * 4,
            3,
            "knot snapping collapsed every knot",
        ),
    ],
    ids=["nan", "infinite", "span-overflows"],
)
def test_a_space_refuses_nonfinite_knots_and_a_span_beyond_double(
    knots: list[float], degree: int, message: str
) -> None:
    """A space refuses a NaN knot, an infinite one, and finite knots whose span overflows.

    Elevation needs no check of its own on a space's knots: none of these reaches it.  The
    messages are those the space gives today, matched in part.

    Args:
        knots (list[float]): The knot vector.
        degree (int): The degree.
        message (str): The part of the refusal to match.
    """
    with pytest.raises(ValueError, match=message):
        BsplineSpace1D(np.array(knots), degree)


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["float64", "float32"])
def test_degree_elevation_kernel_refuses_a_nan_knot(dtype: type[np.floating]) -> None:
    """The raw entry refuses a NaN knot as it refuses knots out of order.

    Every comparison with NaN is false, so a check written as ``knots[i] < knots[i - 1]`` lets
    it through: the refusal has to be the negation of ``>=``.  The vector is otherwise clamped
    and sorted, so no other check can be the one that fires.

    Args:
        dtype (type[np.floating]): The storage type of the knots and the net.
    """
    knots = np.array([0.0, 0.0, 0.0, np.nan, 1.0, 1.0, 1.0], dtype=dtype)
    ctrl = np.arange(4, dtype=dtype).reshape(-1, 1)

    with pytest.raises(ValueError, match="knots must be non-decreasing"):
        degree_elevate_1d(2, ctrl, knots, 1)


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["float64", "float32"])
@pytest.mark.parametrize(
    "knots",
    [[0.0, 0.0, 0.0, np.inf, np.inf, np.inf], [-np.inf, -np.inf, -np.inf, 0.0, 0.0, 0.0]],
    ids=["infinite-end", "infinite-start"],
)
def test_degree_elevation_kernel_refuses_an_infinite_knot(
    dtype: type[np.floating], knots: list[float]
) -> None:
    """The raw entry refuses an infinite knot, which a sorted, clamped vector can hold.

    Each vector is sorted and clamped at both ends, so only its non-finite length distinguishes
    it from one the kernel serves.  The weights are quotients of knot differences, which here
    are infinite over infinite.

    Args:
        dtype (type[np.floating]): The storage type of the knots and the net.
        knots (list[float]): The knot vector, of degree 2.
    """
    ctrl = np.arange(3, dtype=dtype).reshape(-1, 1)

    with pytest.raises(ValueError, match=r"^knots must span a finite length"):
        degree_elevate_1d(2, ctrl, np.array(knots, dtype=dtype), 1)


def test_degree_elevation_kernel_refuses_finite_knots_whose_span_overflows() -> None:
    """The raw entry refuses finite knots whose span does not fit a double.

    The span ``1.5e308 - (-1.5e308)`` is past ``DBL_MAX``, so the knot differences the weights
    are formed from overflow where every knot is finite, and the kernel's weights are infinite
    over infinite.  A space refuses such knots at construction; the raw entry has to as well,
    or it returns NaN control points with no error.
    """
    knots = np.array([-1.5e308] * 4 + [5e307, 1e308] + [1.5e308] * 4)
    ctrl = np.arange(6, dtype=np.float64).reshape(-1, 1)

    with pytest.raises(ValueError, match=r"^knots must span a finite length"):
        degree_elevate_1d(3, ctrl, knots, 1)
