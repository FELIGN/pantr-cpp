"""Conversion to periodic form keeps the input space's knot tolerance.

``to_periodic`` classes the input's knots at the input space's tolerance. The periodic knot vector
it returns carries ghost knots beyond the domain, which widen its span, so a space built at that
vector's own tolerance merges knots the input keeps apart: a breakpoint just over one input
tolerance from the seam is merged with the ghost of the seam (a refusal, or a seam multiplicity
other than the one asked for), and two interior knots 1.5 input tolerances apart become one.

Oracle: the input space itself. A knot the input space keeps distinct is distinct in the result,
the seam multiplicity is the one asked for (``degree - continuity``), and a spline over the result
round-trips through its open form. The knot data are those of issue #194's reproduction.
"""

import numpy as np
import numpy.typing as npt
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D

_ROUND_TRIPS = 50


def _convert(
    knots: list[float], degree: int, continuity: int, dtype: npt.DTypeLike = np.float64
) -> tuple[BsplineSpace1D, Bspline]:
    """Convert the constant spline over ``knots`` to periodic form.

    Args:
        knots (list[float]): Open knot vector.
        degree (int): Degree.
        continuity (int): Seam continuity asked for.
        dtype (npt.DTypeLike): Knot and control-point type. Defaults to ``np.float64``.

    Returns:
        tuple[BsplineSpace1D, Bspline]: The input space and the converted spline.
    """
    space = BsplineSpace1D(np.array(knots, dtype=dtype), degree)
    f = Bspline(BsplineSpace([space]), np.ones((space.num_basis, 1), dtype=dtype))
    return space, f.to_periodic(continuity)


@pytest.mark.parametrize(("dtype", "ulps"), [(np.float32, 20), (np.float64, 20), (np.float64, 40)])
def test_breakpoint_near_the_domain_end_converts(dtype: type[np.floating], ulps: int) -> None:
    """A breakpoint 20 ulp from the domain end, over one input tolerance away, is kept (case 1).

    The 40-ulp breakpoint, above both the input's and the ghost vector's tolerance, is the control.
    """
    x = dtype(1) - ulps * np.finfo(dtype).eps / 2
    space, g = _convert([0, 0, float(x), 1, 1], 1, 0, dtype)
    result = g.space.spaces[0]
    assert result.periodic
    assert result.tolerance == space.tolerance
    _, mult_in = space.get_unique_knots_and_multiplicity(in_domain=True)
    _, mult_out = result.get_unique_knots_and_multiplicity(in_domain=True)
    assert len(mult_out) == len(mult_in)


@pytest.mark.parametrize("breakpoint", [1.788240310362925e-15, 1e-3])
def test_breakpoint_near_the_seam_keeps_the_seam_continuity(breakpoint: float) -> None:
    """A breakpoint 1.0067 input tolerances from the seam leaves the seam ``C^1`` (case 2).

    The breakpoint at ``1e-3`` is the control.
    """
    space, g = _convert([0, 0, 0, breakpoint, 0.1652942535149074, 1, 1, 1], 2, 1)
    result = g.space.spaces[0]
    _, mult = result.get_unique_knots_and_multiplicity(in_domain=True)
    assert [int(m) for m in mult] == [1, 1, 1, 1]
    rng = np.random.default_rng(0)
    for _ in range(_ROUND_TRIPS):
        h = Bspline(g.space, rng.random((result.num_basis, 1)))
        h.to_open_bspline().to_periodic(1)
    assert result.tolerance == space.tolerance


@pytest.mark.parametrize(
    ("degree", "interior", "continuity"), [(2, [], 1), (3, [0.5], 2), (3, [0.5], 1)]
)
def test_too_few_periodic_functions_are_refused_by_count(
    degree: int, interior: list[float], continuity: int
) -> None:
    """Fewer periodic functions than ``degree + 1`` are refused for their count (case 3).

    The third input keeps its periodic vector sorted, and already had this message.
    """
    knots = [0.0] * (degree + 1) + interior + [1.0] * (degree + 1)
    with pytest.raises(ValueError, match="^Not enough knots for the specified degree$"):
        _convert(knots, degree, continuity)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_interior_knots_one_and_a_half_tolerances_apart_stay_distinct(
    dtype: type[np.floating],
) -> None:
    """Two interior knots 1.5 input tolerances apart stay two knots (case 4)."""
    tol = BsplineSpace1D(np.array([0, 0, 0, 0.5, 1, 1, 1], dtype=dtype), 2).tolerance
    x2 = dtype(0.5 + 1.5 * tol)
    space, g = _convert([0, 0, 0, 0.5, float(x2), 1, 1, 1], 2, 1, dtype)
    assert space.knots[3] != space.knots[4]
    result = g.space.spaces[0]
    unique_in, _ = space.get_unique_knots_and_multiplicity(in_domain=True)
    unique_out, _ = result.get_unique_knots_and_multiplicity(in_domain=True)
    assert len(unique_out) == len(unique_in)
    assert result.tolerance == space.tolerance


def _periodic_space(
    breakpoints: list[tuple[float, int]], degree: int, dtype: npt.DTypeLike
) -> BsplineSpace1D:
    """Build the periodic space on ``[0, 1]`` whose domain holds ``breakpoints``.

    Args:
        breakpoints (list[tuple[float, int]]): Each breakpoint in ``[0, 1)`` with its
            multiplicity, the seam ``0`` first. Their multiplicities after the seam's must
            reach the ghost count ``degree + 1 - m_seam``.
        degree (int): Degree.
        dtype (npt.DTypeLike): Knot type.

    Returns:
        BsplineSpace1D: The periodic space.
    """
    tile = [v for v, m in breakpoints for _ in range(m)]
    m_seam = breakpoints[0][1]
    n_ghost = degree + 1 - m_seam
    left = [v - 1 for v in tile][-n_ghost:]
    right = [v + 1 for v, m in breakpoints[1:] for _ in range(m)][:n_ghost]
    return BsplineSpace1D(
        np.array(left + tile + [1.0] * m_seam + right, dtype=dtype), degree, periodic=True
    )


def _near_seam(
    breakpoints: list[tuple[float, int]], degree: int, dtype: type[np.floating], tolerances: float
) -> BsplineSpace1D:
    """Build ``_periodic_space`` with its second breakpoint moved next to the seam.

    The breakpoint is put about ``tolerances`` times the space's tolerance from the seam. Moving
    it moves its ghost knot, and with it the span the tolerance is read from, so the distance is
    set at the tolerance of the moved layout and then checked against the space built.

    Args:
        breakpoints (list[tuple[float, int]]): As for ``_periodic_space``; the second is moved.
        degree (int): Degree.
        dtype (type[np.floating]): Knot type.
        tolerances (float): Distance from the seam, in tolerances of the space, in ``(1, 2)``.

    Returns:
        BsplineSpace1D: The periodic space.
    """

    def moved(e: float) -> list[tuple[float, int]]:
        return [breakpoints[0], (e, breakpoints[1][1]), *breakpoints[2:]]

    # Far enough from the seam to stay a knot of its own (the tolerance is 8 eps times a span
    # under 4), near enough that the span differs from the final one by rounding only.
    nominal = 64 * float(np.finfo(dtype).eps)
    tol = _periodic_space(moved(nominal), degree, dtype).tolerance
    e = float(dtype(tolerances * tol))
    space = _periodic_space(moved(e), degree, dtype)
    assert 1.0 < e / space.tolerance < 2.0
    return space


def _in_domain_multiplicities(space: BsplineSpace1D) -> list[int]:
    """Return the multiplicities of the in-domain unique knots of ``space``.

    Args:
        space (BsplineSpace1D): The space.

    Returns:
        list[int]: One multiplicity per unique knot in the domain, the seam first.
    """
    _, mult = space.get_unique_knots_and_multiplicity(in_domain=True)
    return [int(m) for m in mult]


_GHOSTS_WIDEN = [(0.0, 2), (0.125, 2), (0.25, 2), (0.5, 2), (0.75, 2)]
"""Degree 3, seam multiplicity 2, interior multiplicity 2: reducing the degree by one halves the
multiplicities, which spreads the two ghost knots at each end over a wider span."""

_SEAM_CLOSE = [(0.0, 1), (0.125, 1), (0.5, 1)]
"""Degree 2, every multiplicity 1: a ``C^1`` seam."""


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tolerances", [1.25, 1.75])
def test_reduce_degree_keeps_a_breakpoint_next_to_the_seam(
    dtype: type[np.floating], tolerances: float
) -> None:
    """Periodic degree reduction keeps a breakpoint 1-2 tolerances from the seam distinct.

    The reduced periodic vector's ghost knots spread wider than the input's, so its own
    tolerance is larger, and at it the breakpoint joins the seam.
    """
    space = _near_seam(_GHOSTS_WIDEN, 3, dtype, tolerances)
    net = np.linspace(1.0, 2.0, space.num_basis, dtype=dtype).reshape(-1, 1)
    g = Bspline(BsplineSpace([space]), net).reduce_degree(1)
    result = g.space.spaces[0]
    assert _in_domain_multiplicities(result) == [1] * 6
    assert result.tolerance == space.tolerance


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tolerances", [1.25, 1.75])
def test_elevate_degree_keeps_the_input_tolerance(
    dtype: type[np.floating], tolerances: float
) -> None:
    """Periodic degree elevation builds its result at the input's tolerance."""
    space = _near_seam(_SEAM_CLOSE, 2, dtype, tolerances)
    net = np.linspace(1.0, 2.0, space.num_basis, dtype=dtype).reshape(-1, 1)
    g = Bspline(BsplineSpace([space]), net).elevate_degree(1)
    result = g.space.spaces[0]
    assert _in_domain_multiplicities(result) == [2] * 4
    assert result.tolerance == space.tolerance


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tolerances", [1.25, 1.75])
def test_rational_derivative_keeps_a_breakpoint_next_to_the_seam(
    dtype: type[np.floating], tolerances: float
) -> None:
    """A periodic rational derivative keeps a breakpoint 1-2 tolerances from the seam distinct.

    Its result is built at its own vector's tolerance, which is no larger than the input's here,
    so nothing merges. Unit weights and a constant curve keep the derivative exactly zero.
    """
    space = _near_seam(_SEAM_CLOSE, 2, dtype, tolerances)
    net = np.ones((space.num_basis, 2), dtype=dtype)
    g = Bspline(BsplineSpace([space]), net, is_rational=True).derivative(0)
    result = g.space.spaces[0]
    assert result.tolerance <= space.tolerance
    assert len(_in_domain_multiplicities(result)) == len(_in_domain_multiplicities(space))
    assert result.periodic


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tolerances", [1.25, 1.75])
def test_product_keeps_a_breakpoint_next_to_the_seam(
    dtype: type[np.floating], tolerances: float
) -> None:
    """A periodic product keeps a breakpoint 1-2 tolerances from the seam distinct.

    Its result is built at its own vector's tolerance, which is no larger than the input's here,
    so nothing merges.
    """
    space = _near_seam(_SEAM_CLOSE, 2, dtype, tolerances)
    net = np.linspace(1.0, 2.0, space.num_basis, dtype=dtype).reshape(-1, 1)
    f = Bspline(BsplineSpace([space]), net)
    result = f.multiply(f).space.spaces[0]
    assert result.tolerance <= space.tolerance
    assert len(_in_domain_multiplicities(result)) == len(_in_domain_multiplicities(space))
    assert result.periodic
