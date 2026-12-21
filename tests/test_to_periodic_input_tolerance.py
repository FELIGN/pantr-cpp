"""Conversion to periodic form keeps the input space's knot tolerance.

``to_periodic`` classes the input's knots at the input space's tolerance. The periodic knot vector
it returns carries ghost knots beyond the domain, which widen its span, so a space built at that
vector's own tolerance merges knots the input keeps apart: a breakpoint just over one input
tolerance from the seam is merged with the ghost of the seam (a refusal, or a seam multiplicity
other than the one asked for), and two interior knots 1.5 input tolerances apart become one.

Oracle: the input space itself. A knot the input space keeps distinct is distinct in the result,
the seam multiplicity is the one asked for (``degree - continuity``), and a spline over the result
converts to open form and back again. The knot data are those of issue #194's reproduction, each
case checking first that its knots sit where it says, in tolerances of the input space.
"""

from collections.abc import Callable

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
    assert (1 - float(x)) / space.tolerance > 1.0
    result = g.space.spaces[0]
    assert result.periodic
    _, mult_in = space.get_unique_knots_and_multiplicity(in_domain=True)
    _, mult_out = result.get_unique_knots_and_multiplicity(in_domain=True)
    assert len(mult_out) == len(mult_in)
    assert [int(m) for m in mult_out] == [1] * len(mult_out)
    assert result.tolerance == space.tolerance


@pytest.mark.parametrize("knot", [1.788240310362925e-15, 1e-3])
def test_breakpoint_near_the_seam_keeps_the_seam_continuity(knot: float) -> None:
    """A breakpoint 1.0067 input tolerances from the seam leaves the seam ``C^1`` (case 2).

    The breakpoint at ``1e-3`` is the control.
    """
    space, g = _convert([0, 0, 0, knot, 0.1652942535149074, 1, 1, 1], 2, 1)
    assert knot / space.tolerance > 1.0
    if knot < 1e-3:
        assert knot / space.tolerance < 2.0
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


def _two_knots_apart(a: float, b: float, dtype: type[np.floating]) -> list[float]:
    """Return the degree-2 open knots on ``[a, b]`` with two interior knots 1.5 tolerances apart.

    The tolerance is read from the vector with the midpoint alone: interior knots do not move it.

    Args:
        a (float): Domain start.
        b (float): Domain end.
        dtype (type[np.floating]): Knot type.

    Returns:
        list[float]: The knots, as values of ``dtype``.
    """
    mid = a + 0.5 * (b - a)
    tol = BsplineSpace1D(np.array([a, a, a, mid, b, b, b], dtype=dtype), 2).tolerance
    x2 = float(dtype(mid + 1.5 * tol))
    return [a, a, a, mid, x2, b, b, b]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("a", "b"), [(0.0, 1.0), (1000.0, 1001.0), (0.0, 1000.0)])
def test_interior_knots_one_and_a_half_tolerances_apart_stay_distinct(
    dtype: type[np.floating], a: float, b: float
) -> None:
    """Two interior knots 1.5 input tolerances apart stay two knots (case 4).

    The shifted and the scaled domain read the tolerance from the domain's magnitude and from its
    length, where on ``[0, 1]`` the two agree.
    """
    space, g = _convert(_two_knots_apart(a, b, dtype), 2, 1, dtype)
    assert 1.0 < float(space.knots[4] - space.knots[3]) / space.tolerance < 2.0
    result = g.space.spaces[0]
    unique_in, _ = space.get_unique_knots_and_multiplicity(in_domain=True)
    unique_out, _ = result.get_unique_knots_and_multiplicity(in_domain=True)
    np.testing.assert_array_equal(unique_out, unique_in)
    assert result.tolerance == space.tolerance


def test_every_converted_direction_keeps_its_own_tolerance() -> None:
    """Each direction of a bivariate conversion keeps its own tolerance, at two scales."""
    spaces = [
        BsplineSpace1D(np.array(_two_knots_apart(a, b, np.float64)), 2)
        for a, b in [(0.0, 1.0), (0.0, 1000.0)]
    ]
    assert spaces[0].tolerance != spaces[1].tolerance
    n = [s.num_basis for s in spaces]
    f = Bspline(BsplineSpace(spaces), np.ones((n[0] * n[1], 1)))
    results = f.to_periodic(1).space.spaces
    for space, result in zip(spaces, results, strict=True):
        assert len(_in_domain_multiplicities(result)) == len(_in_domain_multiplicities(space))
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
    assert len(left) == len(right) == n_ghost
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
"""Degree 3, every multiplicity 2: reducing the degree by one lowers each multiplicity to 1, which
spreads the two ghost knots at each end over a wider span."""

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

    The input is built from its periodic vector, so its tolerance is that vector's. The result
    keeps the open derivative's tolerance, at which its knots were classed, no larger here. Unit
    weights and a constant curve keep the derivative exactly zero.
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

    The input is built from its periodic vector, so its tolerance is that vector's. The product
    keeps its open form's tolerance, at which its knots were grouped, no larger here.
    """
    space = _near_seam(_SEAM_CLOSE, 2, dtype, tolerances)
    net = np.linspace(1.0, 2.0, space.num_basis, dtype=dtype).reshape(-1, 1)
    f = Bspline(BsplineSpace([space]), net)
    result = f.multiply(f).space.spaces[0]
    assert result.tolerance <= space.tolerance
    f_open = f.to_open_bspline()
    assert result.tolerance == f_open.multiply(f_open).space.spaces[0].tolerance
    assert len(_in_domain_multiplicities(result)) == len(_in_domain_multiplicities(space))
    assert result.periodic


def _periodic_from_open(dtype: type[np.floating], tolerances: float) -> Bspline:
    """Convert to periodic form a quadratic with a breakpoint next to the seam.

    The breakpoint is ``tolerances`` input tolerances from the seam; the periodic result keeps
    that tolerance, smaller than its own vector's, as ``to_periodic`` now builds it.

    Args:
        dtype (type[np.floating]): Knot and control-point type.
        tolerances (float): Distance from the seam, in input tolerances, in ``(1, 2)``.

    Returns:
        Bspline: The periodic spline, ``C^1`` at the seam, with unit control points.
    """
    tol = BsplineSpace1D(np.array([0, 0, 0, 0.125, 0.5, 1, 1, 1], dtype=dtype), 2).tolerance
    e = float(dtype(tolerances * tol))
    space = BsplineSpace1D(np.array([0, 0, 0, e, 0.5, 1, 1, 1], dtype=dtype), 2)
    assert 1.0 < e / space.tolerance < 2.0
    f = Bspline(BsplineSpace([space]), np.ones((space.num_basis, 1), dtype=dtype))
    return f.to_periodic(1)


def _product(f: Bspline) -> Bspline:
    """Return ``f * f``.

    Args:
        f (Bspline): The spline.

    Returns:
        Bspline: The product.
    """
    return f.multiply(f)


def _derivative(f: Bspline) -> Bspline:
    """Return the derivative of ``f``.

    Args:
        f (Bspline): The spline.

    Returns:
        Bspline: Its derivative.
    """
    return f.derivative(0)


def _rational_derivative(f: Bspline) -> Bspline:
    """Return the derivative of ``f`` made rational with unit weights.

    Args:
        f (Bspline): The spline.

    Returns:
        Bspline: The derivative of the rational spline over ``f``'s space.
    """
    ctrl = np.ones((f.space.spaces[0].num_basis, 2), dtype=f.control_points.dtype)
    return Bspline(f.space, ctrl, is_rational=True).derivative(0)


def _reverse(f: Bspline) -> Bspline:
    """Return ``f`` with its parameter reversed.

    Args:
        f (Bspline): The spline.

    Returns:
        Bspline: The reversed spline.
    """
    return f.reverse(0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tolerances", [1.25, 1.75])
@pytest.mark.parametrize("operation", [_product, _derivative, _rational_derivative, _reverse])
def test_operations_on_a_converted_spline_keep_a_breakpoint_next_to_the_seam(
    dtype: type[np.floating], tolerances: float, operation: Callable[[Bspline], Bspline]
) -> None:
    """Product, derivatives and reversal of a ``to_periodic`` result keep its knots and tolerance.

    The result of ``to_periodic`` carries a tolerance smaller than its vector's own. A periodic
    result built at its own vector's tolerance, wider again, merges the breakpoint into the seam.
    """
    f = _periodic_from_open(dtype, tolerances)
    space = f.space.spaces[0]
    result = operation(f).space.spaces[0]
    assert result.periodic
    assert len(_in_domain_multiplicities(result)) == len(_in_domain_multiplicities(space))
    assert result.tolerance == space.tolerance


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tolerances", [1.25, 1.75])
def test_derivative_keeps_a_double_knot_beside_a_simple_one(
    dtype: type[np.floating], tolerances: float
) -> None:
    """The derivative of a ``to_periodic`` result keeps a simple knot beside a double one.

    The two are ``tolerances`` input tolerances apart. The hodograph's own vector, its ghost knots
    past the domain, has a wider tolerance, at which the three copies are one class above the
    derivative's ``degree + 1``; dropped there, a copy goes with a function the result needs.
    At 1.75 tolerances the hodograph's tolerance no longer reaches the pair: a control.
    Oracle: the input's multiplicities, none above the derivative's ``degree + 1``.
    """
    tol = BsplineSpace1D(np.array([0, 0, 0, 0.5, 1, 1, 1], dtype=dtype), 2).tolerance
    x2 = float(dtype(0.5 + tolerances * tol))
    space = BsplineSpace1D(np.array([0, 0, 0, 0.25, 0.5, 0.5, x2, 0.75, 1, 1, 1], dtype=dtype), 2)
    assert 1.0 < (x2 - 0.5) / space.tolerance < 2.0
    f = Bspline(BsplineSpace([space]), np.ones((space.num_basis, 1), dtype=dtype)).to_periodic(1)
    per = f.space
    assert _in_domain_multiplicities(per.spaces[0]) == [1, 1, 2, 1, 1, 1]
    rng = np.random.default_rng(194)
    f = Bspline(per, rng.random((per.spaces[0].num_basis, 1)).astype(dtype))
    d = f.derivative(0)
    assert _in_domain_multiplicities(d.space.spaces[0]) == [1, 1, 2, 1, 1, 1]
    assert d.space.spaces[0].tolerance == per.spaces[0].tolerance
