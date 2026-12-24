"""Tests for B-spline pointwise multiplication."""

from __future__ import annotations

import itertools
import math
import time

import numpy as np
import numpy.typing as npt
import pytest

from pantr._testing import knot_tolerance
from pantr.bspline import (
    Bspline,
    BsplineSpace,
    BsplineSpace1D,
    create_uniform_periodic_knots,
    create_uniform_space,
)
from tests.oracles import bspline_exact

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_bspline(
    knots: list[float],
    degree: int,
    ctrl: list[float] | list[list[float]],
    is_rational: bool = False,
    dtype: type = np.float64,
) -> Bspline:
    """Create a 1D B-spline from plain Python lists."""
    space_1d = BsplineSpace1D(np.array(knots, dtype=dtype), degree)
    space = BsplineSpace([space_1d])
    cp: npt.NDArray[np.float32 | np.float64] = np.array(ctrl, dtype=dtype)
    return Bspline(space, cp, is_rational=is_rational)


def eval_pts(a: float = 0.0, b: float = 1.0, n: int = 201) -> npt.NDArray[np.float64]:
    """Return n evenly-spaced evaluation points in [a, b]."""
    return np.linspace(a, b, n, dtype=np.float64)


def chained_float32_knots() -> tuple[float, float, list[float]]:
    """Return the domain ends and three interior knots that chain only at a product's tolerance.

    The values are float32, held as the Python floats they are exactly. Under the tolerance of a
    linear float32 space on that domain the three knots are separate classes; under a product's,
    rounded to float32 a hair above it, they chain into one. They come from a search for gaps in
    that window.

    Returns:
        tuple[float, float, list[float]]: The domain start, its end, and the three knots.
    """
    lo, hi = (float(np.float32(v)) for v in ("-0.082945026", "0.55987614"))
    cluster = [float(np.float32(v)) for v in ("9.24729e-08", "7.0551494e-07", "1.318557e-06")]
    return lo, hi, cluster


# ---------------------------------------------------------------------------
# Non-rational tests
# ---------------------------------------------------------------------------


class TestNonRationalProduct:
    """Correctness tests for non-rational B-spline multiplication."""

    def test_same_knot_vector_degree2(self) -> None:
        """Product of two quadratic B-splines on the same mesh."""
        knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        f = make_bspline(knots, 2, [1.0, 2.0, 1.5, 3.0])
        g = make_bspline(knots, 2, [0.5, 1.0, 2.0, 0.5])

        h = f.multiply(g)

        pts = eval_pts()
        f_vals = f.evaluate(pts)
        g_vals = g.evaluate(pts)
        h_vals = h.evaluate(pts)

        np.testing.assert_allclose(h_vals, f_vals * g_vals, atol=1e-11)

    def test_different_knot_vectors(self) -> None:
        """Product with non-matching interior breakpoints (union rule)."""
        knots_f = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        knots_g = [0.0, 0.0, 0.0, 0.75, 1.0, 1.0, 1.0]
        f = make_bspline(knots_f, 2, [1.0, 2.0, 0.5, 3.0])
        g = make_bspline(knots_g, 2, [2.0, 1.0, 3.0, 0.5])

        h = f.multiply(g)

        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    def test_different_degrees(self) -> None:
        """Product of splines with different degrees (p=2, q=3)."""
        knots_f = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        knots_g = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0]
        f = make_bspline(knots_f, 2, [1.0, 2.0, 0.5, 3.0])
        g = make_bspline(knots_g, 3, [1.0, 0.5, 2.0, 1.5, 0.5])

        h = f.multiply(g)

        assert h.degree == (5,)
        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    def test_additive_multiplicity_at_shared_knot(self) -> None:
        """Interior multiplicity in h equals sum of multiplicities in f and g."""
        # f: degree 2, interior knot 0.5 with mult 2 (C^0)
        knots_f = [0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0]
        # g: degree 2, interior knot 0.5 with mult 1 (C^1)
        knots_g = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        f = make_bspline(knots_f, 2, [1.0, 2.0, 3.0, 1.5, 2.0])
        g = make_bspline(knots_g, 2, [0.5, 1.5, 2.5, 1.0])

        h = f.multiply(g)

        # Product degree = 4, interior mult = max(2+2, 1+2) = 4
        assert h.degree == (4,)
        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    def test_vector_rank(self) -> None:
        """Component-wise product for rank-2 splines."""
        knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        f = make_bspline(knots, 2, [[1.0, 2.0], [0.5, 1.0], [2.0, 3.0], [1.5, 0.5]])
        g = make_bspline(knots, 2, [[2.0, 0.5], [1.0, 3.0], [0.5, 1.5], [3.0, 2.0]])

        h = f.multiply(g)

        assert h.rank == 2
        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    def test_three_element_mesh(self) -> None:
        """Product on a mesh with two interior breakpoints."""
        # degree=3, knots give 10-3-1=6 basis functions for each spline
        knots = [0.0, 0.0, 0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 1.0, 1.0]
        f = make_bspline(knots, 3, [1.0, 0.5, 2.0, 1.5, 3.0, 0.5])
        g = make_bspline(knots, 3, [2.0, 1.0, 0.5, 3.0, 1.5, 2.0])

        h = f.multiply(g)

        assert h.degree == (6,)
        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    def test_mul_operator(self) -> None:
        """``f * g`` is equivalent to ``f.multiply(g)``."""
        knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        f = make_bspline(knots, 2, [1.0, 2.0, 3.0])
        g = make_bspline(knots, 2, [2.0, 1.0, 0.5])

        h_mul = f.multiply(g)
        h_op = f * g

        pts = eval_pts()
        np.testing.assert_allclose(h_mul.evaluate(pts), h_op.evaluate(pts), atol=1e-15)


# ---------------------------------------------------------------------------
# Rational tests
# ---------------------------------------------------------------------------


class TestRationalProduct:
    """Tests for products involving rational (NURBS) B-splines."""

    def test_mixed_nonrational_times_rational(self) -> None:
        """Non-rational x rational: result should be rational."""
        knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        f = make_bspline(knots, 2, [1.0, 2.0, 3.0])
        # Rational with non-unit weights: CPs store [w*P, w]
        g = make_bspline(knots, 2, [[1.0, 1.0], [4.0, 2.0], [3.0, 1.0]], is_rational=True)

        h = f.multiply(g)

        assert h.is_rational
        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    def test_rational_times_rational(self) -> None:
        """Rational x rational with non-unit weights."""
        knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        # f: w*P stored in col 0, w in col 1
        f = make_bspline(
            knots, 2, [[1.0, 1.0], [4.0, 2.0], [1.5, 1.0], [3.0, 1.5]], is_rational=True
        )
        g = make_bspline(
            knots, 2, [[2.0, 2.0], [1.0, 1.0], [3.0, 1.5], [0.5, 0.5]], is_rational=True
        )

        h = f.multiply(g)

        assert h.is_rational
        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge-case tests for B-spline multiplication."""

    def test_single_bezier_element(self) -> None:
        """Single-element Bezier x Bezier (no interior breakpoints)."""
        knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        f = make_bspline(knots, 2, [1.0, 2.0, 3.0])
        g = make_bspline(knots, 2, [3.0, 1.0, 2.0])

        h = f.multiply(g)

        assert h.degree == (4,)
        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    def test_multiply_by_constant(self) -> None:
        """Multiplying by a degree-0 constant spline scales the result."""
        knots_f = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        f = make_bspline(knots_f, 2, [1.0, 2.0, 0.5, 3.0])
        # Degree-0 constant: B-spline of value 2 everywhere
        knots_c = [0.0, 1.0]
        c = make_bspline(knots_c, 0, [2.0])

        h = f.multiply(c)

        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * 2.0, atol=1e-11)

    def test_multiply_by_one(self) -> None:
        """Multiplying by the constant spline 1 is the identity (up to degree)."""
        knots_f = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        f = make_bspline(knots_f, 2, [1.0, 2.0, 0.5, 3.0])
        knots_one = [0.0, 1.0]
        one = make_bspline(knots_one, 0, [1.0])

        h = f.multiply(one)

        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts), atol=1e-11)

    @pytest.mark.parametrize("rational", [False, True])
    def test_degree_0_double_knot_times_degree_2_drops_the_extra_copy(self, rational: bool) -> None:
        """Issue #60: a product knot past ``degree + 1`` copies loses them with their functions.

        The degree-0 ``[0, .5, .5, 1]`` (degree 0 is not limited) times a quadratic repeats 0.5
        four times at degree 2. The extra copy's function is identically zero, so the product
        constructs with one control point fewer and its values are ``f g``. Oracle: the operands'
        own evaluations, multiplied, at the file's tolerance.
        """
        f = make_bspline([0.0, 0.5, 0.5, 1.0], 0, [[1.5], [-2.0], [3.0]])
        g_ctrl = [[1.0, 1.0], [2.0, 0.5], [-1.0, 2.0]] if rational else [[1.0], [2.0], [-1.0]]
        g = make_bspline([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2, g_ctrl, is_rational=rational)

        h = f.multiply(g)

        np.testing.assert_array_equal(
            h.space.spaces[0].knots, [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
        )
        assert h.space.spaces[0].num_basis == 6
        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    def test_degree_0_double_knot_on_the_projection_path_drops_the_extra_copy(self) -> None:
        """The dropped copy leaves the Bezier and the minimal knot vectors alike.

        ``g``'s simple knot 0.25 is raised to Bezier form and projected back, so the product is
        projected onto its minimal knots, from which the extra copy of 0.5 must go too. Oracle:
        the operands' own evaluations, multiplied, at the file's tolerance.
        """
        f = make_bspline([0.0, 0.5, 0.5, 1.0], 0, [[1.5], [-2.0], [3.0]])
        g = make_bspline([0.0, 0.0, 0.0, 0.25, 1.0, 1.0, 1.0], 2, [[1.0], [2.0], [-1.0], [0.5]])

        h = f.multiply(g)

        np.testing.assert_array_equal(
            h.space.spaces[0].knots, [0.0, 0.0, 0.0, 0.25, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
        )
        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    @pytest.mark.parametrize("rational", [False, True])
    @pytest.mark.parametrize("swap", [False, True])
    @pytest.mark.parametrize(
        ("knots", "ctrl"),
        [
            ([0.0, 0.0, 0.5, 1.0], [5.0, 2.0, 3.0]),
            ([0.0, 0.0, 0.0, 0.5, 1.0], [5.0, -4.0, 2.0, 3.0]),
            ([0.0, 0.0, 1.0], [5.0, 2.0]),
            ([0.0, 0.0, 0.5, 1.0, 1.0], [5.0, 2.0, 3.0, -1.0]),
        ],
    )
    def test_degree_0_start_repeat_reads_the_live_functions(
        self, knots: list[float], ctrl: list[float], swap: bool, rational: bool
    ) -> None:
        """Issue #75: a degree-0 operand with a repeated first knot times a linear spline.

        The first function of ``[0, 0, 0.5, 1]`` has the empty support ``[0, 0)``, so it is
        identically zero and the space ignores its coefficient (5 here); the product must read the
        functions after it (also with no interior knot, and beside a repeated last knot, whose
        function of empty support is past the elements). Oracle: the operands' own evaluations,
        multiplied, at the file's tolerance.
        """
        f = make_bspline(knots, 0, [[c] for c in ctrl])
        g_ctrl = [[0.3, 1.0], [1.7, 2.0]] if rational else [[0.3], [1.7]]
        g = make_bspline([0.0, 0.0, 1.0, 1.0], 1, g_ctrl, is_rational=rational)

        h = g.multiply(f) if swap else f.multiply(g)

        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    @pytest.mark.parametrize("rational", [False, True])
    def test_degree_0_start_repeat_in_either_direction_of_a_2d_product(
        self, rational: bool
    ) -> None:
        """Issue #75: the start repeat read along each axis of a 2D control net.

        ``f`` repeats its first knot in direction 1 and ``g`` in direction 0, both at degree 0,
        beside a linear and a quadratic direction. Oracle: the operands' own evaluations,
        multiplied, at the file's tolerance.
        """
        one_dead = BsplineSpace1D(np.array([0.0, 0.0, 0.5, 1.0]), 0)
        two_dead = BsplineSpace1D(np.array([0.0, 0.0, 0.0, 0.5, 1.0]), 0)
        linear = BsplineSpace1D(np.array([0.0, 0.0, 1.0, 1.0]), 1)
        quadratic = BsplineSpace1D(np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), 2)
        if rational:
            f_ctrl = [[[5.0, 1.0], [1.0, 1.5], [-2.0, 2.0]], [[-3.0, 2.0], [0.5, 1.0], [2.5, 1.5]]]
        else:
            f_ctrl = [[[5.0], [1.0], [-2.0]], [[-3.0], [0.5], [2.5]]]
        f = Bspline(BsplineSpace([linear, one_dead]), np.array(f_ctrl), is_rational=rational)
        g_ctrl = [
            [[4.0], [-4.0], [3.0]],
            [[1.0], [2.0], [-1.0]],
            [[0.5], [1.5], [-2.0]],
            [[-1.0], [0.25], [1.0]],
        ]
        g = Bspline(BsplineSpace([two_dead, quadratic]), np.array(g_ctrl))

        pts = np.random.default_rng(75).uniform(0.0, 1.0, (400, 2))
        for h in (f.multiply(g), g.multiply(f)):
            np.testing.assert_allclose(
                h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11
            )

    @pytest.mark.parametrize("rational", [False, True])
    @pytest.mark.parametrize("repeat", [[0.0, 0.5, 0.5, 1.0], [0.0, 0.0, 0.5, 1.0]])
    def test_degree_0_repeat_beside_a_projecting_direction(
        self, repeat: list[float], rational: bool
    ) -> None:
        """Issue #76: a degree-0 direction with a repeated knot keeps its values.

        Direction 0 is of degree 0 in both operands, so the product keeps the function of empty
        support over the repeat; direction 1 (a quadratic with the simple knot 0.3, times degree
        0) is projected onto its minimal knots, and direction 0 must come through unchanged. The
        rational twin checks the product's weights: its weight function is ``f``'s. Oracle: the
        operands' own evaluations, multiplied, at the file's tolerance. The start repeat is #75's.
        """
        f_space = BsplineSpace(
            [
                BsplineSpace1D(np.array(repeat), 0),
                BsplineSpace1D(np.array([0.0, 0.0, 0.0, 0.3, 1.0, 1.0, 1.0]), 2),
            ]
        )
        values = [[0.4, -0.8, 0.9, 0.1], [-0.6, 0.3, -0.2, 0.7], [0.5, -0.9, 0.8, -0.3]]
        weights = [[1.0, 1.5, 2.0, 1.25], [1.75, 1.0, 1.5, 2.0], [1.25, 2.0, 1.0, 1.5]]
        ctrl = np.array(values)[..., None]
        if rational:
            ctrl = np.stack([np.array(values), np.array(weights)], axis=-1)
        f = Bspline(f_space, ctrl, is_rational=rational)
        constant = BsplineSpace1D(np.array([0.0, 1.0]), 0)
        g = Bspline(BsplineSpace([constant, constant]), np.array([[[1.7]]]))

        pts = np.random.default_rng(76).uniform(0.02, 0.98, (2000, 2))
        for h in (f.multiply(g), g.multiply(f)):
            np.testing.assert_allclose(
                h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11
            )
            if rational:
                h_w = Bspline(h.space, h.control_points[..., -1:])
                f_w = Bspline(f.space, f.control_points[..., -1:])
                np.testing.assert_allclose(h_w.evaluate(pts), f_w.evaluate(pts), atol=1e-11)

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("swap", [False, True])
    @pytest.mark.parametrize("n", [2, 16])
    def test_knots_merged_into_one_breakpoint_keep_both_multiplicities(
        self, n: int, swap: bool, dtype: type
    ) -> None:
        """Issue #77: knots ``n`` units in the last place apart at 0.5, merged at their midpoint.

        From about 2 units apart the midpoint lies above the lower knot, and the operand holding
        that knot must still count it there; 16 units is the most the tolerance merges at 0.5.
        Oracle: the operands' own evaluations, multiplied, away from the breakpoint (where the
        product and ``f g`` agree), at the file's tolerance, or float32's.
        """
        x = dtype(0.5)
        y = x
        for _ in range(n):
            y = np.nextafter(y, dtype(1))
        f = make_bspline([0.0, 0.0, float(x), 1.0, 1.0], 1, [[0.2], [-0.7], [0.9]], dtype=dtype)
        g = make_bspline([0.0, 0.0, float(y), 1.0, 1.0], 1, [[0.5], [0.1], [-0.4]], dtype=dtype)
        assert float(y - x) <= float(f.space.spaces[0].tolerance)

        h = g.multiply(f) if swap else f.multiply(g)

        assert h.space.spaces[0].num_basis == 5
        assert float(h.space.spaces[0].get_unique_knots_and_multiplicity()[0][1]) > float(x)
        pts = np.linspace(0.05, 0.95, 91)
        pts = pts[np.abs(pts - 0.5) > 1e-3].astype(dtype)
        atol = 1e-11 if dtype == np.float64 else 1e-5
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=atol)

    def test_double_knots_merged_into_one_breakpoint(self) -> None:
        """Issue #77 at a double knot: ``[0.3, 0.3]`` and its copy 2 units in the last place up.

        The operand holding the lower knot lost it, so the product inserted two more copies
        beside it and refused the class. Oracle: the operands' own evaluations, multiplied, at
        the file's tolerance.
        """
        x = 0.3
        y = float(np.nextafter(np.nextafter(x, 1.0), 1.0))
        f = make_bspline([0.0] * 3 + [x, x] + [1.0] * 3, 2, [[0.2], [-0.7], [0.9], [0.4], [-0.1]])
        g = make_bspline([0.0] * 3 + [y, y] + [1.0] * 3, 2, [[0.5], [0.1], [-0.4], [0.3], [0.8]])

        h = f.multiply(g)

        assert h.space.spaces[0].num_basis == 9
        pts = np.linspace(0.05, 0.95, 91)
        pts = pts[np.abs(pts - x) > 1e-3]
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    @pytest.mark.parametrize("swap", [False, True])
    def test_a_positive_degree_class_that_chains_only_in_the_product_is_refused(
        self, swap: bool
    ) -> None:
        """Three knots of a linear float32 operand, separate classes under its own tolerance.

        The product groups breakpoints at its tolerance rounded to float32, a hair above the
        operand's, under which the three knots chain into one breakpoint of 3 copies at degree 1.
        That is not a degree-0 repeat, so nothing is dropped (a dropped copy would move values
        inside the cluster) and the product's space refuses the class, in either operand order.
        The knots come from a search for gaps in that window; the premise asserts the lower end
        (separate classes of the operand), and the refusal the upper.
        """
        lo, hi, cluster = chained_float32_knots()
        f = make_bspline(
            [lo, lo, *cluster, hi, hi], 1, [[1.0], [-1.0], [2.0], [0.5], [1.5]], dtype=np.float32
        )
        g = make_bspline([lo, lo, hi, hi], 1, [[1.0], [2.0]], dtype=np.float32)
        tol = float(f.space.spaces[0].tolerance)
        # Separate classes under f's own tolerance: each gap, formed in float32 as the space
        # forms it, is above that tolerance.
        np.testing.assert_array_equal(
            f.space.spaces[0].get_unique_knots_and_multiplicity()[1], [2, 1, 1, 1, 2]
        )
        c32 = np.array(cluster, dtype=np.float32)
        assert float(np.min(np.diff(c32))) > tol
        with pytest.raises(ValueError, match=r"repeats 4 times at degree 2"):
            g.multiply(f) if swap else f.multiply(g)

    @pytest.mark.parametrize("swap", [False, True])
    def test_a_degree_0_repeat_beside_a_chained_class_is_refused_as_a_whole(
        self, swap: bool
    ) -> None:
        """Issue #60: one direction holds a degree-0 repeat and a class chaining in the product.

        ``f`` (degree 0) repeats ``0.3``; ``g`` is linear with the three knots of
        ``chained_float32_knots``, one breakpoint of 3 copies at the product's tolerance. Times a
        plain linear operand the repeat alone is dropped with its zero function (the premise). With
        the chained class in the same direction nothing is dropped there, and the product's space
        refuses, in either operand order. Both breakpoints repeat 3 times at degree 1, and either
        may be named: the match is on the count, not on the knot.
        """
        lo, hi, cluster = chained_float32_knots()
        f = make_bspline([lo, 0.3, 0.3, hi], 0, [[1.0], [2.0], [3.0]], dtype=np.float32)
        g = make_bspline(
            [lo, lo, *cluster, hi, hi], 1, [[1.0], [-1.0], [2.0], [0.5], [1.5]], dtype=np.float32
        )
        plain = make_bspline([lo, lo, hi, hi], 1, [[1.0], [2.0]], dtype=np.float32)
        np.testing.assert_array_equal(
            f.multiply(plain).space.spaces[0].knots,
            np.array([lo, lo, 0.3, 0.3, hi, hi], dtype=np.float32),
        )
        with pytest.raises(
            ValueError,
            match=r"repeats 3 times at degree 1: a knot may repeat at most degree \+ 1 = 2 times",
        ):
            g.multiply(f) if swap else f.multiply(g)

    def test_breakpoints_chaining_within_the_tolerance_are_still_refused(self) -> None:
        """Issue #60: knots of the two operands chaining into one class past ``degree + 1``.

        Each operand is legal under its own tolerance ``t``, but 0.5, 0.5 + 0.6 t and
        0.5 + 1.2 t are one class of the product's space, of 4 knots at degree 2, which it refuses.
        """
        t = float(BsplineSpace1D(np.array([0.0, 0.0, 1.0, 1.0]), 1).tolerance)
        f = make_bspline([0.0, 0.0, 0.5, 0.5 + 1.2 * t, 1.0, 1.0], 1, [[1.0], [2.0], [0.5], [3.0]])
        g = make_bspline([0.0, 0.0, 0.5 + 0.6 * t, 1.0, 1.0], 1, [[2.0], [1.0], [-1.0]])
        with pytest.raises(
            ValueError, match=r"repeats 4 times at degree 2: a knot may repeat at most degree \+ 1"
        ):
            f.multiply(g)

    def test_error_dim_not_1_f(self) -> None:
        """Raises ValueError when f has dim != 1."""
        knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        space_1d = BsplineSpace1D(knots, 2)
        space_2d = BsplineSpace([space_1d, space_1d])
        f2d = Bspline(space_2d, np.ones((3, 3, 1), dtype=np.float64))

        knots_1d = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        g = make_bspline(knots_1d, 2, [1.0, 1.0, 1.0])

        with pytest.raises(ValueError, match="dim=2"):
            f2d.multiply(g)

    def test_error_dtype_mismatch(self) -> None:
        """Raises ValueError when dtypes differ."""
        knots64 = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        f = make_bspline(knots64, 2, [1.0, 2.0, 3.0], dtype=np.float64)
        g = make_bspline(knots64, 2, [1.0, 1.0, 1.0], dtype=np.float32)

        with pytest.raises(ValueError, match="dtype"):
            f.multiply(g)

    def test_error_rank_mismatch(self) -> None:
        """Raises ValueError when ranks differ."""
        knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        f = make_bspline(knots, 2, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])  # rank 2
        g = make_bspline(knots, 2, [1.0, 1.0, 1.0])  # rank 1

        with pytest.raises(ValueError, match="rank"):
            f.multiply(g)

    def test_error_domain_mismatch(self) -> None:
        """Raises ValueError when domains differ."""
        f = make_bspline([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2, [1.0, 2.0, 3.0])
        g = make_bspline([0.0, 0.0, 0.0, 2.0, 2.0, 2.0], 2, [1.0, 1.0, 1.0])

        with pytest.raises(ValueError, match="domain"):
            f.multiply(g)

    def test_error_periodic_was_removed(self) -> None:
        """Periodic B-splines no longer raise NotImplementedError; they are converted."""
        # Periodic degree-1 spline over domain [0, 1]: knots [-0.5, 0, 0.5, 1, 1.5].
        knots_p = create_uniform_periodic_knots(2, 1, domain=(0.0, 1.0))
        space_p_1d = BsplineSpace1D(knots_p, 1, periodic=True)
        space_p = BsplineSpace([space_p_1d])
        n_basis = space_p.num_total_basis
        g_p = Bspline(space_p, np.ones(n_basis, dtype=np.float64))
        f = make_bspline([0.0, 0.0, 0.5, 1.0, 1.0], 1, [1.0, 2.0, 3.0])
        # Should not raise — periodic operand is converted to open form.
        h = f.multiply(g_p)
        assert not h.space.spaces[0].periodic


# ---------------------------------------------------------------------------
# Optimal continuity tests
# ---------------------------------------------------------------------------


class TestOptimalContinuity:
    """Tests verifying that the product has optimal continuity in the knot vector."""

    def test_optimal_multiplicity_at_shared_knot(self) -> None:
        """Interior multiplicity equals max(m_f+q, m_g+p).

        f: degree 2, interior knot 0.5 with mult 2 → C^0
        g: degree 2, interior knot 0.5 with mult 1 → C^1
        Product continuity = C^{min(p-m_f, q-m_g)} = C^{min(0,1)} = C^0.
        Product degree 4, interior mult = max(2+2, 1+2) = 4 = full-Bezier.
        """
        knots_f = [0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0]
        knots_g = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        f = make_bspline(knots_f, 2, [1.0, 2.0, 3.0, 1.5, 2.0])
        g = make_bspline(knots_g, 2, [0.5, 1.5, 2.5, 1.0])

        h = f.multiply(g)

        # Product degree must be 4.
        assert h.degree == (4,)

        # Interior multiplicity of 0.5 in the product: max(2+2, 1+2) = 4.
        h_space = h.space.spaces[0]
        unique, mults = h_space.get_unique_knots_and_multiplicity(in_domain=True)
        # unique[0]=0.0, unique[1]=0.5, unique[2]=1.0
        assert unique.shape[0] == 3
        np.testing.assert_allclose(unique[1], 0.5, atol=1e-12)
        assert int(mults[1]) == 4

        # Correctness check.
        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    def test_fewer_basis_than_full_bezier(self) -> None:
        """Product has fewer basis functions than full-Bezier when interior mults < p+q.

        Both f and g have degree 2 with interior knot 0.5 at mult 1 (C^1).
        Full-Bezier would give interior mult 4 → 9 basis functions.
        Optimal: interior mult = max(1+2, 1+2) = 3 → 5+3+5 = 13 knots → 8 basis.
        """
        knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        f = make_bspline(knots, 2, [1.0, 2.0, 0.5, 3.0])
        g = make_bspline(knots, 2, [0.5, 1.5, 2.5, 1.0])

        h = f.multiply(g)

        # Full-Bezier product: degree 4, 2 elements → 4*2+1 = 9 basis functions.
        # Optimal: interior mult = max(1+2, 1+2) = 3 → [0]*5+[0.5]*3+[1]*5 = 13 knots → 8 basis.
        n_h = h.space.num_total_basis
        assert n_h == 8

        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    def test_single_element_no_interior_knots(self) -> None:
        """Single Bezier element: optimal and full-Bezier coincide (no interior knots)."""
        knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        f = make_bspline(knots, 2, [1.0, 2.0, 3.0])
        g = make_bspline(knots, 2, [3.0, 1.0, 2.0])

        h = f.multiply(g)

        # Single element, degree 4: 5 basis functions.
        assert h.space.num_total_basis == 5
        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)


# ---------------------------------------------------------------------------
# Periodic product tests
# ---------------------------------------------------------------------------


def _make_periodic(
    num_intervals: int, degree: int, domain: tuple[float, float] = (0.0, 1.0)
) -> Bspline:
    """Create a periodic B-spline with simple linear control points."""
    knots = create_uniform_periodic_knots(num_intervals, degree, domain=domain)
    space_1d = BsplineSpace1D(knots, degree, periodic=True)
    space = BsplineSpace([space_1d])
    n = space.num_total_basis
    ctrl = np.linspace(1.0, 2.0, n, dtype=np.float64)
    return Bspline(space, ctrl)


def _eval_periodic_correct(f: Bspline, pts: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Evaluate a periodic B-spline by its definition, in exact arithmetic.

    The oracle is :mod:`tests.oracles.bspline_exact`: the Cox-de Boor recursion from the
    definition on the unwrapped knot vector, with the control point of basis function ``i`` read
    at ``i % n_stored`` (the standard definition of a periodic B-spline), summed over the local
    functions in exact rational arithmetic and rounded once. It shares no code or formula with
    the library's evaluation.

    Args:
        f (Bspline): A 1D periodic B-spline.
        pts (npt.NDArray[np.float64]): Interior evaluation points (must lie strictly inside
            domain).

    Returns:
        npt.NDArray[np.float64]: Evaluated values at the given points.
    """
    space_1d = f.space.spaces[0]
    ctrl = f.control_points  # shape (n_stored, rank)
    rows = [
        bspline_exact.derivative([space_1d.knots], [space_1d.degree], ctrl, [float(x)]) for x in pts
    ]
    result: npt.NDArray[np.float64] = bspline_exact.to_float_array(rows)
    return result.squeeze()


class TestPeriodicProduct:
    """Correctness tests for multiplication involving periodic B-splines."""

    def test_periodic_times_open_correctness(self) -> None:
        """Product of periodic and open B-splines equals pointwise product at interior pts."""
        f_per = _make_periodic(4, 2)
        g_open = make_bspline(
            [0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0],
            2,
            [1.0, 1.5, 2.0, 1.5, 1.0, 1.5],
        )
        h = f_per.multiply(g_open)

        pts = eval_pts()[1:-1]  # interior only
        expected = _eval_periodic_correct(f_per, pts) * g_open.evaluate(pts)
        np.testing.assert_allclose(h.evaluate(pts), expected, atol=1e-11)

    def test_open_times_periodic_correctness(self) -> None:
        """Commutativity: open * periodic gives same values as periodic * open."""
        f_per = _make_periodic(4, 2)
        g_open = make_bspline(
            [0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0],
            2,
            [1.0, 1.5, 2.0, 1.5, 1.0, 1.5],
        )
        h1 = f_per.multiply(g_open)
        h2 = g_open.multiply(f_per)

        pts = eval_pts()[1:-1]
        np.testing.assert_allclose(h1.evaluate(pts), h2.evaluate(pts), atol=1e-11)

    def test_periodic_times_periodic_correctness(self) -> None:
        """Product of two periodic B-splines equals pointwise product at interior pts."""
        f_per = _make_periodic(3, 2)
        g_per = _make_periodic(4, 2)
        h = f_per.multiply(g_per)

        pts = eval_pts()[1:-1]
        expected = _eval_periodic_correct(f_per, pts) * _eval_periodic_correct(g_per, pts)
        np.testing.assert_allclose(_eval_periodic_correct(h, pts), expected, atol=1e-11)

    def test_periodic_times_periodic_is_periodic(self) -> None:
        """Product of two periodic operands is periodic."""
        f_per = _make_periodic(3, 2)
        g_per = _make_periodic(3, 1)
        h = f_per.multiply(g_per)
        assert h.space.spaces[0].periodic
        assert not h.space.spaces[0].has_open_knots()

    def test_periodic_degree3_correctness(self) -> None:
        """Works for degree-3 periodic splines."""
        f_per = _make_periodic(4, 3)
        g_open = make_bspline(
            [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0],
            3,
            [1.0, 1.2, 0.8, 1.5, 1.0],
        )
        h = f_per.multiply(g_open)

        pts = eval_pts()[1:-1]
        expected = _eval_periodic_correct(f_per, pts) * g_open.evaluate(pts)
        np.testing.assert_allclose(h.evaluate(pts), expected, atol=1e-11)

    def test_periodic_product_different_degrees(self) -> None:
        """Product of periodic splines with different degrees is periodic and correct."""
        f_per = _make_periodic(3, 2)
        g_per = _make_periodic(4, 3)
        h = f_per.multiply(g_per)

        assert h.space.spaces[0].periodic
        assert h.degree == (5,)
        pts = eval_pts()[1:-1]
        expected = _eval_periodic_correct(f_per, pts) * _eval_periodic_correct(g_per, pts)
        np.testing.assert_allclose(_eval_periodic_correct(h, pts), expected, atol=1e-11)

    def test_periodic_product_few_elements(self) -> None:
        """Periodic product with minimal number of elements."""
        f_per = _make_periodic(3, 2)
        g_per = _make_periodic(3, 2)
        h = f_per.multiply(g_per)

        assert h.space.spaces[0].periodic
        pts = eval_pts()[1:-1]
        expected = _eval_periodic_correct(f_per, pts) * _eval_periodic_correct(g_per, pts)
        np.testing.assert_allclose(_eval_periodic_correct(h, pts), expected, atol=1e-11)

    def test_periodic_product_different_meshes(self) -> None:
        """Product of periodic splines on different meshes is periodic and correct."""
        f_per = _make_periodic(3, 2)
        g_per = _make_periodic(5, 2)
        h = f_per.multiply(g_per)

        assert h.space.spaces[0].periodic
        pts = eval_pts()[1:-1]
        expected = _eval_periodic_correct(f_per, pts) * _eval_periodic_correct(g_per, pts)
        np.testing.assert_allclose(_eval_periodic_correct(h, pts), expected, atol=1e-11)

    def test_periodic_times_open_stays_open(self) -> None:
        """When only one operand is periodic, result is open."""
        f_per = _make_periodic(3, 2)
        g_open = make_bspline(
            [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
            2,
            [1.0, 2.0, 1.5, 3.0],
        )
        h = f_per.multiply(g_open)
        assert not h.space.spaces[0].periodic
        assert h.space.spaces[0].has_open_knots()

    @pytest.mark.parametrize("rational", [False, True])
    def test_degree_0_repeat_keeps_the_live_coefficient(self, rational: bool) -> None:
        """Issue #82: a periodic degree-0 repeat does not halve the product after it.

        ``f`` is periodic of degree 0 on ``[0, 0.5, 0.5, 1]``, its middle function of empty support
        (coefficient 99, which does not enter ``f``): 2 on ``[0, 0.5)``, 3 on ``[0.5, 1)``. ``g``
        is 5 then 7. The product is periodic, and its least-squares conversion from open form must
        not be constrained by the dead function's coefficient. Oracle: the values worked by hand
        (10 and 21), and the operands' own evaluations multiplied, at the file's tolerance; and,
        for the polynomial pair, the converted control points, 0 on the dead function. The
        rational twin carries non-unit weights and checks the product's weight function, since a
        weight halved with its numerator leaves the quotient unchanged. Both operand orders.
        """
        space_f = BsplineSpace([BsplineSpace1D(np.array([0.0, 0.5, 0.5, 1.0]), 0, True)])
        space_g = BsplineSpace([BsplineSpace1D(np.array([0.0, 0.5, 1.0]), 0, True)])
        if rational:
            f = Bspline(space_f, np.array([[2.0, 1.0], [99.0, 1.5], [4.5, 1.5]]), is_rational=True)
            g = Bspline(space_g, np.array([[5.0, 1.0], [14.0, 2.0]]), is_rational=True)
        else:
            f = Bspline(space_f, np.array([[2.0], [99.0], [3.0]]))
            g = Bspline(space_g, np.array([[5.0], [7.0]]))

        pts = eval_pts(0.0, 1.0, 201)[:-1]
        for h in (f.multiply(g), g.multiply(f)):
            assert h.space.spaces[0].periodic
            np.testing.assert_allclose(
                h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11
            )
            if rational:
                h_w = Bspline(h.space, h.control_points[..., -1:])
                f_w = Bspline(f.space, f.control_points[..., -1:])
                g_w = Bspline(g.space, g.control_points[..., -1:])
                np.testing.assert_allclose(
                    h_w.evaluate(pts), f_w.evaluate(pts) * g_w.evaluate(pts), atol=1e-11
                )
            else:
                np.testing.assert_allclose(
                    h.evaluate(np.array([0.25, 0.75])).ravel(), [10.0, 21.0], atol=1e-11
                )
                # The dead function's column of the conversion's system is zero, so the system is
                # rank-deficient and its minimum-norm solution gives that coefficient 0 (issue
                # #181's invariant); the values above cannot see it. The coefficients are exact.
                np.testing.assert_allclose(
                    h.control_points.ravel(), [10.0, 0.0, 21.0], rtol=0.0, atol=1e-11
                )

    def test_degree_0_triple_knot_keeps_the_live_coefficient(self) -> None:
        """Issue #82: two dead functions in a row do not divide the product after them.

        As the double knot above, with ``f`` on ``[0, 0.5, 0.5, 0.5, 1]``: its two middle functions
        have empty support (coefficients 99 and -4). Oracle: the values worked by hand, 10 and 21,
        and the converted control points, the minimum-norm solution's 0 on the two dead
        functions.
        """
        f_space = BsplineSpace([BsplineSpace1D(np.array([0.0, 0.5, 0.5, 0.5, 1.0]), 0, True)])
        g_space = BsplineSpace([BsplineSpace1D(np.array([0.0, 0.5, 1.0]), 0, True)])
        f = Bspline(f_space, np.array([[2.0], [99.0], [-4.0], [3.0]]))
        g = Bspline(g_space, np.array([[5.0], [7.0]]))
        for h in (f.multiply(g), g.multiply(f)):
            np.testing.assert_allclose(
                h.evaluate(np.array([0.25, 0.75])).ravel(), [10.0, 21.0], atol=1e-11
            )
            np.testing.assert_allclose(
                h.control_points.ravel(), [10.0, 0.0, 0.0, 21.0], rtol=0.0, atol=1e-11
            )

    @pytest.mark.parametrize("degree", [1, 2, 3])
    @pytest.mark.parametrize("swap", [False, True], ids=["f*g", "g*f"])
    def test_degree_0_by_positive_degree_is_refused_by_name(self, degree: int, swap: bool) -> None:
        """Issue #103: a periodic degree-0 operand times a periodic one of positive degree.

        The product's seam repeats ``degree + 1`` times at degree ``degree``, which no periodic
        space holds. ``multiply`` refuses it by name, with the operand degrees and the product's
        seam, and not with the message of a periodic space the caller never built. The degree-0
        operand is the issue's reproduction (four cells); the other is uniform, seam once.
        """
        g0 = BsplineSpace([BsplineSpace1D(np.array([0.0, 0.25, 0.5, 0.75, 1.0]), 0, True)])
        zero = Bspline(g0, np.arange(4.0).reshape(-1, 1))
        positive = _make_periodic(4, degree)
        first, second = (positive, zero) if swap else (zero, positive)
        degrees = f"{degree} and 0" if swap else f"0 and {degree}"
        with pytest.raises(ValueError) as info:
            first.multiply(second)
        message = str(info.value)
        assert message == (
            f"Cannot multiply periodic B-splines in direction 0 (operand degrees {degrees}): the "
            f"product's seam would repeat {degree + 1} times at degree {degree}, so it is "
            "discontinuous at the seam and has no periodic representation. Multiply the open "
            "forms instead: to_open_bspline on each operand, then multiply."
        )
        assert "a periodic space of degree" not in message

    def test_the_open_forms_are_the_remedy_the_message_names(self) -> None:
        """Control: ``to_open_bspline()`` on each operand, then ``multiply``, serves the product."""
        g0 = BsplineSpace([BsplineSpace1D(np.array([0.0, 0.25, 0.5, 0.75, 1.0]), 0, True)])
        zero = Bspline(g0, np.arange(4.0).reshape(-1, 1))
        positive = _make_periodic(4, 2)
        h = zero.to_open_bspline().multiply(positive.to_open_bspline())
        assert not h.space.spaces[0].periodic
        pts = eval_pts()[1:-1]
        np.testing.assert_allclose(
            h.evaluate(pts),
            zero.to_open_bspline().evaluate(pts) * positive.to_open_bspline().evaluate(pts),
            atol=1e-11,
        )

    def test_two_degree_0_periodic_operands_are_not_refused(self) -> None:
        """Control: at degree 0 a space does not limit its seam, so the product of two is served."""
        space = BsplineSpace([BsplineSpace1D(np.array([0.0, 0.25, 0.5, 0.75, 1.0]), 0, True)])
        f = Bspline(space, np.arange(1.0, 5.0).reshape(-1, 1))
        h = f.multiply(f)
        assert h.space.spaces[0].periodic
        assert h.degree == (0,)


# ---------------------------------------------------------------------------
# Non-open product tests
# ---------------------------------------------------------------------------


def _make_nonopen(
    num_intervals: int, degree: int, domain: tuple[float, float] = (0.0, 1.0)
) -> Bspline:
    """Create a non-open, non-periodic B-spline (unclamped boundary knots).

    Uses a periodic knot vector but with ``periodic=False``, giving an unclamped
    spline with boundary multiplicity < degree + 1.
    """
    knots = create_uniform_periodic_knots(num_intervals, degree, domain=domain)
    space_1d = BsplineSpace1D(knots, degree, periodic=False)
    space = BsplineSpace([space_1d])
    n = space.num_total_basis
    ctrl = np.linspace(1.0, 3.0, n, dtype=np.float64)
    return Bspline(space, ctrl)


class TestNonOpenProduct:
    """Correctness tests for multiplication involving non-open B-splines."""

    def test_nonopen_times_nonopen_correctness(self) -> None:
        """Product of two non-open splines is non-open and correct."""
        f = _make_nonopen(3, 2)
        g = _make_nonopen(4, 2)
        h = f.multiply(g)

        assert not h.space.spaces[0].has_open_knots()
        assert not h.space.spaces[0].periodic

        pts = eval_pts()[1:-1]
        expected = f.evaluate(pts) * g.evaluate(pts)
        np.testing.assert_allclose(h.evaluate(pts), expected, atol=1e-11)

    def test_nonopen_times_periodic_is_nonopen(self) -> None:
        """Product of non-open and periodic is non-open (not periodic)."""
        f_no = _make_nonopen(3, 2)
        g_per = _make_periodic(3, 2)
        h = f_no.multiply(g_per)

        assert not h.space.spaces[0].periodic
        assert not h.space.spaces[0].has_open_knots()

        pts = eval_pts()[1:-1]
        expected = f_no.evaluate(pts) * _eval_periodic_correct(g_per, pts)
        np.testing.assert_allclose(h.evaluate(pts), expected, atol=1e-11)

    def test_nonopen_times_open_stays_open(self) -> None:
        """When one operand is open and the other non-open, result is open."""
        f_no = _make_nonopen(3, 2)
        g_open = make_bspline(
            [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
            2,
            [1.0, 2.0, 1.5, 3.0],
        )
        h = f_no.multiply(g_open)
        assert h.space.spaces[0].has_open_knots()
        assert not h.space.spaces[0].periodic

    def test_nonopen_different_degrees(self) -> None:
        """Product of non-open splines with different degrees."""
        f = _make_nonopen(3, 2)
        g = _make_nonopen(3, 3)
        h = f.multiply(g)

        assert not h.space.spaces[0].has_open_knots()
        assert h.degree == (5,)

        pts = eval_pts()[1:-1]
        expected = f.evaluate(pts) * g.evaluate(pts)
        np.testing.assert_allclose(h.evaluate(pts), expected, atol=1e-11)


# ---------------------------------------------------------------------------
# Product multiplicity rule (shared, unshared and discontinuous breakpoints)
# ---------------------------------------------------------------------------


def _interior_mult(spline: Bspline, xi: float) -> int:
    """Return the multiplicity of interior breakpoint ``xi`` in a 1D spline."""
    space_1d = spline.space.spaces[0]
    unique, mults = space_1d.get_unique_knots_and_multiplicity(in_domain=True)
    matches = np.flatnonzero(np.abs(unique - xi) <= float(space_1d.tolerance))
    assert matches.size == 1, f"breakpoint {xi} not found in {unique}"
    return int(mults[matches[0]])


def _open_knots(degree: int, interior: list[tuple[float, int]]) -> list[float]:
    """Build a clamped knot vector on ``[0, 1]`` from interior (value, multiplicity) pairs."""
    knots = [0.0] * (degree + 1)
    for xi, mult in interior:
        knots.extend([xi] * mult)
    knots.extend([1.0] * (degree + 1))
    return knots


class TestProductMultiplicityRule:
    """The interior multiplicity of the product follows the smoothness rule.

    The product of splines of smoothness ``s_f`` and ``s_g`` at a breakpoint is
    ``C^{min(s_f, s_g)}`` there, so its multiplicity is
    ``(p + q) - min(s_f, s_g)``, with ``s = degree - m`` and ``s = +inf`` for an
    operand that has no knot at that breakpoint.  Discontinuous (``m = p + 1``)
    operands are inside that rule, not an exception to it.
    """

    def test_multiplying_by_the_constant_one_returns_the_operand(self) -> None:
        """``f * 1`` must be ``f``, including across a C^-1 jump.

        ``f`` is the degree-1 spline that jumps from 2 to 3 at 0.5; ``g`` is the
        constant 1.  Reading the unshared breakpoint 0.5 as ``p + q`` instead of
        ``m_f + q`` builds multiplicity 2 where 3 is needed, and the product then
        interpolates across the jump instead of reproducing it.
        """
        f = make_bspline([0.0, 0.0, 0.5, 0.5, 1.0, 1.0], 1, [[1.0], [2.0], [3.0], [4.0]])
        g = make_bspline([0.0, 0.0, 1.0, 1.0], 1, [[1.0], [1.0]])

        h = f.multiply(g)

        assert h.degree == (2,)
        assert _interior_mult(h, 0.5) == 3

        # f is 1 + 2x on [0, 0.5) and 2 + 2x on (0.5, 1]; the product is exact and
        # every control point is dyadic, so it is reproduced bit for bit.
        np.testing.assert_array_equal(
            h.control_points, np.array([[1.0], [1.5], [2.0], [3.0], [3.5], [4.0]])
        )
        pts = np.array([0.1, 0.25, 0.4999, 0.5001, 0.6, 0.9])
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts), atol=1e-15)

    def test_product_of_discontinuous_operands_keeps_the_jump(self) -> None:
        """A C^-1 operand gives a C^-1 product with the same one-sided limits."""
        f = make_bspline(_open_knots(2, [(0.5, 3)]), 2, [[1.0], [2.0], [3.0], [-1.0], [0.5], [2.0]])
        g = make_bspline(_open_knots(1, [(0.5, 1)]), 1, [[1.0], [2.0], [0.5]])

        h = f.multiply(g)

        assert h.degree == (3,)
        assert _interior_mult(h, 0.5) == 4  # p + q + 1: the product jumps too

        # One-sided limits: f jumps 3 -> -1 and g is continuous with g(0.5) = 2.
        eps = 1e-9
        pts = np.array([0.5 - eps, 0.5 + eps])
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)
        np.testing.assert_allclose(h.evaluate(pts).ravel(), [6.0, -2.0], atol=1e-7)

    def test_unshared_breakpoint_uses_the_minimal_multiplicity(self) -> None:
        """A breakpoint carried by one operand alone gets ``m_f + q``, not ``p + q``.

        ``f`` is C^3 at 0.5 (degree 4, multiplicity 1) and ``g`` has no knot
        there, so the product is C^3 as well: multiplicity ``1 + 1 = 2`` in the
        degree-5 product space, giving 8 control points rather than the 11 a
        ``p + q`` multiplicity would need.
        """
        f = make_bspline(_open_knots(4, [(0.5, 1)]), 4, [[1.0], [2.0], [-1.0], [3.0], [0.5], [2.5]])
        g = make_bspline(_open_knots(1, []), 1, [[2.0], [-1.0]])

        h = f.multiply(g)

        assert h.degree == (5,)
        assert _interior_mult(h, 0.5) == 2
        assert h.space.num_total_basis == 8

        pts = eval_pts()
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), atol=1e-11)

    @pytest.mark.parametrize("degree_f", [1, 2, 3])
    @pytest.mark.parametrize("degree_g", [1, 2, 3])
    @pytest.mark.parametrize("shift_f", [0, 1])
    @pytest.mark.parametrize("shift_g", [0, 1])
    def test_multiplicity_and_values_over_the_smoothness_range(
        self, degree_f: int, degree_g: int, shift_f: int, shift_g: int
    ) -> None:
        """Sweep the two most-singular multiplicities of each operand, C^0 and C^-1."""
        mult_f = degree_f + shift_f
        mult_g = degree_g + shift_g
        rng = np.random.default_rng(1234 + 100 * degree_f + 10 * degree_g + shift_f)

        knots_f = _open_knots(degree_f, [(0.5, mult_f)])
        knots_g = _open_knots(degree_g, [(0.5, mult_g)])
        ctrl_f = rng.standard_normal((len(knots_f) - degree_f - 1, 1)).tolist()
        ctrl_g = rng.standard_normal((len(knots_g) - degree_g - 1, 1)).tolist()
        f = make_bspline(knots_f, degree_f, ctrl_f)
        g = make_bspline(knots_g, degree_g, ctrl_g)

        h = f.multiply(g)

        degree_h = degree_f + degree_g
        expected = degree_h - min(degree_f - mult_f, degree_g - mult_g)
        assert h.degree == (degree_h,)
        assert _interior_mult(h, 0.5) == expected

        # Stay off the breakpoint: the value of a C^-1 spline exactly at its jump
        # is a one-sided convention, not a property the product has to match.
        pts = eval_pts()[1:-1] + 1.0e-7
        np.testing.assert_allclose(
            h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), rtol=1e-11, atol=1e-11
        )

    def test_float32_keeps_the_rule_and_the_dtype(self) -> None:
        """The multiplicity rule is integer arithmetic; float32 changes only the values."""
        f = make_bspline(
            _open_knots(2, [(0.5, 3)]),
            2,
            [[1.0], [2.0], [3.0], [-1.0], [0.5], [2.0]],
            dtype=np.float32,
        )
        g = make_bspline(_open_knots(1, [(0.5, 1)]), 1, [[1.0], [2.0], [0.5]], dtype=np.float32)

        h = f.multiply(g)

        assert np.dtype(h.dtype) == np.float32
        assert _interior_mult(h, 0.5) == 4

        pts = eval_pts()[1:-1].astype(np.float32) + np.float32(1.0e-5)
        np.testing.assert_allclose(
            h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), rtol=1e-5, atol=1e-5
        )

    def test_rational_operands_with_a_jump(self) -> None:
        """The homogeneous-coordinate path carries a C^-1 operand through as well."""
        f = make_bspline(
            _open_knots(2, [(0.5, 3)]),
            2,
            [[1.0, 1.0], [2.0, 2.0], [3.0, 1.5], [-1.0, 1.0], [0.5, 2.0], [2.0, 1.0]],
            is_rational=True,
        )
        g = make_bspline(
            _open_knots(1, [(0.5, 1)]),
            1,
            [[1.0, 2.0], [2.0, 1.0], [0.5, 3.0]],
            is_rational=True,
        )

        h = f.multiply(g)

        assert h.is_rational
        assert _interior_mult(h, 0.5) == 4

        pts = eval_pts()[1:-1] + 1.0e-7
        np.testing.assert_allclose(
            h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), rtol=1e-11, atol=1e-11
        )

    def test_degree_zero_operands_on_different_meshes(self) -> None:
        """Every breakpoint of a degree-0 spline is C^-1, and it may miss the other's.

        The element windows are cumulative offsets over the Bézier multiplicities,
        which at degree 0 are 1 where the operand has a knot and 0 where it does
        not: an operand that is constant across a breakpoint the other introduces
        contributes the same coefficient to both elements.
        """
        f = make_bspline([0.0, 0.25, 0.6, 1.0], 0, [[2.0], [-3.0], [5.0]])
        g = make_bspline([0.0, 0.4, 1.0], 0, [[7.0], [-1.0]])

        h = f.multiply(g)

        assert h.degree == (0,)
        # The breakpoints come back within an ulp rather than exactly: the unique-knot
        # helper returns the value rounded onto its 1/tolerance grouping grid, not the
        # knot it grouped. That is a separate, pre-existing defect; what this test pins
        # is the element structure and the products.
        np.testing.assert_allclose(
            h.space.spaces[0].knots,
            [0.0, 0.25, 0.4, 0.6, 1.0],
            rtol=8.0 * float(np.finfo(np.float64).eps),
            atol=0.0,
        )
        # Piecewise constant products: 2*7, -3*7, -3*-1, 5*-1.
        np.testing.assert_array_equal(h.control_points, np.array([[14.0], [-21.0], [3.0], [-5.0]]))

    def test_product_multiplicities_formula(self) -> None:
        """Unit-test the rule itself, including the absent-operand convention."""
        # p = 4, q = 1.  Breakpoints 0.2, 0.4, 0.6, 0.8 are, in turn: shared C^0, f-only C^3,
        # g-only C^0, both C^-1.  Read through the multiplicities of the product's own space.
        rng = np.random.default_rng(4)
        knots_f = _open_knots(4, [(0.2, 4), (0.4, 1), (0.8, 5)])
        knots_g = _open_knots(1, [(0.2, 1), (0.6, 1), (0.8, 2)])
        f = make_bspline(knots_f, 4, rng.standard_normal((len(knots_f) - 5, 1)).tolist())
        g = make_bspline(knots_g, 1, rng.standard_normal((len(knots_g) - 2, 1)).tolist())

        h = f.multiply(g)

        assert h.degree == (5,)
        unique, mults = h.space.spaces[0].get_unique_knots_and_multiplicity(in_domain=True)
        np.testing.assert_allclose(unique[1:-1], [0.2, 0.4, 0.6, 0.8], rtol=0.0, atol=1e-15)
        np.testing.assert_array_equal(mults[1:-1], [5, 2, 5, 6])


def _uniform_open_bspline(degree: int) -> Bspline:
    """Return an open uniform scalar B-spline of ``degree`` over ``degree + 1`` intervals.

    The coefficients are standard normal draws from the fixed seed 0, so the operand is generic
    (no coefficient pattern the product could exploit) and the same on every run.
    """
    space = create_uniform_space(degree, degree + 1)
    rng = np.random.default_rng(0)
    return Bspline(space, rng.standard_normal((space.spaces[0].num_basis, 1)))


def _fastest_product_seconds(f: Bspline, repeats: int) -> float:
    """Return the fastest of ``repeats`` timings of ``f.multiply(f)``, in CPU seconds.

    CPU time of this process, not wall time: at these sizes the product runs on one thread, so
    the CPU time is its cost, and a busy host that delays the call does not add to it. The
    minimum, not the mean, because what a shared host adds is never negative.

    Each timing runs the product until at least ``_COST_SPAN_SECONDS`` of CPU time have passed and
    divides by the number of calls: Windows advances this clock only at its scheduler tick (about
    1/64 s), so one call shorter than a tick reads as 0 s. A timing is off by less than one tick,
    so over 16 ticks by under 1/16 of itself, and a ratio of two by under 1/8: far inside the 10x
    bars the callers hold to costs predicted at 2.4x and 3.6x.

    Raises:
        RuntimeError: If the clock has not passed the span after ``_COST_MAX_CALLS`` calls.
    """
    best = float("inf")
    for _ in range(repeats):
        start = time.process_time()
        calls = 0
        elapsed = 0.0
        while elapsed < _COST_SPAN_SECONDS:
            if calls == _COST_MAX_CALLS:
                msg = f"the CPU clock passed {elapsed} s in {calls} products"
                raise RuntimeError(msg)
            f.multiply(f)
            calls += 1
            elapsed = time.process_time() - start
        best = min(best, elapsed / calls)
    return best


_COST_SPAN_SECONDS = 16.0 / 64.0
"""The CPU time one cost timing spans: 16 ticks of Windows' process clock (about 1/64 s)."""

_COST_MAX_CALLS = 100_000
"""Products one cost timing may run before a clock that does not advance is reported."""


def test_fastest_product_seconds_spans_a_coarse_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cost helper returns a positive time on a clock that ticks every 1/64 s.

    Windows advances the process CPU clock only at its scheduler tick, so a product shorter than
    one tick timed as 0 s and the cost tests' ratio divided by zero. The clock here is the real
    one rounded down to whole ticks of 1/64 s, the order of that tick.
    """
    tick = 1.0 / 64.0
    real = time.process_time
    monkeypatch.setattr(time, "process_time", lambda: math.floor(real() / tick) * tick)
    seconds = _fastest_product_seconds(_uniform_open_bspline(2), 3)
    assert 0.0 < seconds < math.inf, seconds


class TestHighDegreeProduct:
    """Issue #164: the open product's projection at high degree, its cost and its accuracy."""

    @pytest.mark.slow
    def test_cost_grows_with_the_size_not_past_a_conditioning_cliff(self) -> None:
        """Degree 40 over 41 intervals costs within 10x of degree 32 over 33.

        The projection onto the minimal knots used to fall from its banded QR to a dense SVD
        once the Oslo matrix's rank certificate failed (between degrees 32 and 33 here), and the
        dense solve, cubic in the matrix's size, broke the 10x the ticket allows. The banded
        solve costs ``O(m w^2)``, its rows ``m`` growing by about 1.55x over that step and its
        band ``w`` by about 1.25x, so about 2.4x in all. The ratio is measured, never a time.
        """
        low = _uniform_open_bspline(32)
        high = _uniform_open_bspline(40)
        repeats = 3
        t_low = _fastest_product_seconds(low, repeats)
        t_high = _fastest_product_seconds(high, repeats)
        ratio = t_high / t_low
        assert ratio <= 10.0, (
            f"degree 40 took {t_high:.3g} s, {ratio:.1f}x degree 32's {t_low:.3g} s (bar 10x)"
        )

    @pytest.mark.parametrize("degree", [20, 40])
    def test_values_are_the_pointwise_product(self, degree: int) -> None:
        """``h(x) = f(x) f(x)`` at 101 points, within the suite's ``multiply`` tolerance.

        Degree 20 keeps the banded QR under either solver; degree 40 is past the point where the
        rank certificate used to fail. The oracle is the operand evaluated and squared, a route
        that does not go through the product's Bezier form or its projection.
        """
        f = _uniform_open_bspline(degree)
        h = f.multiply(f)
        assert h.degree == (2 * degree,)
        pts = np.linspace(0.0, 1.0, 101)
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) ** 2, rtol=1e-11, atol=1e-11)


_PROJECTION_GROWTH_BAR = 3.0
"""The largest cost ratio a doubling of the intervals may give the projected product.

A heuristic margin for timer noise: work linear in the intervals gives 2 per doubling, the dense
Oslo matrix of issue #182 gave 4.
"""


class TestManyIntervalProduct:
    """Issue #182: the projection onto the minimal knots over many intervals, its cost."""

    @pytest.mark.slow
    def test_cost_grows_linearly_with_the_intervals(self) -> None:
        """Doubling the intervals of a ``C^1`` quadratic product costs at most 3x.

        A ``C^1`` quadratic times itself has interior multiplicity 3 at degree 4, below the
        Bézier form's 4, so the product is projected onto its minimal knots. The projection built
        its Oslo matrix dense, ``m`` by ``n`` with both linear in the intervals, and scanned it, so
        each doubling cost 4x where the banded work costs 2x. The ratio is measured, never a time.

        The sizes are timed in turn, round after round, each keeping its fastest round: a busy
        host can inflate CPU time too (a process sharing the core's other hardware thread slows
        every instruction), and a burst of it timed against one size alone moved one ratio past
        the bar in a full parallel suite run. Interleaved, a burst lasting a round reaches every
        size of it, and a size keeps the round it missed.
        """
        rounds = 5
        operands = []
        for intervals in (1000, 2000, 4000):
            space = create_uniform_space(2, intervals, periodic=False)
            rng = np.random.default_rng(0)
            f = Bspline(space, rng.standard_normal((space.spaces[0].num_basis, 1)))
            h = f.multiply(f)
            _, mults = h.space.spaces[0].get_unique_knots_and_multiplicity(in_domain=True)
            assert h.degree == (4,)
            # Interior multiplicity 3, below the Bezier form's 4: the product is projected.
            np.testing.assert_array_equal(mults[1:-1], 3)
            operands.append(f)
        times = [math.inf] * len(operands)
        for _ in range(rounds):
            for k, f in enumerate(operands):
                times[k] = min(times[k], _fastest_product_seconds(f, 1))
        ratios = [later / earlier for earlier, later in itertools.pairwise(times)]
        assert max(ratios) <= _PROJECTION_GROWTH_BAR, (
            f"CPU seconds at 1000, 2000, 4000 intervals: {times}; ratios {ratios} "
            f"(bar {_PROJECTION_GROWTH_BAR}x per doubling)"
        )


def _uniform_converted_bspline(
    degree: int,
    *,
    periodic: bool,
    intervals: int | None = None,
    dtype: type[np.floating] = np.float64,
    seed: int = 0,
) -> Bspline:
    """Return a uniform periodic or unclamped scalar B-spline of ``degree``.

    It spans ``intervals`` intervals, ``degree + 1`` by default. Both kinds are built on the
    uniform periodic knot vector; the unclamped one is that knot vector read as a non-periodic
    space, so its product is converted to the unclamped form. The coefficients are standard normal
    draws from the fixed ``seed``, 0 by default as in :func:`_uniform_open_bspline`. For another
    ``dtype`` the knots and the coefficients are those of ``float64`` cast to it.
    """
    knots = create_uniform_periodic_knots(degree + 1 if intervals is None else intervals, degree)
    space = BsplineSpace([BsplineSpace1D(knots.astype(dtype), degree, periodic=periodic)])
    rng = np.random.default_rng(seed)
    ctrl = rng.standard_normal((space.spaces[0].num_basis, 1)).astype(dtype)
    return Bspline(space, ctrl)


class TestHighDegreeConvertedProduct:
    """Issue #181: a periodic product's conversion at high degree, its cost and its values."""

    @pytest.mark.slow
    def test_cost_grows_with_the_size_not_past_a_conditioning_cliff(self) -> None:
        """Periodic degree 40 over 41 intervals costs within 10x of degree 32 over 33.

        The conversion from open form solves a least-squares system through the ghost knot
        vector and the wrap. Its banded QR used to be refused by a rank certificate between these
        degrees, though the system has full column rank, and the dense SVD it then fell to, cubic
        in the system's size, broke the 10x the ticket allows. Without the dense SVD the cost was
        at most that of the conversion's dense product of Oslo matrices, cubic in the system's
        size: (1721 / 1121)^3, about 3.6, for the 1721 by 1681 and 1121 by 1089 systems of these
        two products (that product is banded since issue #187). The ratio is measured, never a
        time.
        """
        low = _uniform_converted_bspline(32, periodic=True)
        high = _uniform_converted_bspline(40, periodic=True)
        repeats = 3
        t_low = _fastest_product_seconds(low, repeats)
        t_high = _fastest_product_seconds(high, repeats)
        ratio = t_high / t_low
        assert ratio <= 10.0, (
            f"degree 40 took {t_high:.3g} s, {ratio:.1f}x degree 32's {t_low:.3g} s (bar 10x)"
        )

    @pytest.mark.parametrize(
        ("degree", "periodic"),
        [(20, True), (40, True), (20, False), (40, False)],
        ids=["20-periodic", "40-periodic", "20-unclamped", "40-unclamped"],
    )
    def test_values_are_the_pointwise_product(self, degree: int, periodic: bool) -> None:
        """``h(x) = f(x) f(x)`` at 101 points, within the suite's ``multiply`` tolerance.

        Degree 40 is past the point where a rank certificate would decline the periodic
        conversion, so it holds the uncertified QR to the values; degree 20 is below it. The
        unclamped conversion solves the two end blocks of its system by a truncated SVD (issue
        #190); these cases hold its values to the suite's tolerance at the cutoff it uses, and the
        C++ tests pin the truncation. The oracle is
        the operand evaluated and squared, a route that goes through neither the product's Bezier
        form nor its conversion.
        """
        f = _uniform_converted_bspline(degree, periodic=periodic)
        h = f.multiply(f)
        assert h.degree == (2 * degree,)
        assert h.space.spaces[0].periodic == periodic
        pts = np.linspace(0.0, 1.0, 101)
        np.testing.assert_allclose(h.evaluate(pts), f.evaluate(pts) ** 2, rtol=1e-11, atol=1e-11)

    @pytest.mark.slow
    def test_values_of_operands_on_different_meshes(self) -> None:
        """``h(x) = f(x) g(x)`` for periodic operands of degree 40 on 41 and 43 intervals.

        It holds the periodic conversion's banded QR, which runs without a rank certificate, to the
        values where the product's knots merge two meshes, so its ghost knot vector is not uniform
        and its intervals range in width. The 2001 points sample every interval of the merged
        mesh, the narrowest included. The oracle is the operands evaluated and multiplied, at the
        suite's ``multiply`` tolerance.
        """
        f = _uniform_converted_bspline(40, periodic=True, intervals=41)
        g = _uniform_converted_bspline(40, periodic=True, intervals=43)
        h = f.multiply(g)
        assert h.degree == (80,)
        assert h.space.spaces[0].periodic
        pts = np.linspace(0.0, 1.0, 2001)
        np.testing.assert_allclose(
            h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), rtol=1e-11, atol=1e-11
        )


def _interleaved_fastest_seconds(operands: list[Bspline], rounds: int) -> list[float]:
    """Return each operand's fastest ``f.multiply(f)`` in CPU seconds, timed in interleaved rounds.

    Each round times every operand once (:func:`_fastest_product_seconds`), and each operand keeps
    its fastest round: a burst of load on a shared host lasting a round reaches every operand of
    it, so it cannot move a ratio alone, as in ``TestManyIntervalProduct``.
    """
    times = [math.inf] * len(operands)
    for _ in range(rounds):
        for k, f in enumerate(operands):
            times[k] = min(times[k], _fastest_product_seconds(f, 1))
    return times


_CONVERSION_GROWTH_BAR = 40.0
"""The largest cost ratio of the periodic products of degree 72 and 32 (issue #187).

The product of a uniform periodic degree-``p`` operand over ``p + 1`` intervals has degree
``r = 2p`` and about ``p^2`` coefficients ``n``. Work that follows the band costs about
``n r^2``, so ``(72 / 32)^4``, about 26; the dense product of two ``n`` by ``n`` Oslo matrices
cost ``n^3``, ``(72 / 32)^6``, about 130. The bar between them is a heuristic margin of about 1.6
over the banded model, for timer noise and the terms the model leaves out.
"""

_NON_FINITE_COST_BAR = 3.0
"""The largest cost ratio of a product with one non-finite control point to the finite one.

A heuristic margin for timer noise: a coordinate holding a NaN or an infinity is not solved in a
least-squares step, so its product does no more work than the finite one, a ratio of at most
about 1. Its solves falling to a dense SVD gave about 20x periodic and 50x open (issue #188).
"""


class TestConvertedProductCostFollowsTheBand:
    """Issue #187: the periodic conversion forms its system by banded products of Oslo rows."""

    @pytest.mark.slow
    def test_cost_grows_as_the_band_not_as_a_dense_product(self) -> None:
        """Periodic degree 72 over 73 intervals costs within 40x of degree 32 over 33.

        The conversion formed its system by a dense product of two Oslo matrices, cubic in the
        number of coefficients, which broke the bar; see ``_CONVERSION_GROWTH_BAR`` for the
        models. The ratio is measured, never a time.
        """
        operands = [_uniform_converted_bspline(p, periodic=True) for p in (32, 72)]
        t_low, t_high = _interleaved_fastest_seconds(operands, 3)
        ratio = t_high / t_low
        assert ratio <= _CONVERSION_GROWTH_BAR, (
            f"degree 72 took {t_high:.3g} s, {ratio:.1f}x degree 32's {t_low:.3g} s "
            f"(bar {_CONVERSION_GROWTH_BAR}x)"
        )


_UNCLAMPED_COST_BAR = 3.0
"""The largest cost ratio of the unclamped product of degree 32 to the periodic one (issue #190).

The ticket's bar. On the same knots both conversions form their system as the banded product of
two Oslo matrices' rows, about ``n r^2`` for ``n`` coefficients of degree ``r``. The periodic one
then factors it by a banded QR of about the same cost; the unclamped one copies all but its first
and last ``p`` coefficients and solves those by the SVD of two ``p`` by ``p`` blocks, so the ratio
is about 1 or below. Its dense SVD of the whole system, cubic in ``n``, broke the bar.
"""


class TestUnclampedConversionSolvesItsEndBlocks:
    """Issue #190: the unclamped conversion copies its middle and solves its two end blocks."""

    @pytest.mark.slow
    def test_cost_is_within_3x_of_the_periodic_product(self) -> None:
        """Unclamped degree 32 over 33 intervals costs within 3x of the periodic product.

        Both operands are on the same uniform knots; see ``_UNCLAMPED_COST_BAR`` for the models.
        The ratio is measured, never a time.
        """
        operands = [_uniform_converted_bspline(32, periodic=per) for per in (False, True)]
        t_unclamped, t_periodic = _interleaved_fastest_seconds(operands, 3)
        ratio = t_unclamped / t_periodic
        assert ratio <= _UNCLAMPED_COST_BAR, (
            f"unclamped took {t_unclamped:.3g} s, {ratio:.2f}x the periodic {t_periodic:.3g} s "
            f"(bar {_UNCLAMPED_COST_BAR}x)"
        )

    @pytest.mark.parametrize("intervals", [41, 1], ids=["41-intervals", "1-interval"])
    def test_float32_degree_40_keeps_its_values(self, intervals: int) -> None:
        """``float32`` unclamped degree-40 products match ``f(x)^2`` at 101 points within 1e-5.

        The ticket's bar, held over the operands of the fixed seeds 0 to 11 rather than one: the
        error is heavy-tailed over operands, and some of these break the bar without the
        ``eps(float32)`` floor of the end blocks' truncation. One interval leaves a middle of one
        coefficient between the end blocks. The oracle is the operand evaluated in ``float32`` and
        squared in ``float64``, so the oracle adds no rounding of its own. The bar is the ticket's
        absolute ``1e-5``; each product's largest value is asserted between 0.01 and 2, so the bar
        is at most ``1e-3`` relative to it.
        """
        pts = np.linspace(0.0, 1.0, 101, dtype=np.float32)
        for seed in range(12):
            f = _uniform_converted_bspline(
                40, periodic=False, intervals=intervals, dtype=np.float32, seed=seed
            )
            h = f.multiply(f)
            assert h.control_points.dtype == np.float32
            assert not h.space.spaces[0].periodic
            square = f.evaluate(pts).astype(np.float64) ** 2
            assert 0.01 < np.max(square) < 2.0, seed
            np.testing.assert_allclose(
                h.evaluate(pts), square, rtol=0.0, atol=1e-5, err_msg=f"seed {seed}"
            )

    def test_float32_product_unclamped_in_two_directions_keeps_its_values(self) -> None:
        """A ``float32`` product unclamped in two directions of degree 24 keeps the ticket's bar.

        Each direction is converted in turn, the second acting on the first's result, and without
        the ``eps(float32)`` floor of the end blocks' truncation these products lost their values,
        as they did before issue #190. One interval per direction keeps the operands small. The
        oracle is the operand evaluated in ``float32`` and squared in ``float64`` on a 21 by 21
        lattice, for the fixed seeds 0 to 3; the bar is the ticket's absolute ``1e-5``, each
        product's largest value asserted between 0.01 and 2 as in the one-direction test.
        """
        degree = 24
        knots = create_uniform_periodic_knots(1, degree).astype(np.float32)
        space = BsplineSpace1D(knots, degree)
        assert not space.has_left_end_open() and not space.has_right_end_open()
        grid = np.linspace(0.0, 1.0, 21, dtype=np.float32)
        pts = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(-1, 2)
        for seed in range(4):
            rng = np.random.default_rng(seed)
            ctrl = rng.standard_normal((space.num_basis**2, 1)).astype(np.float32)
            f = Bspline(BsplineSpace([space, space]), ctrl)
            h = f.multiply(f)
            assert h.control_points.dtype == np.float32
            square = f.evaluate(pts).astype(np.float64) ** 2
            assert 0.01 < np.max(square) < 2.0, seed
            np.testing.assert_allclose(
                h.evaluate(pts), square, rtol=0.0, atol=1e-5, err_msg=f"seed {seed}"
            )

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason=(
            "the eps(float32) floor of the unclamped end blocks' truncation loses the values of "
            "operands whose exterior knots cluster at an end; tracked in #221"
        ),
    )
    def test_float32_operand_with_clustered_exterior_knots_keeps_its_values(self) -> None:
        """A ``float32`` operand whose exterior knots cluster at its start keeps the ticket's bar.

        Its own left exterior knots sit at ``-1e-4 (p, ..., 1)`` before ``[0, 1]``, cut into 10
        uniform intervals, at degree 20, where the floor breaks the bar and the code before issue
        #190, truncating the whole system with no floor, met it. That the end block's small
        singular directions then carry genuine coefficients, which the ``eps(float32)`` floor
        drops, is inferred (#221). The oracle is the operand evaluated in ``float32`` and squared
        in ``float64``, at 201 points over the domain and 51 in its first interval, where the
        clustered knots act; the largest value is required between 0.1 and 1, so the ticket's
        absolute ``1e-5`` applies as it does at degree 40. A premise that does not hold fails the
        test outright rather than counting as the expected failure.
        """
        degree, intervals = 20, 10
        inner = np.linspace(0.0, 1.0, intervals + 1)
        left = -1e-4 * np.arange(degree, 0, -1)
        right = 1.0 + np.arange(1, degree + 1) / intervals
        knots = np.concatenate([left, inner, right]).astype(np.float32)
        space = BsplineSpace1D(knots, degree)
        if space.has_left_end_open() or space.has_right_end_open():
            pytest.fail("premise: the operand is unclamped at both ends")
        ctrl = np.random.default_rng(0).standard_normal((space.num_basis, 1)).astype(np.float32)
        f = Bspline(BsplineSpace([space]), ctrl)
        h = f.multiply(f)
        if h.control_points.dtype != np.float32 or h.space.spaces[0].periodic:
            pytest.fail("premise: the product is float32 and unclamped")
        pts = np.concatenate(
            [np.linspace(0.0, 1.0 / intervals, 51), np.linspace(0.0, 1.0, 201)]
        ).astype(np.float32)
        square = f.evaluate(pts).astype(np.float64) ** 2
        if not 0.1 < np.max(square) < 1.0:
            pytest.fail("premise: the largest value lies between 0.1 and 1")
        np.testing.assert_allclose(h.evaluate(pts), square, rtol=0.0, atol=1e-5)

    @pytest.mark.parametrize("seed", [0, 1, 200])
    def test_float64_product_unclamped_in_two_directions_of_degree_48(self, seed: int) -> None:
        """Issue #223: a ``float64`` product unclamped in two directions of degree 48 holds 3e-11.

        Each direction over 12 uniform intervals, coefficients standard normal draws from
        ``seed``; the issue's operand has 49 intervals and costs far more. With each end block
        truncated at numpy's cutoff for the block's size, the product kept singular directions the
        whole system's cutoff drops, and in two directions missed ``f(x)^2`` past this bar at two
        or more of these seeds on each ISA rung, as it did on the issue's operand (observed; that
        the kept directions amplify rounding is inferred). The oracle is the operand evaluated and
        squared on a 21 by 21 lattice, a route through neither the product's Bezier form nor its
        conversion.

        The bar is absolute and admitted, not derived: three times the suite's ``multiply``
        tolerance, since on these operands the error of the same product moves by a factor of 3
        to 6 between ISA rungs, and the whole system's cutoff, like the code before issue #190,
        misses ``1e-11`` on some seeds at this degree. Each product's largest value is asserted
        between 0.05 and 1 so that the bar is neither vacuous nor looser than ``6e-10`` relative to
        the values.
        """
        degree = 48
        space = BsplineSpace1D(create_uniform_periodic_knots(12, degree), degree)
        assert not space.has_left_end_open() and not space.has_right_end_open()
        ctrl = np.random.default_rng(seed).standard_normal((space.num_basis**2, 1))
        f = Bspline(BsplineSpace([space, space]), ctrl)
        h = f.multiply(f)
        assert not any(s.periodic for s in h.space.spaces)
        grid = np.linspace(0.0, 1.0, 21)
        pts = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(-1, 2)
        square = f.evaluate(pts) ** 2
        assert 0.05 < np.max(square) < 1.0, seed
        np.testing.assert_allclose(h.evaluate(pts), square, rtol=0.0, atol=3e-11)

    def test_both_ends_clamped_by_the_product_convert_as_the_identity(self) -> None:
        """A periodic degree-0 operand times an unclamped cubic: both end blocks are empty.

        Neither operand is open and not both are periodic, so the product is converted to the
        unclamped form, and each end has multiplicity ``max(1 + 3, 1 + 0) = 4 = r + 1``: both end
        blocks are empty and the conversion copies every coefficient. The oracle is the operands
        evaluated and multiplied, at the suite's ``multiply`` tolerance, at points off the
        degree-0 operand's breakpoints (asserted), where it jumps.
        """
        kp = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        f = Bspline(
            BsplineSpace([BsplineSpace1D(kp, 0, periodic=True)]), np.arange(1.0, 5.0)[:, None]
        )
        ku = np.linspace(-0.75, 1.75, 11)
        rng = np.random.default_rng(0)
        g = Bspline(BsplineSpace([BsplineSpace1D(ku, 3)]), rng.standard_normal((7, 1)))
        h = f.multiply(g)
        space = h.space.spaces[0]
        assert h.degree == (3,)
        assert space.has_left_end_open() and space.has_right_end_open()
        pts = np.linspace(0.01, 0.99, 96)
        assert np.min(np.abs(pts[:, None] - kp[None, :])) > 1e-3
        np.testing.assert_allclose(
            h.evaluate(pts), f.evaluate(pts) * g.evaluate(pts), rtol=1e-11, atol=1e-11
        )


def _with_one_point(f: Bspline, value: float) -> Bspline:
    """Return ``f`` with its control point 3 set to ``value`` in every coordinate."""
    ctrl = f.control_points.copy()
    ctrl[3] = value
    return Bspline(f.space, ctrl)


_COORDINATE_SCALES = (1.0, -2.0, 3.0)
"""The factors of ``_three_coordinate_operand``'s coordinates: distinct, so a finite coordinate
written back to another's column fails its own oracle."""


def _three_coordinate_operand(kind: str, degree: int) -> tuple[Bspline, Bspline]:
    """Return the scalar operand of ``kind`` and a copy of it with three coordinates.

    ``kind`` is ``open``, ``periodic`` or ``unclamped``; coordinate ``c`` of the copy is the scalar
    operand times ``_COORDINATE_SCALES[c]``. A non-finite value put in one coordinate leaves the
    others' product to compare against ``_COORDINATE_SCALES[c] ** 2`` times the scalar operand
    squared.
    """
    f = (
        _uniform_open_bspline(degree)
        if kind == "open"
        else _uniform_converted_bspline(degree, periodic=kind == "periodic")
    )
    return f, Bspline(f.space, f.control_points * np.asarray(_COORDINATE_SCALES))


class TestNonFiniteControlPoints:
    """Issue #188 (merged into #187): a NaN or infinite control point and the least-squares steps.

    The policy, as ``Bspline.multiply`` states it: a NaN or an infinity is not refused. In each
    direction re-expressed by least squares (the projection onto the minimal knots, the conversion
    to periodic or unclamped form), a coordinate whose right-hand side holds one is NaN throughout
    that step's result and is not solved; the other coordinates are solved as for finite data.
    """

    @pytest.mark.parametrize("kind", ["open", "periodic", "unclamped"])
    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
    @pytest.mark.parametrize("bad", [0, 1], ids=["first", "middle"])
    def test_the_coordinate_is_nan_and_the_others_are_the_product(
        self, kind: str, value: float, bad: int
    ) -> None:
        """One coordinate holds a non-finite point: it is NaN throughout, the others are ``f f``.

        The non-finite coordinate is the first or the middle of three, so the finite ones are
        written back to columns other than their place among the solved ones. The ``open`` case
        sees a misplaced write: its product passes one least-squares step. A periodic or unclamped
        product passes two, and with two finite columns the same swap in both would cancel.

        Degree 3 over 4 intervals: the open product is projected (its minimal multiplicity 4 is
        below the Bézier form's 7), and the periodic and unclamped ones are converted, so every
        least-squares step runs. The oracle of a finite coordinate is the scalar operand evaluated
        and squared, times its coordinate's scale squared, at the suite's ``multiply`` tolerance.
        """
        scalar, f = _three_coordinate_operand(kind, 3)
        ctrl = f.control_points.copy()
        ctrl[3, bad] = value
        g = Bspline(f.space, ctrl)
        h = g.multiply(g)
        assert np.isnan(h.control_points[:, bad]).all(), h.control_points[:, bad]
        pts = np.linspace(0.0, 1.0, 101)
        square = scalar.evaluate(pts).reshape(-1) ** 2
        for c in sorted({0, 1, 2} - {bad}):
            finite = Bspline(h.space, np.ascontiguousarray(h.control_points[:, c : c + 1]))
            np.testing.assert_allclose(
                finite.evaluate(pts).reshape(-1),
                _COORDINATE_SCALES[c] ** 2 * square,
                rtol=1e-11,
                atol=1e-11,
            )

    @pytest.mark.slow
    @pytest.mark.parametrize("kind", ["periodic", "open"])
    @pytest.mark.parametrize("value", [math.nan, math.inf], ids=["nan", "inf"])
    def test_cost_is_that_of_the_finite_product(self, kind: str, value: float) -> None:
        """Degree 40 with one non-finite point costs within 3x of the finite operand.

        The reproductions of issue #188: a periodic and an open uniform operand of degree 40 over
        41 intervals, control point 3 made NaN or infinite. Its least-squares solves declined the
        non-finite right-hand side for a dense SVD, cubic in the system's size. See
        ``_NON_FINITE_COST_BAR``. The ratio is measured, never a time.
        """
        f = (
            _uniform_open_bspline(40)
            if kind == "open"
            else _uniform_converted_bspline(40, periodic=True)
        )
        g = _with_one_point(f, value)
        assert np.isnan(g.multiply(g).control_points).all()
        t_finite, t_bad = _interleaved_fastest_seconds([f, g], 3)
        ratio = t_bad / t_finite
        assert ratio <= _NON_FINITE_COST_BAR, (
            f"{kind} with {value} took {t_bad:.3g} s, {ratio:.1f}x the finite {t_finite:.3g} s "
            f"(bar {_NON_FINITE_COST_BAR}x)"
        )


def _scaled_float32_unclamped(degree: int, scale: float) -> Bspline:
    """Return the uniform unclamped operand of :func:`_uniform_converted_bspline`, scaled, float32.

    The float64 coefficients are scaled before the cast, so a scale near the float32 range keeps
    the digits the draw has.

    Args:
        degree (int): The degree, over ``degree + 1`` intervals.
        scale (float): The factor of the coefficients.

    Returns:
        Bspline: The scalar operand, float32.
    """
    space = _uniform_converted_bspline(degree, periodic=False, dtype=np.float32).space
    draw = _uniform_converted_bspline(degree, periodic=False).control_points
    return Bspline(space, (draw * scale).astype(np.float32))


class TestLeastSquaresOverflowRaises:
    """Issue #224: finite operands whose least-squares step overflows raise ``OverflowError``.

    ``Bspline.multiply`` documents ``OverflowError`` where finite control points give a non-finite
    product control point. Each least-squares step rounds its ``double`` solution to ``T``, and on
    unclamped float32 operands of high degree that solution can be larger than the values, so the
    product overflowed there, silently, although ``max f**2`` is below the float32 maximum
    (``3.40e38``). At degree 30 the unclamped conversion overflows (one control point of 991 did);
    at degree 40, and at the issue's degree 64, already the projection onto the minimal knots.

    The operands overflow only in a narrow band of scales just below the Bezier product's own
    overflow (at degree 40 with seed 0, for ``e`` from 38.2 to 38.3 in steps of 0.1), which a
    rounding difference between ISA rungs can move. So the oracle is the documented contract
    itself: the call raises the least-squares refusal, or every control point is finite. The old
    code met neither. The refusal is pinned without that dependence by the C++ test of
    ``solve_finite_columns``.
    """

    @pytest.mark.parametrize(
        ("degree", "log10_square"),
        [
            pytest.param(40, 38.3, marks=pytest.mark.slow, id="p40-38.3"),
            pytest.param(30, 38.5, id="p30-38.5"),
        ],
    )
    def test_unclamped_float32_overflow_is_refused(self, degree: int, log10_square: float) -> None:
        """Two operands like the issue's: their products overflowed in a least-squares step.

        The operand's square is scaled to about ``10**log10_square``. A check of the whole
        product, not of a sample, is what the degree-30 case needs. The degree-40 case is slow
        before and after the fix: where the projection onto the minimal knots has no finite banded
        solution, ``lstsq_known_rank_banded`` falls back to a dense SVD, cubic in the system's
        size. The issue's degree-64 operand takes that path too, at about twenty times the cost,
        and pins nothing the degree-40 one does not.
        """
        f = _scaled_float32_unclamped(degree, 10.0 ** (log10_square / 2))
        assert np.isfinite(f.control_points).all()
        try:
            h = f.multiply(f)
        except OverflowError as error:
            assert "least-squares" in str(error), error
        else:
            assert np.isfinite(h.control_points).all(), "non-finite control points, no error"

    def test_unclamped_float32_below_the_overflow_is_finite(self) -> None:
        """The degree-64 operand at a square of ``1e30`` gives a finite product, no error."""
        f = _scaled_float32_unclamped(64, 1e15)
        assert np.isfinite(f.multiply(f).control_points).all()


# ---------------------------------------------------------------------------
# Boundary conversion of a product of several directions
# ---------------------------------------------------------------------------


def _with_open_linear_direction(f: Bspline) -> Bspline:
    """Return ``F(x, y) = f(x)``: the 1D spline ``f`` times an open linear second direction.

    Args:
        f (Bspline): A 1D B-spline.

    Returns:
        Bspline: The 2D B-spline, its control points those of ``f`` repeated along ``y``.
    """
    dtype = f.control_points.dtype
    lin = BsplineSpace1D(np.array([0.0, 0.0, 1.0, 1.0], dtype=dtype), 1)
    ctrl = np.repeat(f.control_points[:, None, :], 2, axis=1)
    return Bspline(BsplineSpace([f.space.spaces[0], lin]), ctrl)


def _random_bspline(space_1d: BsplineSpace1D, seed: int) -> Bspline:
    """Return a scalar 1D B-spline on ``space_1d`` with control points drawn from ``seed``.

    Args:
        space_1d (BsplineSpace1D): The space.
        seed (int): The seed of the standard-normal control points.

    Returns:
        Bspline: The B-spline, in the space's dtype.
    """
    ctrl = np.random.default_rng(seed).standard_normal((space_1d.num_basis, 1))
    return Bspline(BsplineSpace([space_1d]), ctrl.astype(space_1d.knots.dtype))


def _periodic_knots(degree: int, interior: list[float]) -> npt.NDArray[np.float64]:
    """Return a periodic knot vector on ``[0, 1]`` with the given interior knots.

    The breakpoints ``0, *interior, 1`` are extended by ``degree`` knots on each side, each the
    breakpoint one period away.

    Args:
        degree (int): The degree.
        interior (list[float]): The interior knots, increasing, inside ``(0, 1)``.

    Returns:
        npt.NDArray[np.float64]: The knot vector.
    """
    breaks = np.array([0.0, *interior, 1.0])
    left = breaks[-1 - degree : -1] - 1.0
    right = breaks[1 : 1 + degree] + 1.0
    return np.concatenate([left, breaks, right])


_EPS64 = float(np.finfo(np.float64).eps)


class TestMultiDirectionBoundaryGrouping:
    """A product of several directions converts each to its boundary form like one direction.

    ``f`` has knots ``0.3`` and ``0.3 + gap``, ``g`` neither. In the window cases the gap lies
    farther apart than ``f``'s tolerance and closer than ``g``'s, which its far exterior knots make
    large: grouping the open product's knots at the operands' larger tolerance merges the two, so
    the converted 2D product lost a breakpoint (issue #189). The separated cases put the gap above
    both tolerances, where both knots must stay whatever tolerance groups them. Every case checks
    its own premise against the tolerances involved, so a drifted literal fails loudly instead of
    leaving the bug's window.

    The oracle is the operands evaluated and multiplied, a route through neither the product's
    Bezier form nor its conversion, at the suite's ``multiply`` tolerance; the knot checks are each
    gap knot's multiplicity in both products, and the 2D product's first direction against the
    1D product.
    """

    @staticmethod
    def _unclamped_operands(degree_f: int, dtype: type, gap: float) -> tuple[Bspline, Bspline]:
        """Return ``f`` and ``g``: unclamped, with knots ``0.3`` and ``0.3 + gap`` in ``f`` only.

        Args:
            degree_f (int): The degree of ``f``, 1 or 2; ``g`` is linear.
            dtype (type): ``np.float32`` or ``np.float64``.
            gap (float): The distance between ``f``'s two close knots.

        Returns:
            tuple[Bspline, Bspline]: ``f`` and ``g``, scalar, control points from seeds 1 and 2.
        """
        far = 1e12 if dtype == np.float64 else 1e3
        if degree_f == 2:
            kf = [-0.2, -0.1, 0.0, 0.3, 0.3 + gap, 0.6, 1.0, 1.1, 1.2]
        else:
            kf = [-0.1, 0.0, 0.3, 0.3 + gap, 1.0, 1.1]
        sf = BsplineSpace1D(np.array(kf, dtype=dtype), degree_f)
        sg = BsplineSpace1D(np.array([-far, 0.0, 0.5, 1.0, far], dtype=dtype), 1)
        return _random_bspline(sf, 1), _random_bspline(sg, 2)

    @staticmethod
    def _check_2d_against_1d(f: Bspline, g: Bspline, atol: float, *, in_window: bool) -> None:
        """Assert the premise, then that the 2D product is ``f(x) g(x)`` with both gap knots.

        The premise is read from the stored knots: the gap between ``f``'s knot nearest ``0.3``
        and the next one lies above ``f``'s tolerance, the open product's and the converted
        space's, and below ``g``'s where ``in_window``, above it otherwise.

        Args:
            f (Bspline): The first 1D operand, with the two close knots.
            g (Bspline): The second, of ``f``'s dtype and domain.
            atol (float): The absolute tolerance on the values at 2001 points of ``[0, 1]`` and 21
                points of the gap.
            in_window (bool): Whether the gap lies below ``g``'s tolerance.
        """
        sf, sg = f.space.spaces[0], g.space.spaces[0]
        u = np.unique(sf.knots)
        i = int(np.argmin(np.abs(u - 0.3)))
        lo, hi = u[i], u[i + 1]
        gap = float(hi) - float(lo)
        h1 = f.multiply(g)
        h_open = f.to_open_bspline().multiply(g.to_open_bspline())
        below = {
            "f": sf.tolerance,
            "open product": h_open.space.spaces[0].tolerance,
            "converted": h1.space.spaces[0].tolerance,
        }
        for name, tol in below.items():
            assert tol < gap, f"premise: the gap {gap} is not above the {name} tolerance {tol}"
        assert (gap < sg.tolerance) == in_window, (
            f"premise: the gap {gap} against g's tolerance {sg.tolerance}, in_window={in_window}"
        )

        h2 = _with_open_linear_direction(f).multiply(_with_open_linear_direction(g))
        x = np.concatenate([np.linspace(0.0, 1.0, 2001), np.linspace(float(lo), float(hi), 21)])
        x = x.astype(sf.knots.dtype)
        exact = f.evaluate(x).reshape(-1) * g.evaluate(x).reshape(-1)
        pts = np.stack([x, np.full_like(x, 0.37)], axis=1)
        np.testing.assert_allclose(
            h1.evaluate(x).reshape(-1), exact, rtol=0.0, atol=atol, err_msg="1D values"
        )
        np.testing.assert_allclose(
            h2.evaluate(pts).reshape(-1), exact, rtol=0.0, atol=atol, err_msg="2D values"
        )
        # A simple knot of f has continuity degree_f - 1 and g is smooth there, so the product, of
        # degree degree_f + 1, repeats it (degree_f + 1) - (degree_f - 1) = 2 times.
        for name, h in (("1D", h1), ("2D", h2)):
            knots = h.space.spaces[0].knots
            for k in (lo, hi):
                assert np.count_nonzero(knots == k) == 2, f"{name} product knots at {k}: {knots}"
        # Exact equality covers the exterior knots, which are computed rather than stored: both
        # products run the same conversion on the same first-direction inputs.
        np.testing.assert_array_equal(
            h2.space.spaces[0].knots, h1.space.spaces[0].knots, err_msg="2D knots against 1D"
        )

    @pytest.mark.parametrize("degree_f", [2, 1], ids=["degree-2", "degree-1"])
    @pytest.mark.parametrize(
        ("gap", "in_window"),
        [(1e-3, True), (1e-12, True), (1e-2, False)],
        ids=["window", "window-near-converted-tol", "separated"],
    )
    def test_unclamped_float64(self, degree_f: int, gap: float, in_window: bool) -> None:
        """Values and knots, float64; at degree 1 a merged pair would be a class of four copies."""
        f, g = self._unclamped_operands(degree_f, np.float64, gap)
        self._check_2d_against_1d(f, g, atol=1e-11, in_window=in_window)

    @pytest.mark.parametrize("degree_f", [2, 1], ids=["degree-2", "degree-1"])
    @pytest.mark.parametrize(
        ("gap", "in_window"), [(1e-3, True), (1e-2, False)], ids=["window", "separated"]
    )
    def test_unclamped_float32(self, degree_f: int, gap: float, in_window: bool) -> None:
        """The same in float32, at the suite's float32 ``multiply`` tolerance."""
        f, g = self._unclamped_operands(degree_f, np.float32, gap)
        self._check_2d_against_1d(f, g, atol=1e-5, in_window=in_window)

    @pytest.mark.parametrize("degree_f", [2, 1], ids=["degree-2", "degree-1"])
    @pytest.mark.parametrize(
        ("gap_eps", "in_window"), [(13, True), (20, False)], ids=["window", "separated"]
    )
    def test_periodic(self, degree_f: int, gap_eps: int, in_window: bool) -> None:
        """Periodic operands with knots ``0.3`` and ``0.3 + gap_eps * eps``."""
        interior = [0.1, 0.2, 0.3, 0.3 + gap_eps * _EPS64, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        sf = BsplineSpace1D(_periodic_knots(degree_f, interior), degree_f, periodic=True)
        sg = BsplineSpace1D(np.array([-0.5, 0.0, 0.5, 1.0, 1.5]), 1, periodic=True)
        f, g = _random_bspline(sf, 1), _random_bspline(sg, 2)
        self._check_2d_against_1d(f, g, atol=1e-11, in_window=in_window)


def _classes_at(knots: npt.NDArray[np.floating], tol: float) -> list[tuple[float, int]]:
    """Group a knot vector into classes: consecutive knots at most ``tol`` apart chain into one.

    Args:
        knots (npt.NDArray[np.floating]): A non-decreasing knot vector.
        tol (float): The grouping tolerance.

    Returns:
        list[tuple[float, int]]: Each class's first knot and its number of knots, in order.
    """
    out: list[tuple[float, int]] = []
    prev = None
    for k in (float(v) for v in knots):
        if prev is not None and k - prev <= tol:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((k, 1))
        prev = k
    return out


def _interior_classes_at(space: BsplineSpace1D, tol: float) -> list[tuple[float, int]]:
    """Return the classes at ``tol`` strictly between the classes of the domain's two ends.

    Args:
        space (BsplineSpace1D): The space; its domain ends are ``knots[degree]`` and
            ``knots[-degree - 1]``.
        tol (float): The grouping tolerance.

    Returns:
        list[tuple[float, int]]: The interior classes, each its first knot and multiplicity.
    """
    knots, p = space.knots, space.degree
    classes = _classes_at(knots, tol)
    ends = np.cumsum([m for _, m in classes])
    lo = int(np.searchsorted(ends, p, side="right"))
    hi = int(np.searchsorted(ends, len(knots) - p - 1, side="right"))
    return classes[lo + 1 : hi]


class TestConversionAtOpenProductTolerance:
    """A non-open direction converts with the classes the open product has at its own tolerance.

    Each ``f`` has two knots a few eps apart, or an exterior knot just outside the domain: farther
    apart than ``f``'s tolerance and the open product's, closer than another tolerance the
    conversion could read (the operands' larger one, which counted the periodic basis and each
    operand's seam and end runs, or one taken from the ghost knot vector, which extends past the
    domain). Read at that larger tolerance, the two knots were one class: the periodic count was
    one too many for the
    converted space, the unclamped space refused a class of more than ``degree + 1`` knots, the
    seam was refused as repeated past the degree, or an exterior knot was counted as an end copy
    (issue #193). The controls put the gap above every tolerance involved. Each product is also
    formed with its operands swapped, so the second operand's counts are read too. Every case
    checks its
    premise against those tolerances, so a drifted literal fails loudly instead of leaving the
    window.

    The oracle is the operands evaluated and multiplied, at the suite's ``multiply`` tolerance; the
    knot check groups the converted and the open products' knots by a chain of steps written here,
    independent of the library's classification.
    """

    @classmethod
    def _check(cls, f: Bspline, g: Bspline) -> Bspline:
        """Assert ``f g`` and ``g f``, in 1D and 2D, are ``f(x) g(x)`` with the open classes.

        Args:
            f (Bspline): The first 1D operand.
            g (Bspline): The second, of ``f``'s domain.

        Returns:
            Bspline: The 1D product ``f g``.
        """
        h1 = cls._check_order(f, g)
        cls._check_order(g, f)
        return h1

    @staticmethod
    def _check_order(f: Bspline, g: Bspline) -> Bspline:
        """Assert the 1D and 2D products ``f g`` are ``f(x) g(x)`` and keep the open classes.

        Args:
            f (Bspline): The first 1D operand.
            g (Bspline): The second, of ``f``'s domain.

        Returns:
            Bspline: The 1D product.
        """
        h_open = f.to_open_bspline().multiply(g.to_open_bspline())
        h1 = f.multiply(g)
        h2 = _with_open_linear_direction(f).multiply(_with_open_linear_direction(g))
        x = np.linspace(0.0, 1.0, 2001)
        exact = f.evaluate(x).reshape(-1) * g.evaluate(x).reshape(-1)
        np.testing.assert_allclose(
            h1.evaluate(x).reshape(-1), exact, rtol=0.0, atol=1e-11, err_msg="1D values"
        )
        pts = np.stack([x, np.full_like(x, 0.37)], axis=1)
        np.testing.assert_allclose(
            h2.evaluate(pts).reshape(-1), exact, rtol=0.0, atol=1e-11, err_msg="2D values"
        )
        open_space = h_open.space.spaces[0]
        tol = open_space.tolerance
        expected = _interior_classes_at(open_space, tol)
        assert _interior_classes_at(h1.space.spaces[0], tol) == expected, "the interior classes"
        assert h1.space.spaces[0].tolerance == tol, "the converted space's tolerance"
        assert h2.space.spaces[0].tolerance == tol, "the 2D converted space's tolerance"
        np.testing.assert_array_equal(
            h2.space.spaces[0].knots, h1.space.spaces[0].knots, err_msg="2D knots against 1D"
        )
        return h1

    @staticmethod
    def _check_premise(f: Bspline, g: Bspline, gap: float, window: float | None) -> None:
        """Assert the gap is above ``f``'s and the open product's tolerances and in its window.

        Args:
            f (Bspline): The first 1D operand.
            g (Bspline): The second.
            gap (float): The distance between the two knots the conversion must keep apart.
            window (float | None): The tolerance the gap must not exceed for the case to reach the
                bug, or None for a control, whose gap must exceed every tolerance involved.
        """
        sf, sg = f.space.spaces[0], g.space.spaces[0]
        h1 = f.multiply(g)
        h_open = f.to_open_bspline().multiply(g.to_open_bspline())
        tols = {
            "f": sf.tolerance,
            "g": sg.tolerance,
            "open product": h_open.space.spaces[0].tolerance,
            "ghost knot vector": knot_tolerance(
                np.asarray(h1.space.spaces[0].knots, dtype=np.float64)
            ),
        }
        for name in ("f", "open product"):
            assert tols[name] < gap, f"premise: the gap {gap} is not above the {name} tolerance"
        if window is None:
            assert gap > max(tols.values()), f"premise: the control gap {gap} against {tols}"
        else:
            assert gap <= window, f"premise: the gap {gap} is above its window {window}"

    @pytest.mark.parametrize(
        ("gap_eps", "control"),
        [(15, False), (16, False), (20, True)],
        ids=["15eps", "16eps", "control-20eps"],
    )
    def test_periodic_knot_below_the_end(self, gap_eps: int, control: bool) -> None:
        """Periodic, degree 2 by 1: an interior knot ``gap_eps`` eps below the domain's end.

        Its window is the operands' larger tolerance, at which the periodic basis was counted.
        """
        knots = _periodic_knots(2, [0.2, 0.5, 0.7, 1.0 - gap_eps * _EPS64])
        sf = BsplineSpace1D(knots, 2, periodic=True)
        sg = BsplineSpace1D(np.array([-0.5, 0.0, 0.5, 1.0, 1.5]), 1, periodic=True)
        f, g = _random_bspline(sf, 1), _random_bspline(sg, 2)
        window = None if control else max(sf.tolerance, sg.tolerance)
        self._check_premise(f, g, float(sf.knots[-3]) - float(sf.knots[-4]), window)
        self._check(f, g)

    @pytest.mark.parametrize(
        ("gap_eps", "control"),
        [(9, False), (10, False), (14, False), (16, True)],
        ids=["9eps", "10eps", "14eps", "control-16eps"],
    )
    def test_unclamped_close_interior_knots(self, gap_eps: int, control: bool) -> None:
        """Unclamped, degree 1 by 1: knots ``0.3`` and ``0.3 + gap_eps`` eps.

        Its window is the tolerance of the converted ghost knot vector, which the space took
        before the fix.
        """
        sf = BsplineSpace1D(np.array([-0.05, 0.0, 0.3, 0.3 + gap_eps * _EPS64, 1.0, 1.05]), 1)
        sg = BsplineSpace1D(np.array([-0.05, 0.0, 0.5, 1.0, 1.05]), 1)
        f, g = _random_bspline(sf, 1), _random_bspline(sg, 2)
        h1 = self._check(f, g)
        window = (
            None
            if control
            else knot_tolerance(np.asarray(h1.space.spaces[0].knots, dtype=np.float64))
        )
        self._check_premise(f, g, float(sf.knots[3]) - float(sf.knots[2]), window)

    @pytest.mark.parametrize(
        ("gap_eps", "control"),
        [(10, False), (12, False), (14, False), (16, True)],
        ids=["10eps", "12eps", "14eps", "control-16eps"],
    )
    def test_unclamped_close_interior_knots_merge_silently(
        self, gap_eps: int, control: bool
    ) -> None:
        """Unclamped, degree 2 by 1: knots ``0.3`` and ``0.3 + gap_eps`` eps, kept as two classes.

        Read at the ghost knot vector's tolerance, the two double knots were one class of four,
        which degree 3 admits: the call returned values within round-off of ``f(x) g(x)`` on a
        knot vector that lost a class, so only the class comparison catches it. Its window is the
        tolerance of the converted ghost knot vector, which the space took before the fix.
        """
        sf = BsplineSpace1D(
            np.array([-0.1, -0.05, 0.0, 0.3, 0.3 + gap_eps * _EPS64, 1.0, 1.05, 1.1]), 2
        )
        sg = BsplineSpace1D(np.array([-0.05, 0.0, 0.5, 1.0, 1.05]), 1)
        f, g = _random_bspline(sf, 1), _random_bspline(sg, 2)
        h1 = self._check(f, g)
        window = (
            None
            if control
            else knot_tolerance(np.asarray(h1.space.spaces[0].knots, dtype=np.float64))
        )
        self._check_premise(f, g, float(sf.knots[4]) - float(sf.knots[3]), window)

    @pytest.mark.parametrize(
        ("gap_eps", "control"),
        [(13, False), (17, False), (19, True)],
        ids=["13eps", "17eps", "control-19eps"],
    )
    def test_periodic_seam_counted_at_each_operands_tolerance(
        self, gap_eps: int, control: bool
    ) -> None:
        """Periodic, degree 1 by 2: ``f``'s knot ``gap_eps`` eps below the end is not a seam copy.

        ``f``'s own tolerance keeps the knot apart from the seam, and ``g``'s, larger, would take
        its wrapped copy for a second seam copy: counted there, the product's seam repeated four
        times at degree 3 and the call refused it. Its window is ``g``'s tolerance.
        """
        sf = BsplineSpace1D(_periodic_knots(1, [0.5, 1.0 - gap_eps * _EPS64]), 1, periodic=True)
        sg = BsplineSpace1D(_periodic_knots(2, [0.3, 0.6]), 2, periodic=True)
        f, g = _random_bspline(sf, 1), _random_bspline(sg, 2)
        window = None if control else sg.tolerance
        self._check_premise(f, g, float(sf.knots[-2]) - float(sf.knots[-3]), window)
        self._check(f, g)

    def test_unclamped_exterior_knot_is_not_an_end_copy(self) -> None:
        """Unclamped, degree 1 by 1: ``f``'s exterior knots lie ``1e-4`` outside the domain.

        ``g``'s far exterior knots make its tolerance larger than that, ``f``'s is smaller. Counted
        at ``g``'s, each exterior knot of ``f`` was a second copy of the domain end and the
        converted ends repeated three times. Both operands have a simple knot at each end, so they
        are continuous there and their product, of degree 2, repeats each end ``2 - 0 = 2`` times.
        """
        delta = 1e-4
        sf = BsplineSpace1D(np.array([-delta, 0.0, 0.5, 1.0, 1.0 + delta]), 1)
        sg = BsplineSpace1D(np.array([-1e12, 0.0, 0.3, 1.0, 1e12]), 1)
        assert sf.tolerance < delta <= sg.tolerance, "premise: delta between the two tolerances"
        f, g = _random_bspline(sf, 1), _random_bspline(sg, 2)
        h_open = f.to_open_bspline().multiply(g.to_open_bspline())
        assert h_open.space.spaces[0].tolerance < delta, "premise: delta above the open tolerance"
        h1 = self._check(f, g)
        knots = h1.space.spaces[0].knots
        assert np.count_nonzero(knots == 0.0) == 2, f"copies of the start: {knots}"
        assert np.count_nonzero(knots == 1.0) == 2, f"copies of the end: {knots}"


class TestPeriodicSeamStoredPastTheWindow:
    """A periodic operand may store its seam's copies past its first ``degree + 1`` knots.

    ``[-1, -0.5, 0, 0, 0.5, 1, 1, 1.5]`` at degree 2 starts its domain at ``k[2] = 0``, the first
    copy of a double seam, and stores the second copy at ``k[3]``. Counting the seam among
    ``k[0..2]`` only gave one copy, so the product's seam was one copy short and the product, not
    in the converted space, came back wrong with no exception (issue #197). The same space stored
    one period earlier, ``[-0.5, 0, 0, 0.5, 1, 1, 1.5]``, puts both copies in that window and is the
    control.

    The oracle is the operands evaluated and multiplied, a route through neither the product's
    Bezier form nor its conversion, at the suite's ``multiply`` tolerance; the seam multiplicity
    is read from the converted knots against the product rule ``max(m_f + q, m_g + p)``.
    """

    _SIMPLE_SEAM = (-0.5, -0.25, 0.0, 0.5, 0.75, 1.0, 1.5, 1.75)
    _PAST_WINDOW = (-1.0, -0.5, 0.0, 0.0, 0.5, 1.0, 1.0, 1.5)
    _IN_WINDOW = (-0.5, 0.0, 0.0, 0.5, 1.0, 1.0, 1.5)

    @staticmethod
    def _product(
        kf: tuple[float, ...],
        p: int,
        kg: tuple[float, ...],
        q: int,
        dtype: type[np.floating] = np.float64,
    ) -> Bspline:
        """Return the product of random periodic splines on ``kf`` and ``kg``, checked on [0, 1].

        Args:
            kf (tuple[float, ...]): The first operand's knots, periodic on ``[0, 1]``.
            p (int): Its degree.
            kg (tuple[float, ...]): The second operand's knots, periodic on ``[0, 1]``.
            q (int): Its degree.
            dtype (type[np.floating]): The storage type; the bound is the suite's ``multiply``
                tolerance for it. Defaults to ``np.float64``.

        Returns:
            Bspline: ``f g``, after asserting its values at 2001 points of ``[0, 1]``.
        """
        f = _random_bspline(BsplineSpace1D(np.array(kf, dtype=dtype), p, periodic=True), 1)
        g = _random_bspline(BsplineSpace1D(np.array(kg, dtype=dtype), q, periodic=True), 2)
        h = f.multiply(g)
        x = np.linspace(0.0, 1.0, 2001).astype(dtype)
        atol = 1e-11 if dtype == np.float64 else 1e-5
        np.testing.assert_allclose(
            h.evaluate(x).ravel(), f.evaluate(x).ravel() * g.evaluate(x).ravel(), rtol=0, atol=atol
        )
        return h

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("layout", ["past-window", "in-window"])
    def test_issue_197_reproduction(self, layout: str, dtype: type[np.floating]) -> None:
        """Both layouts multiply to ``f g``, with the seam ``max(2 + 2, 1 + 2) = 4`` times."""
        kf = self._PAST_WINDOW if layout == "past-window" else self._IN_WINDOW
        h = self._product(kf, 2, self._SIMPLE_SEAM, 2, dtype)
        knots = h.space.spaces[0].knots
        assert np.count_nonzero(knots == 0.0) == 4, knots

    def test_issue_197_layouts_give_one_product(self) -> None:
        """The two storages of one space give the same converted knots and the same values.

        The converted knot vector is built from the open product's domain and breakpoints, which
        the storage phase does not change, so the period shift between the two is zero and the
        knots compare exactly.
        """
        x = np.linspace(0.0, 1.0, 2001)
        f1 = _random_bspline(BsplineSpace1D(np.array(self._PAST_WINDOW), 2, periodic=True), 1)
        # Function ``j + 1`` of the first storage is function ``j`` of the second, so the same
        # spline takes the coefficients rolled by one.
        f2 = Bspline(
            BsplineSpace([BsplineSpace1D(np.array(self._IN_WINDOW), 2, periodic=True)]),
            np.roll(f1.control_points, -1, axis=0),
        )
        np.testing.assert_allclose(f2.evaluate(x), f1.evaluate(x), rtol=0, atol=1e-11)
        g = _random_bspline(BsplineSpace1D(np.array(self._SIMPLE_SEAM), 2, periodic=True), 2)
        h1, h2 = f1.multiply(g), f2.multiply(g)
        np.testing.assert_array_equal(h1.space.spaces[0].knots, h2.space.spaces[0].knots)
        np.testing.assert_allclose(h1.evaluate(x), h2.evaluate(x), rtol=0, atol=1e-11)

    def test_degree_3_seam_past_the_window(self) -> None:
        """A cubic with its triple seam at ``k[3..5]``, times a quadratic.

        The seam is ``max(3 + 2, 1 + 3) = 5``; counted among ``k[0..3]`` it was ``max(1 + 2, 1 + 3)
        = 4``, where the quadratic's term hides nothing.
        """
        kf = (-1.0, -1.0, -0.5, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.5)
        assert BsplineSpace1D(np.array(kf), 3, periodic=True).domain == (0.0, 1.0)
        h = self._product(kf, 3, self._SIMPLE_SEAM, 2)
        assert np.count_nonzero(h.space.spaces[0].knots == 0.0) == 5

    def test_snapped_seam_past_the_window(self) -> None:
        """The snapping constructor stores this layout itself: a knot ``5 eps`` above the seam."""
        sf = BsplineSpace1D(_periodic_knots(2, [5 * _EPS64, 0.4, 0.7]), 2, periodic=True)
        assert sf.knots[2] == sf.knots[3] == 0.0, sf.knots
        assert sf.knots[1] < 0.0, sf.knots
        h = self._product(tuple(float(k) for k in sf.knots), 2, self._SIMPLE_SEAM, 2)
        assert np.count_nonzero(h.space.spaces[0].knots == 0.0) == 4


def _float32_tie_operands(
    periodic: bool,
) -> tuple[Bspline, Bspline, float]:
    """Return linear float32 operands where ``f`` has a knot at its tolerance rounded to float32.

    ``f``'s tolerance lies below the gap in double and rounds onto it in float32, so a count that
    compares in float32 takes the knot for a copy of the domain end, and ``f``'s own
    classification, in double, does not (issue #197, merged from #200). Periodic: the knot is
    ``25`` units in the last place below the seam end ``1`` (the issue's reproduction). Unclamped:
    the exterior knot ``-G`` below the domain start ``0``, with ``G`` the float32 rounding of
    ``f``'s tolerance; ``f``'s last knot fixes the tolerance so that ``G`` lies above it, and
    ``g`` repeats the domain end ``1``.

    Args:
        periodic (bool): Which of the two cases.

    Returns:
        tuple[Bspline, Bspline, float]: ``f``, ``g`` (scalar, seeds 1 and 2) and the gap.
    """
    f32 = np.float32
    if periodic:
        unit = 2.0**-24
        gap = 25 * unit

        def knots(d: int, b: list[float]) -> npt.NDArray[np.float32]:
            v = np.asarray(b, dtype=f32)
            return np.concatenate([v[-1 - d : -1] - f32(1), v, v[1 : 1 + d] + f32(1)]).astype(f32)

        sf = BsplineSpace1D(knots(1, [0.0, 0.5625 - 26 * unit, 1 - gap, 1.0]), 1, periodic=True)
        sg = BsplineSpace1D(knots(1, [0.0, 0.1, 0.9, 1.0]), 1, periodic=True)
    else:
        # The tolerance is 8 eps32 times the span, 2 - 2**-23 + G: 2**-19 - 2**-43 + 2**-20 G, which
        # is 7.5 float32 units in the last place of 2**-19 above it plus 2**-20 (G - 2**-19), so it
        # rounds to G = 2**-19 + 8 * 2**-42 = 2**-19 + 2**-39 and lies 2**-43 - 2**-59 below it.
        gap = 2.0**-19 + 2.0**-39
        sf = BsplineSpace1D(np.array([-gap, 0.0, 0.5, 1.0, 2.0 - 2.0**-23], dtype=f32), 1)
        # A double end at 1, so the product's end needs 3 copies: one multiplicity for both ends,
        # the smaller, would otherwise give the start 2 copies whether the tie counted or not.
        sg = BsplineSpace1D(np.array([-0.25, 0.0, 0.75, 1.0, 1.0, 1.25], dtype=f32), 1)
    assert sf.tolerance < gap, "premise: the gap is above f's tolerance"
    assert float(f32(sf.tolerance)) == gap, "premise: f's tolerance rounds onto the gap"
    return _random_bspline(sf, 1), _random_bspline(sg, 2), gap


class TestFloat32EndCountTie:
    """The end counts compare in double, as the space's own classification does (#200 in #197).

    Oracle: the operands evaluated and multiplied, at the suite's float32 ``multiply`` tolerance.
    """

    @pytest.mark.parametrize("swap", [False, True], ids=["f*g", "g*f"])
    def test_periodic_tie_is_not_a_seam_copy(self, swap: bool) -> None:
        """Both orders multiply; the seam is ``1 + 1 = 2`` copies, not 3, and the product is f g."""
        f, g, _ = _float32_tie_operands(periodic=True)
        h = g.multiply(f) if swap else f.multiply(g)
        x = np.linspace(0.0, 1.0, 2001).astype(np.float32)
        np.testing.assert_allclose(
            h.evaluate(x).ravel(), f.evaluate(x).ravel() * g.evaluate(x).ravel(), rtol=0, atol=1e-5
        )

    @pytest.mark.parametrize("swap", [False, True], ids=["f*g", "g*f"])
    def test_unclamped_tie_is_not_an_end_copy(self, swap: bool) -> None:
        """The exterior knot ``-G`` is no copy of ``0``: the start repeats ``1 + 1 = 2`` times.

        The end repeats ``max(1 + 1, 2 + 1) = 3`` times.
        """
        f, g, _ = _float32_tie_operands(periodic=False)
        h = g.multiply(f) if swap else f.multiply(g)
        knots = h.space.spaces[0].knots
        assert np.count_nonzero(knots == 0.0) == 2, knots
        assert np.count_nonzero(knots == 1.0) == 3, knots
        x = np.linspace(0.0, 1.0, 2001).astype(np.float32)
        np.testing.assert_allclose(
            h.evaluate(x).ravel(), f.evaluate(x).ravel() * g.evaluate(x).ravel(), rtol=0, atol=1e-5
        )


class TestUnclampedEndsOfDifferentMultiplicity:
    """An unclamped product keeps each end's own multiplicity (issue #198).

    ``f`` repeats its end ``1`` twice with a knot ``gap`` below it, ``g`` is simple there: the
    product's end needs ``2 + 2 = 4`` copies and its start ``max(1 + 2, 1 + 2) = 3``. One
    multiplicity for both ends, the smaller, left a B-spline over ``[1 - gap, 1, 1, 1, ...]`` whose
    coefficient in the product is of order ``gap**-1``, and the fit lost it: values wrong near the
    end, with no exception. Mirrored at ``0``, the start needs 4 and the end 3.
    The controls make the end simple, or both ends double, with the near knot kept.

    The oracle is the operands evaluated and multiplied, at the suite's ``multiply`` tolerance, at
    the issue's five points (three of them inside the sliver) and at 2001 points of ``[0, 1]``.
    """

    _G = (-0.5, -0.25, 0.0, 1.0, 1.25, 1.5)

    @staticmethod
    def _check(kf: list[float], kg: tuple[float, ...], x_near: list[float]) -> Bspline:
        """Assert ``f g`` at ``x_near`` and at 2001 points of ``[0, 1]``.

        Args:
            kf (list[float]): ``f``'s knots, unclamped degree 2 on ``[0, 1]``.
            kg (tuple[float, ...]): ``g``'s knots, the same.
            x_near (list[float]): Extra points, near the end with the short element.

        Returns:
            Bspline: The product.
        """
        f = _random_bspline(BsplineSpace1D(np.array(kf), 2), 1)
        g = _random_bspline(BsplineSpace1D(np.array(kg), 2), 2)
        h = f.multiply(g)
        x = np.concatenate([np.array(x_near), np.linspace(0.0, 1.0, 2001)])
        np.testing.assert_allclose(
            h.evaluate(x).ravel(), f.evaluate(x).ravel() * g.evaluate(x).ravel(), rtol=0, atol=1e-11
        )
        return h

    def test_issue_198_reproduction(self) -> None:
        """The issue's case: the end needs 4 copies, the start 3."""
        eps = _EPS64
        h = self._check(
            [-0.25, -0.125, 0.0, 1.0 - 20 * eps, 1.0, 1.0, 1.25],
            self._G,
            [0.0, 0.5, 1.0 - 12 * eps, 1.0 - 6 * eps, 1.0],
        )
        knots = h.space.spaces[0].knots
        assert np.count_nonzero(knots == 0.0) == 3, knots
        assert np.count_nonzero(knots == 1.0) == 4, knots

    @pytest.mark.parametrize(
        "gap_eps",
        [11, 20, 100, 1000],
    )
    @pytest.mark.parametrize("end", ["right", "left"])
    def test_gap_and_mirror(self, gap_eps: int, end: str) -> None:
        """Gaps of 11 to 1000 eps, at the end and mirrored at the start.

        The operands span ``[-0.125, 1.125]``, so their tolerances, ``8 eps`` times the span, lie
        below 11 eps and keep the near knot apart from the end.
        """
        eps = _EPS64
        kg = (-0.125, -0.0625, 0.0, 1.0, 1.0625, 1.125)
        if end == "right":
            kf = [-0.125, -0.0625, 0.0, 1.0 - gap_eps * eps, 1.0, 1.0, 1.125]
            near = [1.0 - k * eps for k in (gap_eps // 2, 1, 0)]
        else:
            kf = [-0.125, 0.0, 0.0, gap_eps * eps, 1.0, 1.0625, 1.125]
            near = [k * eps for k in (0, 1, gap_eps // 2)]
        tols = [BsplineSpace1D(np.array(k), 2).tolerance for k in (kf, kg)]
        assert max(tols) < gap_eps * eps, f"premise: tolerances {tols} reach the gap"
        self._check(kf, kg, near)

    @pytest.mark.parametrize("gap_units", [40, 100, 1000])
    @pytest.mark.parametrize("end", ["right", "left"])
    def test_float32_gap_and_mirror(self, gap_units: int, end: str) -> None:
        """The issue's operands in float32, the gap in units of ``2**-24``, the spacing below 1.

        The operands' tolerances are ``8 eps32`` times their spans, at most ``2``: at most 32 units,
        below every gap, so the near knot stays apart from the end. Held to the suite's float32
        ``multiply`` tolerance. The end with the near knot repeats ``2 + 2 = 4`` times and the other
        ``3``; one multiplicity for both ends gave each 3.
        """
        f32, unit = np.float32, 2.0**-24
        gap = gap_units * unit
        if end == "right":
            kf = [-0.25, -0.125, 0.0, 1.0 - gap, 1.0, 1.0, 1.25]
            near = [1.0 - k * unit for k in (gap_units // 2, 1, 0)]
        else:
            kf = [-0.25, 0.0, 0.0, gap, 1.0, 1.125, 1.25]
            near = [k * unit for k in (0, 1, gap_units // 2)]
        sf = BsplineSpace1D(np.array(kf, dtype=f32), 2)
        sg = BsplineSpace1D(np.array(self._G, dtype=f32), 2)
        assert max(sf.tolerance, sg.tolerance) < gap, "premise: the tolerances reach the gap"
        f, g = _random_bspline(sf, 1), _random_bspline(sg, 2)
        h = f.multiply(g)
        knots = h.space.spaces[0].knots
        near_end, far_end = (1.0, 0.0) if end == "right" else (0.0, 1.0)
        assert np.count_nonzero(knots == near_end) == 4, knots
        assert np.count_nonzero(knots == far_end) == 3, knots
        x = np.concatenate([np.array(near), np.linspace(0.0, 1.0, 2001)]).astype(f32)
        np.testing.assert_allclose(
            h.evaluate(x).ravel(), f.evaluate(x).ravel() * g.evaluate(x).ravel(), rtol=0, atol=1e-5
        )

    def test_end_counted_at_each_operands_tolerance(self) -> None:
        """``f``'s start is counted at ``f``'s tolerance, not at ``g``'s larger one.

        ``f`` keeps ``-d``, ``0``, ``0``, ``d`` (``d = 20 eps``) apart at its own tolerance, and
        ``g``'s far exterior knots make its tolerance large enough to take them into one class of
        four. Counted at ``f``'s tolerance its start repeats twice, so the product's start repeats
        ``max(2 + 2, 1 + 2) = 4`` times; at ``g``'s it would be ``4 + 2 = 6``, more than the
        ``r + 1 = 5`` a space of degree 4 holds.
        """
        d = 20 * _EPS64
        sf = BsplineSpace1D(np.array([-d, 0.0, 0.0, d, 0.5, 1.0, 1.1, 1.2]), 2, snap_knots=False)
        sg = BsplineSpace1D(np.array([-50.0, -25.0, 0.0, 1.0, 26.0, 51.0]), 2)
        assert sf.tolerance < d < sg.tolerance, "premise: f keeps the class apart, g merges it"
        f, g = _random_bspline(sf, 1), _random_bspline(sg, 2)
        h = f.multiply(g)
        assert np.count_nonzero(h.space.spaces[0].knots == 0.0) == 4
        x = np.linspace(0.0, 1.0, 2001)
        np.testing.assert_allclose(
            h.evaluate(x).ravel(), f.evaluate(x).ravel() * g.evaluate(x).ravel(), rtol=0, atol=1e-11
        )

    def test_end_copy_stored_past_degree_plus_one(self) -> None:
        """An unclamped operand whose start's second copy is ``k[p + 1]`` counts both copies.

        ``f`` starts its domain at ``k[2] = 0`` and repeats it at ``k[3]``; counted among
        ``k[0..2]`` it had one copy. The product's start repeats ``max(2 + 2, 1 + 2) = 4`` times
        and its end ``3``.
        """
        h = self._check([-0.5, -0.25, 0.0, 0.0, 0.5, 1.0, 1.25, 1.5], self._G, [0.0, 1.0])
        knots = h.space.spaces[0].knots
        assert np.count_nonzero(knots == 0.0) == 4, knots
        assert np.count_nonzero(knots == 1.0) == 3, knots

    def test_unequal_ends_with_no_interior_knot(self) -> None:
        """Ends of different multiplicity on a product with no interior breakpoint.

        ``f`` repeats its end ``1`` and has no interior knot, nor has ``g``: the ghost knot vector's
        period is the end copies alone, ``3`` at the start and ``2 + 2 = 4`` at the end.
        """
        h = self._check([-0.25, -0.125, 0.0, 1.0, 1.0, 1.25], self._G, [0.0, 1.0])
        knots = h.space.spaces[0].knots
        assert np.count_nonzero(knots == 0.0) == 3, knots
        assert np.count_nonzero(knots == 1.0) == 4, knots
        assert np.all((knots <= 0.0) | (knots >= 1.0)), knots

    @pytest.mark.parametrize(
        "kf",
        [
            [-0.25, -0.125, 0.0, 1.0 - 20 * _EPS64, 1.0, 1.25, 1.5],
            [-0.25, 0.0, 0.0, 1.0 - 20 * _EPS64, 1.0, 1.0, 1.25],
        ],
        ids=["simple-end", "double-both"],
    )
    def test_equal_end_controls(self, kf: list[float]) -> None:
        """The issue's controls, ends of equal multiplicity, stay exact."""
        self._check(kf, self._G, [1.0 - 12 * _EPS64, 1.0 - 6 * _EPS64, 1.0])


class TestPeriodicDegreeZeroRepeatedSeamIsRefused:
    """A periodic degree-0 operand repeating its seam is refused before any conversion.

    A space of degree 0 accepts the repeat, and a product end counted from it could exceed the
    ``r + 1`` copies a ghost knot vector holds; ``multiply`` refuses the product first, by the
    periodic seam rule where both operands are periodic, else through the operand's open form.
    """

    @staticmethod
    def _f() -> Bspline:
        """Return a periodic degree-0 spline on ``[0, 0, 0.5, 1]``, its seam ``0`` twice.

        Returns:
            Bspline: The spline, coefficients from seed 1.
        """
        return _random_bspline(BsplineSpace1D(np.array([0.0, 0.0, 0.5, 1.0]), 0, periodic=True), 1)

    def test_times_unclamped_is_refused_by_the_open_form(self) -> None:
        """Times an unclamped linear operand: the open form refuses the double end."""
        f = self._f()
        g = _random_bspline(BsplineSpace1D(np.array([-0.5, 0.0, 0.5, 1.0, 1.5]), 1), 2)
        with pytest.raises(ValueError, match=r"^to_open: the domain end 0\.0 has 2 copies"):
            f.multiply(g)

    def test_times_periodic_degree_0_is_refused_by_the_open_form(self) -> None:
        """Times a periodic degree-0 one: the seam rule skips degree 0, the open form refuses."""
        f = self._f()
        g = _random_bspline(BsplineSpace1D(np.array([0.0, 0.5, 1.0]), 0, True), 2)
        with pytest.raises(ValueError, match=r"^to_open: the domain end 0\.0 has 2 copies"):
            f.multiply(g)

    def test_times_periodic_is_refused_by_the_seam_rule(self) -> None:
        """Times a periodic linear operand: the seam would repeat ``max(2 + 1, 1 + 0) = 3``."""
        f = self._f()
        g = _random_bspline(BsplineSpace1D(np.array([-0.5, 0.0, 0.5, 1.0, 1.5]), 1, True), 2)
        with pytest.raises(ValueError, match=r"seam would repeat 3 times at degree 1"):
            f.multiply(g)
