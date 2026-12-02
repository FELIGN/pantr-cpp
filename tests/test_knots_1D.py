"""Tests for knot vector utilities."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import numpy.testing as nptest
import numpy.typing as npt
import pytest

from pantr.bspline import (
    Bspline,
    BsplineSpace,
    BsplineSpace1D,
    create_cardinal_knots,
    create_uniform_open_knots,
    create_uniform_periodic_knots,
    create_uniform_space,
)
from pantr.bspline._bspline_knots import _get_knots_ends_and_dtype
from pantr.tolerance import get_strict

_UNIFORM_FACTORIES = [create_uniform_open_knots, create_uniform_periodic_knots]
"""The two public factories that validate ``(num_intervals, degree, continuity, domain, dtype)``."""


@pytest.mark.parametrize("factory", _UNIFORM_FACTORIES)
class TestUniformKnotArgumentValidation:
    """Tests for the argument checks of the uniform knot factories.

    These checks used to be tested on the private validator ``_validate_knot_input``; they
    are now reached through the public factories, which apply them before building any knot.
    """

    def test_valid_inputs(self, factory: Callable[..., npt.NDArray[Any]]) -> None:
        """Accept well-formed parameters without raising."""
        factory(
            num_intervals=2,
            degree=2,
            continuity=1,
            domain=(np.float64(0.0), np.float64(1.0)),
            dtype=np.float64,
        )

    def test_domain_order_error(self, factory: Callable[..., npt.NDArray[Any]]) -> None:
        """Reject domains whose start exceeds the end.

        The factory resolves the domain before the validator runs, so the message is the
        resolver's (``end must be greater than start``), not the validator's
        ``domain[0] must be less than domain[1]``, which no public path reaches any more.
        """
        with pytest.raises(ValueError, match="end must be greater than start"):
            factory(
                num_intervals=2,
                degree=2,
                continuity=1,
                domain=(np.float64(1.0), np.float64(0.0)),
                dtype=np.float64,
            )

    def test_negative_num_intervals_error(self, factory: Callable[..., npt.NDArray[Any]]) -> None:
        """Reject negative interval counts."""
        with pytest.raises(ValueError, match="num_intervals must be at least 1"):
            factory(
                num_intervals=-1,
                degree=2,
                continuity=1,
                domain=(np.float64(0.0), np.float64(1.0)),
                dtype=np.float64,
            )

    def test_zero_num_intervals_error(self, factory: Callable[..., npt.NDArray[Any]]) -> None:
        """Reject a zero interval count: a mesh with no cell has nothing defined over it."""
        with pytest.raises(ValueError, match="num_intervals must be at least 1"):
            factory(
                num_intervals=0,
                degree=2,
                continuity=1,
                domain=(np.float64(0.0), np.float64(1.0)),
                dtype=np.float64,
            )

    def test_negative_degree_error(self, factory: Callable[..., npt.NDArray[Any]]) -> None:
        """Reject negative spline degrees."""
        with pytest.raises(ValueError, match="degree must be non-negative"):
            factory(
                num_intervals=2,
                degree=-1,
                continuity=1,
                domain=(np.float64(0.0), np.float64(1.0)),
                dtype=np.float64,
            )

    def test_invalid_continuity_upper_bound_error(
        self, factory: Callable[..., npt.NDArray[Any]]
    ) -> None:
        """Reject continuity higher than degree - 1."""
        with pytest.raises(ValueError, match="Continuity must be between"):
            factory(
                num_intervals=2,
                degree=2,
                continuity=2,
                domain=(np.float64(0.0), np.float64(1.0)),
                dtype=np.float64,
            )

    def test_invalid_continuity_lower_bound_error(
        self, factory: Callable[..., npt.NDArray[Any]]
    ) -> None:
        """Reject continuity less than -1."""
        with pytest.raises(ValueError, match="Continuity must be between"):
            factory(
                num_intervals=2,
                degree=2,
                continuity=-2,
                domain=(np.float64(0.0), np.float64(1.0)),
                dtype=np.float64,
            )

    def test_invalid_dtype_error(self, factory: Callable[..., npt.NDArray[Any]]) -> None:
        """Reject floating dtypes that are neither float32 nor float64."""
        with pytest.raises(ValueError, match="dtype must be float32 or float64"):
            factory(
                num_intervals=2,
                degree=2,
                continuity=1,
                domain=(np.float16(0.0), np.float16(1.0)),
                dtype=np.float16,
            )

    def test_non_floating_dtype_error(self, factory: Callable[..., npt.NDArray[Any]]) -> None:
        """Reject non-floating dtype requests.

        The old test passed ``np.int32`` to the validator and matched ``dtype must be
        float32 or float64``; through the factory an integer dtype is refused earlier, with
        ``dtype must be a floating-point type``, and ``float16`` (above) reaches the old message.
        """
        with pytest.raises(ValueError, match="dtype must be a floating-point type"):
            factory(
                num_intervals=2,
                degree=2,
                continuity=1,
                domain=(np.float64(0.0), np.float64(1.0)),
                dtype=np.int32,
            )


class TestGetEndsAndType:
    """Tests for `_get_knots_ends_and_dtype`."""

    def test_defaults(self) -> None:
        """Return default [0, 1] domain in float64."""
        start, end, dtype = _get_knots_ends_and_dtype()
        assert isinstance(start, np.float64)
        assert isinstance(end, np.float64)
        assert start == np.float64(0.0)
        assert end == np.float64(1.0)
        assert dtype == np.dtype(np.float64)

    def test_provided_start_end(self) -> None:
        """Respect provided start and end values."""
        start, end, dtype = _get_knots_ends_and_dtype(start=0.5, end=2.0)
        assert start == np.float64(0.5)
        assert end == np.float64(2.0)
        assert dtype == np.dtype(np.float64)

    def test_provided_dtype(self) -> None:
        """Respect explicit dtype requests."""
        start, end, dtype = _get_knots_ends_and_dtype(dtype=np.float32)
        assert isinstance(start, np.float32)
        assert isinstance(end, np.float32)
        assert start == np.float32(0.0)
        assert end == np.float32(1.0)
        assert dtype == np.dtype(np.float32)

    def test_integer_inputs_promote_to_float64(self) -> None:
        """Promote integer inputs to float64."""
        start, end, dtype = _get_knots_ends_and_dtype(start=0, end=3)
        assert isinstance(start, np.float64)
        assert isinstance(end, np.float64)
        assert start == np.float64(0.0)
        assert end == np.float64(3.0)
        assert dtype == np.dtype(np.float64)

    def test_end_less_than_start_error(self) -> None:
        """Reject decreasing domains."""
        with pytest.raises(ValueError, match="end must be greater than start"):
            _get_knots_ends_and_dtype(start=1.0, end=0.0)

    def test_inferred_dtype_mismatch_error(self) -> None:
        """Reject inconsistent scalar dtypes when inferring."""
        with pytest.raises(ValueError, match="start and end must have the same dtype"):
            _get_knots_ends_and_dtype(start=np.float32(0.0), end=np.float64(1.0))

    def test_requested_dtype_mismatch_error(self) -> None:
        """Reject scalars incompatible with requested dtype."""
        with pytest.raises(ValueError, match="start must be of type dtype float64"):
            _get_knots_ends_and_dtype(
                start=np.float32(0.0),
                end=np.float32(1.0),
                dtype=np.float64,
            )

    def test_invalid_requested_dtype_error(self) -> None:
        """Reject non-floating dtype requests."""
        with pytest.raises(ValueError, match="dtype must be a floating-point type"):
            _get_knots_ends_and_dtype(dtype=np.int32)

    def test_non_scalar_input_error(self) -> None:
        """Reject array-valued inputs when resolving start/end."""
        with pytest.raises(ValueError, match="start must be a scalar value"):
            _get_knots_ends_and_dtype(
                start=cast(Any, np.array([0.0, 1.0], dtype=np.float64)),
            )


class TestCreateUniformOpenKnotVector:
    """Tests for `create_uniform_open_knots`."""

    def test_basic_functionality(self) -> None:
        """Create uniform open knot vector with default continuity."""
        result = create_uniform_open_knots(2, 2, domain=(0.0, 1.0))
        expected: npt.NDArray[np.float64] = np.array(
            [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
            dtype=np.float64,
        )
        assert result.dtype == np.float64
        nptest.assert_allclose(result, expected)

    def test_degree_zero(self) -> None:
        """Handle degree 0 splines."""
        result = create_uniform_open_knots(2, 0, domain=(0.0, 1.0))
        expected: npt.NDArray[np.float64] = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        nptest.assert_allclose(result, expected)

    def test_degree_one(self) -> None:
        """Handle degree 1 splines."""
        result = create_uniform_open_knots(2, 1, domain=(0.0, 1.0))
        expected: npt.NDArray[np.float64] = np.array(
            [0.0, 0.0, 0.5, 1.0, 1.0],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_single_interval(self) -> None:
        """Handle the single-interval case."""
        result = create_uniform_open_knots(1, 2, domain=(0.0, 1.0))
        expected: npt.NDArray[np.float64] = np.array(
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_custom_continuity(self) -> None:
        """Increase interior knot multiplicity when continuity decreases."""
        result = create_uniform_open_knots(2, 2, continuity=0, domain=(0.0, 1.0))
        expected: npt.NDArray[np.float64] = np.array(
            [0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_custom_domain(self) -> None:
        """Respect non-default domain."""
        result = create_uniform_open_knots(2, 2, domain=(1.0, 3.0))
        expected: npt.NDArray[np.float64] = np.array(
            [1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_float32_dtype(self) -> None:
        """Preserve float32 dtype requests."""
        result = create_uniform_open_knots(2, 2, dtype=np.float32)
        expected: npt.NDArray[np.float32] = np.array(
            [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
            dtype=np.float32,
        )
        assert result.dtype == np.float32
        nptest.assert_allclose(result, expected)

    def test_negative_num_intervals_error(self) -> None:
        """Reject negative interval counts."""
        with pytest.raises(ValueError, match="num_intervals must be at least 1"):
            create_uniform_open_knots(-1, 2)

    def test_zero_num_intervals_error(self) -> None:
        """Reject a zero interval count, which used to return one interval instead."""
        with pytest.raises(ValueError, match="num_intervals must be at least 1"):
            create_uniform_open_knots(0, 3)

    def test_negative_degree_error(self) -> None:
        """Reject negative degrees."""
        with pytest.raises(ValueError, match="degree must be non-negative"):
            create_uniform_open_knots(2, -1)

    def test_invalid_continuity_error(self) -> None:
        """Reject continuity outside valid range."""
        with pytest.raises(ValueError, match="Continuity must be between"):
            create_uniform_open_knots(2, 2, continuity=2)


class TestCreateUniformPeriodicKnotVector:
    """Tests for `create_uniform_periodic_knots`."""

    def test_basic_functionality(self) -> None:
        """Create periodic knot vector extending beyond the domain."""
        result = create_uniform_periodic_knots(2, 2, domain=(0.0, 1.0))
        expected: npt.NDArray[np.float64] = np.array(
            [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_degree_zero(self) -> None:
        """Handle degree 0 periodic splines."""
        result = create_uniform_periodic_knots(2, 0, domain=(0.0, 1.0))
        expected: npt.NDArray[np.float64] = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        nptest.assert_allclose(result, expected)

    def test_degree_one(self) -> None:
        """Handle degree 1 periodic splines."""
        result = create_uniform_periodic_knots(2, 1, domain=(0.0, 1.0))
        expected: npt.NDArray[np.float64] = np.array(
            [-0.5, 0.0, 0.5, 1.0, 1.5],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_single_interval(self) -> None:
        """Handle periodic construction with a single interval."""
        result = create_uniform_periodic_knots(1, 2, domain=(0.0, 1.0))
        expected: npt.NDArray[np.float64] = np.array(
            [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_custom_continuity(self) -> None:
        """Respect reduced continuity via increased multiplicity."""
        result = create_uniform_periodic_knots(2, 2, continuity=0, domain=(0.0, 1.0))
        expected: npt.NDArray[np.float64] = np.array(
            [-0.5, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.5],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_custom_domain(self) -> None:
        """Respect non-default domains."""
        result = create_uniform_periodic_knots(2, 2, domain=(1.0, 3.0))
        expected: npt.NDArray[np.float64] = np.array(
            [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_float32_dtype(self) -> None:
        """Preserve float32 dtype requests."""
        result = create_uniform_periodic_knots(2, 2, dtype=np.float32)
        expected: npt.NDArray[np.float32] = np.array(
            [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0],
            dtype=np.float32,
        )
        assert result.dtype == np.float32
        nptest.assert_allclose(result, expected)

    def test_negative_num_intervals_error(self) -> None:
        """Reject negative interval counts."""
        with pytest.raises(ValueError, match="num_intervals must be at least 1"):
            create_uniform_periodic_knots(-1, 2)

    def test_zero_num_intervals_error(self) -> None:
        """Reject a zero interval count, which used to return NaN and inf knots."""
        with pytest.raises(ValueError, match="num_intervals must be at least 1"):
            create_uniform_periodic_knots(0, 3)

    def test_negative_degree_error(self) -> None:
        """Reject negative degrees."""
        with pytest.raises(ValueError, match="degree must be non-negative"):
            create_uniform_periodic_knots(2, -1)

    def test_invalid_continuity_error(self) -> None:
        """Reject continuity outside valid range."""
        with pytest.raises(ValueError, match="Continuity must be between"):
            create_uniform_periodic_knots(2, 2, continuity=2)

    @pytest.mark.parametrize("degree", [1, 2, 3])
    def test_discontinuous_seam_is_refused_above_degree_zero(self, degree: int) -> None:
        """Issue #95: ``continuity=-1`` repeats the seam ``degree + 1`` times, a C^-1 seam.

        No periodic space of degree >= 1 holds one, so the factory refuses it, pointing to the
        open form; :func:`create_uniform_space` reaches the same refusal.
        """
        message = (
            f"Continuity must be between 0 and {degree - 1} for a periodic knot vector of degree"
            f" {degree}, got -1"
        )
        with pytest.raises(ValueError, match=re.escape(message)) as info:
            create_uniform_periodic_knots(4, degree, continuity=-1)
        assert "to_open_bspline" in str(info.value)
        with pytest.raises(ValueError, match=re.escape(message)):
            create_uniform_space(degree, 4, continuity=-1, periodic=True)

    def test_degree_zero_default_continuity_is_kept(self) -> None:
        """Control: at degree 0 the default continuity is -1, a seam of one copy, as before."""
        knots = create_uniform_periodic_knots(4, 0, continuity=-1)
        nptest.assert_allclose(knots, [0.0, 0.25, 0.5, 0.75, 1.0])
        assert BsplineSpace1D(knots, 0, periodic=True).num_basis == 4


class TestUniformPeriodicKnotsArePeriodic:
    """The knot vector is the periodic continuation of its interior knots, for every continuity.

    Regression for a factory that extended a vector with repeated interior knots (continuity
    ``1 <= c <= p - 2``) by distinct linspace knots, so that ``K[i + n m] = K[i] + L`` failed and a
    periodic spline on it jumped at the seam.
    """

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_extension_is_periodic_for_every_continuity(
        self, dtype: type[np.floating[Any]]
    ) -> None:
        """``K[i + n m] = K[i] + L`` within four roundings, for ``n`` 1-8, ``p`` 0-6, ``c`` < ``p``.

        ``c = -1`` is a periodic continuity at degree 0 alone (issue #95). The images of one
        ``linspace`` knot differ by the rounding of one subtraction and of the interval multiple:
        ``4 eps max|K|``.
        """
        eps = float(np.finfo(dtype).eps)
        for n in range(1, 9):
            for p in range(7):
                for c in range(-1 if p == 0 else 0, p):
                    knots = create_uniform_periodic_knots(n, p, c, dtype=dtype)
                    shift = n * (p - c)
                    bound = 4.0 * eps * float(np.max(np.abs(knots)))
                    err = np.abs(knots[shift:].astype(np.float64) - knots[:-shift] - 1.0)
                    assert err.size == knots.size - shift
                    assert np.all(err <= bound), (n, p, c, float(err.max()), bound)

    def test_hand_worked_extension(self) -> None:
        """Each knot past an end repeats like the interior ones (``p = 3, c = 1, n = 4``)."""
        knots = create_uniform_periodic_knots(4, 3, 1)
        expected = [-0.25] * 2 + [0.0] * 2 + [0.25] * 2 + [0.5] * 2 + [0.75] * 2 + [1.0] * 2
        expected += [1.25] * 2
        nptest.assert_array_equal(knots, np.array(expected))

    def test_partial_outer_multiplicity(self) -> None:
        """When ``c + 1`` is not a multiple of ``p - c`` the farthest knot repeats fewer times.

        ``p = 5, c = 3, n = 2``: multiplicity 2, four knots past each end, so two distinct knots
        twice each; ``p = 6, c = 2, n = 2``: multiplicity 4, three past each end, one knot thrice.
        """
        k = create_uniform_periodic_knots(2, 5, 3)
        nptest.assert_array_equal(k[:4], [-1.0, -1.0, -0.5, -0.5])
        nptest.assert_array_equal(k[-4:], [1.5, 1.5, 2.0, 2.0])
        k = create_uniform_periodic_knots(2, 6, 2)
        nptest.assert_array_equal(k[:3], [-0.5] * 3)
        nptest.assert_array_equal(k[-3:], [1.5] * 3)

    @pytest.mark.parametrize(
        ("degree", "continuity"), [(p, c) for p in (3, 4, 5) for c in range(p)]
    )
    def test_periodic_spline_has_no_seam_jump(self, degree: int, continuity: int) -> None:
        """``|f^(k)(0) - f^(k)(1)| <= 8 (p + 1) (2 p n)^k eps`` for ``k <= c``, random coefficients.

        Every row of the ticket's table with ``c >= 0`` (``c = -1`` has no seam to be smooth at);
        the rows with ``c = 0`` and ``c = p - 1`` were correct before and are the controls.

        The factor ``(2 p n)^k`` is the scale of the ``k``-th derivative of a degree-``p`` spline on
        ``n`` equal intervals and ``8 (p + 1) eps`` the rounding of one evaluation (an admitted
        heuristic bound, not a derived one).
        """
        n = 6
        eps = float(np.finfo(np.float64).eps)
        knots = create_uniform_periodic_knots(n, degree, continuity)
        space = BsplineSpace1D(knots, degree, periodic=True)
        rng = np.random.default_rng(0)
        spline = Bspline(BsplineSpace([space]), rng.uniform(-1.0, 1.0, (space.num_basis, 1)))
        ends = np.array([[0.0], [1.0]])
        for k in range(continuity + 1):
            values = np.asarray(spline.evaluate_derivatives(ends, [k])).ravel()
            bound = 8.0 * (degree + 1) * (2.0 * degree * n) ** k * eps
            assert abs(values[0] - values[1]) <= bound, (k, float(values[0] - values[1]), bound)


class TestCreateCardinalBsplineKnotVector:
    """Tests for `create_cardinal_knots`."""

    def test_basic_functionality(self) -> None:
        """Create cardinal knot vector with default dtype."""
        result = create_cardinal_knots(2, 2)
        expected: npt.NDArray[np.float64] = np.array(
            [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_degree_zero(self) -> None:
        """Handle degree 0."""
        result = create_cardinal_knots(2, 0)
        expected: npt.NDArray[np.float64] = np.array([0.0, 1.0, 2.0], dtype=np.float64)
        nptest.assert_allclose(result, expected)

    def test_degree_one(self) -> None:
        """Handle degree 1."""
        result = create_cardinal_knots(2, 1)
        expected: npt.NDArray[np.float64] = np.array(
            [-1.0, 0.0, 1.0, 2.0, 3.0],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_single_interval(self) -> None:
        """Handle single interval."""
        result = create_cardinal_knots(1, 2)
        expected: npt.NDArray[np.float64] = np.array(
            [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_high_degree(self) -> None:
        """Handle higher degrees."""
        result = create_cardinal_knots(2, 5)
        expected: npt.NDArray[np.float64] = np.array(
            [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            dtype=np.float64,
        )
        nptest.assert_allclose(result, expected)

    def test_float32_dtype(self) -> None:
        """Preserve float32 dtype requests."""
        result = create_cardinal_knots(2, 2, dtype=np.float32)
        expected: npt.NDArray[np.float32] = np.array(
            [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0],
            dtype=np.float32,
        )
        assert result.dtype == np.float32
        nptest.assert_allclose(result, expected)

    def test_invalid_num_intervals_error(self) -> None:
        """Reject interval counts less than one."""
        with pytest.raises(ValueError, match="num_intervals must be at least 1"):
            create_cardinal_knots(0, 2)

    def test_negative_degree_error(self) -> None:
        """Reject negative degrees."""
        with pytest.raises(ValueError, match="degree must be non-negative"):
            create_cardinal_knots(2, -1)

    def test_invalid_dtype_error(self) -> None:
        """Reject non-floating dtype requests."""
        with pytest.raises(ValueError, match="dtype must be float32 or float64"):
            create_cardinal_knots(2, 2, dtype=np.int32)


class TestKnotVectorIntegration:
    """Cross-check behaviours shared across knot construction helpers."""

    def test_consistency_across_functions(self) -> None:
        """Ensure outputs are non-decreasing and float64 by default."""
        knots_open = create_uniform_open_knots(3, 2, domain=(0.0, 1.0))
        knots_periodic = create_uniform_periodic_knots(3, 2, domain=(0.0, 1.0))
        knots_cardinal = create_cardinal_knots(3, 2)
        for knots in (knots_open, knots_periodic, knots_cardinal):
            diffs = np.diff(knots.astype(np.float64))
            assert np.all(diffs >= 0.0)
            assert knots.dtype == np.float64

    def test_domain_consistency(self) -> None:
        """Verify domain endpoints appear in expected positions."""
        start = np.float64(0.5)
        end = np.float64(2.5)
        degree = 2
        domain = (start, end)
        knots_open = create_uniform_open_knots(2, degree, domain=domain)
        knots_periodic = create_uniform_periodic_knots(2, degree, domain=domain)
        assert knots_open[degree] == start
        assert knots_open[-degree - 1] == end
        assert knots_periodic[degree] == start
        assert knots_periodic[-degree - 1] == end

    def test_continuity_consistency(self) -> None:
        """Check multiplicities align with requested continuity."""
        degree = 3
        continuity = 1
        domain = (0.0, 1.0)
        knots_open = create_uniform_open_knots(2, degree, continuity=continuity, domain=domain)
        knots_periodic = create_uniform_periodic_knots(
            2, degree, continuity=continuity, domain=domain
        )
        multiplicity = degree - continuity
        for knots in (knots_open, knots_periodic):
            tol = get_strict(knots.dtype)
            domain_start = knots[degree]
            domain_end = knots[-degree - 1]
            mask = (knots > domain_start + tol) & (knots < domain_end - tol)
            interior_knots = knots[mask]
            if interior_knots.size == 0:
                continue
            unique_vals = np.unique(interior_knots)
            for val in unique_vals:
                count = np.sum(np.abs(interior_knots - val) < tol)
                assert count == multiplicity

    def test_vector_length(self) -> None:
        """Confirm lengths follow combinatorial expectations."""
        num_intervals = 2
        degree = 2
        continuity = degree - 1
        multiplicity = degree - continuity
        knots_open = create_uniform_open_knots(num_intervals, degree)
        knots_periodic = create_uniform_periodic_knots(num_intervals, degree)
        knots_cardinal = create_cardinal_knots(num_intervals, degree)
        expected_open = 2 * (degree + 1) + (num_intervals - 1) * multiplicity
        expected_periodic = 2 * (degree + 1 - multiplicity) + (num_intervals + 1) * multiplicity
        expected_cardinal = expected_periodic
        assert knots_open.size == expected_open
        assert knots_periodic.size == expected_periodic
        assert knots_cardinal.size == expected_cardinal

    def test_dtype_consistency(self) -> None:
        """Respect dtype arguments across generators."""
        dtype = np.dtype(np.float32)
        knots_open = create_uniform_open_knots(2, 2, dtype=dtype)
        knots_periodic = create_uniform_periodic_knots(2, 2, dtype=dtype)
        knots_cardinal = create_cardinal_knots(2, 2, dtype=dtype)
        assert knots_open.dtype == dtype
        assert knots_periodic.dtype == dtype
        assert knots_cardinal.dtype == dtype
