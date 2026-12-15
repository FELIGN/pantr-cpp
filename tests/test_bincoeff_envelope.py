"""The degree limit at ``BINCOEFF_MAX_N``: each entry point at the limit and one past it.

Two different reasons stand at that one number.

``_bincoeff`` runs an exact-integer multiplicative recurrence whose largest intermediate is
``C(n, k) * min(k, n - k)``. In signed 64-bit arithmetic that fits for every ``k`` up to ``n = 61``
and overflows from ``n = 62``, so ``check_bincoeff_envelope`` refuses a larger upper index before
a coefficient is formed. The Bézier entry points that form binomial coefficients, which are
``Bezier.elevate_degree``, ``Bezier.minimize_degree`` and ``Bezier.compose``, are held to that
envelope here. Elevation and composition preserve values, so a coefficient wrong past the envelope
would corrupt the geometry silently instead of raising.

B-spline elevation forms no binomial coefficient: it averages blossom values obtained by knot
insertion. It refuses past the same degree as a policy limit, and its message says so. The
refusal reaches callers who ask for no elevation: the derivative of a rational B-spline
re-elevates internally, and so does a non-rational one with ``keep_degree=True``. At the limit
the explicit elevation and the degree-preserving derivative are held to the derived rounding bound
of the elevation, against an exact elevation. The rational derivative's elevating stage is not
visible through its result, so its test checks the wiring only.

Two Bézier entry points reach the envelope with no degree change requested, or with small operand
degrees: ``Bezier.minimize_degree`` re-elevates each trial to score it, and ``Bezier.compose`` has
a **multiplicative** envelope, ``sum(outer.degree) * inner.degree[0]``, which binds at far lower
operand degrees than the additive one: an outer of degree 6 with an inner of degree 11 already asks
for ``C(66, k)``.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Final

import numpy as np
import pytest
from numpy import typing as npt

from pantr._testing import BINCOEFF_MAX_N as _BINCOEFF_MAX_N
from pantr._testing import bincoeff as _bincoeff
from pantr._testing import check_bincoeff_envelope
from pantr.bezier import Bezier
from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D
from tests.oracles.degree_elevation_exact import elevate

# One inside the envelope, one outside. Both are exercised at every entry point so a
# test cannot pass by rejecting everything.
INSIDE = _BINCOEFF_MAX_N
OUTSIDE = _BINCOEFF_MAX_N + 1

ENVELOPE_MSG = "beyond the largest upper index"
# The refusal of B-spline elevation, which states a policy limit and no binomial coefficient.
ELEVATION_LIMIT_MSG = "largest degree that B-spline elevation accepts"

UNIT_ROUNDOFF: Final = Fraction(1, 2**53)
"""The unit roundoff ``u`` of ``double``, the working precision of B-spline elevation."""


def _elevation_bound(degree: int, increment: int, scale: Fraction | int) -> Fraction:
    """Get the rounding bound ``gamma_K M`` of an elevation, exactly.

    The kernel's documented contract (``degree.hpp``, ``elevate_degree_1d``): each coordinate of
    each new control point is within ``gamma_K M`` of the exact elevation of the stored control
    points, with ``gamma_K = K u / (1 - K u)``, ``u`` the unit roundoff of ``double``,
    ``K = 6 p t + 3 t**2 - t`` for degree ``p`` and increment ``t``, and ``M`` the largest
    magnitude of that coordinate among the stored control points. The bound bounds the forward
    error of one coordinate, in absolute value.

    Args:
        degree (int): The degree ``p`` before the elevation.
        increment (int): The increment ``t``.
        scale (Fraction | int): ``M``, an upper bound on the largest magnitude of a coordinate.

    Returns:
        Fraction: ``gamma_K M``.
    """
    k = 6 * degree * increment + 3 * increment**2 - increment
    return k * UNIT_ROUNDOFF / (1 - k * UNIT_ROUNDOFF) * scale


QUADRATIC_ELEVATION_BOUND: Final = _elevation_bound(2, INSIDE - 2, 1)
"""The bound on a coefficient of the identity quadratic elevated to the limit: ``gamma_11092``.

The control points ``[0, 1/2, 1]`` have ``M = 1``, ``p = 2`` and ``t = 59``.
"""

HODOGRAPH_SEED: Final = 20261214
"""The seed of the control points of the degree-61 curve whose hodograph is re-elevated."""

WIRING_ATOL: Final = 2.0**-20
"""The tolerance of the rational derivative's wiring check: a heuristic, not a derived bound.

It has to tell the derivative of the identity, 1, from a wrong derivative, which differs from it
by an amount of the order of 1, and to stay above the rounding of the data of the check, whose
observed error is 0. The elevation's own bound is checked on the stage that elevates, in
``TestDegreePreservingDerivative``.
"""


def _bernstein_line(degree: int) -> npt.NDArray[np.float64]:
    """Control points of the identity map ``f(x) = x`` in the degree-``n`` Bernstein basis."""
    return (np.arange(degree + 1, dtype=np.float64) / degree).reshape(-1, 1)


class TestKernelEnvelope:
    """The envelope constant must match where the kernel actually breaks."""

    def test_exact_up_to_the_declared_bound(self) -> None:
        """``_bincoeff`` agrees with ``math.comb`` for every ``k`` at the bound."""
        for k in range(_BINCOEFF_MAX_N + 1):
            assert _bincoeff(_BINCOEFF_MAX_N, k) == float(math.comb(_BINCOEFF_MAX_N, k))

    def test_the_guard_refuses_one_past_the_declared_bound(self) -> None:
        """At the bound the guard passes; one past it, it refuses with the envelope message.

        The Numba kernel wrapped one past the bound, silently and with a sign flip, so the
        guard was the only thing between a caller and gross geometry corruption. The compiled
        kernel computes in unsigned 64-bit arithmetic and is exact one past the bound (the
        C++ suite pins that), so the property to keep is that the *guard* stands where the
        old kernel's contract ended: a request is accepted or refused exactly as before.
        """
        check_bincoeff_envelope(_BINCOEFF_MAX_N, "the request")

        with pytest.raises(ValueError, match=ENVELOPE_MSG):
            check_bincoeff_envelope(OUTSIDE, "the request")

    def test_bound_is_the_int64_limit_not_the_float_limit(self) -> None:
        """The declared bound is the exact-integer limit (61), not the float one (56).

        Callers only ever consume ``_bincoeff`` inside floating-point *ratios*, so a
        correctly rounded operand is all they can use; capping at the float-lossless
        limit would reject usable degrees for no gain.
        """
        int64_max = 2**63 - 1
        worst = max(
            math.comb(_BINCOEFF_MAX_N, k) * min(k, _BINCOEFF_MAX_N - k)
            for k in range(_BINCOEFF_MAX_N + 1)
        )
        worst_past = max(math.comb(OUTSIDE, k) * min(k, OUTSIDE - k) for k in range(OUTSIDE + 1))

        assert worst <= int64_max
        assert worst_past > int64_max
        # And the bound is genuinely past the float-lossless limit of 56.
        assert max(math.comb(_BINCOEFF_MAX_N, k) for k in range(_BINCOEFF_MAX_N + 1)) > 2**53


class TestBsplineElevateDegree:
    """``Bspline.elevate_degree`` stays within its rounding bound up to the limit, then refuses."""

    @staticmethod
    def _quadratic() -> Bspline:
        """Degree-2 Bézier-like B-spline, so elevation has a closed-form check."""
        knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        ctrl = np.array([[0.0], [0.5], [1.0]])
        return Bspline(BsplineSpace([BsplineSpace1D(knots, 2)]), ctrl)

    def test_elevation_inside_the_envelope_preserves_values(self) -> None:
        """Elevating the identity quadratic to the limit gives the coefficients ``i / 61``.

        The control points ``[0, 1/2, 1]`` are the identity map ``f(x) = x`` in the Bernstein
        basis of degree 2, and so of every higher degree, where the coefficients are
        ``i / degree``: the oracle is that closed form, exact in rationals, not a second
        elevation. The coefficients are compared against it with ``rtol = 0`` and the derived
        bound ``QUADRATIC_ELEVATION_BOUND``, so an elevation that breaks its documented bound
        fails. A comparison of values under numpy's default relative tolerance would let it
        through by several orders of magnitude.
        """
        curve = self._quadratic()

        elevated = curve.elevate_degree((INSIDE - 2,))

        assert elevated.degree == (INSIDE,)
        coefficients = np.asarray(elevated.control_points).ravel()
        errors = [abs(Fraction(float(c)) - Fraction(i, INSIDE)) for i, c in enumerate(coefficients)]
        worst = max(errors)
        assert coefficients.shape == (INSIDE + 1,)
        assert worst <= QUADRATIC_ELEVATION_BOUND, (
            f"coefficient {errors.index(worst)} is off the exact {errors.index(worst)}/{INSIDE} "
            f"by {float(worst):.3e}, past the derived bound gamma_K M = "
            f"{float(QUADRATIC_ELEVATION_BOUND):.3e}"
        )

    def test_elevation_past_the_envelope_raises(self) -> None:
        """One increment past the limit raises, naming the limit as a policy.

        The kernel forms no binomial coefficient, so nothing in it fails past the limit: the
        refusal is the only thing that stops the request.
        """
        curve = self._quadratic()

        with pytest.raises(ValueError, match=ELEVATION_LIMIT_MSG):
            curve.elevate_degree((OUTSIDE - 2,))

    def test_the_cap_names_the_offending_direction(self) -> None:
        """A 2D spline reports which direction overflowed."""
        knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        space = BsplineSpace([BsplineSpace1D(knots, 2), BsplineSpace1D(knots, 2)])
        surface = Bspline(space, np.zeros((3, 3, 1)))

        with pytest.raises(ValueError, match="direction 1"):
            surface.elevate_degree((0, OUTSIDE - 2))


class TestDegreePreservingDerivative:
    """A derivative that keeps its degree re-elevates the hodograph, so it has the degree limit."""

    @staticmethod
    def _identity_on_integer_knots(degree: int) -> Bspline:
        """Degree-``n`` B-spline of the identity map ``f(x) = x`` on ``[0, n]``.

        The knots ``[0] * (n + 1) + [n] * (n + 1)`` give the control points ``[0, 1, ..., n]``,
        every one exactly representable, and a hodograph whose control points are all exactly 1:
        the differences are 1, the factor ``n`` and the knot span ``n`` cancel exactly. The
        elevation back to degree ``n`` is then the only step with rounding.
        """
        knots = np.concatenate([np.zeros(degree + 1), np.full(degree + 1, float(degree))])
        ctrl = np.arange(degree + 1, dtype=np.float64).reshape(-1, 1)
        return Bspline(BsplineSpace([BsplineSpace1D(knots, degree)]), ctrl)

    def test_derivative_at_the_limit_elevates_within_the_bound(self) -> None:
        """The re-elevated hodograph of a degree-61 curve is within ``gamma_362 M`` of the exact.

        The curve is one Bézier piece with two coordinates of random control points on ``[-1, 1]``
        (``HODOGRAPH_SEED``). The plain derivative gives the degree-60 hodograph ``d``, which is
        the net the degree-preserving derivative elevates, both forming it by the same difference
        quotient. The oracle is the exact elevation of ``d`` by one degree, in rational arithmetic
        (:func:`tests.oracles.degree_elevation_exact.elevate`, exact on one piece). Each
        coordinate of the result is held to ``gamma_K M`` of the elevation (``K = 362``, ``M`` the
        largest magnitude of that coordinate of ``d``), so the rounding of the hodograph itself,
        which that bound does not cover, is outside the check. This is the elevation the
        rational derivative reaches for its numerator and its weights.
        """
        knots = np.concatenate([np.zeros(INSIDE + 1), np.ones(INSIDE + 1)])
        ctrl = np.random.default_rng(HODOGRAPH_SEED).uniform(-1.0, 1.0, size=(INSIDE + 1, 2))
        curve = Bspline(BsplineSpace([BsplineSpace1D(knots, INSIDE)]), ctrl)
        hodograph = np.asarray(curve.derivative(0).control_points)

        deriv = curve.derivative(0, keep_degree=True)

        assert deriv.degree == (INSIDE,)
        got = np.asarray(deriv.control_points)
        assert got.shape == (INSIDE + 1, 2)
        _, exact = elevate(
            [Fraction(0)] * INSIDE + [Fraction(1)] * INSIDE,
            INSIDE - 1,
            [[Fraction(float(x)) for x in row] for row in hodograph],
            1,
        )
        for coordinate in range(2):
            scale = max(abs(Fraction(float(x))) for x in hodograph[:, coordinate])
            bound = _elevation_bound(INSIDE - 1, 1, scale)
            errors = [
                abs(Fraction(float(got[i, coordinate])) - exact[i][coordinate])
                for i in range(INSIDE + 1)
            ]
            worst = max(errors)
            assert worst <= bound, (
                f"coordinate {coordinate}, coefficient {errors.index(worst)} is off the exact "
                f"elevation by {float(worst):.3e}, past the derived bound gamma_K M = "
                f"{float(bound):.3e}"
            )

    def test_derivative_past_the_limit_raises(self) -> None:
        """A degree-62 B-spline is refused at the re-elevation from degree 61 to 62.

        The refusal names the limit as a policy, as the explicit elevation's does.
        """
        curve = self._identity_on_integer_knots(OUTSIDE)

        with pytest.raises(ValueError, match=ELEVATION_LIMIT_MSG):
            curve.derivative(0, keep_degree=True)


class TestRationalDerivative:
    """A rational B-spline's derivative re-elevates internally, with no opt-in."""

    @staticmethod
    def _rational_line(degree: int) -> Bspline:
        """Degree-``n`` rational B-spline with unit weights, the identity map on ``[0, n]``.

        The integer knots and control points make the hodograph of the numerator exactly 1 and
        that of the weights exactly 0, as in ``TestDegreePreservingDerivative``.
        """
        knots = np.concatenate([np.zeros(degree + 1), np.full(degree + 1, float(degree))])
        coords = np.arange(degree + 1, dtype=np.float64)
        ctrl = np.stack([coords, np.ones(degree + 1)], axis=1)
        return Bspline(BsplineSpace([BsplineSpace1D(knots, degree)]), ctrl, is_rational=True)

    def test_derivative_at_the_limit_is_that_of_the_identity(self) -> None:
        """A wiring check: the derivative of the identity NURBS at the limit is 1 everywhere.

        The rational derivative applies the quotient rule to the numerator and the weights, each
        differentiated with its degree kept, which elevates their hodographs to the limit. It
        returns only the quotient, so the elevated coefficients are not visible here, and this test
        holds no accuracy bound of the elevation: it shows that the call reaches the elevation at
        degree 61, is not refused, and returns the derivative, to ``WIRING_ATOL``. The elevation's
        rounding bound is checked in ``TestDegreePreservingDerivative``, on the call this one
        makes for the numerator and the weights.
        """
        curve = self._rational_line(INSIDE)
        pts = INSIDE * np.array([0.3, 0.5, 0.7])

        deriv = curve.derivative(0)

        values = np.asarray(deriv.evaluate(pts))
        np.testing.assert_allclose(
            values,
            1.0,
            rtol=0,
            atol=WIRING_ATOL,
            err_msg="derivative of the identity NURBS at the limit",
        )

    def test_derivative_past_the_envelope_raises(self) -> None:
        """``derivative()`` on a degree-62 NURBS is refused at its internal re-elevation.

        No ``keep_degree`` and no elevation requested: being rational is enough to
        route through the degree-elevation kernel.
        """
        curve = self._rational_line(OUTSIDE)

        with pytest.raises(ValueError, match=ELEVATION_LIMIT_MSG):
            curve.derivative(0)

    def test_nonrational_derivative_is_unaffected(self) -> None:
        """A non-rational derivative lowers the degree and elevates nothing, so it has no limit."""
        knots = np.concatenate([np.zeros(OUTSIDE + 1), np.ones(OUTSIDE + 1)])
        ctrl = _bernstein_line(OUTSIDE)
        curve = Bspline(BsplineSpace([BsplineSpace1D(knots, OUTSIDE)]), ctrl)

        deriv = curve.derivative(0)

        assert deriv.degree == (OUTSIDE - 1,)


class TestBezierElevateDegree:
    """``Bezier.elevate_degree`` is held to the exactness envelope of ``_bincoeff``."""

    def test_elevation_inside_the_envelope_preserves_values(self) -> None:
        """Elevating the identity map to the bound leaves it the identity."""
        curve = Bezier(np.array([[0.0], [1.0]]))
        pts = np.array([0.3, 0.5, 0.7])

        elevated = curve.elevate_degree((INSIDE - 1,))

        assert elevated.degree == (INSIDE,)
        np.testing.assert_allclose(np.asarray(elevated.evaluate(pts)), pts, atol=1e-13)

    def test_elevation_past_the_envelope_raises(self) -> None:
        """Measured before the cap: an error of 1.023 on a curve of range ``[0, 1]``."""
        curve = Bezier(np.array([[0.0], [1.0]]))

        with pytest.raises(ValueError, match=ENVELOPE_MSG):
            curve.elevate_degree((OUTSIDE - 1,))


class TestBezierMinimizeDegree:
    """``Bezier.minimize_degree`` re-elevates each trial to score it."""

    def test_minimization_inside_the_envelope_reduces_a_line(self) -> None:
        """A degree-61 representation of a straight line reduces to degree 1."""
        curve = Bezier(_bernstein_line(INSIDE))

        assert curve.minimize_degree().degree == (1,)

    def test_minimization_past_the_envelope_raises(self) -> None:
        """Before the cap this silently failed to reduce at all.

        The round-trip error measure was computed from wrapped coefficients, so the
        exact reduction of a straight line was rejected and degree 62 came back
        unchanged. The verdict itself was untrustworthy, not merely conservative,
        which is why this raises rather than degrading quietly.
        """
        curve = Bezier(_bernstein_line(OUTSIDE))

        with pytest.raises(ValueError, match=ENVELOPE_MSG):
            curve.minimize_degree()


class TestBezierCompose:
    """``Bezier.compose``'s envelope is multiplicative, not additive."""

    @staticmethod
    def _identity(degree: int) -> Bezier:
        """Identity map ``t -> t`` as a degree-``n`` Bézier."""
        return Bezier(_bernstein_line(degree))

    @pytest.mark.parametrize(
        ("outer_degree", "inner_degree"),
        [(INSIDE, 1), (2, 30), (3, 20)],
    )
    def test_composition_inside_the_envelope_is_the_identity(
        self, outer_degree: int, inner_degree: int
    ) -> None:
        """Identity composed with identity is the identity, exactly."""
        pts = np.array([0.1, 0.3, 0.5, 0.7, 0.9])

        composed = self._identity(outer_degree).compose(self._identity(inner_degree))

        assert composed.degree == (outer_degree * inner_degree,)
        np.testing.assert_allclose(np.asarray(composed.evaluate(pts)), pts, atol=1e-12)

    @pytest.mark.parametrize(
        ("outer_degree", "inner_degree", "measured_error"),
        [(2, 31, 1.010), (3, 21, 2.898), (6, 11, 30.4), (OUTSIDE, 1, 1.010)],
    )
    def test_composition_past_the_envelope_raises(
        self, outer_degree: int, inner_degree: int, measured_error: float
    ) -> None:
        """The product of the degrees is what binds, not either degree alone.

        ``(2, 31)``, ``(3, 21)`` and ``(6, 11)`` all have small operand degrees and all
        exceed the envelope. ``measured_error`` records what the uncapped code produced
        composing the identity with the identity, on a curve whose range is ``[0, 1]``.
        """
        assert measured_error > 1.0  # documents the magnitude; not itself computed here

        with pytest.raises(ValueError, match=ENVELOPE_MSG):
            self._identity(outer_degree).compose(self._identity(inner_degree))

    @pytest.mark.parametrize("inner_degree", [INSIDE, OUTSIDE, 70])
    def test_a_degree_one_1d_outer_is_never_capped(self, inner_degree: int) -> None:
        """A 1D outer of degree 1 forms no Bernstein product, so it needs no cap.

        The power ladder in ``_compute_scalar_powers`` only multiplies from degree 2 up,
        and with a single direction there is no cross-direction product either, so
        ``_bincoeff`` is never called however large the inner degree is. Verified
        against the uncapped code: degree 1 composed with degree 70 reproduced the
        identity to 1.0e-15. Capping this would reject a correct operation.
        """
        pts = np.array([0.1, 0.3, 0.5, 0.7, 0.9])

        composed = self._identity(1).compose(self._identity(inner_degree))

        assert composed.degree == (inner_degree,)
        np.testing.assert_allclose(np.asarray(composed.evaluate(pts)), pts, atol=1e-12)

    def test_a_degree_one_2d_outer_is_capped(self) -> None:
        """A degree-(1, 1) *2D* outer is not exempt: the cross-direction product runs.

        Measured off by 2.019 at a composed degree of 62, against an exact answer of
        ``2t``, so the exemption above is genuinely about a missing product rather than
        about the operand degree being small.
        """
        u = np.arange(2, dtype=np.float64)
        outer = Bezier((u[:, None] + u[None, :])[..., None])
        coords = np.arange(32, dtype=np.float64) / 31
        inner = Bezier(np.stack([coords, coords], axis=1))

        with pytest.raises(ValueError, match=ENVELOPE_MSG):
            outer.compose(inner)
