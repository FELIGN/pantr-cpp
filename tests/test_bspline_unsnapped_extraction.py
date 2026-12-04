"""Extraction and the interval queries of a space built without snapping read the stored knots.

``evaluate`` and ``slice`` read an unsnapped space's knots value by value: across a cluster of knots
closer than the tolerance the function moves from one control point to the next. Extraction
(``to_beziers`` and the Bézier, Lagrange and cardinal operators), ``num_intervals``,
``first_basis_per_interval``, ``get_cardinal_intervals`` and the Bézier-like decision read them the
same way, so there is one piece per stored interval, sub-tolerance ones included (#107).

Oracle: ``evaluate``, which an exact Cox-de Boor on the stored knots agrees with (#107's
reproduction), within ``8 (degree + 1) u max|P|``, #107's acceptance figure.
"""

from __future__ import annotations

import numpy as np
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D

_U = float(np.finfo(np.float64).eps) / 2
"""The unit roundoff of float64."""


def _agreement_bound(degree: int, cps: list[float]) -> float:
    """Get #107's bound on the gap between two readings of one value, ``8 (p + 1) u max|P|``.

    Args:
        degree (int): The degree.
        cps (list[float]): The control points.

    Returns:
        float: The bound.
    """
    return 8 * (degree + 1) * _U * float(np.max(np.abs(cps)))


class TestUnsnappedExtractionReadsStoredKnots:
    """#107's degree-1 reproduction: knots ``[-1, 0, 1e-15, 1, 2]``, control points ``[3, 1, 5]``.

    The space is built without snapping, so its knots are stored as given.
    """

    KNOTS = (-1.0, 0.0, 1e-15, 1.0, 2.0)
    """The knot vector, whose stored step ``0 .. 1e-15`` is below the tolerance."""

    CPS = (3.0, 1.0, 5.0)
    """The control points."""

    def _curve(self) -> Bspline:
        """Get the curve on the unsnapped space.

        Returns:
            Bspline: The curve.
        """
        space = BsplineSpace1D(np.array(self.KNOTS), 1, snap_knots=False)
        np.testing.assert_array_equal(space.knots, np.array(self.KNOTS))
        assert self.KNOTS[2] - self.KNOTS[1] < space.tolerance
        return Bspline(BsplineSpace([space]), np.array(self.CPS).reshape(-1, 1))

    def test_one_piece_per_stored_interval(self) -> None:
        """The interval queries and the operators count the two stored intervals of the domain."""
        crv = self._curve()
        space = crv.space.spaces[0]
        assert space.num_intervals == 2
        np.testing.assert_array_equal(
            space.get_unique_knots_and_multiplicity(in_domain=True)[0], [0.0, 1e-15, 1.0]
        )
        np.testing.assert_array_equal(space.first_basis_per_interval(), [0, 1])
        assert space.get_cardinal_intervals().shape == (2,)
        assert space.tabulate_Bezier_extraction_operators().shape == (2, 2, 2)
        assert space.tabulate_Lagrange_extraction_operators().shape == (2, 2, 2)
        assert space.tabulate_cardinal_extraction_operators().shape == (2, 2, 2)
        assert len(crv.to_beziers()) == 2

    @pytest.mark.parametrize("u", [0.0, 5e-16, 9e-16, 1e-15])
    def test_piece_agrees_with_evaluate(self, u: float) -> None:
        """The piece covering ``u``, at its local parameter, is the curve's value at ``u``."""
        crv = self._curve()
        breaks = crv.space.spaces[0].get_unique_knots_and_multiplicity(in_domain=True)[0]
        i = min(int(np.searchsorted(breaks, u, side="right")) - 1, len(breaks) - 2)
        s = (u - breaks[i]) / (breaks[i + 1] - breaks[i])
        piece = crv.to_beziers()[i]
        got = float(np.ravel(piece.evaluate(np.array([s])))[0])
        want = float(np.ravel(crv.evaluate(np.array([u])))[0])
        assert abs(got - want) <= _agreement_bound(1, list(self.CPS)), f"u={u!r}"


class TestUnsnappedSpikeAtTheStart:
    """#107's Bézier-like spike: the first ``p`` knots at 0, then ``1.7e-15``, then ``p + 1`` ones.

    Within the tolerance the start is one knot repeated ``p + 1`` times; as stored it is not. Read
    as stored, the space is no Bézier piece, so ``evaluate`` takes the Cox-de Boor recurrence on the
    stored knots as ``slice`` does, rather than the Bernstein form.
    """

    @pytest.mark.parametrize("degree", [2, 3, 4, 5])
    def test_slice_agrees_with_evaluate(self, degree: int) -> None:
        """At ``u = 1e-6`` the slice and the evaluation agree within #107's bound."""
        knots = [0.0] * degree + [1.7e-15] + [1.0] * (degree + 1)
        space = BsplineSpace1D(np.array(knots), degree, snap_knots=False)
        assert knots[degree] - knots[0] <= space.tolerance
        assert not space.has_Bezier_like_knots()
        cps = [(-1.0) ** i for i in range(degree + 1)]
        crv = Bspline(BsplineSpace([space]), np.array(cps).reshape(-1, 1))
        u = 1e-6
        by_evaluate = float(np.ravel(crv.evaluate(np.array([u])))[0])
        point = crv.slice(0, u)
        assert isinstance(point, np.ndarray)
        by_slice = float(np.ravel(point)[0])
        assert abs(by_slice - by_evaluate) <= _agreement_bound(degree, cps)
