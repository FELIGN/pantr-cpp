"""Tests for the periodic structure a periodic ``BsplineSpace1D`` must have at construction.

A periodic knot vector satisfies ``K[i + S] = K[i] + L`` over the whole vector, ``L`` the domain
length and ``S`` the number of knots in ``[a, b)``, and its domain ends on the first copy of the
end knot, so that the space's ``num_basis`` is ``S``. A vector that does not is refused, where it
used to build a space whose spline jumps at the seam. The comparison is made under the space's own
knot tolerance, since the layouts of ``create_uniform_periodic_knots`` satisfy it only up to
rounding.

Oracle: the vectors are worked out by hand from the definition above, and the number of functions of
a uniform periodic layout is the closed form ``n * (degree - continuity)``, the count of knots in
``[a, b)``; none of it is computed by the code under test.
"""

import re

import numpy as np
import pytest

from pantr.bspline import (
    Bspline,
    BsplineSpace,
    BsplineSpace1D,
    create_uniform_periodic_knots,
)

_END_COPY = "the domain end knots[{e}] = 1.0 is copy {c} of it (the first is knots[{e0}]), "
"""The start of the refusal of a domain that ends past the first copy of its end knot."""


def _periodic(knots: list[float], degree: int) -> BsplineSpace1D:
    """Build a periodic space over ``knots`` without snapping.

    Args:
        knots (list[float]): The knot vector.
        degree (int): The degree.

    Returns:
        BsplineSpace1D: The periodic space.
    """
    return BsplineSpace1D(np.asarray(knots, dtype=np.float64), degree, True, False)


class TestDomainEndOnALaterCopy:
    """A domain that ends past the first copy of its end knot is refused."""

    def test_the_end_on_the_last_copy_is_refused(self) -> None:
        """The vector of the report: 4 functions for a period of 3 knots, a jump at the seam."""
        message = (
            _END_COPY.format(e=5, c=2, e0=4)
            + "so the space would count 4 basis functions for a period of 3 knots. "
            + "Keep only knots[0] to knots[6]."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            _periodic([-0.5, 0.0, 0.0, 0.5, 1.0, 1.0, 1.5, 2.0], 2)

    def test_the_end_on_the_first_copy_is_a_space_of_the_period(self) -> None:
        """The control: the same vector ending on the first copy has 3 functions, and no jump."""
        space = _periodic([-0.5, 0.0, 0.0, 0.5, 1.0, 1.0, 1.5], 2)
        assert space.num_basis == 3
        f = Bspline(BsplineSpace([space]), np.arange(3, dtype=np.float64).reshape(-1, 1))
        ends = np.asarray(f.evaluate(np.array([0.0, 1.0])), dtype=np.float64).ravel()
        # The bound of the report: 8 (p + 1) u max|P|, with u = eps / 2 and max|P| = 2.
        bound = 8 * 3 * (np.finfo(np.float64).eps / 2) * 2
        assert abs(ends[1] - ends[0]) <= bound

    def test_the_end_on_the_middle_of_three_copies_is_refused(self) -> None:
        """Degree 3, the seam three times, the domain ending on the second copy of 1."""
        message = (
            _END_COPY.format(e=10, c=2, e0=9)
            + "so the space would count 7 basis functions for a period of 6 knots. "
            + "Keep only knots[0] to knots[12]."
        )
        knots = [-0.5, -0.5, -0.5, 0, 0, 0, 0.5, 0.5, 0.5, 1, 1, 1, 1.5, 1.5]
        with pytest.raises(ValueError, match=re.escape(message)):
            _periodic(knots, 3)
        assert _periodic(knots[:-1], 3).num_basis == 6


class TestVectorWithoutPeriod:
    """A knot vector with no periodic structure is refused, naming the knot pair."""

    def test_the_vector_of_the_report_is_refused(self) -> None:
        """``[0, 1, 3, 4, 10, 11, 12, 13]``: ``knots[3]`` is 4, and ``knots[0] + 8`` is 8."""
        head = "a periodic space needs knots[i + 3] = knots[i] + 8.0 (the period in knots and "
        pair = "but knots[3] = 4.0 and knots[0] + 8.0 = 8.0 differ by "
        with pytest.raises(ValueError, match=re.escape(head)) as info:
            _periodic([0.0, 1.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0], 2)
        assert pair in str(info.value)

    def test_the_seam_repeated_unequally_is_refused(self) -> None:
        """Seam 0 once and seam 1 twice: the ghost knots are not images of the domain knots."""
        pair = "but knots[3] = 0.3 and knots[0] + 1.0 = 0.8 differ by "
        with pytest.raises(ValueError, match=re.escape(pair)):
            BsplineSpace1D(
                np.array([-0.2, -0.1, 0.0, 0.3, 0.6, 1.0, 1.0, 1.1, 1.2]), 2, True, False
            )

    def test_the_same_vector_is_a_space_when_not_periodic(self) -> None:
        """The refusal is of ``periodic=True``, not of the knots."""
        knots = np.array([0.0, 1.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0])
        assert BsplineSpace1D(knots, 2, False, False).num_basis == 5


class TestUniformPeriodicLayouts:
    """Every layout of ``create_uniform_periodic_knots`` is a space of the closed-form size."""

    @pytest.mark.parametrize("domain", [(0.0, 1.0), (-1.3, 2.9)])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_every_layout_constructs(
        self, domain: tuple[float, float], dtype: type[np.floating]
    ) -> None:
        """Degrees 0 to 4, every continuity, 1 to 6 intervals: ``n * (degree - continuity)``."""
        typed = (dtype(domain[0]), dtype(domain[1]))
        for degree in range(5):
            for continuity in range(-1 if degree == 0 else 0, degree):
                for n in range(1, 7):
                    knots = create_uniform_periodic_knots(n, degree, continuity, typed, dtype)
                    expected = n * (degree - continuity)
                    if expected < degree + 1:
                        with pytest.raises(ValueError, match="Not enough knots"):
                            BsplineSpace1D(knots, degree, True)
                        continue
                    space = BsplineSpace1D(knots, degree, True)
                    assert space.num_basis == expected, (degree, continuity, n)

    def test_the_knot_tolerance_decides_not_equality(self) -> None:
        """A ghost knot moved by half the tolerance still images its partner; by twice, not."""
        exact = create_uniform_periodic_knots(4, 2, 1, (0.0, 4.0))
        tol = BsplineSpace1D(exact, 2, True, False).tolerance
        for i in (0, 1, len(exact) - 1):
            within = exact.copy()
            within[i] += 0.5 * tol
            assert BsplineSpace1D(within, 2, True, False).num_basis == 4
            beyond = exact.copy()
            beyond[i] += 2.0 * tol
            with pytest.raises(ValueError, match="a periodic space needs knots"):
                BsplineSpace1D(beyond, 2, True, False)
