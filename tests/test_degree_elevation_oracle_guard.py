"""The exact oracle of the elevation accuracy tests is the elevation, and its guard blames rightly.

The oracle (:func:`tests.oracles.degree_elevation_exact.elevate`) is held to be the elevation on
every family the accuracy tests stand on, and shown not to be on vectors of the region its docstring
records; ``_check_against_exact`` names the oracle, not the kernel, as the fault when the oracle is
wrong, and the kernel when the kernel is.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Final

import numpy as np
import pytest

from pantr.bspline import Bspline
from tests._degree_elevation_support import (
    FAMILIES,
    MIXED_DEGREES,
    MIXED_FAMILIES,
    _check_against_exact,
    _curve,
    _exact_inputs,
    _family,
)
from tests.oracles.degree_elevation_exact import curve_defect, elevate

ORACLE_CASES: Final = [(f, p) for f in FAMILIES for p in (1, 2, 3, 5, 8, 13, 21)] + [
    (f, p) for f in MIXED_FAMILIES for p in MIXED_DEGREES
]
"""``(family, degree)`` at which the exact oracle is held to be the elevation."""


PERTURBATION: Final = Fraction(1, 2**30)
"""The error, in units of ``M``, put into a row on purpose to test the oracle guard.

Far above ``gamma_K`` for the degree used (``K = 20`` at degree 3, so about ``2e-15``), so the
disagreement is beyond the bound.
"""


@pytest.mark.parametrize(("family", "degree"), ORACLE_CASES)
def test_the_exact_oracle_is_the_elevation(family: str, degree: int) -> None:
    """The oracle's elevated curve equals the original, both evaluated exactly off the knots.

    An equality in exact rationals, not a tolerance. It is what lets a family stand on the oracle,
    the mixed ones above all, which sit near the region where the oracle is not the elevation.
    Costs one exact evaluation per knot interval and curve, beside the oracle's own run.

    Args:
        family (str): The knot family.
        degree (int): The degree.
    """
    curve = _curve(degree, _family(family, degree, np.float64), np.float64)
    knots, rows = _exact_inputs(curve)
    want_knots, want = elevate(knots, degree, rows, 1)

    assert curve_defect(knots, rows, want_knots, want) == 0


@pytest.mark.parametrize(
    ("degree", "m1", "m2"), [(10, 1, 3), (11, 1, 4), (12, 1, 5), (14, 2, 5), (20, 3, 9)]
)
def test_the_oracle_is_not_the_elevation_where_its_docstring_says(
    degree: int, m1: int, m2: int
) -> None:
    """``curve_defect`` sees a real wrong oracle, not only a perturbed row.

    Interior knots ``0.25^m1, 0.5^m2``: vectors of the region the oracle's docstring records
    (``tests/oracles/degree_elevation_exact.py``). A family placed there would test round-off
    against a wrong value. If the oracle is ever repaired this fails, and that docstring and the
    mixed families (``tests/_degree_elevation_support.py``) are to be revisited.

    Args:
        degree (int): The degree.
        m1 (int): The multiplicity of the knot at 0.25.
        m2 (int): The multiplicity of the knot at 0.5.
    """
    knots = np.array([0.0] * (degree + 1) + [0.25] * m1 + [0.5] * m2 + [1.0] * (degree + 1))
    exact_knots, rows = _exact_inputs(_curve(degree, knots, np.float64))
    want_knots, want = elevate(exact_knots, degree, rows, 1)

    assert curve_defect(exact_knots, rows, want_knots, want) != 0


def test_an_oracle_that_is_not_the_elevation_is_named_as_the_fault() -> None:
    """An oracle row perturbed on purpose is reported as the oracle's fault, not the kernel's.

    Catches the check that, on a disagreement, blames the kernel for an error that is the
    oracle's: the failure that has a maintainer change a correct kernel to match a wrong oracle.
    """
    degree = 3
    curve = _curve(degree, _family("uniform", degree, np.float64), np.float64)

    def perturbed(
        knots: Sequence[Fraction],
        degree: int,
        rows: Sequence[Sequence[Fraction]],
        increment: int,
    ) -> tuple[list[Fraction], list[list[Fraction]]]:
        new_knots, new_rows = elevate(knots, degree, rows, increment)
        new_rows[3] = [v + PERTURBATION for v in new_rows[3]]
        return new_knots, new_rows

    with pytest.raises(AssertionError, match="the oracle is not the elevation"):
        _check_against_exact(curve, 1, np.float64, oracle=perturbed)


def test_a_kernel_error_is_not_blamed_on_a_correct_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
    """A kernel result perturbed on purpose is reported as the kernel's, with the oracle correct.

    The other half of the guard: it must not hand every failure to the oracle. The kernel is what
    is replaced, at the boundary of the check; the oracle is the real one.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces ``Bspline.elevate_degree`` for the test.
    """
    degree = 3
    curve = _curve(degree, _family("uniform", degree, np.float64), np.float64)
    real = Bspline.elevate_degree

    def perturbed(self: Bspline, degree_increments: int | Sequence[int]) -> Bspline:
        elevated = real(self, degree_increments)
        ctrl = np.array(elevated.control_points)
        ctrl[3] += float(PERTURBATION)
        return Bspline(elevated.space, ctrl)

    monkeypatch.setattr(Bspline, "elevate_degree", perturbed)

    with pytest.raises(AssertionError, match="exceeds the derived") as caught:
        _check_against_exact(curve, 1, np.float64)
    assert "oracle" not in str(caught.value)
