"""A knot class of more than ``degree + 1`` knots is refused, wherever it lies.

``BsplineSpace1D`` used to refuse such a class only at the last knot of the whole
vector. ``[0, 0, 0, 1, 2, 3, 3, 3, 3]`` at degree 2 built a space whose basis sums to
``0`` at the right endpoint, and whose derivatives there raised ``ZeroDivisionError``.

The same excess at the first knot, in the interior, or at the domain's end followed by
an external knot was accepted (issue #60). The values were right, but the space held an
identically zero basis function that counted in ``num_basis`` and needed a control point,
and almost every later operation refused that space, each with its own message:
``insert_knots`` and ``restrict`` on the maximum multiplicity, the degree routines on a
knot that "may repeat at most degree + 1", quasi-interpolation on a function with no knot
interval, and ``reverse`` of a start excess on the last knot, about a space the caller
never built. Refusing every such class at construction, with one message naming the knot
and its count, gives the caller one diagnosis at the point where the vector is supplied.

A class is counted as the space groups knots (within its tolerance), so an excess hidden
by an unsnapped knot a sub-tolerance step away is refused too. Two neighbouring cases
stay legal:

- a class of exactly ``degree + 1``, at an end or in the interior, the ordinary way to
  clamp a vector or lower continuity to ``C^-1``;
- **degree 0** at any multiplicity, whose recurrence has no denominator.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D

_TOO_MANY = re.compile(r"repeats \d+ times at degree \d+: a knot may repeat at most degree \+ 1")
"""Match the refusal without pinning the whole message."""


def test_an_excess_at_the_last_knot_is_refused() -> None:
    with pytest.raises(ValueError, match=_TOO_MANY) as excinfo:
        BsplineSpace1D(np.array([0.0, 0, 0, 1, 2, 3, 3, 3, 3]), 2)

    # The caller has to be able to act without opening our source: the knot, its count
    # and the ceiling are what they compare their own vector against.
    assert str(excinfo.value).startswith("the knot 3.0 repeats 4 times"), str(excinfo.value)
    assert "at most degree + 1 = 3 times" in str(excinfo.value), str(excinfo.value)


def test_a_periodic_space_is_refused_on_the_same_evidence() -> None:
    # Not an exemption: the partition of unity fails at the right endpoint there
    # exactly as it does on a clamped space.
    with pytest.raises(ValueError, match=_TOO_MANY):
        BsplineSpace1D(np.array([0.0, 0, 0, 1, 2, 3, 3, 3, 3]), 2, periodic=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_the_ceiling_is_degree_plus_one_at_every_degree_and_dtype(
    degree: int, dtype: type[Any]
) -> None:
    interior = np.arange(1.0, 5.0)
    at_the_ceiling = np.concatenate(
        [np.zeros(degree + 1), interior, np.full(degree + 1, 5.0)]
    ).astype(dtype)
    one_too_many = np.concatenate([at_the_ceiling, np.array([5.0], dtype=dtype)])

    assert BsplineSpace1D(at_the_ceiling, degree).num_basis == len(at_the_ceiling) - degree - 1
    with pytest.raises(ValueError, match=_TOO_MANY):
        BsplineSpace1D(one_too_many, degree)


@pytest.mark.parametrize("multiplicity", [1, 2, 3, 4])
def test_degree_zero_is_not_subject_to_the_rule(multiplicity: int) -> None:
    # Measured before the rule existed: at degree 0 the basis sums to one everywhere
    # and the derivatives are clean at every multiplicity tried.
    # The recurrence has no denominator, so the failure the rule guards cannot occur
    # and a ceiling here would refuse spaces that compute correctly.
    knots = np.concatenate([np.zeros(1), np.full(multiplicity, 1.0)])
    space = BsplineSpace1D(knots, 0)

    assert space.num_basis == len(knots) - 1
    basis, _ = space.tabulate_basis(np.array([0.0, 0.5, 1.0]))
    # Exact, and legitimately so: a degree-0 basis function is an indicator, so the
    # sum is a single stored 1.0 rather than the result of any arithmetic.
    np.testing.assert_array_equal(np.asarray(basis).sum(axis=-1), 1.0)


def test_an_excess_at_the_first_knot_is_refused() -> None:
    # Issue #60. It used to construct, with one identically zero basis function, and
    # `reverse` then refused it as an excess at the last knot.
    with pytest.raises(ValueError, match="^the knot 0.0 repeats 4 times at degree 2: "):
        BsplineSpace1D(np.array([0.0, 0, 0, 0, 1, 2, 3, 3, 3]), 2)


@pytest.mark.parametrize("snap_knots", [True, False])
def test_an_excess_hidden_by_a_sub_tolerance_step_is_refused(snap_knots: bool) -> None:
    # The tolerance of this vector is 8 eps 3 = 5.3e-15, so 1e-15 is in the class of 0:
    # four knots at degree 2, counted as the space counts them, snapped or not.
    knots = np.array([0.0, 0, 0, 1e-15, 1, 2, 3, 3, 3])
    with pytest.raises(ValueError, match="^the knot 0.0 repeats 4 times at degree 2: "):
        BsplineSpace1D(knots, 2, snap_knots=snap_knots)


def test_an_interior_knot_of_high_multiplicity_stays_legal() -> None:
    # The rule must not widen into the interior: this is how continuity is lowered,
    # and the space it builds is correct.
    space = BsplineSpace1D(np.array([0.0, 0, 0, 1, 1, 1, 2, 3, 3, 3]), 2)

    assert space.num_basis == 7
    basis, _ = space.tabulate_basis(np.array([0.0, 0.5, 1.0, 2.5, 3.0]))
    partition = (space.degree + 2) * float(np.finfo(np.float64).eps)
    np.testing.assert_allclose(np.asarray(basis).sum(axis=-1), 1.0, rtol=0.0, atol=partition)


def test_a_vector_that_fails_two_rules_is_told_about_the_interval_first() -> None:
    # The order is the content of the decision: a mesh with no interval at all is
    # the more useful diagnosis, so this check runs after that one and never
    # shadows it.
    with pytest.raises(ValueError, match="spans no interval"):
        BsplineSpace1D(np.zeros(8), 2)


_CEILING = "a knot may repeat at most degree + 1 = 3 times."


@pytest.mark.parametrize(
    ("knots", "message"),
    [
        ([0, 0, 0, 0, 0.5, 1, 1, 1], "the knot 0.0 repeats 4 times at degree 2: "),
        ([0, 0, 0, 0.5, 0.5, 0.5, 0.5, 1, 1, 1], "the knot 0.5 repeats 4 times at degree 2: "),
        ([0, 0, 0, 0.5, 1, 1, 1, 1], "the knot 1.0 repeats 4 times at degree 2: "),
        ([0, 0, 0, 0.5, 1, 1, 1, 1, 1.5], "the knot 1.0 repeats 4 times at degree 2: "),
    ],
    ids=["start", "interior", "end", "end-with-external-knot"],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_an_excess_class_is_refused_with_one_message_wherever_it_lies(
    knots: list[float], message: str, dtype: type[Any]
) -> None:
    # Issue #60: a start or interior excess used to construct a space with an
    # identically zero basis function, which most later operations then refused, each
    # with its own message. All four positions now get the same one, at construction.
    with pytest.raises(ValueError, match="^" + re.escape(message + _CEILING) + "$"):
        BsplineSpace1D(np.array(knots, dtype=dtype), 2)


def test_a_float32_excess_is_named_as_the_float32_knot() -> None:
    knots = np.array([0, 0, 0, 0.1, 0.1, 0.1, 0.1, 1, 1, 1], dtype=np.float32)
    with pytest.raises(ValueError, match="^the knot 0\\.1 repeats 4 times at degree 2: "):
        BsplineSpace1D(knots, 2)


@pytest.mark.parametrize(
    ("knots", "periodic", "message"),
    [
        ([-1, -1, -1, -1, 0, 1, 2, 3, 4, 5], False, "the knot -1.0 repeats 4 times at degree 2: "),
        (
            [-0.5, -0.2, 0, 0.5, 0.5, 0.5, 0.5, 0.8, 1, 1.5, 1.5],
            True,
            "the knot 0.5 repeats 4 times",
        ),
    ],
    ids=["class-wholly-before-the-domain", "periodic-interior"],
)
def test_an_excess_outside_the_domain_or_on_a_periodic_space_is_refused(
    knots: list[float], periodic: bool, message: str
) -> None:
    # One rule for every class: one wholly among the external knots, and an interior one
    # of a periodic space, which the last-knot rule never read.
    with pytest.raises(ValueError, match="^" + re.escape(message)):
        BsplineSpace1D(np.array(knots, dtype=np.float64), 2, periodic=periodic)


def test_a_degree_1_derivative_keeps_its_degree_0_double_knot() -> None:
    # The derivative of a degree-1 spline with a double interior knot is degree 0, which is not
    # limited: the double knot stays, and no copy is dropped.
    space = BsplineSpace1D(np.array([0.0, 0, 0.5, 0.5, 1, 1]), 1)
    f = Bspline(BsplineSpace([space]), np.array([[0.0], [1.0], [3.0], [4.0]]))
    np.testing.assert_array_equal(f.derivative().space.spaces[0].knots, [0.0, 0.5, 0.5, 1.0])
