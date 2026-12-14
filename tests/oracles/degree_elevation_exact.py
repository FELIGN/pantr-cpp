"""Exact-rational degree elevation of a clamped 1D B-spline: an oracle sharing nothing with pantr.

The algorithm is Piegl and Tiller's degree elevation (*The NURBS Book*, 2nd ed., algorithm A5.9):
decompose the spline into Bézier segments by knot insertion, elevate each segment with the Bézier
degree-elevation coefficients, and remove the inserted knots again. It is run in
:class:`fractions.Fraction` arithmetic, where every step is exact, so its result is the exact
elevation ``R c`` of the stored control points over the stored knots, wherever the algorithm is
right. pantr computes the elevation by another route (averages of blossom values,
``include/pantr/bspline/degree.hpp``), so the two share no formula beyond the definition of the
elevated space.

Two amendments, both needed for vectors the library accepts: the segment walk runs while
``b <= m`` rather than ``b < m``, so that a degree-0 vector, whose closing run is a single knot,
still yields its last segment; and a segment after an interior knot of multiplicity
``degree + 1`` contributes from its own first coefficient, since the two segments share no control
point there.

Known wrong region (measured; the cause is not traced). On a vector with interior knots
``0.25^m1, 0.5^m2`` on ``[0, 1]`` and clamped ends, the oracle's elevated curve differs from the
original in exact arithmetic, which a correct elevation never does. :func:`curve_defect` measures
that difference, at one point per knot interval, on one random net per vector. What it found:

- every ``(m1, m2)`` with ``1 <= m1, m2 <= p + 1`` at each degree ``p`` from 2 to 12: none differs
  at degrees 2 to 9 (380 vectors); at 10, 11 and 12 the ones that differ are ``(10, 1, 3)``,
  ``(11, 1, 3..4)`` and ``(12, 1, 3..5)``, each a simple knot followed by one of multiplicity 3 or
  more;
- degree 14: ``m1 = 1`` with ``m2 = 3..7``, ``m1 = 2`` with ``m2 = 4..5``, none for ``m1 = 3``;
- degree 20: ``m1 = 1`` with ``m2 = 3..13``, ``m1 = 2`` with ``m2 = 4..11``, ``m1 = 3`` with
  ``m2 = 5..9``;
- degrees 13 to 30 with ``m1`` in ``{2, 3, 4, 5, p // 2, p}`` and every ``m2``: each vector that
  differs has ``m2 >= m1 + 2``, none has ``m2 = m1 +- 1``, none has ``m1 = p // 2`` or ``p``;
- an earlier, wider scan over patterns of more distinct knots is reported to have found no
  difference at degrees 2 to 8 (1533 patterns) and 9 (84 patterns); it was not re-run.

Nothing is claimed beyond what was run: not three or more distinct interior knots above degree 9,
nor the vectors above degree 12 that are not listed. The difference is of the order of 1e-3 to
3e-2 times the largest control point on these nets; an exact solve for the true elevation, outside
this suite, put the oracle's result 4.2e-2 times that away at ``(10, 1, 3)``. The oracle is the
same algorithm as the kernel that elevation replaced, and there it gives the same wrong curve, so
it can never give that region a regression test: a kernel that agreed with it there would be
wrong. The accuracy tests use the oracle only on knot families where it is the elevation, and on
every disagreement they check that first, so a fault in it shows as a failure, never as a pass.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from itertools import pairwise
from math import comb

from tests.oracles.bspline_exact import ExactBasis


def _bezier_elevation_table(degree: int, increment: int) -> list[list[Fraction]]:
    """Get the Bézier degree-elevation coefficients ``C(p, j) C(t, i - j) / C(p + t, i)``.

    Args:
        degree (int): The degree ``p`` of the segment.
        increment (int): The increment ``t``.

    Returns:
        list[list[Fraction]]: ``table[j][i]``, for ``j`` in ``[0, p]`` and ``i`` in ``[0, p + t]``.
    """
    ph = degree + increment
    table = [[Fraction(0)] * (ph + 1) for _ in range(degree + 1)]
    for i in range(ph + 1):
        for j in range(max(0, i - increment), min(degree, i) + 1):
            table[j][i] = Fraction(comb(degree, j) * comb(increment, i - j), comb(ph, i))
    return table


def elevate(  # noqa: PLR0912, PLR0915 (one published algorithm, kept in its own shape)
    knots: Sequence[Fraction],
    degree: int,
    ctrl: Sequence[Sequence[Fraction]],
    increment: int,
) -> tuple[list[Fraction], list[list[Fraction]]]:
    """Elevate the degree of a clamped 1D B-spline exactly (Piegl and Tiller A5.9).

    Args:
        knots (Sequence[Fraction]): A clamped knot vector, ``len(ctrl) + degree + 1`` entries, no
            knot repeated more than ``degree + 1`` times.
        degree (int): The degree ``p``.
        ctrl (Sequence[Sequence[Fraction]]): The control points, one row per point.
        increment (int): The degrees to add, at least 1.

    Returns:
        tuple[list[Fraction], list[list[Fraction]]]: The elevated knot vector and control points.
    """
    d, t = degree, increment
    cols = len(ctrl[0])
    n = len(ctrl) - 1
    ph = d + t
    m = n + d + 1
    bez = _bezier_elevation_table(d, t)

    def zero() -> list[Fraction]:
        return [Fraction(0)] * cols

    def blend(w: Fraction, a: Sequence[Fraction], b: Sequence[Fraction]) -> list[Fraction]:
        return [w * x + (1 - w) * y for x, y in zip(a, b, strict=True)]

    new_knots: list[Fraction] = [knots[0]] * (ph + 1)
    new_ctrl: list[list[Fraction]] = [list(ctrl[0])]
    bpts = [list(ctrl[i]) for i in range(d + 1)]
    nextbpts = [zero() for _ in range(d + 1)]
    ebpts = [zero() for _ in range(ph + 1)]
    r = -1
    a = d
    b = d + 1
    ua = knots[0]
    while b <= m:
        i = b
        while b < m and knots[b] == knots[b + 1]:
            b += 1
        mul = b - i + 1
        ub = knots[b]
        oldr = r
        r = d - mul
        if oldr > 0:
            lbz = (oldr + 2) // 2
        elif oldr < 0 and a != d:
            lbz = 0
        else:
            lbz = 1
        rbz = ph - (r + 1) // 2 if r > 0 else ph
        # Insert ub r times: bpts becomes the Bézier form of the segment [ua, ub].
        if r > 0:
            alfs = [(ub - ua) / (knots[a + q] - ua) for q in range(mul + 1, d + 1)]
            for j in range(1, r + 1):
                s = mul + j
                for q in range(d, s - 1, -1):
                    bpts[q] = blend(alfs[q - s], bpts[q], bpts[q - 1])
                nextbpts[r - j] = list(bpts[d])
        # Elevate the Bézier segment.
        for k in range(lbz, ph + 1):
            acc = zero()
            for j in range(max(0, k - t), min(d, k) + 1):
                acc = [x + bez[j][k] * y for x, y in zip(acc, bpts[j], strict=True)]
            ebpts[k] = acc
        # Remove the knot ua oldr times.
        if oldr > 1:
            first = len(new_knots) - 2
            last = len(new_knots)
            kind = len(new_knots)
            den = ub - ua
            bet = (ub - new_knots[kind - 1]) / den
            for tr in range(1, oldr):
                ii, jj = first, last
                kj = jj - kind + 1
                while jj - ii > tr:
                    if ii < len(new_ctrl):
                        alf = (ub - new_knots[ii]) / (ua - new_knots[ii])
                        new_ctrl[ii] = blend(alf, new_ctrl[ii], new_ctrl[ii - 1])
                    if jj >= lbz:
                        if jj - tr <= kind - ph + oldr:
                            gam = (ub - new_knots[jj - tr]) / den
                            ebpts[kj] = blend(gam, ebpts[kj], ebpts[kj + 1])
                        else:
                            ebpts[kj] = blend(bet, ebpts[kj], ebpts[kj + 1])
                    ii += 1
                    jj -= 1
                    kj -= 1
                first -= 1
                last += 1
        if a != d:
            new_knots.extend([ua] * (ph - oldr))
        new_ctrl.extend(list(ebpts[j]) for j in range(lbz, rbz + 1))
        if b < m:
            for j in range(r):
                bpts[j] = list(nextbpts[j])
            for j in range(max(r, 0), d + 1):
                bpts[j] = list(ctrl[b - d + j])
            a = b
            b += 1
            ua = ub
        else:
            new_knots.extend([ub] * (ph + 1))
            break
    return new_knots, new_ctrl


SAMPLE_FRACTION = Fraction(3, 8)
"""Where in each knot interval :func:`curve_defect` samples, as a fraction of its length.

Not ``1/2``: a defect symmetric about the middle of an interval would vanish there.
"""


def _exact_float(value: Fraction) -> float:
    """Get a fraction that is a double as that double.

    Args:
        value (Fraction): A value that is exactly a ``float``.

    Returns:
        float: The double.

    Raises:
        ValueError: If ``value`` is not exactly a double.
    """
    result = float(value)
    if Fraction(result) != value:
        raise ValueError(f"{value} is not a double")
    return result


def _evaluate(
    knots: Sequence[float], degree: int, ctrl: Sequence[Sequence[Fraction]], x: float
) -> list[Fraction]:
    """Evaluate a spline at ``x`` in exact arithmetic, from the Cox-de Boor definition.

    Args:
        knots (Sequence[float]): The knot vector.
        degree (int): The degree.
        ctrl (Sequence[Sequence[Fraction]]): The control points, one row per point.
        x (float): The point, inside the domain.

    Returns:
        list[Fraction]: One value per coordinate.
    """
    basis = ExactBasis(knots, degree, x)
    first = basis.span - degree
    weights = basis.local()
    return [
        sum((w * ctrl[first + j][c] for j, w in enumerate(weights)), start=Fraction(0))
        for c in range(len(ctrl[0]))
    ]


def curve_defect(
    knots: Sequence[Fraction],
    ctrl: Sequence[Sequence[Fraction]],
    new_knots: Sequence[Fraction],
    new_ctrl: Sequence[Sequence[Fraction]],
) -> Fraction:
    """Get how far a claimed elevation is from the spline it elevates, exactly.

    Both splines are evaluated, in exact arithmetic from the Cox-de Boor definition, at one point
    strictly inside each nonempty interval of ``knots`` (at ``SAMPLE_FRACTION`` of its length,
    rounded to a double); the result is the largest absolute difference of a coordinate. An
    elevation is the same curve, so the result is zero for the exact elevation: it is not a
    tolerance question, and any other value means ``new_ctrl`` is not the elevation of ``ctrl``.
    A few points per interval cannot prove two polynomials equal, but a defect of the size the
    known wrong region shows moves the curve over the whole interval.

    The degrees are read from the vectors: ``len(knots) - len(ctrl) - 1`` and the same for the
    new ones.

    Args:
        knots (Sequence[Fraction]): The original clamped knot vector, every knot a double.
        ctrl (Sequence[Sequence[Fraction]]): The original control points, one row per point.
        new_knots (Sequence[Fraction]): The elevated knot vector, every knot a double.
        new_ctrl (Sequence[Sequence[Fraction]]): The elevated control points.

    Returns:
        Fraction: The largest difference between the two curves at the sample points.

    Raises:
        ValueError: If a knot is not a double, or an interval is too short to hold a double strictly
            inside it.
    """
    degree = len(knots) - len(ctrl) - 1
    new_degree = len(new_knots) - len(new_ctrl) - 1
    old = [_exact_float(k) for k in knots]
    new = [_exact_float(k) for k in new_knots]
    breaks = sorted(set(knots))
    worst = Fraction(0)
    for left, right in pairwise(breaks):
        x = _exact_float(Fraction(float(left + (right - left) * SAMPLE_FRACTION)))
        if not left < Fraction(x) < right:
            raise ValueError(f"no double lies strictly inside [{float(left)}, {float(right)}]")
        for a, b in zip(
            _evaluate(old, degree, ctrl, x), _evaluate(new, new_degree, new_ctrl, x), strict=True
        ):
            worst = max(worst, abs(a - b))
    return worst


__all__ = ["curve_defect", "elevate"]
