"""Exact-rational degree elevation of a clamped 1D B-spline: an oracle sharing nothing with pantr.

The algorithm is Piegl and Tiller's degree elevation (*The NURBS Book*, 2nd ed., algorithm A5.9):
decompose the spline into Bézier segments by knot insertion, elevate each segment with the Bézier
degree-elevation coefficients, and remove the inserted knots again. It is run in
:class:`fractions.Fraction` arithmetic, where every step is exact, so its result is the exact
elevation ``R c`` of the stored control points over the stored knots. pantr computes the elevation
by another route (averages of blossom values, ``include/pantr/bspline/degree.hpp``), so the two
share no formula beyond the definition of the elevated space.

Two amendments, both needed for vectors the library accepts: the segment walk runs while
``b <= m`` rather than ``b < m``, so that a degree-0 vector, whose closing run is a single knot,
still yields its last segment; and a segment after an interior knot of multiplicity
``degree + 1`` contributes from its own first coefficient, since the two segments share no control
point there.

Not exact on every vector: at degree 10, interior knots of multiplicities 1 and 3 (``0^11, 0.25,
0.5^3, 1^11``) give an elevated curve that differs from the original in exact arithmetic, by about
1e-2. The cause is not traced. The accuracy tests use it only on families where it agrees with the
kernel within the derived bound, so a fault in it shows as a failure there, never as a pass.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from math import comb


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


__all__ = ["elevate"]
