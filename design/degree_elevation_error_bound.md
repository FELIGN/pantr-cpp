# The rounding error of B-spline degree elevation

The derivation of the bound that `elevate_degree_1d` (`include/pantr/bspline/degree.hpp`) documents
and the tests hold it to: `tests/test_degree_elevation_accuracy.py` against an exact elevation, per
knot family; `tests/test_degree_elevation_range.py` at the ends of the floating-point range;
`elevation_error_bound` in `cpp/tests/bspline_test_support.hpp` for the C++ suite.

## The bound

`u = 2**-53`, the unit roundoff of the working precision, `double` for both storage types;
`gamma_k = k u / (1 - k u)` (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
Lemma 3.1 and Lemma 3.3). For an increment of 1 from degree `p`, each new control point is
`sum_v r_v F_v / (p + 1)`, with integer weights `r_v` summing to `p + 1`, each `F_v` a blossom value
of one polynomial piece. `F_v` comes from the piece's `p + 1` control points by at most `p` knot
insertions, each replacing a value by `beta a + alpha b` with `alpha = (x - w0) / (w1 - w0)` and
`beta = (w1 - x) / (w1 - w0)` both in `[0, 1]` and summing to 1 in exact arithmetic. The kernel
shares insertions among the `F_v` (`SharedRefinements`, `include/pantr/bspline/degree.hpp`): a
window that has received the insertions several `F_v` have in common is copied, and each copy goes
on with its own. A copy is exact, so the operations that produce one `F_v` are those of one sequence
of at most `p` insertions applied to the piece's control points, in the order the sharing gives; the
steps below hold for any such sequence. They use only that each insertion combines two current
values with weights computed from stored knots, and that every value in the window, in exact
arithmetic, is a convex combination of the piece's control points. The second holds because every
knot the kernel inserts lies in `[w[p], w[2p-1])` of the window at its turn, or is the left end
`w[p-1]`, so every insertion's exact weights are convex, whatever the order:

- each weight is two subtractions of stored knots and a division, so carries a factor
  `1 + theta_3`; the two products and the sum add two roundings, so one combination is within
  `gamma_5 (beta |a| + alpha |b|) <= gamma_5 max(|a|, |b|)` of `beta a + alpha b` computed from the
  same, possibly perturbed, `a` and `b`;
- the exact weights are convex, so an error `eps` in the inputs passes through as at most `eps`,
  and with `M` the largest magnitude of the coordinate among the input control points `s`
  insertions leave `eps_s <= (1 + gamma_5) eps_{s-1} + gamma_5 M`, that is
  `eps_s <= ((1 + gamma_5)**s - 1) M <= gamma_{5s} M <= gamma_{5p} M`;
- the weighted sum of at most `p + 1` terms and the division by `p + 1` cost each term at most
  `p + 2` roundings, so the new control point is within
  `((1 + gamma_{5p}) (1 + gamma_{p+2}) - 1) M <= gamma_{6p+2} M` of the exact one.

So `c(p) eps = gamma_{6p+2}` with `eps = 2 u`: `c(p) = (3p + 1) / (1 - (6p + 2) u)`, linear in `p`
up to a factor within `1e-13` of 1. An increment `t` is `t` passes, the exact operator of each
nonnegative with unit row sums, so the errors add up to `gamma_K`,
`K = sum_{k<t} (6 (p + k) + 2) = 6 p t + 3 t**2 - t`. `float32` storage rounds the result `c` once
more, to nearest with `u32 = 2**-24`: `|fl(c) - c| <= u32 |c| + 2**-150` (the second term for a
subnormal result), `|c - w| <= gamma_K M` and `|c| <= |w| + gamma_K M`, so a coefficient of exact
value `w` is within `gamma_K M (1 + u32) + u32 |w| + 2**-150`.

`M` is per coordinate, so the nets of rank 3 in the tests scale their columns apart. Scaling the
knots by a power of 2 changes no weight, so the bound holds at every such scale, as it must;
shifting them changes the weights' rounding, and a shifted family holds the bound too.

## Where the rounding model holds

The rounding model `fl(x op y) = (x op y)(1 + delta)` holds for results in the normal range. The
weights `r_v` sum to `p + 1`, so the weighted sum would reach `(p + 1) M`; the kernel multiplies
each `F_v` by `2**-k`, with `2**k >= p + 1` (`2**k >= p + t` at the last step of an increment `t`),
before weighting and divides the sum by `(p + 1) 2**-k`. Both are exact for normal values (a power
of 2, and an integer times one), so the count of roundings above is unchanged, and the sum stays
within `M`: no `M` overflows it where `(1 + gamma_K) M` is representable. At the other end the
scaled values leave the normal range for `M` below `2**(k - 1022)`, where the bound is not claimed.
Products can underflow above that too; with gradual underflow a product that does is still rounded
to the nearest subnormal, and the tests hold the bound at `M = 2**(k - 1022)` itself, but that it
holds there for every input is observed, not derived. Under flush-to-zero or denormals-are-zero
such a product becomes zero instead, and the bound fails at small `M`: gradual underflow is a
hypothesis of the bound, which nothing checks. The relation `elevate(2**s c) == 2**s elevate(c)`,
exact while every intermediate is normal, is tested bit for bit at the top of the range and at a
bottom derived from the knot gaps.

## Several directions

A tensor-product spline is elevated one direction at a time. With `a = gamma_K` for a direction,
the error after it is `E' = E + a (M + E)`, since the control points it starts from are within
`M + E` in magnitude; from `E = 0`, two directions give `((1 + gamma_K1) (1 + gamma_K2) - 1) M`. A `float32`
result takes `a = gamma_K (1 + u32) + u32` and adds `2**-150` per direction, the rounding of
each direction's result to storage.
The elevated basis is a partition of unity with nonnegative functions, so the same quantity bounds
the exact difference between the curve of the computed control points and the original curve, at
every point.
