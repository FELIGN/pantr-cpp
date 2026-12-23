# The rounding error of B-spline degree elevation

The derivation of the bound that `elevate_degree_1d` (`include/pantr/bspline/degree.hpp`) documents
and the tests hold it to: `tests/test_degree_elevation_accuracy.py` against an exact elevation, per
knot family; `tests/test_degree_elevation_range.py` at the ends of the floating-point range;
`elevation_error_bound` in `cpp/tests/bspline_test_support.hpp` for the C++ suite. A periodic
direction has its own bound ("Periodic directions"), which `tests/test_degree_elevation.py` holds it
to, and `cpp/tests/test_bspline_degree.cpp` through `periodic_elevation_error_bound` of the same
support header.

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

## Periodic directions

A periodic direction is elevated through its open form
(`include/pantr/bspline/degree.hpp:1214-1238`): `to_open_1d`, the kernel bounded above,
`to_periodic_1d`. The last one inverts a change of basis by a QR factorization, so its error is
amplified by the conditioning of one small matrix, the *seam block*. The bound below covers the
three together, against the exact elevation of the stored spline.

### Statement

A direction of degree `p >= 1` whose seam knot has multiplicity `m`, `1 <= m <= p`, is raised by
`t >= 1` to degree `P = p + t`. Its seam multiplicity becomes `m + t`, so `g = p + 1 - m`, the
number of ghost knots at each end of the result's vector, does not change. `n` is the number of
periodic functions of the elevated space, `M` the largest magnitude of the coordinate among the
stored control points, `u = 2**-53`, `u_T` the unit roundoff of the storage type (`2**-53` or
`2**-24`), `gamma_k = k u / (1 - k u)`, and `gamma^T_k` the same with `u_T`. `f` is 0 for `double`
and 1 for `float`.

The seam block `A` is `2g` by `g`: the rows `0 .. g-1` and `n .. n+g-1` of the exact matrix that
takes the periodic control points of the elevated space to those of its clamped form, on the columns
`0 .. g-1` (the other rows and columns are the identity's,
`include/pantr/bspline/detail/periodic_projection.hpp:10-20`). `S` is the largest 2-norm of a row of
its pseudoinverse: `S**2 = max_i ((A^T A)^-1)_ii`. Let

```text
a1    = gamma^T_{6p+1+f}                               open conversion
a2    = gamma_K,  K = 6pt + 3t**2 - t                  elevation, double
      = gamma_K (1 + u_T) + u_T                        elevation, float
a     = a1 + a2 + a1 a2                                open control points, elevated
alpha = gamma^T_{5P+f}                                 entries of the seam block
q     = g (15g + 55) / 2                               QR of the seam block
d     = S sqrt(2) g (alpha + gamma_{q+g+1} (1 + alpha))
B0    = S sqrt(2g) (a + alpha + gamma_q (1 + a) + sqrt(g) gamma_{q+g+1} (1 + alpha)) / (1 - d)
B     = B0  (double),   B0 (1 + u_T) + u_T  (float)
```

**Theorem (floating point; proved below).** Under the hypotheses below, if the elevation returns,
every coordinate of every computed periodic control point is within `B M` of the exact one, and the
curve of the computed control points is within `B M` of the original curve, coordinate by
coordinate, at every point.

- **Periodic knots.** The stored knots of the space and of the result repeat exactly:
  `k_{i+N} = k_i + L` for every `i`, `N` the number of periodic functions and `L` the exact length
  of the domain. Required: otherwise the ghost knots define another spline than the domain's knots
  do, and the difference is not rounding (`periodic_knot_allowance` in
  `include/pantr/bspline/periodic.hpp` bounds the gap it opens between the two end values).
- **Separated knots.** Distinct knots are farther apart than the space's tolerance. Required: the
  result takes each class of knots at its first knot (`periodic_knots_from_open`).
- **Range.** In every operation of the three steps the operands are zero or normal, and a result
  that is not exactly zero is finite and larger in magnitude than the smallest normal number of its
  type. Required by the rounding model, as above.
- **Arithmetic.** Each operation is evaluated in its declared type and rounded to nearest, without
  reassociation; an `a b + c` may be contracted, and a division is a division. Eigen runs its own
  kernels, not a BLAS or LAPACK. Required by the counts. The `pantr::pantr` target asks for
  contraction and for no fast-math flag (`CMakeLists.txt:67`), and `include/pantr/config.hpp:18`
  refuses `-ffast-math` and the finite-math modes; component flags such as `-freciprocal-math` go
  undetected.
- **Small seam.** `g <= 47`. Required by the count of step 6: from 48 on, Eigen can apply the
  reflections by blocks (`Eigen/src/Householder/HouseholderSequence.h:332`, Eigen 5.0.1).
- **Small perturbation.** `d < 1`, and `k u < 1` for every `gamma_k` of this section (`k u_T < 1`
  for `gamma^T_k`). Required: the second gives `gamma_k` its meaning, and the first gives the
  computed block full rank.

### Proof

The weight is in steps 5 to 7: that the exact result stays within `M`, and that the open control
points are an exact image of it but for `a M`, is what makes the conditioning enter once, as `S`,
and not squared.

**1. Counting.** Let `I_k = [(1 - v)**k, (1 - v)**-k]`, `v` the roundoff at hand and `k >= 0` real.
By **Range** and **Arithmetic** each operation contributes a factor in `I_1`. Then
`I_j I_k = I_{j+k}`; the reciprocal of a number in `I_k` is in `I_k`; the square root of one is in
`I_{k/2}`; a sum of nonnegative terms, each off by a factor in `I_k`, is off by a factor in `I_k`;
and `I_k` lies within `gamma_k` of 1 for `k >= 1`, by Bernoulli's inequality and `k v < 1` (**Small
perturbation**). Also `gamma_j + gamma_k <= gamma_{j+k}` and
`(1 + gamma_j) (1 + gamma_k) <= 1 + gamma_{j+k}`. A sum of `k` terms, in any order, puts at most
`k - 1` factors on each. Contraction only removes factors.

**2. Rows of a knot insertion.** Both conversions form rows of the Oslo matrix with `oslo_band`
(`include/pantr/bspline/detail/oslo.hpp:114-143`). Take a refinement `tau` of a knot vector `k`,
with `k_j = tau_{r(j)}`, `r` strictly increasing, and a row `i` with `tau_i` in the domain, its
right end excluded: `k_mu <= tau_i < k_{mu+1}`. Level `l` holds entries for the functions `j` in
`[mu-l+1, mu]` and combines them with the weights `(k_{j+l} - tau_{i+l}) / (k_{j+l} - k_j)`, which
moves an entry to `j-1`, and `(tau_{i+l} - k_j) / (k_{j+l} - k_j)`, which keeps it at `j`. The
denominator is positive, as `j <= mu < j+l`. Claim: an entry that is not zero has `r(j+l) >= i+l`.
It holds at `l = 1`, where `j = mu`, since `k_{mu+1} > tau_i`. An entry kept at `j` needs
`r(j+l+1) >= i+l+1`, which holds since `r` increases. One moved to `j-1` needs `r(j+l) >= i+l+1`; if
not, `r(j+l) = i+l`, so `k_{j+l} = tau_{i+l}` and its weight is zero, in floating point too. By the
claim both numerators are nonnegative wherever the entry is not zero, so every entry is a sum of
nonnegative products, and a product is computed as zero only where it is zero (**Range**). A level
puts at most five factors on each: two subtractions, the division, the product (`:127`, `:132-133`)
and the sum (`:137`). For `float` the sum is rounded in `double` and then stored; the factors of the
first rounding, one per level and fewer than `2**28` levels (`elevation_max_degree`,
`include/pantr/bspline/degree.hpp:64`), together lie in one `I_1` of `u_T`. So an entry of a row of
degree `s` is within `gamma^T_{5s+f}` of the exact one, relative to it.

**3. Open conversion.** `to_open_1d` repeats the stored control points over the ghost functions
(`include/pantr/bspline/knot_insertion.hpp:466-474`), inserts the missing copies of both ends in one
pass (`:476-488`) and copies out the rows inside the domain (`:495-505`). `combine_oslo_row`
(`include/pantr/bspline/detail/oslo.hpp:317-345`) adds a product and at most `p` sums to the entry's
factors, `6p + 1 + f` in all. The exact rows are nonnegative with unit sum, so each open control
point is within `a1 M` of the exact one.

**4. Elevation.** The exact open control points are within `M` in magnitude, the computed ones
within `(1 + a1) M`. The kernel (`include/pantr/bspline/degree.hpp:1224-1225`) adds at most
`a2 (1 + a1) M`, by the bound for one open direction, whose term for a subnormal result **Range**
removes; its exact operator, nonnegative with unit row sums, passes the `a1 M` on unamplified. So
the computed clamped control points `b^` are within `a M` of the exact ones, `b`.

**5. The exact result.** Let `x` be the exact periodic control points of the elevated spline, which
exist since elevation keeps the smoothness at every breakpoint, the seam included, where **Periodic
knots** gives it a meaning. Write `|.|` for the max norm of a vector of control points and `|.|_2`
for the 2-norm. Two facts hold.

- `|x| <= M`. By **Periodic knots** the spline extends periodically over any number of periods, on
  knots that repeat and with the stored control points repeated. Extend it until the support of the
  function of `x_j` lies strictly inside, and take the open form there. Its control points are
  convex combinations of the stored ones, and its elevated ones convex combinations of those; `x_j`
  is one of the latter, since its function belongs to both bases and coefficients are unique. So the
  exact operator of a periodic direction, too, is nonnegative with unit row sums.
- `b = A x` on the block's rows, and `b = x` on the rows `g .. n-1`. By **Separated knots** and
  **Periodic knots**, `to_periodic_1d` builds the knots of the elevated space itself
  (`include/pantr/bspline/periodic.hpp:944`), and the clamped vector (`:982-984`) is the one that
  `g` more copies of each end give, less the ghost knots: its row `i` is row `i + g` of that
  insertion, so step 2 applies to it and the exact rows are nonnegative with unit sum. `A` has full
  column rank, since a periodic spline whose clamped form is zero is zero, and its control points
  with it.

On the rows `g .. n-1` the computed `x^` is a copy of `b^`
(`include/pantr/bspline/detail/periodic_projection.hpp:131-135`), within `a M` of `x`. The other `g`
rows solve the least-squares problem of the block (`:152`), for a right-hand side divided by a power
of 2 (`include/pantr/bspline/periodic.hpp:914-920`), which is exact by **Range**. The seam and
residual tests (`:923-942`, `:1014-1037`) refuse or pass, and change no value.

**6. The computed factorization.** By step 2, `periodic_rows`
(`include/pantr/bspline/detail/periodic_projection.hpp:76-104`) gives `A^ = A + D1` with
`|D1| <= alpha A` entry by entry: a row has `P + 1` consecutive columns and `n >= P + 1`
(`include/pantr/bspline/periodic.hpp:956`, `:968`), so no two fold onto one column and the sum at
`periodic_projection.hpp:144` has one term. Consider one reflection of `HouseholderQR`
(`Eigen/src/Householder/Householder.h:65-118`), of length `k`, that takes the column `(c, y)` to
`(beta, 0)`, and let `s = k/2 + 1`:

- `beta = -+ sqrt(c**2 + |y|_2**2)` is off by a factor in `I_s`: a square carries at most `k`
  factors, the root halves them and adds one.
- `e = y / (c - beta)` is off by factors in `I_{s+2}`, entry by entry: `beta` has the sign opposite
  to `c`, so nothing cancels. So is `tau = (beta - c) / beta`, which is `1 + |c| / |beta|`: both
  `beta` are the computed one, whose error enters once, and the subtraction and the division add one
  factor each.
- Applied to a column `(z0, z)`, the terms of `w = z0 + e . z` carry at most `s + k + 2` factors,
  and those of `z0 - tau w` and `z - tau e w` at most
  `(s + 2) + (s + 2) + 3 + (s + k + 2) = 5k/2 + 12`, but for one on `z0` and `z` themselves. With
  `v = (1, e)` and `tau |v|_2**2 = 2`, the result is within
  `(gamma_1 + 2 gamma_{5k/2+12}) |(z0, z)|_2 <= gamma_{5k+25} |(z0, z)|_2` of the exact reflection
  of the stored column, in the 2-norm.
- The column `(c, y)` itself becomes `(beta, 0)`, off by `gamma_s |(c, y)|_2`, which is smaller. If
  `y` is zero, Eigen takes the identity and rounds nothing; by **Range** its test (`:76`) finds no
  other `y`.

By **Small seam** and **Arithmetic** the `g` reflections, of lengths `2g .. g+1`, are applied one at
a time, to the block (`Eigen/src/QR/HouseholderQR.h:374-385`, which the blocked driver at
`:444-465` calls once, `g` being below its block size) and to the right-hand side
(`Eigen/src/Householder/HouseholderSequence.h:357-371`). Their counts `5k + 25` add up to `q`. The
exact reflections are orthogonal, so with `Q` their product, `Q R^ = A^ + D2` and
`c^ = Q^T (b^ + h)`, where a column of `D2` is within `gamma_q` times that of `A^` and
`|h|_2 <= gamma_q |b^|_2`, in the 2-norm.

No pivot of `R^` is zero (step 7). The triangular solve multiplies by the computed reciprocal of
each pivot (`Eigen/src/Core/products/TriangularSolverMatrix.h:60`; the AVX-512 kernels, which
`CMakeLists.txt` leaves on for Clang, do too). As a backward error on the matrix alone, whatever the
order of its sums, a row of at most `g - 1` products puts at most `g + 1` factors on the pivot and
`g - 1` on each other entry: `(R^ + D3) x^ = c^` on the first `g` rows, with
`|D3| <= gamma_{g+1} |R^|`; read `D3` as `2g` by `g` below, zero in its last `g` rows. So `x^` is
the least-squares solution of `A' x^ = b'`,

```text
A' = A + D,   D = D1 + D2 + Q D3,   b' = b^ + h,
```

and column `j` of `D2 + Q D3` is within `gamma_{q+g+1} (1 + alpha) |a_j|_2` in the 2-norm, `a_j`
that of `A`.

**7. The perturbed problem.** A row of `A` is nonnegative with unit sum, so its 2-norm is at most 1,
the Frobenius norm of `A` is at most `sqrt(2g)`, and `sum_j |a_j|_2 <= sqrt(2) g`. For any `y`,
`y = A^+ A y = A^+ (A' y - D y)`, since `A` has full column rank (step 5), so

```text
|y| <= S (|A' y|_2 + sum_j |D e_j|_2 |y|) <= S |A' y|_2 + d |y|.
```

The same holds with `D1 + D2` for `D`, whose columns have no larger bounds, and
`A + D1 + D2 = Q R^`. By **Small perturbation**, then, `Q R^ y = 0` only for `y = 0`, so no pivot of
`R^` is zero and the `D3` of step 6 exists; and `A' y = 0` only for `y = 0`, so `A'` has full rank.
Now take `y = x^ - x`, the least-squares solution for the right-hand side `b' - A' x`, so that
`A' y` is a projection of it and no longer. Since `b = A x`,

```text
b' - A' x = (b^ - b) + h - D1 x - (D2 + Q D3) x,
```

whose terms have 2-norms at most `sqrt(2g) a M`, `gamma_q sqrt(2g) (1 + a) M`, `sqrt(2g) alpha M`
(each row of `A` sums to 1) and `sqrt(2) g gamma_{q+g+1} (1 + alpha) M`, by `|x| <= M`. Hence
`|x^ - x| <= B0 M`.

**8. Conclusion.** `B0 >= a`, which covers the rows that step 5 copies. It follows from **Small
perturbation** (`0 < 1 - d <= 1`) and `S sqrt(2g) >= 1`: `S |a_j|_2 >= 1` for every column, the
diagonal of `A^+ A`, and the shortest column has `|a_j|_2 <= sqrt(2)`. The product with the power of
2 is exact by **Range**, and the cast to `float` (`include/pantr/bspline/periodic.hpp:1003-1011`)
rounds once, to nearest and to no subnormal (**Arithmetic**, **Range**), a value within
`(1 + B0) M`: hence `B`. The periodic basis is nonnegative with unit sum, so the curves differ by at
most `B M`, by steps 3 to 8. ∎

### The seam block of a uniform vector

Suppose that the two breakpoints next to the seam lie at the same distance from it, and that each
has at least `g - 1` copies in the elevated vector. Then row `i` of the block, `0 <= i < g`, holds
`C(g-1-i, j) / 2**(g-1-i)` in the columns `i + j`, and row `g + i` holds `C(i, j) / 2**i` in the
columns `j`. Indeed the `P` blossom arguments of each of the `g` functions include the `m + t`
copies of the seam, which leaves `g - 1` arguments, copies of the left and of the right neighbor:
these are the control points of a Bézier segment of degree `g - 1` from one neighbor to the other.
The clamped rows are its blossom with the seam, its midpoint, in the place of the left neighbor's
copies, and in the last `g` rows of the right neighbor's. Hence

| `g` | 1 | 2 | 3 |
|---|---|---|---|
| `S**2` | 1/2 | 3/4 | 3/2 |

For uniform breakpoints that all have multiplicity `m` the condition is `t >= p - 2m`. Any other
block comes from an exact knot insertion (`oslo_matrix`, `tests/oracles/knot_insertion_exact.py`),
and `S**2` from one rational inverse.

### Using the bound

Directions compose as in "Several directions", with `B` for the `a` of a periodic direction, since
its exact operator is nonnegative with unit row sums (step 5); under **Range** the terms `2**-150`
are absent.

The bound is for the splines as stored, whose knots have to meet **Periodic knots**: dyadic
breakpoints with room for the period in the significand do, and rounded ones in general do not. A
periodic spline can be evaluated exactly without opening it, reading its control points modulo their
number, and the difference of the two curves is then within `B M`. Taking each through
`to_open_bspline` first adds the rounding of two more conversions, under **Range** and
**Arithmetic** for them too: `(a1 + gamma^T_{6P+1+f} (1 + B)) M` for a periodic curve.

Evaluated in `double` as written, `B` is made of positive terms and, unless `d` is close to 1, off
by a small multiple of `u` relative. Forming `a` as `(1 + a1) (1 + a2) - 1` instead cancels, and is
off by about `u` in absolute terms, which `S sqrt(2g)` amplifies.

Shifting every control point of the result by `2 B M` shifts its curve by as much, so it leaves the
bound whenever the error of the result itself is below `B M`; rounding the shifted points to storage
takes at most `u_T (1 + 3B) M` off that. Shifting one control point need not show, as its function
can stay at or below 1/2 at every sampled point.
