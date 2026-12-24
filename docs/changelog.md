# Changelog

## Unreleased

### Added
- **A METIS graph partitioner for C++ users** (`pantr::metis::Partitioner`, target `pantr::metis`,
  CMake option `PANTR_WITH_METIS`, off by default), against a METIS the user installs. It does what
  `partition_graph(backend="metis")` does through pymetis. The Python package does not use it:
  `backend="metis"` still needs `pymetis` (`pip install 'pantr[metis]'`).

- **`pantr-mpi`, the MPI part of `pantr.mpi`, is a separate distribution.** `pantr.mpi`'s
  distributed algorithms are compiled into pantr's extension, which links no MPI; an
  `mpi4py` communicator reaches them through `pantr-mpi`, which is built for one MPI family
  (Open MPI, or the MPICH ABI: MPICH, Intel MPI, MVAPICH). `pip install "pantr[mpi]"` installs
  `mpi4py` 4.0 or later and `pantr-mpi` at pantr's own version (the previous extra installed
  `mpi4py` 3.1 or later alone). The first time an `mpi4py` communicator is used, the family
  `pantr-mpi` was built for is compared with the library `mpi4py` loaded
  (`MPI.Get_library_version()`): a mismatch, or an extension that fails to load, raises
  `ImportError` naming the family built for and the library loaded, and a missing `pantr-mpi`
  raises `ImportError` asking for `pantr[mpi]`. A duck-typed communicator (any object with
  `rank`, `size`, `allgather` and `allreduce`) needs neither `mpi4py` nor `pantr-mpi`. The C++
  API has the same algorithms (`include/pantr/mpi/`, MPI-free except `mpi_table.hpp` and
  `mpi_communicator.hpp`, over a `Communicator` concept) and an `MpiCommunicator` (in
  `mpi_communicator.hpp`) on the `pantr::mpi` target.
- **The pantr wheel ships pantr's C++ headers and a CMake package**, under `pantr/include` and
  `pantr/share/cmake/pantr`, and **`pantr.cmake_dir()`** returns the package's directory, to pass to
  CMake as `pantr_DIR` (it raises `FileNotFoundError` in a source checkout, which has none). The
  wheel does not carry the third-party headers a CMake install of pantr bundles, so its package
  provides `find_package(pantr COMPONENTS mpi-capsule)` only and refuses `pantr::pantr` with a
  message saying so. This is what `pantr-mpi`'s source distribution builds against, so
  `pip install --no-binary pantr-mpi pantr-mpi` builds it for a local MPI, provided the `pantr`
  the build finds is this release's wheel (see the distributed guide on build isolation).

### Rejected where it used to be accepted
- **`Bspline.restrict` with a bound that is not a `(lower, upper)` pair of real numbers** (issue
  #168). Each message names the expected form and, for a bound of a multi-dimensional B-spline, its
  direction.
  - A bound that is not a sequence, that holds a `None`, or that is a pair with an entry that is not
    a real number raises `TypeError`. `None` itself still keeps a direction of a multi-dimensional
    B-spline; given as the bounds of a 1D one, it raised `ValueError` before.
  - Any other sequence that does not have two entries raises `ValueError`. The previous release
    dropped the entries past the second without a word, and raised `IndexError` or `TypeError` from
    a failed conversion for a shorter bound, the multi-dimensional form `[(lower, upper)]` on a 1D
    B-spline included.
  - An integer too large for a float raises `ValueError` (it was an `OverflowError`).
  - A pair holding a NumPy complex number raises `TypeError`. It was accepted with only a
    `ComplexWarning`, its imaginary part dropped.
  - A list, a tuple or a 1D array of two reals is accepted as before. An object that supports
    indexing but is not a sequence, such as a dict with the keys 0 and 1, no longer is: pass
    `(b[0], b[1])`.
- **`Bezier.restrict` with a bound that is not a `(lower, upper)` pair of real numbers** (issue
  #170) is refused as `Bspline.restrict` refuses it above, with the same messages, the direction
  named for a bound of a multi-dimensional Bézier.
  - The previous release raised whichever unpacking or comparison failed first, such as
    `ValueError: too many values to unpack` for three entries or `TypeError: cannot unpack
    non-iterable float object` for a scalar, the 1D form on a surface included.
  - A pair holding a NumPy complex number raises `TypeError`.
  - `None` given as the bounds of a curve raises `TypeError` (it was a `ValueError` saying the
    bounds match the full domain); `None` still keeps a direction of a multi-dimensional Bézier.
  - A dict with the keys 0 and 1 raises `TypeError`; its keys were read as the bounds.
- **`BsplineSpace1D.insert_knots` and `subdivide` on a periodic space** (issue #159) now refuse
  what `Bspline.insert_knots` refuses for the knots alone: values at the seam that would repeat
  the seam knot more than `degree` times ("insert_knots: with the inserted seam knots, a periodic
  space of degree ... repeats its seam knot ..."), and any insertion into a periodic space of
  degree 0, which has no ghost knots to close it again ("A periodic knot vector needs a boundary
  multiplicity in [1, degree] ..."). Both returned a non-periodic space before.
- **`insert_knots` and `subdivide` (of `Bspline` and of `BsplineSpace1D`) and THB space
  construction, where a knot to insert would join two knots into one** (issue #144), raise
  `ValueError` ("Inserting [...] would join the knots from ... to ... into one knot: each is
  within the tolerance ... of the next, but not of each other."). Knots group into one knot where
  each is within the knot tolerance of the next, so a knot within the tolerance of both its
  neighbours, which are not within it of each other, joined them, and the refined space then moved
  the far neighbour onto the first, by more than the tolerance. On an open spline the previous
  release returned a different spline with no error; on a periodic one it raised an internal error
  ("The interior breakpoints of the knot vector are not consistent ..."). A space built with
  `snap_knots=False` that already holds such a run refuses every insertion ("The knot vector holds
  the knots from ... as one knot: ..."), and `to_periodic` of such a space, where the run lies in
  the domain, names the run and the tolerance in place of that internal error.
- **The C++ blossom (`pantr::bspline::blossom`) of a knot vector that is not non-decreasing, or
  with a `tol` that is NaN, infinite or negative,** raises `value_error` ("knots must be
  non-decreasing", "tol must be finite and non-negative, got ..."), at degree 0 too. The previous
  release returned a value for unsorted knots, and a NaN or infinite `tol` switched off the domain
  test, so any parameter was accepted and extrapolated (#94). No pantr code and no public Python function calls `blossom`; only a C++
  caller and the private test binding `pantr._testing.evaluate_blossom_1d` see the change.
- **A periodic `BsplineSpace1D` of degree 1 or more whose seam knot repeats `degree + 1`
  times** (a discontinuous, C^-1, seam) raises `ValueError` at construction, naming the seam knot
  and its count and pointing to the open form (a non-periodic space, as `to_open_bspline`
  returns). The previous release built it, and then `reduce_degree`, `elevate_degree` and
  `insert_knots` refused it with a message about degree 0. For the same reason
  `create_uniform_periodic_knots` (and `create_uniform_space` with `periodic=True`) refuses
  `continuity=-1` at degree 1 or more; at degree 0, where `-1` is the default and the seam is one
  knot, nothing changes. A pickle of such a space no longer loads. The refusal of a periodic knot
  vector's boundary multiplicity explains degree 0 only at degree 0, and calls a multiplicity
  above a positive degree a discontinuous seam (as when elevating a periodic spline of degree 0).
  Two operations whose periodic result would carry such a seam are refused now, where the
  previous release returned it: the non-rational `derivative()` of a periodic direction of degree
  2 or more with a C^0 seam, and `multiply` of two periodic directions one of which has degree 0
  and the other a positive degree. Each refuses at the operation, before it builds its result,
  with a message that names the operation, the direction, the seam multiplicity or the operand
  degrees, and the open form as the remedy (`to_open_bspline()`, then the operation); it does not
  name a space of the result's degree that the caller never built.
- **A periodic `BsplineSpace1D` whose knot vector has no period, or whose domain ends on a
  later copy of its end knot than the first,** raises `ValueError` at construction. The previous
  release built both: `[0, 1, 3, 4, 10, 11, 12, 13]` with `periodic=True`, and a vector such as
  `[-0.5, 0, 0, 0.5, 1, 1, 1.5, 2]` of degree 2, whose domain `[0, 1]` ends on the second
  copy of `1` and whose space counted 4 basis functions for a period of 3 knots, so its spline
  jumped at the seam without a word (`insert_knots` and `elevate_degree` refused it later, and
  `evaluate`, `to_open_bspline`, `restrict`, `split` and the rest did not). A periodic vector
  satisfies `knots[i + S] = knots[i] + (b - a)` for every `i`, ghost knots included, `S` being
  the number of knots in the domain `[a, b)`; the message names the first pair that does not.
  A domain ending on a later copy is refused with the knots to keep (`knots[0]` to
  `knots[e0 + degree]`, `e0` the index of the first copy), and no space the library builds
  changes its `num_basis`. The shifted knots are compared under the space's own knot tolerance
  (`BsplineSpace1D.tolerance`, the one that merges knots), not bitwise: the knots
  `create_uniform_periodic_knots` builds carry rounding that an exact comparison refuses, on
  `[0, 1]` for some layouts and on `[-1.3, 2.9]` for all of them. A pickle of such a space no
  longer loads. A widening cast (`float32` to `float64`, as the mixed-dtype
  `detect_interfaces` does) keeps the source space's tolerance and its stored knots, so a
  `float32` periodic space, whose knots are periodic only to `float32` rounding, still converts;
  a narrowing cast still takes the tolerance of the target type. The mixed-dtype `make_compat`
  still merges a `float32` input's non-periodic directions at the `float64` tolerance, as before.
- **`quasi_interpolate_bspline` on a space with a function that has no knot interval of the
  domain in its support** (an interior knot repeated more than `degree + 1` times, which only a
  space of degree 0 now holds, or a function lying wholly before or after the domain) raises
  `ValueError` naming the function; the previous release built a functional for it on an interval
  outside its support and returned an unrelated coefficient, which does not change the spline on
  the domain, or raised `IndexError`.
- **`Bezier.multiply` and `Bspline.multiply` of finite control points whose product overflows**
  raise `OverflowError`; the previous release returned `inf` control points with NumPy's
  "overflow encountered in multiply" `RuntimeWarning`. With two or more parametric directions the
  formula forms products of binomial coefficients and control points before scaling, so it can
  overflow (and raise) for `float64` control points near `1e150` whose product is representable.
  `Bspline.multiply` raises the same way where a least-squares step overflows (the projection
  onto the minimal knots, the conversion to periodic or unclamped form), whose `float32` solution
  at high degree can be larger than the values (#224). NaN or infinite control points are not
  refused: they propagate to the product control points that read them.
- **`create_uniform_open_knots` and `create_uniform_periodic_knots` with a NaN or infinite
  domain end** raise `ValueError` ("domain must be finite, ..."); the previous release returned
  NaN or infinite knots.
- **`THBSplineSpace.refine` and `refine_region` on a `float32` knot vector whose knots within one
  refinement window lie more than the `float32` range apart** (for example degree 2 on
  `[-2e38, 0, 2e38]`) raise `OverflowError`, as does a space built on such a refined grid: the
  two-scale matrix between the levels overflows. The previous release built the refined space, and its
  `prolongation_to` returned NaN entries without a warning.
- **`Bezier.minimize_degree` with `tol=inf` or `tol=nan`** raises `ValueError` ("tol must be
  finite"); the previous release reduced any Bézier to degree 0 with either, without a warning. A
  finite zero or negative `tol` still keeps the input; `tol=-inf`, which kept it, now raises too.
- **A raw `BVH` whose internal node has a `node_cell` below `-1`** raises `ValueError`; the
  documented encoding is `-1`, and the previous release accepted any negative value.
- **`THBSplineSpace` whose grid's root bounds miss a small axis of the root space's domain**
  raises `ValueError` ("grid root bounds must match root_space domain"). Each axis is now held to
  its own knot tolerance; the previous release used the largest over the axes, so beside a
  `[0, 1e6]` axis a `[0, 1e-3]` axis's bound off by `1e-9` was accepted.
- **`create_distributed_space` and `create_distributed_function` with a duck-typed communicator
  of more than one rank that has no `allgather`** raise `AttributeError`: the partition is now
  sent from rank 0 (see under Changed). The previous release read only `rank` and `size`.
- **`pantr.mpi.configure_threads` has no `limit_blas` argument**: passing it raises `TypeError`.
  It limited BLAS threads through `threadpoolctl`; the dense solves of the distributed algorithms
  are compiled Eigen, which starts no thread of its own.
- **`pantr.num_threads` has no `limit_blas` argument**: `pantr.num_threads(n, limit_blas=True)`
  raises `TypeError`. It limited BLAS threads through `threadpoolctl`, which pantr no longer
  depends on. pantr's dense solves are compiled Eigen, which starts no thread of its own, but some
  calls still reach NumPy's BLAS (for example `THBSplineSpace.restriction_to`, through
  `numpy.linalg.pinv`). To limit the BLAS threads of those and of NumPy or SciPy calls in your
  code, use `threadpoolctl.threadpool_limits` directly.
- **An `mpi4py` communicator of an MPI initialized below `MPI_THREAD_FUNNELED`** is refused with
  `RuntimeError` (`mpi4py` asks for `MPI_THREAD_MULTIPLE` by default). pantr calls MPI only from
  the thread that calls the distributed algorithm, outside its thread pool; at
  `MPI_THREAD_FUNNELED` exactly, that thread must be the one that initialized MPI, and a
  collective called from another thread is refused too.
- **`num_intervals=0` is refused by all three knot-vector factories.**
  `create_uniform_open_knots` and `create_uniform_periodic_knots` documented
  `num_intervals` as *"must be non-negative"* and their shared validator enforced exactly
  that, so zero was inside the stated contract and neither returned a usable vector.
  `create_uniform_periodic_knots(0, 3)` returned `[nan, nan, nan, 0.0, inf, inf, inf]` --
  the periodic extension divides by the interval count -- announcing itself only through
  a `RuntimeWarning` that nothing raises on, so the caller received a mostly non-finite
  knot vector and met it somewhere downstream. `create_uniform_open_knots(0, 3)` returned
  a finite vector with *one* interval rather than none, which constructs a perfectly
  ordinary space and is therefore the quieter of the two. `create_cardinal_knots` had
  always refused zero with `num_intervals must be at least 1`, so the module already
  carried the right answer one function away; the shared validator now applies that rule
  to the two that call it, and both docstrings say so. `create_cardinal_knots` keeps its
  own copy of the check rather than delegating, because it derives its domain from the
  count and a zero would reach the validator as `domain=(0, 0)` and be reported against a
  parameter the caller never passed. This is the same rule `BsplineSpace1D` applies to a knot
  vector whose domain is a single point, moved one step earlier to where the offending
  argument still has a name: the constructor could only report that the vector it was
  handed spans no interval, which for the periodic case was not even the reason it
  failed.
- **A knot vector in which any knot repeats more than `degree + 1` times is refused by
  `BsplineSpace1D`** at positive degree, wherever the knot lies: first, interior, last, or
  among the external knots of an unclamped vector, and on a periodic space too. The message
  names the knot and its count ("the knot 0.5 repeats 4 times at degree 2: a knot may repeat
  at most degree + 1 = 3 times."). An excess at the last knot used to build a space whose
  basis does not sum to 1 at the right endpoint. An excess anywhere else used to build a
  space with an identically zero basis function, which counted in `num_basis`, and which
  `reverse`, `insert_knots`, `elevate_degree` and most other operations then refused, each
  with its own message. Degree 0 is still not limited. A pickled space of a previous release
  holding such a class no longer loads. For a spline of degree 2 or more with a knot
  repeated `degree + 1` times (a `C^-1` knot, or an end class beside an external knot),
  `Bspline.derivative` now drops one copy of it with its identically zero basis function, so
  the derivative has one control point fewer; its values are unchanged (for a derivative of a
  space built with `snap_knots=False`, a class whose knots chain over more than the tolerance
  can split once that copy is dropped, leaving an interval of a few tolerances that the
  original did not have). `Bspline.multiply` of a degree-0 spline with a repeated knot (degree 0
  is not limited) by one of positive degree likewise drops the copies past the product's
  `degree + 1` of that knot, with their identically zero basis functions, so the product has
  fewer control points; its values are unchanged. Knots of the operands that only chain within
  the tolerance into one class of more than `degree + 1` knots of the product are refused.
- **`Bspline.elevate_degree` refuses a direction that is not clamped** (a run of
  `degree + 1` equal knots at each end) unless it is periodic, which is converted to open
  form first. It used to fail on a coefficient count or return a different function.
  `Bspline.to_open_bspline` is the way forward.
- **`Bspline.derivative(keep_degree=True)` refuses an unclamped direction**, and so does a
  rational `derivative()` in either setting, since both re-elevate. It used to return a
  function that disagrees with the true derivative. A non-rational `derivative()` with
  `keep_degree=False`, and a non-rational direction of degree 1, are unaffected. A rational
  direction of degree 1 that is not clamped at both ends (unclamped, or clamped at one end only)
  is differentiated, where the previous release raised `ValueError` (see the rational `derivative`
  under Changed); a periodic one is refused as before.
- **A rational `derivative()` on a periodic direction whose seam is not C^1 is refused**
  (seam multiplicity equal to the degree, a C^0 seam; a periodic space holds none above it). The
  derivative is discontinuous at the seam and has no periodic form; the error says so, giving the
  seam multiplicity and the degree. In 0.7.0, a C^0 seam raised `ValueError` "Inserting these
  knots would exceed the maximum multiplicity of ...", as every periodic rational direction did
  (degrees 1 to 4, C^0 and smoother seams, tried at the tag `v0.7.0`).
- **`reduce_degree` on a rational `Bezier` or `Bspline` refuses a reduction that makes a
  control weight zero or negative.** The result would have a pole on the domain and would
  not be a NURBS. `Bezier.minimize_degree` already declined such reductions.
- **The raw Kronecker application refuses an identity-flagged operator that is not square**
  (`pantr._testing.kron_apply` and the C++ `pantr::bspline::apply_kron`, which replace the
  private Layer 2 extraction dispatchers). The identity branch assumes a square operator and
  used to read past the operand. No public path builds such an operator.
- **Complex `PointsLattice` coordinates are refused** (`ValueError`), and a non-integer
  point count given to `create_lagrange_points_lattice` raises `TypeError` instead of being
  truncated. A complex lattice used to keep its dtype, which no tabulation could use.
- **An unknown Lagrange variant is refused** by `tabulate_lagrange_1d`, `tabulate_lagrange`,
  `create_lagrange_points_lattice` and `compute_lagrange_to_bernstein_1d` with a `ValueError`
  (`'...' is not a valid LagrangeVariant`). Any value that was not one of the five used to select
  the Chebyshev second-kind nodes silently. The variant is now converted once, for the C++
  library, which knows the five families and nothing else; except in `tabulate_lagrange`, which
  still checks its degrees first, it is checked before the count or degree
  (`compute_bernstein_to_lagrange_1d` already refused it). The same holds for
  `BsplineSpace1D.tabulate_Lagrange_extraction_operators` and for `SpanwiseElementExtraction`
  with `target="lagrange"`, which treated any other value as the Chebyshev second-kind variant;
  lower-case string values are still accepted, and the other targets still ignore the variant.
- **`Bspline.remove_knots` refuses a knot that is not an interior knot of the domain** (a knot
  outside the domain of an unclamped direction): `ValueError` "Cannot remove knot v: it is not
  an interior knot of the domain [lo, hi]." The previous kernel indexed past its arrays for such
  a knot; it returned the B-spline unchanged in most cases, and one with other values under a
  large `tol`.
- **A knot repeated more than `degree + 1` times is refused** with a `ValueError` naming the
  knot, its multiplicity and the degree: by `Bspline.remove_knots` when it is the knot to
  remove, and by `elevate_degree`, `reduce_degree`, `derivative(keep_degree=True)` and the
  rational `derivative` for any such knot in a direction they work on. A space of positive degree
  now refuses such a knot at construction (above), so of these only `remove_knots` and
  `elevate_degree` meet one, in a space of degree 0 (`reduce_degree` and `derivative` refuse
  degree 0 first); the C++ 1D entry points, which take a raw knot vector, meet one too, and a
  knot of `degree + 1` copies of the original (a `C^-1` knot, or an end class beside an external
  knot) still reaches `derivative(keep_degree=True)` and the rational `derivative` through the
  knot vector of its hodograph. The algorithms index their arrays
  assuming at most `degree + 1` copies of a knot, and the C++ code refuses rather than
  read past them. For the knot to remove, the previous release returned the B-spline unchanged by
  default and with `num=1`, and removed up to `degree` copies under a large `tol` (through a
  wrapped negative index). In the other operations the result depended on where the excess
  stood: `elevate_degree`, `reduce_degree` and `derivative(keep_degree=True)` returned the right
  function for most excesses at the first knot, and `reduce_degree` for most interior ones;
  otherwise they raised an unrelated error ("The number of control points must be a multiple of
  ...", "Inserting these knots would exceed the maximum multiplicity", `ZeroDivisionError`) or
  ended the process, except that `reduce_degree` returned another function in one sampled
  degree-1 case; the rational `derivative` raised, ended the process or, in a sampled degree-1
  case, returned another function. The non-rational `derivative()` with `keep_degree=False`
  works on a knot of `degree + 1` copies, dropping the copy its hodograph cannot hold (see the
  `BsplineSpace1D` entry above).
- **`Bspline.reduce_degree` refuses a direction whose knot vector is not clamped** ("needs a
  clamped knot vector"); the previous release returned a different function or raised another
  error ("knots must be non-decreasing", "knot vector spans no interval", "A periodic knot vector
  needs a boundary multiplicity").
- **A NaN `value` in `Bspline.slice`** raises `ValueError` ("value nan is outside the domain");
  it was an `IndexError` raised after reading past the knots.
- **A `scratch` array of `SpanwiseElementExtraction`'s `apply` family that overlaps the operand
  or `out`** raises `ValueError` ("scratch must not overlap the operand or out"). The previous
  kernels used it as working memory: depending on the overlap, the identity pattern and the
  number of directions, the result was right or corrupted.
- **`SpanwiseElementExtraction` of a `BsplineSpace` with no direction** raises `IndexError`; the
  previous release built one.
- **A `BVH` built from node arrays that do not form a tree** raises `ValueError` ("the node
  arrays do not encode a tree"): every node must be reachable from the root exactly once, which the
  compiled traversal relies on. The previous release accepted node arrays whose internal nodes
  share a child, and a query then returned a cell once per path to it (8 ids from a 4-cell
  hierarchy whose nodes each point both children at the next node).
- **A `BVH` whose node arrays leave a node unreachable from the root** raises the same
  `ValueError`; the previous release accepted it.
- **A `BVH` whose child pointers form a cycle** raises the same `ValueError`; the previous release
  raised a `ValueError` saying the tree exceeded the traversal's stack depth.
- **Refining a `HierarchicalGrid` to a level with more than 2**63 - 1 cells along one axis** raises
  `OverflowError` and leaves the grid unchanged. The previous release refined the grid; its
  `collect_cell_bounds` then returned wrong bounds (NaN, inverted, or finite but wrong) for a level
  whose `factor ** level` exceeded 2**63 - 1, and right ones where only the product with the root
  cell count exceeded it.
- **`HierarchicalGrid.level_cells_per_axis` for a level with more than 2**63 - 1 cells along one
  axis** raises `OverflowError`; the previous release returned the count as a Python integer.
- **A `TensorProductGrid` with 2**63 cells or more** raises `OverflowError`, from its constructor,
  `uniform_grid`, `tensor_product_grid` and `overlay` alike; the previous release built it.
- **`partition_graph` refuses a `CouplingGraph` whose `vertex_weights` are negative or not
  finite** (`ValueError`, "vertex_weights must be finite and non-negative."). The previous release
  partitioned it: the bisection cuts where a running sum of the weights reaches half their total,
  and with a negative or NaN weight that sum is not monotone or not a number, so the cut was
  arbitrary.
- **`partition_graph` checks the arrays of the `CouplingGraph` it is given** and raises
  `ValueError` naming the array when `xadj` does not hold `num_vertices + 1` non-decreasing entries
  from 0 to `len(adjncy)`, when `edge_weights` or `vertex_weights` has the wrong length, or when an
  `adjncy` entry is outside `[0, num_vertices)`. The previous release raised scipy's `ValueError`
  ("index pointer size 4 should be 5") or an `IndexError` for some of these. For others what
  happened depended on the values and on memory: a `vertex_weights` longer than `num_vertices` and
  an `xadj` ending before `len(adjncy)` were accepted silently; a decreasing `xadj` or an `adjncy`
  entry outside `[0, num_vertices)` was sometimes partitioned silently, sometimes raised an
  unrelated error (a `RuntimeError` from scipy for a decreasing `xadj` with `backend="metis"`), and
  sometimes ended the process.
- **`partition_graph` refuses a `CouplingGraph` whose `edge_weights` are not integers in the
  64-bit range** (`ValueError`): a fraction, an infinity, NaN, a float outside
  `[-2**63, 2**63)`, or an unsigned integer past `2**63 - 1`. Integer values held in a float array
  are accepted. The previous release used the float values in the spectral backend and rounded
  them in the METIS backend. An object array (of Python ints) now raises `TypeError`, where the
  previous release accepted it.
- **`THBSplineSpace` whose grid's root breakpoints are not the root space's knots** raises
  `ValueError` naming the axis and the first differing breakpoint ("grid root breakpoints must
  match root_space knots: along axis 0, breakpoint 1 is 0.1 where the knot is 0.25."). Each
  interior breakpoint is held to the root space's distinct in-domain knot along that axis, within
  that axis's knot tolerance. The previous release checked only the cell counts and the bounds, so
  a grid with the right number of cells on other breakpoints was accepted, and its cells were given
  the functions of other knot spans: `tabulate_basis` returned values that do not sum to one,
  without an error. A root grid built with `tensor_product_grid(root_space)` takes its breakpoints
  from those knots.
- **`create_ruled` with control nets of one size and different shapes after `make_compat`**
  raises `ValueError` naming both shapes ("ruled requires B-splines whose control nets have the
  same shape after making them compatible, got (3, 2) and (2, 3)."). `make_compat` matches
  interior knot classes only, so inputs whose end knot classes differ (an end function wholly
  outside the domain, or knots outside the domain) can keep nets such as `(3, 2)` and `(2, 3)`;
  the previous release paired their points by flat index and returned a B-spline whose second end
  face was not the second input, without an error. Nets of different sizes are refused as before.
  Inputs whose end knot classes differ while their nets keep one shape are refused too (next
  entry).
- **`create_ruled` with end knot classes that differ after `make_compat` while the control nets
  keep one shape** raises `ValueError` naming the direction and both classes ("ruled requires
  B-splines with the same end knot classes after making them compatible, got (3, 2) and (2, 3) in
  direction 0 ..."), a class being the number of knots at or before the domain's start and at or
  after its end (issue #54). Curves on `[0, 0, 0, 1, 1]` and `[0, 0, 1, 1, 2]` at degree 1 both
  have three control points (a space now refuses the first at construction; `[-1, 0, 0, 1, 1]` has
  the same end classes); the previous release built the result on the first input's knots, so its
  second end face was the second input's control points on another basis, without an
  error. Inputs with equal end classes are unaffected, including knots that differ in value within
  one class. `create_coons_surface`, which builds its ruled terms with `create_ruled`, now
  refuses, with this message, opposite curves whose end classes differ while their nets keep one
  shape; it refused them before too, when combining terms of different shapes. Inputs whose end
  classes agree while the values of their knots differ are refused too (next entry).
- **`create_ruled` with knots that differ after `make_compat` while the end knot classes and the
  control nets agree** raises `ValueError` naming the direction, the knot and both values ("ruled
  requires B-splines with the same basis on the domain after making them compatible: in direction
  0, knot 1 is 0.0 and -0.5 ..."), issue #69. A basis on the domain reads the knots `knots[1]` to
  `knots[-2]`, and `make_compat` matches interior knot classes only. Curves of degree 2 on
  `[0, 0, 0, 0.5, 1, 1, 1]` and `[-1, -0.5, 0, 0.5, 1, 1.5, 2]` have the end counts (3, 3) and one
  net shape; the previous release built the result on the first input's knots, so its second end
  face was the second input's control points on another basis, without an error. The knots are
  compared pairwise within the first input's knot tolerance, the one `make_compat` groups classes
  with, so knots that differ by no more than it are accepted as before. The end knot classes of
  both inputs are counted at that tolerance too: the previous release counted each input's at its
  own stored tolerance, so one knot vector stored at two tolerances (`[-1, 0, 1e-9, 1, 1]` at 1e-2
  and at 1e-12, degree 1) was refused as having different end classes.

### Changed
- **B-spline degree elevation accepts degrees above 61** (issue #177). `Bspline.elevate_degree`,
  `Bspline.derivative` with `keep_degree=True`, the derivative of a rational B-spline, and
  `make_compat`, `join` and `create_ruled` where they elevate, refused an elevated degree above 61, a
  policy limit kept from when elevation formed binomial coefficients. Elevation now refuses only a
  degree above 54794158, the largest at which its documented rounding bound (`K u < 1`,
  `K = 6 p t + 3 t^2 - t`) holds from any starting degree, and the non-rational degree-preserving
  derivative, whose one-step elevation keeps that bound at every degree, refuses none. The limit is
  nominal: the bound `gamma_K M` grows quadratically with the degree, and the cost, `O(p^2 log p)`
  per new control point and degree step (issue #178), keeps every call far from it. The derivative
  of a rational B-spline multiplies two operands of its degree, and so stops where `multiply` does,
  at a product degree of 1029 (an `OverflowError`).
- **The refusal of a cardinal extraction past its degree cap names the extraction**:
  `BsplineSpace1D.tabulate_cardinal_extraction_operators`, and `SpanwiseElementExtraction` and
  `MultiLevelExtraction` with `target="cardinal"`, refuse a degree above 8 in float32 or 14 in float64 with a `ValueError` whose
  message now starts `cardinal_extraction_operators (its cardinal-to-Bernstein matrix,
  compute_cardinal_to_bernstein_1d): ...` rather than `compute_cardinal_to_bernstein_1d: ...`. The
  refusal and its type are unchanged; their `Raises:` sections now state the cap.
- **The B-spline refinements and modifications and the CAD constructions release the GIL when
  long**: `Bspline.insert_knots`, `subdivide`, `restrict`, `split`, `to_open_bspline`,
  `to_periodic`, `elevate_degree`, `reduce_degree`, `remove_knots` and a non-rational
  B-spline's `derivative`, `BsplineSpace1D.insert_knots` and `subdivide`, and `make_compat`, `create_ruled`, `create_revolution`, `create_coons_surface`,
  `create_coons_volume` and `join`, from a fixed amount of work, about the default switch interval
  (`sys.getswitchinterval()`), as the other calls that never use the thread pool do. They held it
  for the whole call, however large the input. `BsplineSpace1D.insert_knots` and `subdivide` build
  the new space inside the call that releases it.
- **A tensor-product grid's `collect_cell_bounds`, `cell_quadrature` and `partition_grid`, and
  `cell_quadrature` with a cell selection on a hierarchical grid, release the GIL when long**: from
  a fixed amount of work, about the default switch interval (`sys.getswitchinterval()`), as the
  other calls that never use the thread pool do. They held it for the whole call, however many
  cells. A hierarchical grid's `cell_quadrature` without a selection, which released it only when
  its corners were collected on the thread pool, now also releases it when its mapping of the rule
  is long.
- **A grid's first `query_aabb` or `cell_bvh` keeps the GIL while it builds a small grid's BVH**,
  and releases it for a large one (about the default switch interval of work or more) or one whose
  corners are collected on the thread pool. It released it for every build, so under a CPU-bound
  Python thread the first query of a small grid waited about a switch interval.
- **`TensorProductGrid.is_uniform` judges an axis's spacings relative to its scale**: uniform when
  their spread is at most `16 eps max(span, |b[0]|, |b[-1]|)`, where the previous release took an
  absolute `1e-10`. That read spacings of `1e-13` and `9e-13` as uniform, and most `linspace`
  grids of span `1e6` or offset by `1e6` as not; both now read the other way. An axis whose span
  overflows the double range makes that tolerance infinite, so it reads as uniform only when its
  spacings are exactly equal: `[-1e308, -5e307, 0, 1e308]` is not uniform, as before.
- **`partition_grid` with more parts than the grid has cells raises at once.** The error is the
  same; the previous release raised it only after searching the divisors of `n_parts`, whose cost
  grows with its square root, so a huge count held the caller.
- **`overlay` of two grids whose domains overlap on an axis by more than the largest double**
  raises `ValueError` "overlay(): the overlap of the domains on axis N, [lo, hi], is wider than
  the largest double."; the previous release said that the domains do not overlap.
- **pantr needs Python 3.12 or later.** pantr is becoming a C++ library with a compiled
  Python extension, built for CPython's stable ABI so that one wheel per platform serves
  every Python from 3.12 on; the binding library's stable-ABI support starts at 3.12.
  Python 3.11 is no longer supported.
- **pantr is built with scikit-build-core and ships compiled extension modules.** A source
  install needs a C++20 compiler and CMake 3.28 or later. In a source checkout, `make ext`
  builds the extension into `src/pantr` (there is no editable install), and importing pantr
  fails with a message saying so when the module is missing or was built from other
  bindings.
- **The macOS wheel (arm64) needs macOS 14 or later**: the compiled library uses floating-point
  `std::to_chars`, which macOS 13 provides only from a minor release, and a wheel tag cannot name a
  minor version, so it is tagged and built for 14.0. pip installs it on no earlier macOS; there a source build is
  needed. The previous release was pure Python.
- **The wheels carry the licences of the code compiled into them**, in `.dist-info/licenses`: the
  `pantr` wheel those of Eigen, Spectra, Kokkos mdspan, Boost, nanobind and robin_map, and
  `THIRD_PARTY_NOTICES.md`; the `pantr-mpi` wheel those of nanobind and robin_map.
- `PointsLattice` copies the arrays it is given and freezes the copies, so a later change
  to the caller's arrays no longer alters the lattice. Its arrays are read-only, and
  `pts_per_dir` returns fresh read-only views on each access. Code that wrote through
  `lattice.pts_per_dir[0][:] = ...` now raises `ValueError`.
- `Bspline.derivative(keep_degree=True)` on a B-spline with several directions converts
  only the differentiated direction to open form. The other directions keep their
  periodicity and their knot vectors; before, every direction came back open and clamped.
- `to_periodic` grades the seam in control-point units, from the control points' scale and
  dtype. The budget no longer depends on the knot vector's magnitude or on the parametric
  `tol`.
- **Quadrature, tolerance, basis tabulation and change of basis run in pantr's C++
  library** (`pantr.quad`, `pantr.tolerance`, `pantr.basis`, `pantr.change_basis` are thin
  wrappers over it; names, signatures and defaults are unchanged, and messages too except as
  listed below). Floating-point results can move in the last bits, and an ill-conditioned
  change-of-basis matrix by up to the accuracy bound its builder documents (past degree 10 in
  float64 for the cardinal-to-Bernstein one, a bound above 100%): Gauss-Legendre and Gauss-Lobatto nodes come from
  Newton's iteration on the Legendre recurrence instead of NumPy's eigenvalue route, the
  tanh-sinh step from a Lambert W evaluation of pantr's own, and the change-of-basis
  matrices from Eigen's LU instead of LAPACK's. `compute_monomial_to_bernstein_1d` is
  unchanged to the bit, every entry the double nearest `C(i, j) / C(degree, j)`.
- **The Lagrange basis is evaluated by pantr's barycentric formula**, with weights
  accumulated as mantissa and exponent so they neither overflow nor underflow, instead of
  SciPy's `BarycentricInterpolator` and its seeded random permutation of the products. The
  values are the same polynomial to the accuracy of the formula, reproducible on every
  platform and with every SciPy version; they are not bit-identical to the previous
  release's. The 16-epsilon snap to the Kronecker row at a node is kept.
- **The basis tabulations run on pantr's own thread pool and release the GIL** while a
  large batch is computed, so several Python threads can tabulate at once. Results do not
  depend on the thread count. `pantr.set_num_threads` sets their parallelism.
- **`PANTR_NUM_THREADS` caps pantr's C++ thread pool** (the previous release ignored it): unset
  or empty, the pool may use every CPU the process may run on, and a larger count is lowered to
  that. It is read once, on the first call that needs the thread count (`get_num_threads`,
  `set_num_threads`, `num_threads`, or a call that runs on the pool), not at import. A value that is not a positive decimal
  integer (`abc`, `0`, `-1`, `+2`, `" 2"`, `2.5`), or one above 18446744073709551609 on a 64-bit
  platform, makes each call that uses the pool raise `ValueError` "PANTR_NUM_THREADS must be a
  positive integer, got '...'": among them a basis tabulation or a B-spline or Bézier evaluation
  large enough to run on the pool, `pantr.get_num_threads`, `pantr.set_num_threads` and
  `pantr.num_threads`.
- **The thread count is the C++ pool's, and `NUMBA_NUM_THREADS` is no longer read.**
  `pantr.get_num_threads`, `pantr.set_num_threads` and `pantr.num_threads` act on pantr's own
  thread pool, still per thread. Their maximum, the default of every thread, is the pool's
  capacity: the CPUs the process may run on, lowered by `PANTR_NUM_THREADS`. The previous
  release's was Numba's, `NUMBA_NUM_THREADS` when set; so with `NUMBA_NUM_THREADS=2` on four
  CPUs, `get_num_threads()` was 2 and `set_num_threads(3)` raised, and they are now 4 and
  accepted, while `PANTR_NUM_THREADS=2` now makes them 2 and `ValueError`. A count above the CPUs
  the process may run on, which `NUMBA_NUM_THREADS` allowed, is no longer possible. The
  `ValueError` for a count above the maximum names the pool's capacity instead of
  `NUMBA_NUM_THREADS`.
- **`PANTR_NUM_THREADS`, not `NUMBA_NUM_THREADS`, disables `pantr.mpi`'s default thread
  policy.** The policy, one thread per rank on the first `DistributedSpace` or `from_dolfinx`,
  is skipped when the thread count was configured explicitly: by `pantr.set_num_threads`,
  `pantr.num_threads` or `pantr.mpi.configure_threads`, as before, or now by a non-empty
  `PANTR_NUM_THREADS` in the environment, which replaces `NUMBA_NUM_THREADS` there. With
  `PANTR_NUM_THREADS=3` a rank keeps 3 threads where the previous release cut it to 1, and with
  `NUMBA_NUM_THREADS=3` it is cut to 1 where it kept 3. The policy reads the variable each time it
  applies, while the capacity is read once: a value set after the first parallel call disables the
  policy without lowering the capacity.
- **Compiled calls release the GIL when they run on pantr's thread pool or are long**, so other
  Python threads run meanwhile. `Bezier.split`, `slice` and `restrict`, like the evaluations and
  tabulations, release it when their nets are large enough to use the thread pool.
  `Bezier.multiply`, `compose`, `reduce_degree`, `degree_reduction_error` and `minimize_degree`, and
  the compiled parts of `fit_bezier`, `interpolate_bezier`, `fit_bspline`, `interpolate_bspline`,
  `l2_project_bspline` and `quasi_interpolate_bspline`, never use the pool and release it only when
  their estimated work is about the default switch interval (`sys.getswitchinterval()`) or more:
  while another Python thread is busy, releasing costs the caller about a switch interval, more than
  a shorter call computes. A degree reduction that first builds an exact operator counts a lower
  bound on that build toward its work. The bound is conservative, so a build of low or middle degree
  can keep the GIL for its whole first call, and a high-degree one releases it. A call on the pool
  releases from a far smaller size, so Python threads that each run pantr calls scale, and a
  mid-size pool call can wait up to a switch interval when another Python thread is busy.
  `THBSpline.prolong_to`, the THB prolongation and multipatch interface detection release it only
  when their work reaches the pool, where they used to release it always.
- **numba and threadpoolctl are no longer dependencies**, and `import pantr` imports neither:
  every Numba kernel is replaced by C++ compiled into pantr's extension, and its thread pool
  replaces Numba's. Nor does the import start a background thread to compile kernels, and the
  private `pantr._numba_compat` (with `wait_for_jit_warmup`) is gone. `NUMBA_DISABLE_JIT`,
  `NUMBA_THREADING_LAYER` and the other Numba settings have no effect on pantr.
- **`PointsLattice` stores coordinates of a dtype other than float32 and float64 as
  float64.** The lattice is a C++ value of one of those two types; an integer lattice used
  to keep its dtype, and no tabulation could use it.
- **Masked point arrays are refused by the Lagrange tabulations at every degree >= 1, first**:
  the previous release refused them only on reaching SciPy (after the degree, variant and `out`
  checks); the C++ kernel would otherwise tabulate the masked-out values as data.
- **`PointsLattice` and `QuadratureRule` pickle and copy through their constructor**
  (`__reduce__`), since they now hold a C++ value that Python cannot pickle by itself. A
  `copy.deepcopy` of either is therefore immutable like the original: its arrays are read-only
  (a deep copy used to give writable arrays).
- `PointsLattice.get_all_points("C")` returns a C-contiguous array (it was a transposed,
  F-contiguous view); the values are unchanged. The C++ lattice builds the points in the order
  asked for, so no transpose is left to return.
- **Results are NumPy arrays that do not own their data**: a tabulation, rule or matrix is a C++
  buffer handed to NumPy without a copy (`flags.owndata` is `False`), so `ndarray.resize` raises
  on it where it used to work; copy the array first.
- **Dtype arguments in another byte order** (`">f8"`, `np.dtype(">f4")`) give native-order
  results; the C++ library computes in native `float` or `double`, and the previous release cast
  to the requested order. `compute_lagrange_to_bernstein_1d` and
  `compute_bernstein_to_lagrange_1d` now accept such a dtype, which they refused with
  "Output array has dtype ...".
- **Integer-like counts and degrees are accepted** by the 1D rules, `create_lagrange_points_lattice`
  and the change-of-basis builders: an object with `__index__` (or a 0-d integer array) is
  converted as an integer by the compiled binding, where the previous release raised `TypeError`
  or NumPy's "Series must have maximum degree of at least 1". The 1D and tensor tabulations and
  `gauss_legendre_quadrature` refuse them as before (a `float` `ndim` there is now the binding's
  `TypeError`; it used to be accepted).
- **No `RuntimeWarning` from the tabulations** at infinite or subnormal points: the values are
  the same, computed in C++ rather than through NumPy operations that warned.
- **A `PointsLattice` of strings is refused** ("could not convert string to float"); it used to
  be built with a string dtype no tabulation could use (non-float coordinates are converted to
  float64, see above).
- **Counts and degrees outside the annotated types or past memory** may be refused with another
  exception or message than before, because the C++ library's binding and allocation now see
  them first. In the 1D rules, `create_lagrange_points_lattice`, the 1D tabulations and the
  change-of-basis builders, a count or degree that is not an integer (a float, even `2.0`, a
  string, `None`) or an integer outside the int64 range is a `TypeError` from the compiled
  binding; the previous release raised assorted `ValueError`, `OverflowError`, `IndexError`,
  `MemoryError` and `TypeError`s, and some rules accepted it (a float count in the Lobatto and
  Chebyshev rules, `2**63` and `2**63 - 1` in the two Chebyshev ones). A `bool` is accepted as
  the integer it is. A degree above `2**31 - 1`, the C++ `int`, is a `ValueError` ("exceeds the
  largest supported degree") in the 1D and tensor tabulations and the builders; a
  change-of-basis matrix too large to allocate is a `ValueError` ("... more elements than fit in
  memory") raised before any work; an allocation that fails in C++ is a `MemoryError` reading
  "std::bad_alloc" (a 1D tabulation's output is still allocated by NumPy, with NumPy's text); and a rule of `2**62` points is a `ValueError` naming the C++ container's
  limit where NumPy raised "array is too big" or a `MemoryError`. `gauss_legendre_quadrature`
  still converts its counts (not `ndim`) with `int()` and checks `ndim` first (a `bool` `ndim` is now quoted
  as `1` in its message), and the tensor tabulations still refuse a non-integer degree with "All
  degrees must be non-negative integers". The 1D tabulations convert their points before
  checking the degree, so a call with both invalid reports the points.
- **An invalid `funcs_order`** in the tensor tabulations is a `ValueError` ("funcs_order must be
  'C' or 'F'") checked first. The previous release treated it as `'C'` for an array of points and
  raised NumPy's `einsum` error for a `PointsLattice`; an unchecked value is a silent ordering.
- `tensor_product_quadrature` accepts any iterable of `(nodes, weights)` pairs (an iterator
  used to raise `TypeError` for want of `len`): the pairs are converted once, in order, for the
  C++ call. So an empty iterator is "rules must have at least one axis" and a non-iterable a
  `TypeError` reading "... is not iterable" rather than "... has no len()".
- **Which of two invalid arguments is reported** follows the wrappers' order: the Lagrange
  variant first (before points, dtype, `out` and counts, except the tensor `tabulate_lagrange`,
  which checks its degrees first), then the dtype, then the points, then sizes; a lattice's
  complex coordinates are reported before its empty ones. A non-integer degree in the 1D
  tabulations reads "'<=' not supported" (the wrapper's range check) where it read "'<' not
  supported".
- **A parallel tabulation can fail to start pool threads** under a tight address-space limit
  (`ulimit -v`): the call raises `RuntimeError` ("Resource temporarily unavailable"), and
  `pantr.set_num_threads(1)` runs it on the calling thread.
- When both the size (`n_pts`, `degree` or a lattice's counts) and `dtype` are invalid, the
  quadrature functions and the change-of-basis builders report the `dtype` first, because the
  wrapper selects the `float` or `double` C++ function before calling it; each is reported as
  before when it is the only invalid argument. The private imports `pantr.quad` and
  `pantr.change_basis` used to re-export by accident (NumPy's `chebyshev` and `legendre`,
  `functools`, `comb`, a few pantr functions; `Callable` from `pantr.change_basis`) are gone from
  their namespaces. Other names that modules imported for their own use changed too, none in
  `__all__`: `pantr` no longer has `sys`, `logging`, `threading` or `TYPE_CHECKING`, and
  `pantr.geometry` no longer has `Final`; `pantr.geometry`, `pantr.transform` and
  `pantr.bspline.spanwise_element_extraction` gain `ext` and `Any`, and the last also `cast` and
  `math`.
- **`AABB`, `AffineTransform` and the `Bezier` value type run in pantr's C++ library**
  (`pantr.geometry`, `pantr.transform` and `pantr.bezier.Bezier` are thin wrappers over it;
  names, signatures and defaults are unchanged, and messages too except as listed below).
  Results can move in the last bits: Bézier contractions are summed point by point in C++ instead of by
  `einsum`/`tensordot` (on a lattice, in whichever order of directions writes fewer values),
  the 1D evaluation seeds its recurrence with an exact integer power instead of `pow`, a
  polynomial curve's derivative is evaluated on its hodograph (the forward differences of its
  control points, a Bézier of lower degree) instead of the derivative basis, which is several
  times faster, and affine maps and transforms are applied by plain loops instead of BLAS.
  Evaluation, and `AffineTransform.__call__` on many points, run on pantr's thread pool with the
  GIL released (NumPy's `@` ran on BLAS's threads). Where a result overflows, the plain loops can
  leave NaN where BLAS left `inf` (or the reverse), and NumPy's `RuntimeWarning`s for overflow and
  invalid values in these operations are no longer emitted. The sign of a zero result can differ (the values
  compare equal): the `-0.0` against `+0.0` tie in `AABB.union` and `intersect`, a zero bound
  from `AABB.transform`, a zero entry of `AffineTransform.inverse`'s offset.
- A derivative of a polynomial `Bezier` above its degree in some direction is computed as the
  exact zero it is, without the derivative table, at any order: an order of `2**31 - 1` or more is
  refused as "derivative order N is too large" (`ValueError`), where the table used to be
  allocated and fail with a `MemoryError` past memory. At a point with a NaN or infinite
  coordinate it is NaN; the previous release gave NaN only when such a coordinate lay in a
  direction whose derivative order was below its degree, and zero otherwise. A component whose
  control points hold a NaN or an infinity is NaN there too, as in the previous release.
- At a point with an infinite coordinate, derivatives within the degree can be NaN where the
  previous release gave `inf` or `-inf` (or the reverse), since the evaluation order differs.
- **A `Bezier` is immutable**, as the C++ values are (they are shared rather than copied, which
  is what makes them cheap to pass and safe across threads): the constructor copies the control
  points, so a later write to the array it was given no longer changes the Bézier;
  `control_points` is a read-only view; `reverse()` returns an independent Bézier (it shared
  memory with the original through `np.flip`); `reverse`, `permute_directions` and `transform`
  with `in_place=True` replace the value the object holds, so a `control_points` array read
  before the call keeps the values it had. The conversions between `Bezier` and `Bspline` with
  `copy=False` are described with `Bspline` below.
- **`Bezier` keeps `float32` and stores every other real dtype as `float64`**: integers as
  before, and now booleans, `float16`, `longdouble` and byte-swapped arrays (`">f4"` becomes
  native `float32`). The previous release stored those dtypes as given and then failed in
  evaluation (or, for booleans, computed in boolean arithmetic). Complex control points are a
  `TypeError`. The C++ library instantiates the two storage types only.
- **`Bezier`, `AABB` and `AffineTransform` pickle and copy explicitly** (`__reduce__`; for
  `Bezier` also `__copy__` and `__deepcopy__`, which share the immutable value), since they now
  hold a C++ value Python cannot pickle by itself. A deep copy is immutable like the original:
  its arrays are read-only, where they used to be writable. A `Bezier` or `AffineTransform`
  pickled by the previous release still loads: its plain attributes rebuild the value.
- `AABB.lo` and `hi`, `AffineTransform.matrix` and `offset`, `Bezier.control_points` and the
  Bézier results are NumPy arrays over C++ buffers that do not own their data
  (`flags.owndata` is `False`); the read-only ones cannot be made writeable
  (`flags.writeable = True` raises `ValueError`, where `AABB.lo` and the matrix of an
  `AffineTransform` used to allow it, being arrays the object owned). `Bezier.control_points` is a
  cached property and `AABB` has an extra slot; assigning or deleting `control_points` is
  refused as before.
- `AffineTransform.inverse` refuses a matrix whose LU factorisation meets a NaN pivot
  ("Cannot invert a singular affine transformation."), as it refuses an exactly zero one;
  NumPy returned NaNs there or raised, depending on where the NaN sat. One rule for the C++
  library, NumPy's for the zero pivot. Which numerically singular matrices meet an exactly zero
  pivot also changes, since Eigen's elimination rounds differently from LAPACK's:
  `[[1, 2, 3], [4, 5, 6], [7, 8, 9]]` is now inverted (to entries of order `1e15`, noise, as any
  inverse of it is) where it was refused, and some other near-singular matrices are refused where
  they were inverted. A matrix with a zero row or a zero column is refused as before. A matrix
  with equal rows is refused up to 16 dimensions (the previous release inverted some of them to
  noise, depending on BLAS rounding); above that size neither library refuses them reliably. Results can move in the last bits for a well-conditioned matrix;
  for an ill-conditioned one they move within the bound the condition number gives.
- `AABB.transform` given an offset without `ndim` entries is a `ValueError` ("affine.offset must
  have shape ..."). NumPy broadcast a one-entry or 0-d offset to every axis and raised a
  broadcasting error for other lengths; the C++ library checks every input.
- **Inputs outside the annotated types, and calls with two invalid arguments**, in
  `pantr.geometry`, `pantr.transform` and `Bezier`, may raise another exception or message than
  before, since the compiled binding converts an argument (an index, a float) before the checks
  run and most checks now run in C++: for example a `bool` direction can be quoted as `1`, a
  non-numeric `factor` or `angle` is a `TypeError` from the binding before any range check, an
  integer outside the int64 range for a `direction`, `axis`, `ndim`, `n`, `dim`, `component` or
  degree increment is a `TypeError` from the binding (it was a `ValueError` from the range
  check), and a `center` of the wrong rank in the factories reports its ravelled shape. A `bool`
  given for an integer is the integer it is (`True` is `1`) everywhere: `AABB.empty(True)`,
  `AABB.unbounded(True)`, `AffineTransform.identity(True)` and `Bezier.permute_directions` with
  `bool` entries are accepted where they were a `TypeError`; `AffineTransform.shear` with a `bool`
  `component` or `direction` (`True` or `False`) shears along that axis (the previous release used
  it as a mask); `Bezier.evaluate_derivatives(points, True)` and a list of `bool` orders are the
  first derivative; the previous release raised `ValueError` for a surface or volume and, for a
  curve, returned the table of orders 0 and 1 with an extra axis. `False` is order 0 (it raised
  `IndexError` for a curve). Messages can still echo a `bool` as given. Bounds and split
  values given as NumPy scalars are converted to `double` by the binding, whatever their
  precision: `restrict` with two `np.float32` bounds on a `float64` Bézier computes in `float64`
  (it computed in `float32`, because both bounds kept their `float32` type).
- **Under a tight address-space limit** (`ulimit -v`), the first parallel `Bezier.evaluate` or
  `AffineTransform.__call__` can fail to start pool threads, as the tabulations can (above):
  `RuntimeError` ("Resource temporarily unavailable") or `MemoryError` ("std::bad_alloc"), and
  `pantr.set_num_threads(1)` runs it on the calling thread.
- The private modules `pantr.bezier._bezier_core`, `_bezier_eval`, `_bezier_derivative`,
  `_bezier_compose`, `_bezier_collapse`, `_bezier_split`, `_bezier_slice` and `_bezier_restrict`,
  and `_bezier_degree._degree_elevate_bezier`, are gone with the Numba kernels they held, as are
  the private helpers `pantr.geometry._BOUNDS_NDIM`, `_BOUNDS_AXIS_LEN` and `_require_same_ndim`,
  `pantr.transform._apply_center` and `_with_optional_center`, the helpers
  `pantr.bezier._bezier_product._multiply_bezier`, `_multiply_nonrational`, `_multiply_rational`,
  `_ensure_rational_ctrl` and `_append_unit_weight_column`,
  `_bezier_utils._tabulate_Bernstein_basis_1D_core`,
  `_bezier_degree._degree_elevate_bezier_1d_core` and `_tabulate_Bernstein_basis_1D_serial_core`,
  and the attribute `Bezier._control_points`, whose work is now done in C++.

- **Degree reduction (`Bezier.reduce_degree`, `degree_reduction_error`, `minimize_degree`) and
  fitting (`interpolate_bezier`, `fit_bezier`) run in pantr's C++ library**; `pantr.bezier` is
  now a thin wrapper over it, with the names, signatures and defaults it had. The reduction
  operators are assembled in exact rationals as before (now Boost.Multiprecision) and are the same
  bits. `reduce_degree` reproduces the previous release's values bit for bit on `float32` and
  `float64` (measured over random, constructed and special-value inputs).
  `degree_reduction_error` sums its Gram contraction in another order and
  moves within that contraction's rounding, which grows with the degree: from the last bits at
  low degree, to about `1e-6` relative at degree 20 for random coefficients (`1e-1` for smooth
  ones), `1e-3` at degree 25 and tens of percent and more near degree 30, where the
  previous release's own value was as far from the exact one; its docstring no longer calls the
  value exact. `minimize_degree` rests its decisions on the same contraction: it makes the
  previous release's decisions up to degree about 23, and above that its final degree can differ
  (neither is reliably the exact greedy answer there). `degree_reduction_error` and
  `minimize_degree` no longer emit NumPy's `RuntimeWarning`s (invalid value, overflow) on
  non-finite or overflowing control points; the results are the same, except `minimize_degree`
  of non-finite control points (under "Fixed"). The fits' singular value
  decomposition is Eigen's instead of LAPACK's, so a fit moves within the bound the Vandermonde
  matrix's conditioning gives (a few units in the last place on a small well-conditioned grid,
  growing with the node count and the conditioning).
- **`fit_bezier` and `interpolate_bezier` with `float16`, `longdouble` or byte-swapped values
  compute in `float64`** (nodes included) and return a `float64` Bézier (also for byte-swapped
  `float32`, which `Bezier` itself would store as native `float32`). `fit_bezier` failed in the previous release's Numba basis kernel
  (`NotImplementedError` for `float16`, a Numba `TypingError` for `longdouble` and byte-swapped
  arrays) whenever a direction had more than one node, and returned the values' dtype with one
  node per direction. `interpolate_bezier` returned `longdouble` for `longdouble` values, and the
  values' dtype with one node per direction; it now returns `float64` in both cases.
- **`reduce_degree`, `degree_reduction_error` and `minimize_degree` accept a Bézier built from
  `float16`, `longdouble`, boolean or byte-swapped control points**, which `Bezier` now stores as
  `float64` (or native `float32`). For `float16`, `longdouble` and byte-swapped arrays the
  previous release failed in its kernels (`NotImplementedError`, a Numba `TypingError`). For
  boolean control points its `reduce_degree` returned a
  boolean Bézier whose every point was `True` (silently wrong), `degree_reduction_error` raised
  NumPy's boolean-subtract `TypeError` and `minimize_degree` a `ValueError` ("... not inexact");
  all now compute on the `float64` values.
- **A NaN or infinite node in `fit_bezier` or `interpolate_bezier`** (or a scattered point), in a
  direction with more than one node, raises `ValueError` ("SVD did not converge"), as before, but
  no longer `numpy.linalg.LinAlgError` (a `ValueError` subclass), since the decomposition is no
  longer NumPy's.
- **A NaN, infinite or negative `tol`** in `fit_bezier`, `interpolate_bezier`, `fit_bspline`,
  `interpolate_bspline`, `l2_project_bspline`, `pantr.multipatch.detect_interfaces` and
  `pantr.multipatch.MultiPatch` raises `ValueError` ("tol must be finite and non-negative, got
  nan"), as do the distributed fits in `pantr.mpi`. The
  Bézier fits, and the B-spline fits whenever their system is rectangular or singular, used to
  truncate every singular value and return all-zero control points; `interpolate_bspline`,
  `l2_project_bspline` and `fit_bspline` on a regular square system never read `tol`, so a NaN or
  infinite one was ignored and now raises. `detect_interfaces` returned no interface for a NaN
  `tol` and every pair of faces for an infinite one; so did `MultiPatch` when it detected the
  interfaces, and with an infinite `tol` it accepted a supplied interface between patches that do
  not touch. A negative `tol` kept every singular value, an exactly zero one included, and the
  solve divided by it: the B-spline fits (a rectangular system with zero columns, for example
  nodes that leave a basis function without support) and the Bézier fits returned all-NaN
  control points, with no warning, and `detect_interfaces` returned no interface for a negative
  relative tolerance (the previous release warned in the fits). Zero stays accepted and means
  "drop only the exactly zero singular values": `fit_bezier` and `interpolate_bezier` at `tol=0`
  used to return NaN on a rank-deficient system (six samples at one node) and are now finite, as
  the B-spline fits already were at `tol=0`. The same checks are in the C++ API (`value_error`),
  where `bspline::interpolate`, `bspline::l2_project` and `mpi::interpolate_distributed` also
  refuse `tol` before they call the function (they sampled it first).
  `interpolate_bezier`, `interpolate_bspline`, `l2_project_bspline`,
  `interpolate_bspline_distributed` and `l2_project_bspline_distributed` check `tol` before they
  call the function to project, so a non-finite `tol` is reported even where the
  function would raise its own error, which used to come first.
- **A negative `degree` for scattered `fit_bezier` nodes** is a `ValueError` ("degree must be
  non-negative"); the previous release raised `IndexError` for `-1` and NumPy's "negative
  dimensions are not allowed" below it. An empty sequence of node arrays is a `ValueError`
  ("fit_tensor: values need ... one node array ... per direction") for scalar or 1-D values; the
  previous release returned a Bézier. An empty node array is a `ValueError` ("bernstein_pinv needs 0 <=
  degree < len(nodes) ..."); it was an `IndexError`.
- **Inputs outside the annotated types** of `fit_bezier`, `interpolate_bezier` and
  `minimize_degree`, as for `Bezier` above, can be accepted where they were refused or refused
  with another exception and message, since the binding converts `tol` to a `double`: a NumPy
  `float16`, `longdouble` or `bool` scalar, a 0-d array, a `Fraction` or a `Decimal` `tol` is
  accepted. A one-element array `tol`, accepted before by all three, is now a `TypeError`; a list
  or a string was and is a `TypeError`, with a new message.
- The private modules `pantr.bezier._bezier_degree` and `_bezier_utils`, and the helpers
  `_bezier_interpolate._bernstein_interpolate`, `_bernstein_vandermonde_svd`,
  `_build_bernstein_pinv`, `_build_nd_bernstein_vandermonde`, `_fit_from_scattered` and
  `_fit_from_values`, are gone with the Numba kernels and NumPy code they held, whose work is now
  done in C++.
- **`BsplineSpace1D`, `BsplineSpace`, the knot factories (`create_uniform_open_knots`,
  `create_uniform_periodic_knots`, `create_cardinal_knots`, `create_uniform_space`) and
  `get_greville_abscissae` run in pantr's C++ library**; names, signatures, defaults and messages
  are unchanged except as listed below. The knot vectors, knot classes, tolerances, interval
  counts, first-basis indices, cardinal-interval flags, windowed spaces (`restrict`) and Greville
  abscissae are the previous release's to the bit. Basis values and derivatives can move in the
  last bits. On a space with more than one interval the cause is the C++ build fusing a multiply
  and an add on the AVX2 and AVX-512 builds (the generic build reproduces the previous values); a
  Bézier-like space's values come from pantr's Bernstein recurrence (the one
  `tabulate_bernstein_1d` uses), which moves their last bits on every build from degree 3; its
  derivatives move only on the AVX builds, except with `float64` knots and `float32` points, where
  they move on every build. Observed over sweeps of degrees up to 16 on an AVX-512 machine (maxima
  of finite samples, not bounds): values within about 1.7 `degree` units in the last place of the
  type they are computed in; derivatives of order up to 2 within about twice `degree` units in the
  last place of the largest entry of their row, growing at higher orders (at degree 16 to about 27
  `degree` for a Bézier-like space and for a knotted one with repeated interior knots, and about
  8.5 `degree` for a uniform knotted one, where both releases are far from the exact values
  already). The values are held in the points' type, from knot differences formed in the knots'
  type (so a `float32` space's values at `float64` points are accurate to `float32`, as before);
  the derivatives are computed in the knots' type for a knotted space (a `float32` space's
  derivatives at `float64` points are computed in `float32`, as before) and in the points' type
  for a Bézier-like one.
- **The basis tabulations of `BsplineSpace1D` and `BsplineSpace` run on pantr's thread pool and
  release the GIL** for a large batch; results do not depend on the thread count, and
  `pantr.set_num_threads` sets their parallelism. The serial kernel the previous release used for
  fewer than 4096 points is gone (the pool decides from the work per point).
- **`BsplineSpace1D` and `BsplineSpace` pickle and copy explicitly** (`__reduce__`): a space
  rebuilds from its stored knots and tolerance, so the copy equals the original, and a pickle of
  the previous release still loads. `copy.copy` and `copy.deepcopy` of a `BsplineSpace1D` share
  its immutable C++ value; a subclass instance keeps its class and its own attributes through
  copy and pickle, as before.
- **A space is immutable** (its C++ value is; the Python-side cached `domain` can still be
  assigned, as before): `knots` and the arrays of
  `get_unique_knots_and_multiplicity` and `first_basis_per_interval` are read-only views that do not
  own their data, and their `writeable` flag can no longer be set back to `True` (the previous
  release's arrays could be made writeable and written); arrays of a deep copy or an unpickled
  space are read-only views as well (the previous release's `knots` of a deep copy, or of a space
  unpickled with protocol 0 to 4, was a writeable copy, as was a `first_basis_per_interval` array
  cached before the copy; its other arrays were read-only already but could be made writeable).
  `num_basis` and `num_intervals` are read-only properties (assigning to them used to overwrite a
  cached value).
- **A masked knot array is accepted** by `BsplineSpace1D`: its data is used, the mask is ignored,
  and `knots` is a plain read-only array. The previous release refused it with Numba's
  `NumbaTypeError` ("Unsupported array type: numpy.ma.MaskedArray") in a process that had not yet
  passed a plain array of that dtype to `BsplineSpace1D`, and accepted it (ignoring the mask) after
  that; an all-masked array gave "knots must be non-decreasing", and a masked first or last element
  a `UserWarning` ("converting a masked element to nan").
- **`degree=True` or `False` is the integer it is** (`1` or `0`) in `BsplineSpace1D`; the previous
  release failed in Numba's typing (`TypingError`) on every knot vector that reached its kernels.
- **A `float32` point array on a `float64` Bézier-like space** is accepted by
  `BsplineSpace1D.tabulate_basis` (tabulated in `float32`, the points' dtype) and by
  `BsplineSpace.tabulate_basis` with such a direction (in the space's dtype at scattered points,
  the lattice's on a lattice), and points of a dtype other than the space's by a one-direction
  `BsplineSpace.tabulate_basis` (in the space's dtype): the previous release refused `float32` /
  `float64` swaps, and integer or boolean points on a `float32` space, with "Output array has dtype
  ..." (`tabulate_basis_derivatives` accepted them, and still does), `float16` points with
  `NotImplementedError` and `longdouble` points with a Numba `TypingError`; the last two are now
  accepted by `BsplineSpace.tabulate_basis` of any dimension. A list of points, a tuple or any
  object with `__array__` is accepted by `BsplineSpace.tabulate_basis`, which raised
  `AttributeError` ("... has no attribute 'ndim'"); a `numpy.matrix` or a `memoryview` is accepted
  too (they raised `ValueError` and `TypeError`).
- **`tabulate_basis_derivatives` raises `ZeroDivisionError` at every batch size** when the
  derivative recurrence divides by zero, at order `n_deriv >= 1`. No divisor is zero inside the
  domain; it happens where the knot differences cancel, at a point far outside the domain with
  `validate=False` (`-1e20` on `[-1, 0, 0, 0, 1, 1, 1]` at degree 2), or at a point of the
  tolerance band beside a span shorter than the rounding of its offset (`-1e-15` on
  `[-1, 0, 0, 1e-32, 1, 1, 1]` at degree 2 with `snap_knots=False`). At degree 0 it never does.
  The previous release raised it below 4096 points and returned without an error for a larger
  batch. (A point at or within the tolerance of a domain end beside an empty span no longer
  divides by zero: see *Fixed*.)
- **No `RuntimeWarning` from `create_uniform_open_knots`, `create_uniform_periodic_knots` or
  `BsplineSpace1D`** at an infinite domain end or a span that overflows the dtype; the knot vectors
  and tolerances are the same.
- **Inputs outside the annotated types, and integers past 64 bits**, in `BsplineSpace1D`,
  `BsplineSpace` and the knot factories raise another exception or message than before, since the
  compiled binding converts a degree, a count, a continuity, an `n_deriv` or a `restrict` bound to
  a 64-bit integer before the C++ checks run (the Python-side checks of the knots, and NumPy's
  allocation for a positive `n_deriv`, still come first): a finite non-negative `float` degree in
  `BsplineSpace1D` is a `TypeError` from the binding (it was Numba's `TypingError`; a negative,
  infinite or too-large one was a `ValueError`); a `float`, a NumPy `bool_` or a one-element array
  as a count, degree or continuity in the three knot factories is a `TypeError` with the binding's
  message (NumPy's message, or accepted, before; a one-element array as `create_cardinal_knots`'s
  count was a `ValueError`), and `create_uniform_space` is unchanged; a Python integer outside the
  64-bit range as a degree, a count, a continuity or a `restrict` bound is a `TypeError` (it was
  the range check's `ValueError`, or in a factory NumPy's `IndexError`, `OverflowError` or
  `ValueError`); as `n_deriv`, a negative one is a `TypeError` and a positive one still NumPy's
  `ValueError` ("Maximum allowed dimension exceeded"). A knot count past a quarter of
  `long long`'s range (2**61 - 1) is a `ValueError` ("knot vector too large"), one past
  `std::vector::max_size()` below that a `ValueError` ("cannot create std::vector larger than
  max_size()"), and an allocation that fails below it a `MemoryError` (`std::bad_alloc`), where
  NumPy raised `IndexError`, `MemoryError` or its own allocation error. Tabulating on an empty
  `BsplineSpace([])` at an `(n, 0)` point array raises `AttributeError` (it was an `IndexError`).
- The private module `pantr.bspline._bspline_basis_multidim`, and the helpers
  `_bspline_basis_core._tabulate_Bspline_basis_1D_impl`, `_tabulate_Bspline_basis_deriv_1D_impl`,
  `_find_spans_and_first_basis`, the Bernstein-like and serial kernels and `_PARALLEL_MIN_NUM_PTS`,
  `_bspline_knots._knot_scale`, `_knot_tolerance`, `_KNOT_MERGE_SAFETY`,
  `_check_snapping_kept_an_interval`, `_check_space_has_an_interval`, `_validate_knot_input`,
  `_get_last_knot_smaller_equal_impl`, `_bspline_space_1d._cached_unique_knots_and_multiplicity`,
  and the private methods and cached attributes of `BsplineSpace1D` (`_snap_knots`,
  `_validate_input`, `_get_domain_indices`, `_left_end_open`, `_right_end_open`,
  `_bezier_like_knots`, `_first_basis_per_interval_cached`), together with
  `_bspline_basis_core._normalize_points_1D`, `_reshaped_out`, `_validate_out_array`,
  `_compute_final_output_shape_1D`, `_compute_final_output_shape_1D_deriv`,
  `_tabulate_Bernstein_basis_1D_impl`, `_tabulate_Bernstein_basis_deriv_1D_core`,
  `_tabulate_Bernstein_basis_deriv_1D_serial_core` and `_bspline_knots._validate_float_dtype`, are
  gone with the Numba kernels and
  NumPy code they held, whose work is now done in C++.
- **`Bspline` and `SpanwiseElementExtraction` are C++ values** behind their Python classes, and
  every `Bspline` operation of this section's list runs in C++: evaluation and derivatives, knot
  insertion and removal, `to_open_bspline`, `to_periodic`, `subdivide`, `restrict`, `split`,
  `elevate_degree`, `reduce_degree`, the non-rational `derivative`, `slice`, `boundary`,
  `reverse`, `permute_directions`, `transform`, `to_bezier` and `to_beziers`, together with
  `BsplineSpace1D.insert_knots`, `subdivide` and its three `tabulate_*_extraction_operators`.
  (`multiply`, `locate` and the rational `derivative`, which uses `multiply`, run in C++ as well,
  see below.)
- **`Bspline.control_points` is a cached property**, as `Bezier.control_points` is (it was a
  plain property); assigning or deleting it is refused as before.
- **`pantr.bspline.multilevel_extraction` no longer exposes `SpanwiseElementExtraction`**, which it
  imported for its own use and has no `__all__` to withhold; import it from `pantr.bspline` or
  `pantr.bspline.spanwise_element_extraction`. The module now also shows `Any`, `copy` and `ext`
  (the compiled extension).
- **A `Bspline` is immutable**, as a `Bezier` is: the constructor copies the control points
  (into a C-contiguous array whatever the input layout), so a later write to the array it was
  given no longer changes the B-spline; `control_points` is a read-only view that cannot be made
  writable; the B-splines returned by `reverse`, `slice`, `boundary` and `permute_directions`
  hold read-only, C-contiguous control points (`reverse()` returned a view of the original
  through a flip in most cases, and the others writable arrays); `reverse`, `permute_directions`
  and `transform` with `in_place=True` replace the value the object holds (and, for the first
  two, its space), so an array read before the call keeps its values and `control_points` is a
  new array afterwards. `is_rational` is the `bool` of the argument given (it returned the
  argument as given). `evaluate_derivatives` returns an array owning its data (it could be a view).
  `Bezier.to_bspline(copy=False)` and `create_from_bezier(copy=False)` copy, so the B-spline no
  longer shares the Bézier's array. `Bspline.to_bezier(copy=False)` and
  `create_from_bspline(..., copy=False)` share the B-spline's own buffer, read-only, so an
  in-place operation on the B-spline no longer shows in that Bézier; for a B-spline that is not
  open, the Bézier retains one copy of the open form's control points where the previous release
  retained more, although the conversion's peak memory is higher. Constructing a `Bspline`
  therefore takes time proportional to its control points, where it took a constant time, plus
  the call that builds the compiled value.
- **`Bspline` and `SpanwiseElementExtraction` pickle and copy explicitly** (`__reduce__`,
  `__copy__`, `__deepcopy__`, which share the immutable value). Subclasses and their attributes
  survive. A `Bspline` pickled by the previous release still loads; one pickled now does not load
  in the previous release. The cached Bézier decomposition and point-inversion state of a
  `Bspline` are not pickled, so a B-spline on which `locate` ran now pickles with protocols 0 and
  1 too (it raised there).
- **Values move in the last bits**, since the C++ code orders its sums and products differently
  and the build may contract multiply-adds. In samples of a few hundred random B-splines (one to
  three directions, degree up to 5, open, non-open and periodic knots, rational and polynomial,
  `float32` and `float64`, two instruction sets), the largest difference seen against the previous
  release, in units of `eps * max(1, |largest value|)` of the dtype, was: evaluation 2.5,
  derivatives 38 (rational `float32` on a lattice; 12 otherwise), knot insertion, `subdivide`,
  `to_periodic`, `to_open_bspline`, `restrict` and `split` 4.0, `elevate_degree` 5.1,
  `reduce_degree` 3.5, `derivative` 22, `slice` 2.9, `boundary` 1.4, `to_beziers` 3.1, the Bézier
  extraction operators 1.0, the Lagrange extraction operators 2.5, the extraction applications
  4.3. These are maxima of samples, not bounds. Knot vectors are unchanged. Knot removal removes
  the same knots with the same control points on the generic instruction set; `reverse` and
  `permute_directions` give the same values, and `transform` gives the same values on the
  default build and differs by up to 1.8 of these units on the generic instruction set. The cardinal extraction operators inherit the differences of the
  cardinal-to-Bernstein matrix computed in C++ (above), which grow with the degree and with
  non-uniform knots (largest seen: 22 at degree 3 and 1 383 at degree 5 for uniform open knots on
  one instruction set, 3 426 at degree 5 on another, 29 904 at degree 5 on non-uniform knots).
- **`Bspline` evaluation runs on pantr's thread pool**, as do the batch applications of
  `SpanwiseElementExtraction` and the decomposition of `to_beziers` (whose Python Bézier objects
  are then built with the GIL held), with the GIL released. A lattice of two or more directions
  is contracted direction by direction; the value on such a lattice and at the same points agree
  to rounding, as before. A one-direction B-spline with Bézier-like knots is evaluated through the
  Bernstein basis, as several directions already were. A one-direction `PointsLattice` of the
  other float dtype is evaluated with the basis in the lattice's dtype (it was the B-spline's).
- **`Bspline.evaluate_derivatives` checks `orders` as integers in every dimension.** With one
  direction, `len(orders) != 1` raises `ValueError` "len(orders) must equal spline.dim (1), got
  n" (the previous release raised `IndexError` for `[]` and ignored the extra entries otherwise),
  and a negative order reads "orders[0] must be >= 0, got -1" (it read "n_deriv must be >= 0,
  got -1"). `orders` may be any iterable of integers (a set, a generator), each going through
  `operator.index`: `bool` and objects with `__index__` are accepted, a float order is a
  `TypeError`, a NumPy scalar passed as the whole of `orders` is a `TypeError` (it was an
  `IndexError`), an order from `2**31` raises `ValueError` "derivative order N is too large"
  (the previous release tried to allocate the derivative table and failed with a `MemoryError`,
  ran out of memory, or from `2**58` raised a NumPy `ValueError`, "array is too big" (from
  `2**63 - 1`, "Maximum allowed dimension exceeded" for a rational B-spline or with two
  directions)) and one from
  `2**63` a `TypeError`. The orders are checked before the
  points.
- **A derivative whose recurrence divides by zero** (where the knot differences cancel, as at a
  point of the tolerance band beside a span shorter than the rounding of its offset) raises
  `ZeroDivisionError` in every dimension and at any number of points. The previous release returned NaN, `±inf` or 0.0 with one direction, and with two or three
  raised up to 4 095 points and returned NaN from 4 096; at such a point an order above the
  degree returned 0.0 with one direction, and with two or three from 4 096 points (it raised
  below), and now raises too.
- A rational B-spline with a zero or NaN weight evaluates to `inf` or NaN without the NumPy
  `RuntimeWarning`s (such as "invalid value encountered in divide") the previous release emitted.
- The out-of-domain messages of `Bspline.evaluate` and `evaluate_derivatives` print the domain
  with Python floats (`(0.0, 1.0)`, not `(np.float64(0.0), np.float64(1.0))`; a `float32` domain
  prints as its `float64` value, `0.10000000149011612`, not `np.float32(0.1)`), and
  `Bspline.slice`'s domain message prints a `float32` domain at `float32` precision (`2e-09`, not
  `1.999999943436137e-09`). With one direction, an invalid `out` is reported before an
  out-of-domain point, as several directions already did.
- **Arguments of the ported `Bspline` operations are read as the C++ entry points take them:**
  - `restrict` and `split` read bounds and values as Python floats: `np.float16` and
    `np.float32` bounds now work (they raised an unrelated "knots must have at least
    2*degree+2 elements" or returned a B-spline restricted to another domain), a `Decimal` or any
    object with `__float__` is accepted, a string is a `TypeError` ("expected a real number, got
    str"), and `split(0, 10**400)` raises `OverflowError` (it raised `ValueError`). For a
    `float32` B-spline, `restrict` counts the knots already at an `np.float64` bound in
    `float32`, as it did for a Python float (the previous release counted at an `np.float64`
    bound in `float64` on NumPy 2, in `float32` on NumPy 1), and compares the bound with the
    domain ends, and the keys that place the cut with the knots, in `float64`; `split` compares
    its value with the domain ends in `float64`, as before for a Python float or an
    `np.float64`. Both take a bound within the tolerance of a knot, by the storage-type
    comparison, as that knot (see the `Fixed` entry for #6); the count and the cut can still
    disagree on a bound (#38, open).
  - `remove_knots`' `tol` is read as a Python float: `np.float16`, `Decimal`, `Fraction` and
    objects with `__float__` are accepted (the previous release refused them); on NumPy 2.4 and
    later a one-element array is a `TypeError` (it was accepted), while earlier NumPy versions
    convert it with a `DeprecationWarning`; a list or tuple is still refused, now with a
    `TypeError` instead of Numba's `TypingError`.
  - Directions, axes, counts, `regularity`, `num` and permutation entries go through
    `operator.index`: a float is a `TypeError`, where `subdivide(2, regularity=1.0)` (on
    `Bspline` and on `BsplineSpace1D`) and `remove_knots(..., num=1.0)` were accepted,
    `Bspline.subdivide([1.0])` skipped the direction and `[0.5]` raised `ValueError`; a float, a
    `bool` array or another non-integer axis or direction is a `TypeError` (some were a
    `ValueError`, from the range check that ran first); objects with `__index__` are accepted, as
    is a list of booleans as a permutation; `remove_knots` accepts a 0-d integer `num` (it raised
    Numba's `TypingError`). `boundary`'s `side` keeps the previous handling.
  - An integer argument past 64 bits is reported saturated at `9223372036854775807` in the
    message, and `subdivide(10**30)` (on `Bspline` and `BsplineSpace1D`) raises `ValueError` "...
    would insert more knots than an array can hold." (NumPy's "Maximum allowed size exceeded"
    before).
  - Messages print values as floats where they echoed an integer argument ("got 1.0.", "value
    2.0 is outside"), `True` as `1`, and list every out-of-domain knot to insert at full
    precision without NumPy's array formatting. `insert_knots` checks that every direction's
    `new_knots` is one-dimensional before inserting any.
  - A singular least-squares system in `to_periodic` would raise `ValueError` naming periodic
    control points past the largest finite value (`numpy.linalg.LinAlgError`, a `ValueError`
    subclass, before); no input reaching it was found.
- **Inputs outside the annotated types, and calls with two invalid arguments, in `Bspline` and
  `SpanwiseElementExtraction`** can raise another exception or message than
  before: a conversion error (of an index, a real value, a Lagrange variant or the orders) is
  reported before a range or shape error (for example `slice(10, "x")` is now a `TypeError` for
  the value, where it was a `ValueError` for the axis, and `SpanwiseElementExtraction` of a
  periodic space with an invalid variant raises `ValueError` for the variant, where it raised
  `NotImplementedError`), and an object that is not a space, or `orders=1.0`, fails with another
  message. A `Bezier` with the B-spline's number of directions, dtype and rank given as `other`
  to `multiply` raises `TypeError` from the binding, where it raised `AttributeError` ("... has no
  attribute 'space'").
- **`SpanwiseElementExtraction` takes any number of directions** (its `apply` family raised
  `NotImplementedError` beyond three) and **any memory layout** for the operand, `out`, `scratch`
  and the cell indices, through a temporary where needed. The previous kernels raised Numba's
  typing errors for strided and some Fortran-ordered arrays, and for a masked array until the
  function had been called once with an ordinary array in the process (afterwards it was
  accepted), and returned wrong values
  for a Fortran-ordered matrix in one-cell `apply_MT_K_M` and `apply_M_K_MT` with two or three
  directions. A masked `out` of `BsplineSpace1D.tabulate_*_extraction_operators` is accepted on
  every call (it was refused until the function had been called once with an ordinary array in
  the process). `compact_ops_1d`, `idx_maps_1d` and `is_identity_mask_1d` are read-only views
  over the C++ value. A first argument that is not a `BsplineSpace` raises `AttributeError` for
  `None` and `TypeError` for a `BsplineSpace1D` (both raised `AttributeError` on `.spaces`). When
  a call has two faults, a read-only or wrongly typed `scratch` is reported before a too-small
  one. `ExtractionStructView` keeps its fields, now holding those views; the Numba kernels it was
  meant to feed are gone.
- **`Bspline.multiply` and the rational `Bspline.derivative` run in pantr's C++ library**; names,
  signatures, defaults and messages are unchanged except as listed here and in the entries on
  inputs outside the annotated types above. The rational `derivative` is the quotient rule over
  `multiply`, so it moves with it.
  - **Product values move in the last bits; knot vectors do not.** The knot vectors, degrees,
    boundary types (open, periodic or unclamped, per direction), tolerances, rank, dtype and
    `is_rational` of a product are the previous release's to the bit in all 1 811 random products
    sampled and in 960 more that pair each boundary type with each of the three (degrees 0 to 3,
    polynomial and rational, `float32` and `float64`). The control points are not: the C++ code
    orders its sums and products differently, and solves the least-squares projections (onto the
    minimal product knot vectors, and onto a periodic boundary) by a banded QR where
    the previous release called LAPACK's SVD-based solver through NumPy. The projection and the
    periodic conversion have full column rank at positive degree, so the QR solves them
    without a rank test, keeping singular values that solver's cutoff dropped at high degree,
    which moves coefficients but not values; there the SVD (Eigen's) solves only what the QR
    cannot, such as a degree-0 product with a basis function of empty support. The unclamped
    conversion's system is the identity but for a block at each end of at most `min(p, q)` rows,
    for operand degrees `p` and `q`: it copies the other coefficients and solves each block by the
    SVD, truncated at numpy's cutoff for the block's size rather than the whole system's, and in
    `float32` never below `eps(float32)` relative (#190). As observed, that floor keeps the
    `float32` coefficients of uniform operands small, and most products unclamped in two
    directions of high degree within that bar; on operands whose exterior knots cluster at an
    end it loses accuracy the previous cutoff kept (#221).
    For a product with an open direction the cost of the projection onto the minimal knot vectors
    grows linearly with the number of intervals rather than with its cube, its matrix held by its
    banded rows (#182); the conversion to a periodic or unclamped boundary forms its system from
    the banded rows of two Oslo matrices, where the previous release multiplied them dense at a
    cost cubic in the number of coefficients (#187). A periodic direction solves it held by
    those rows and the columns the wrap makes dense, an unclamped one by its two end blocks
    (#190), so for one coordinate and no other direction the conversion costs about what forming
    its system does. A NaN or infinite control point no longer sends these least-squares solves
    to the SVD: a column of control points along the direction, at one coordinate, whose
    right-hand side holds one is NaN throughout, unsolved, and the others are solved as for
    finite data (#188). Over 1 575 of the random products
    (one to three directions, open,
    unclamped and periodic operands in any pairing, polynomial and
    rational, `float32` and `float64`, domains of length 3e-4 to 3e3), the largest difference seen
    against the previous release, in units of `eps * max(1, |largest control value|)` of the
    dtype, was 182 for `float64` and 29 for `float32`; it was 69 and 3.1 when all operands were
    open, so the largest differences are those of products with a periodic or unclamped operand.
    The 960 paired products differed by at most 7.6 (`float64`) and 4.4 (`float32`). These are
    maxima of samples, not bounds. On domains of other lengths the largest seen in `float64` was
    also 182; in `float32`, three two-direction products differed by up to `8.4e6` units, all
    of them products in which the previous release read control points it had never written (see
    the `multiply` entry under Fixed). In those products the projection is also rank deficient,
    so the two releases' minimum-norm solutions can differ by thousands of units in `float64` as
    well, even where the unwritten control points are zero.
  - **The rational `derivative` moves in the last bits as well**, with the same knot vectors,
    degrees and boundary types to the bit (485 sampled derivatives, `keep_degree` either way). Over
    420 of them (one or two directions, open or periodic differentiated direction, `float32` and
    `float64`, domains of length 3e-4 to 3e3) the largest difference was 7.0 units, as above, in
    `float64` and 23 in `float32`.
  - **A rational `derivative()` of a direction of degree 1 that is not clamped at both ends**
    (unclamped, or clamped at one end only) returns the derivative, open in that direction, for
    either `keep_degree`. The previous release raised `ValueError` ("all the input array
    dimensions except for the concatenation axis must match exactly ..."). A direction of degree 2
    or more that is not clamped is still refused, as above.
  - **A NaN or infinite control point or weight no longer makes `multiply` or the rational
    `derivative` emit NumPy's `RuntimeWarning`s** ("invalid value encountered in ..."; the
    sampled ones were in `add`, `at`, `multiply`, `subtract`, `reduce` and `divide`). With one
    such value placed at random in an operand
    (open, one or two directions, `float32` and `float64`), the previous release warned in 89 of
    300 products and 107 of 200 derivatives and the new release in none. The result is non-finite
    in both releases in all 300 products, and at the same control points in all 200 derivatives;
    the number of non-finite control points can differ between the releases, in either direction.
  - **The domain-mismatch message of `multiply` prints the domain ends as Python floats**
    (`f and g must share the same parametric domain. Got (0.0, 1.0) and (0.0, 2.0).`, or
    `... domain in direction 1. Got ...` for several directions), where it printed NumPy scalars
    (`(np.float64(0.0), np.float64(1.0))`); a `float32` domain prints as its `float64` value
    (`0.10000000149011612`, not `np.float32(0.1)`), as the out-of-domain messages of `evaluate`
    do. Which domains are refused is unchanged: 108 sampled pairs whose domains differ at one end
    by 0.25 to 10 times the tolerance of the first operand's space (open, periodic and unclamped
    operands, `float32` and `float64`) were accepted or refused alike by both releases, as were
    the other mismatches probed.
  - **A rational `derivative()` of a direction with an interior knot of multiplicity
    `degree + 1`** (a `C^-1` knot, which the space accepts; a space of positive degree refuses
    more copies) raises `ValueError` with the degree-preserving derivative's message
    ("Degree-preserving derivative in direction 0 (its degree-1 hodograph) cannot walk a knot vector
    that repeats the knot 0.5 3 times at degree 1: a knot may repeat at most degree + 1 = 2
    times."), for either `keep_degree`. The previous release raised `ValueError` "The number of
    control points must be a multiple of the number of basis functions" in most of the 30 cases
    sampled (degrees 1 to 5, multiplicities `degree + 1` to `degree + 3`) and ended the process in
    some runs of the others, with either `keep_degree` (which cases crash varies from run to run). A
    multiplicity of `degree` is accepted by both.
- The private modules `pantr.bspline._bspline_basis_core`, `_bspline_knot_insertion_core`,
  `_bspline_restrict`, `_bspline_split`, `_bspline_blossom`, `_bspline_blossom_core`,
  `_bspline_degree`, `_bspline_degree_core`, `_bspline_knot_removal`,
  `_bspline_knot_removal_core`, `_bspline_slice`, `_bspline_to_beziers`, `_bspline_extraction`,
  `_extraction_kernels`, `_extraction_helpers` and `pantr._transform_control_points`, the
  evaluation kernels of `_bspline_eval`, every function of `_bspline_knot_insertion` but
  `_compute_oslo_matrix_1d_core`, the non-rational helpers of `_bspline_derivative`,
  `Bspline._control_points`, `SpanwiseElementExtraction._ops_for_cell`, and the helpers
  `_bspline_knots._is_in_domain_impl`, `_check_spline_info`, `_find_span`, `_count_multiplicity`,
  `_find_knot_index_and_multiplicity` and `_get_Bspline_cardinal_intervals_1D_core` and `_impl`,
  `_control_points_utils._reverse_control_points` and `_permute_control_points`, and
  `spanwise_element_extraction._bezier_structural_identity_mask` and
  `_lagrange_structural_identity_mask`, are gone with the Numba kernels and NumPy code they held.
  What tests reach of them is in `pantr._testing`.
- The private modules `pantr.bspline._bspline_product` and `_bspline_product_nd`, the helpers
  `_bspline_knots._get_unique_knots_and_multiplicity_impl`, `_get_Bspline_num_basis_1D_impl` and
  `_get_multiplicity_of_first_knot_in_domain_impl`, and `_bspline_derivative._derivative_rational`,
  `_derivative_rational_open`, `_refine_to_common_space_1d` and `_tile_scalar_bspline`, are gone
  with the Numba kernels and NumPy code they held, whose work is now done in C++.
  What tests reach of the knot classes is in `pantr._testing`.
- **B-spline fitting (`interpolate_bspline`, `fit_bspline`, `l2_project_bspline`,
  `quasi_interpolate_bspline`) runs in pantr's C++ library**, with the names, signatures, defaults
  and dtype rules it had: which dtype a solve runs in, which values are refused and with which
  exception (except as listed below), the error raised before the user's function is called, and how
  often that function is called (once per boundary trace and output component in
  `l2_project_bspline`, as before) and on lattices of the same shape, order and count, whose
  quadrature nodes agree with the previous release's to a few ulps. Each solve keeps the previous
  rule (LU with partial pivoting for a square system, the truncated SVD with `tol` for a rectangular
  one or where LU meets an exactly zero pivot), but a square system with a narrow band is now
  factored within its band, and a rectangular one is first offered to a banded QR that answers only
  where it certifies full rank well clear of that rule's cutoff; the mass matrices and loads of the
  L2 projection are accumulated over the quadrature points rather than by dense products. A fit
  still stores its matrices dense, so its cost per direction grows with the square of the number of
  basis functions rather than the cube. Results move within the rounding of the system's
  conditioning, measured against the previous release over sampled cases (scalar and vector, 1D and
  2D, open and periodic, `float32` and `float64`, square, over- and underdetermined, with and
  without boundary constraints), with two exceptions. Where `float32` nodes (scattered, or a
  `float32` `PointsLattice`) are fitted into a `float64` space through the SVD, the previous release
  rounded the SVD factors to `float32`; the result now keeps `float64` accuracy and moves by up to
  the `float32` rounding of that solve. And where the system is singular (for example
  `l2_project_bspline` with fewer quadrature points than `degree + 1`), whether LU or the SVD
  answers depends on the last bits of the matrix, so such a result is not reproducible across
  releases. The `RuntimeWarning` "divide by zero encountered in
  divide" that the SVD path emitted for an exactly zero singular value is gone: with `tol >= 0` the
  value was dropped either way, and with a negative `tol` its reciprocal is still infinite, now
  without that warning or the "invalid value encountered in matmul" one that followed it.
- **A `tol` that Python's `float()` rejects raises what `float()` raises in the B-spline fits,
  on every system**: `ValueError` for a non-numeric string, `TypeError` for any other type (a
  list, a tuple, an object, a complex number, an array with `ndim > 0`). The previous release
  raised `TypeError` from the SVD path for a string, list, tuple or object, accepted a complex or
  one-element-array `tol` there, and ignored `tol` on a system that LU solved. A numeric string,
  bytes or `Decimal` `tol`, which the SVD path refused, is now accepted.
- **`fit_bspline` refuses or accepts some unusual dtypes differently.** `longdouble` values on a
  `float64` space whose first direction is rectangular and a later one square raise `ValueError`
  ("The control points must have the same dtype as the B-spline space ..."), where they raised
  `TypeError` ("array type float128 is unsupported in linalg"). A `PointsLattice` of `float16`
  or `longdouble` coordinates is fitted (the lattice stores them as `float64`), where it raised
  that `TypeError`. Scattered nodes of object dtype raise `ValueError` ("not inexact") where they
  raised NumPy's casting `TypeError`, and complex scattered nodes raise `TypeError` where they
  raised `ValueError` with a `ComplexWarning`. An `n_quad` entry of the wrong type is still a
  `TypeError`, with the binding's "incompatible function arguments" message.
- **The "invalid value encountered in matmul" or "in dot" `RuntimeWarning`** for an infinite
  value given to `interpolate_bspline`, `fit_bspline` or `quasi_interpolate_bspline` is gone; the
  result is the previous release's.
- **Error messages of the B-spline fits that changed wording, not type** (besides the ones
  above): a node outside the
  domain names the domain as `(0.0, 1.0)` rather than `(np.float64(0.0), np.float64(1.0))`, as
  the B-spline evaluation messages already do, and a tensor fit with no node in a later
  direction reports the first direction's extent in its reshape message.
- **`fit_bspline` with scattered integer nodes and an explicit `tol` fits the basis values.**
  The previous release built the collocation matrix in the nodes' integer dtype, truncating
  every basis value to an integer, and returned a fit to that matrix; with `tol=None` it raised
  `ValueError` ("data type ... not inexact"), which it still does.
- **`fit_bspline` with scattered nodes reports values of the wrong shape with its own message**
  (`ValueError` "Values have shape ...", or a reshape error for the wrong number of rows) instead
  of NumPy's `matmul` or `solve` message; the exception type is unchanged.
- **The `ValueError` for a singular local block in `quasi_interpolate_bspline`** no longer
  carries the two notes (the knot hint and the points) that it carried as exception notes; its
  message is unchanged. The block is singular (to rounding) only when a knot interval is so short,
  relative to the coordinate, that the `degree + 1` points placed in it collide in floating
  point. Some such spaces that the previous release refused now return a spline, and some are
  still refused.
- **The grids run in pantr's C++ library.** `TensorProductGrid`, `HierarchicalGrid`, `BVH`,
  `CellTags`, `FacetTags`, `Partition`, `cell_quadrature`, `overlay` and `partition_grid` are thin
  wrappers over it; names, signatures and defaults are unchanged. In a sweep of calls against the
  previous release, one process each (construction, queries, location, refinement and
  coarsening, tags, hierarchies, partitions, quadrature, overlays, pickling and copying), every
  returned cell id, owner and tag array was equal, and every returned coordinate array had the
  same bytes, except in the cases the entries below describe.
- **`copy.copy` of a grid, a `CellTags` or a `FacetTags` gives an independent tag registry.** In
  the previous release `copy.copy(grid).cell_tags is grid.cell_tags` held once the grid's registry
  existed, and a tag set on a shallow copy of a registry appeared on the original; now it does
  not.
- **`copy.deepcopy` of a grid, a tag registry, a `BVH` or a `Partition` returns read-only arrays**
  (`breakpoints`, `bounds`, the tag ids and values, the node arrays, `cell_owner`), as the
  originals are; the previous release's deep copies had writable arrays.
- **Pickles of the grid classes written by this release do not load in the previous release**
  (`TensorProductGrid`, `HierarchicalGrid`, `BVH`, `CellTags` and `FacetTags` raise
  `AttributeError` there).
  Pickles written by the previous release still load, except pickles of grids that the entries
  above now refuse (2**63 cells or more, or a level past 2**63 - 1 cells along an axis), which
  raise `OverflowError`. Pickle protocols 0 and 1 now work for the grid classes (they raised
  `TypeError`), and arrays unpickled with protocols 2 to 4 are read-only (they were writable).
- **`Grid`, `TensorProductGrid` and `HierarchicalGrid` can no longer be subclassed**: defining a
  subclass raises `TypeError` when the class is created. The grids are C++ values with no
  run-time polymorphism, so a method a subclass overrode would be ignored by the operations that
  take a grid (`partition_grid`, `cell_quadrature`, `query_aabb`). `isinstance(x, Grid)` still
  holds for both grids.
- **`BVH` and `Partition` copy the arrays they are given.** The previous release made the caller's
  arrays read-only in place when they were already contiguous and of the stored dtype, and
  `Partition(owner, n).cell_owner` was then `owner` itself. The caller's arrays now stay writable,
  and the stored arrays are read-only copies.
- **Inputs outside the annotated types, integers past 64 bits, and calls with two invalid
  arguments in `pantr.grid`** can raise another exception or message than before, since the
  binding converts ids and levels to 64-bit integers before the C++ checks run. A cell id past the
  64-bit range is a `TypeError` from the binding (it was an `IndexError`). `Partition.owned_cells`
  converts its rank with `int()`, so `owned_cells(1.5)` returns rank 1's cells (it returned an
  empty array). `name in tags` is `False` for an unhashable `name` (it raised `TypeError`).
  `TensorProductGrid` accepts any iterable of breakpoint arrays, a generator included (a generator
  raised `TypeError`). In `HierarchicalGrid.refine` and `coarsen`, an index that `int()` cannot
  convert is reported before an out-of-range level. In `CellTags.set` and `FacetTags.set`, an error
  in `values` is reported before an out-of-range or duplicate id (an id or key array of the wrong
  dtype or shape is still reported first); in the `BVH` constructor, a wrong dtype of
  an index array before a wrong shape of `node_lo`; in `cell_quadrature`, a dtype or shape error in
  `cells` before a dimension mismatch with the rule. Some integers past 64 bits that the previous
  release accepted are refused with `TypeError` or `OverflowError` (`CellTags(2**70)`,
  `FacetTags(2**70, 4)`, `Partition([0], 2**70)`, `HierarchicalGrid(root, 2**70)`,
  `HierarchicalGrid.cell_id(2**64, ...)`, which returned `None`), and some that made the previous
  release run without bound (`level_cells_per_axis(2**63)`, `partition_grid(grid, 2**64)`) now
  raise at once. `Partition.owned_cells` accepts any rank `int()` converts (`-0.5`, `2.5`, `"1"`)
  and refuses a one-element array.
- **The read-only arrays of the grids** (`breakpoints`, `bounds`, the tag arrays, the `BVH` node
  arrays, `cell_owner`) refuse `setflags(write=True)` with `ValueError`; the previous release let
  a caller make them writable again. `copy.copy` of a `BVH` or a `Partition` no longer shares its
  arrays.
- **`HierarchicalGrid.locate` of a point in a zero-width cell** (a root cell one unit in the last
  place wide, refined) returns the cell's id, as `locate_many` does; the previous release raised
  `ValueError` or `OverflowError` with a `RuntimeWarning`. `locate_many` of a point in such a cell
  can return another child than the previous release did: refining `[0, 5e-324, 1e-323]` by 2 and
  locating `0`, `5e-324` and `1e-323` gives `[0, 1, 3]`, the cells the same grid scaled by `2^1074`
  (`[0, 1, 2]`) gives, where the previous release gave `[0, 0, 2]`. A `TensorProductGrid` whose
  width overflows (`[[-1.7e308, 1.7e308]]`) no longer warns "overflow encountered in subtract".
- **`Bspline.locate` runs in C++**, candidate search and Newton solve alike, with the previous
  release's thresholds, line search and iteration budgets; the default thresholds agree to within a
  few units in the last place (up to 2.6e-16 relative in the sample). A batch is solved one point at
  a time over the thread pool, so it uses `pantr.set_num_threads` and no point's answer depends on
  the number of threads. Compared with the previous release over dimensions 1 to 3, degrees 1 to 5,
  rational and `float32` B-splines, repeated knots, physical and parametric offsets, explicit `tol`,
  `max_iter=1` and points off the image, the same points are found except in the cases below, and
  the exceptions, messages, dtypes and read-only flags are the same except as listed here. The
  reference coordinates differ, because the evaluations, and the Jacobian's singular values and
  solve, are computed by other code: each is within its threshold of the query, so the images of the
  two releases' coordinates are within twice that of each other. So a point within that distance of
  an interior knot line can be reported in the other cell of that line; the tie rule applies to the
  coordinates returned.
  - **A point whose only preimage sits at a discontinuity** (a knot of multiplicity `degree + 1`, as
    at the closed end of knots `[0, 0, 0, 1, 2, 2, 2, 3]` at degree 2, whose end is now evaluated
    on the last non-empty span: see *Fixed*) can be found in one release and not in the other.
  - **An explicit `tol` of a few units in the last place of the physical coordinates or less**
    leaves whether a point is found to rounding, in this release as in the previous one, so the two
    can differ there (in the sample, at 3 units or fewer and not from 4).
  - **With control points near `1e200` to `1e307`, or NURBS coordinates near `1e300`, and an
    explicit `tol`,** the points found can differ from the previous release's, whose computation
    overflowed there; in the sample the new release found more in 17 of the 18 calls that
    differed.
  - **When a B-spline has a non-finite projected control point** (including a finite one whose
    projection overflows), the error about it is now raised before the errors about `max_iter`,
    `tol` and `points` (the previous release checked those first).
  - **Where a Newton step reaches a Jacobian that is undefined or not finite**, the candidate is now
    abandoned, as a rank-deficient one is, instead of raising `numpy.linalg.LinAlgError` ("SVD did
    not converge", with one direction or from 4 096 points) or `ZeroDivisionError` ("division by
    zero", with two or three directions below that), as with an infinite NURBS weight. (The end
    of a domain closed by a knot of full multiplicity before a trailing knot, knots
    `[0, 0, 0, 1, 2, 2, 2, 3]` at degree 2, no longer has an undefined Jacobian: see *Fixed*.)
    The point is reported not found unless another candidate or start finds it.
  - **A query point near `1.7e308` with a `tol` of that size** is reported not found, where the
    previous release raised `ValueError` for a point outside the knot vector domain.
  - **The `RuntimeWarning`s numpy emitted on overflow** (control points near `1e300`, weights near
    `1e-300`) are gone; the errors raised there are unchanged.

- **`coupling_graph` and `partition_graph` run in pantr's C++ library.** Names, signatures and
  defaults are unchanged, `CouplingGraph` is still the same named tuple (built by
  `coupling_graph` with read-only `int64` and `float64` arrays, and constructible by hand), and
  `backend="metis"` still calls pymetis. In a sweep of calls against the previous release, one
  process each (tensor-product and THB graphs in one to three dimensions, `float32` spaces, reduced
  continuity, cell weights given as masked, byte-swapped, `float16`, `longdouble`, integer and
  boolean arrays, part counts and masks of several types, hand-built graphs, and the METIS backend),
  every graph and every METIS partition was equal; the spectral partitions and the other
  differences are the entries below and above.
- **`THBSplineSpace`, `THBSpline`, `MultiLevelExtraction`, `quasi_interpolate_thb_spline`,
  `compute_halo`, `dof_owner`, `dof_owner_windowed` and `build_local` run in pantr's C++ library.**
  Names, signatures and defaults are unchanged. In a sweep of calls against the previous release,
  one process each (1D and 2D spaces of degrees 2 and 3 and 3D spaces of degrees 2 and 3,
  anisotropic degrees and factors, truncated and not, subdivision factors 2 and 3, graded and
  ungraded refinement, reduced regularity, `float32` roots), the active functions of every
  cell, the coupling graph, `build_local`'s maps and masks and the prolongation's sparsity were
  equal; tabulated values and derivatives, prolongation entries and extraction operators agreed
  to rounding, and quasi-interpolation coefficients agreed to rounding except where a function's
  leaf cell differs (see the entry on the leaf cell below). One 3D case with factor 3 was too slow
  to compare and is not counted. The other differences are the entries below.
- The private modules `pantr.bspline._thb_eval_core`, `_local_space_core` and
  `_bspline_knot_insertion` (whose last function, `_compute_oslo_matrix_1d_core`, the entry above
  kept), the helpers `_bspline_quasi_interpolation._interval_interior_points`,
  `_local_weight_row`, `_tensor_point_grid` and `_contract_weights`, and the private attributes
  the THB classes kept their state in, are gone with the Numba kernels and NumPy code they held.
  What tests reach of them is in `pantr._testing`.
- **On a `float32` root, `MultiLevelExtraction`'s operators (every target),
  `tabulate_basis_derivatives` and `THBSpline.evaluate_derivatives`** can differ from the previous release by `float32` rounding.
- **Which entries of `prolongation_to` and `prolongation_to_sparse` are exactly zero, and which are
  a negative zero,** changed: the local systems are solved by a Householder QR (a Jacobi SVD where
  the QR cannot certify the system's rank) instead of LAPACK's SVD, so an entry of rounding size
  (about `1e-15`) can come out as `0.0` where it did not, or the reverse, and `count_nonzero` or
  `eliminate_zeros()` can give another count. The sparsity pattern stored is the same.
- **`coarsen` can number the cells of the coarsened grid differently.** It visits the parents of
  one level in index order, where the previous release followed the iteration order of a Python
  set; the cells, their levels and the space built on them are the same, but their flat ids, and
  with them `active_basis(cid)` and `tabulate_basis(cid, ...)`, can follow another order.
- **`quasi_interpolate_thb_spline` chooses the leaf cell of a function deterministically** (the
  nearest cell centre to the function's Greville point, the first in cell-id order on a tie). The
  previous release measured the distance with `numpy.linalg.norm`, whose rounding depends on the
  BLAS, so where two candidate cells are equally near up to rounding the two releases can choose
  different cells. Both choices are valid quasi-interpolants and reproduce every THB spline.
- **A THB space whose subdivision knots fall within the root space's tolerance of each other** is
  refused with `ValueError` ("Inserting [...] would join the knots from ... to ... into one knot: ...",
  the refusal of `insert_knots` above, for the subdivision knots). The previous release built it,
  with a level space that has fewer intervals than the grid has cells.
- **The point-membership error of `tabulate_basis` and `tabulate_basis_derivatives`** prints the
  cell bounds and the slack as Python lists of floats (`lo=[0.0, 0.5]`), where it printed NumPy
  arrays (`lo=[0.  0.5]`); the message starts as before.
- **`tabulate_basis_derivatives(cid, pts, True)`** evaluates the first derivative in every
  direction; the previous release raised `ValueError`. An object with `__index__` is accepted as
  `refine_region`'s `level` and as an entry of `regularity` (the previous release raised
  `TypeError`).
- **A deep copy of a `THBSpline`** has read-only `control_points`, as the original has; the
  previous release's deep copy was writable.
- **`compute_halo`, `dof_owner` and `dof_owner_windowed` of a `BsplineSpace` with no directions**
  raise `ValueError` "a B-spline space needs at least one direction". The previous release
  returned an empty halo for an empty request; `dof_owner` and `dof_owner_windowed` raised
  `ValueError` about the partition's cell count, except for a one-cell partition, where `dof_owner`
  raised `ValueError` "need at least one array to concatenate" and `dof_owner_windowed` raised it
  too, or returned an empty array when asked for no DOFs.
- **`prolongation_to`, `prolongation_to_sparse` and `restriction_to` between spaces whose roots
  have different dtypes** (a `float32` root and a `float64` one) raise `TypeError`: the compiled
  space exists once per dtype. The previous release computed them.
- **Pickles of `THBSplineSpace`, `THBSpline` and `MultiLevelExtraction` written by the previous
  release load**, a stale space staying stale (it is rebuilt on its grid as it now is, so its
  counts are those of the current grid), except a `THBSpline` whose space was already stale when
  it was pickled, which raises `ValueError` on loading. Pickle protocols 0 and 1, which the
  previous release could not use for these classes, now work. A subclass that declares its own
  `__slots__` loses those attributes when copied or pickled; the previous release kept them.
- **Truncated THB functions evaluate above 24 directions**, where the previous release raised
  `NotImplementedError`; the space's construction tables grow as `2^dim`, so memory is the limit.
  Where a table no longer fits a `std::vector` (from 60 directions on Linux x86-64) the
  construction raises `ValueError`, and from 64 directions its message names the summed-area
  table.
- **A `regularity` that is not an integer** (`1.5`, `numpy.float64(1.0)`) raises `TypeError`. The
  previous release accepted some such values and built a space from them, or raised `ValueError`.
- **Inputs outside the annotated types, and calls with two invalid arguments, in the THB classes
  and the local-space functions** can raise another message than before (an unhashable cell id, a
  non-integer `level`, an integer `regularity` beyond 32 bits, and a `refine_region` level or box
  bound or a negative derivative order beyond 62 bits, each clamped before it is printed). With two
  invalid arguments another one can be reported first: on a stale space, the stale space; on a
  valid one, for example an out-of-range cell id before invalid `orders`. A few such inputs change
  outcome: `admissible_class=float("inf")` raises `OverflowError` and `float("nan")` raises
  `ValueError` (the previous release built the space, or for `refine` with NaN raised
  `AssertionError`),
  a `numpy.float64` `level` for `refine_region` and a one-element array as a `regularity` entry
  raise `TypeError`, `create_thb_space` with a factor past 64 bits raises `TypeError`, and
  `THBSpline.evaluate_derivatives` accepts `orders=True` and huge orders (zero derivatives), where
  the previous release raised.
- **Spectral partitions can change, at any size, where a Fiedler vector the bisection uses is not
  determined by the graph**: the whole graph's, or, with three parts or more, that of a part the
  recursive bisection splits again. The eigenvector of the second-smallest Laplacian eigenvalue is
  now computed by Eigen up to 512 vertices and by Spectra above, not by LAPACK and ARPACK.
  When that eigenvalue is repeated
  (a square grid of cells, as in a uniform space with as many intervals in each direction), every
  vector of its eigenspace is a Fiedler vector and the two releases use different ones, so the
  parts differ and the cut weight can be larger or smaller; when the graph or the part is
  symmetric under reversing the vertex order (or under reflecting one direction of a
  tensor-product grid) and its Fiedler vector is antisymmetric (a 1D space,
  or the first four of the six cells of a quadratic 1D space with a double knot after the second,
  inside a graph that is not symmetric), the vector's two largest entries (in absolute value) tie
  up to rounding, with opposite signs, so the sign chosen for it, and with it the order of the
  vertices, depends on rounding, and the parts can come out mirrored; and where several vertices'
  entries are equal up to rounding where the order is split, which of them falls on each side
  depends on rounding. Without cell weights the parts' sizes are those of the previous release,
  since the split balances the cell count. For the same reasons a partition can differ between the
  extension's builds for different processors (it does not depend on the number of threads), in
  the parts' labels or in the cut, with cell weights or without (they move where the order is
  split, not the Fiedler vector).
- **`partition_graph` with arguments that are not `int`.** `n_parts` and the graph's
  `num_vertices` are converted with `int()` before the part count is compared with the active
  cells, so a float is truncated (`partition_graph(graph, 4.5)` on four cells now partitions into 4
  parts; it raised `ValueError`, and the message for a part count that exceeds the active cells now
  prints the converted value) and a numeric string `num_vertices` (`"4"`) or a float one is
  accepted (the previous release raised `TypeError`). An `n_parts` past the 64-bit range raises
  `TypeError` and `float("inf")` raises `OverflowError` (both raised `ValueError`). A
  `CouplingGraph` whose arrays are Python lists is accepted (the previous release raised
  `AttributeError`).
- **`coupling_graph` of a `BsplineSpace` with no directions** raises `ValueError` "a B-spline space
  needs at least one direction" (it raised `ValueError` "multiple indices are not supported for 0d
  arrays"), and for a periodic space with `cell_weights` that are not 1-D, the error about the
  weights' shape is raised before the one about periodicity.
- **`make_compat`, `create_line`, `create_circle`, `create_bilinear`, `create_trilinear`,
  `create_ruled`, `create_revolution`, `create_coons_surface`, `create_coons_volume` and `join`
  (`pantr.cad`), and `Interface`'s checks, `match_face_cps`, `detect_interfaces` and `MultiPatch`
  (`pantr.multipatch`), run in pantr's C++ library.** Names, signatures, defaults and the types
  returned are unchanged; `create_extrusion`, `create_sweep`, `create_rectangle`, `create_disk` and
  `create_cylinder` are the same Python code as before (`create_disk` calls the compiled
  `create_circle` and `create_ruled`, and `create_cylinder` the compiled `create_circle` and the
  Python `create_extrusion`, all through the public functions). In a sweep against
  the previous release (calls of the CAD functions on random and edge inputs, in `float32`,
  `float64` and mixed precision, rational and not; random multipatch inputs in one to three
  dimensions), the interfaces found, the accepted and refused inputs and the exception types were
  the same, and control points agreed to rounding, except in the entries below.
- **A NumPy array quoted in a CAD mismatch message is printed as a list:** `join` reports "the
  first B-spline gives [1.0, 0.0, 0.0]" where the previous release printed "[1. 0. 0.]". The gap,
  tolerance and scale the messages report are unchanged.
- **Where the previous release failed inside NumPy, the CAD and multipatch functions raise a
  `ValueError` of their own** (it was a `ValueError` from NumPy before): `create_ruled` of two
  B-splines whose control points have different widths (a second B-spline of width one is still
  broadcast and accepted), `join` and the Coons constructions of pieces of different ranks,
  `create_revolution` with an axis of more than three coordinates ("Rotation axis must have at
  most 3 coordinates, got 4."), `join` of two pieces whose transverse knots differ by a rounding
  ("junction faces of different shapes"), and `detect_interfaces` of a patch with fewer
  coordinates than the rank of an earlier one. `create_circle`, `create_disk` and
  `create_revolution` with `angle=inf` raise the same `ValueError` as before without the
  `RuntimeWarning`s NumPy emitted first, and `create_circle(radius=inf)` and `create_revolution`
  with a `point` near the largest double no longer emit NumPy's `RuntimeWarning`s.
- **Inputs of mixed precision are converted to the precision of the result before the operation.**
  `create_ruled` (the first B-spline's precision), the Coons constructions (the first curve's or
  face's) and `join` (`float64`) used to compute each `float32` input in `float32` and convert
  afterwards, so their control points can differ from the previous release by `float32` rounding.
  The tolerance of their checks is still read at the coarsest precision supplied. Where the
  `float32` and `float64` inputs carry one knot in their two precisions, the previous release
  counted its two readings as two knots. A mixed-precision `create_ruled` or Coons construction of
  such inputs could be refused (with a multiplicity error, or with a `ValueError` from NumPy when
  the two pieces came out with different numbers of control points) and is built now. A `join`
  whose first piece is `float64` could be refused with the multiplicity error and is built now; a
  `join` of surfaces or volumes whose first piece is `float32` is still refused (with the dtype
  error; it was a NumPy `ValueError` when the knots differed). One that was built can now have
  fewer control points, the same surface to `float32` rounding: a degree-2 Coons patch whose
  `float64` curve has the knot `0.3` and whose `float32` curve has `0.3f` had 6 x 2 basis
  functions with the interior knots `0.3`, `0.3f`, `0.3f`, and now has 5 x 2 with `0.3` and
  `0.3f`; with a `float32` first curve it had 6 x 2 with `0.3f` three times and now has 4 x 2
  with `0.3f` once. `make_compat` of mixed precisions computes in `float64` and returns each
  B-spline in its own precision, so a `float32` knot and a `float64` knot one `float32` rounding
  apart give both B-splines the same number of basis functions, where the previous release could
  give them different numbers. For the same reason a mixed-precision `make_compat` is built
  where the previous release refused it with the multiplicity error, and is refused where two
  readings of one knot now exceed the degree's maximum multiplicity, with that error at degree 0
  and by the `float32` space, naming the knot, at positive degree (the previous release returned
  B-splines with different knot vectors there).
- **A `float64` control point or weight above the largest `float32` (3.4028234663852886e+38),
  converted to `float32` by a mixed-precision `create_ruled` or Coons construction, raises
  `ValueError`** ("The value 1e+300 is outside the range of the target floating-point type.").
  The previous release stored `inf` and warned (`RuntimeWarning: overflow encountered in cast`)
  from 3.4028235677973366e+38 up, and stored the largest `float32` without a warning for values
  between the two.
- **An `Interface` patch id, face id or axis, or a `match_face_cps` face id or axis, past the
  signed 64-bit range raises `TypeError`.** The previous release built `Interface(2**70, 1,
  2**70 + 1, 0, (1,), (False,))` and refused an out-of-range face with `ValueError`.
- **Inputs outside the annotated types, and calls with two invalid arguments,** in `pantr.cad` and
  `pantr.multipatch`, may be refused with another exception or message: a float id in `Interface`
  raises `TypeError` (it was accepted), `MultiPatch` reports a patch of another dtype before a patch
  of another dimension, rank or rationality that stands earlier in the list, and also when one
  patch differs in both (the previous release reported the dimension, rank or rationality first),
  and `create_revolution` with an
  out-of-range integer `axis` raises its `IndexError` before the checks of the B-spline and of
  `point`.
- **A `bool` `axis` of `join` is taken as the integer it equals:** `join(c1, c2, axis=False)` joins
  two curves along their only axis, where the previous release raised `TypeError` "an integer is
  required for the axis", and a refused `True` is printed as `1` ("axis must be in [0, 1), got
  1."). An axis past the signed 64-bit range in `join` or `make_compat` is printed as
  `9223372036854775807` (`-9223372036854775808` below the range) in the refusal, rather than as
  given. `make_compat(axes=True)` reports "Axis 1 out of range" (it said "Axis True"),
  `join(axis=numpy.True_)` raises `TypeError` where it raised `ValueError`, and
  `join(axis=numpy.False_)` still raises `TypeError`, with another message.
- The private helpers of `pantr.cad` and `pantr.multipatch` are gone with the Python code they
  held: `_validation._ColumnGroup`, `_EUCLIDEAN_COLUMNS`, `_HOMOGENEOUS_COLUMNS`, `_column_groups`
  and `_coarsest_dtype`; every private function, class and constant of `_compat`, `_join` and
  `_coons`; those of `_primitives` and `_operations` except `_primitives._linear_space_1d` and
  `_operations._MAX_DIM_FOR_OPERATIONS`, which the Python extrusion and sweep still use;
  `_interface.face_axis_side` and `tangential_axes`; `_match.face_index_grids`,
  `_face_slab_index` and `_validate_face`; and `_detect.verify_interface` with every private
  function and class of `_detect`. What the tests reach of them
  is in `pantr._testing` (`coons_edge_pairs`). Three private helpers are new, converting arguments
  for the C++ calls: `_primitives._points` and `_sweep_pair`, and `_operations._axis_vector`.

- **`create_distributed_space` and `create_distributed_function` compute the partition on rank 0
  only and send it to the other ranks**, whenever the communicator has more than one rank. Before,
  every rank computed it and the docstrings stated that this needed no communication, but a
  partition computed in floating point (the spectral graph partition, a weighted recursive
  bisection) can differ between two ranks' machines, for instance between two builds of the
  extension for different processors, and the ranks must agree on it. The partition is sent with
  one `comm.allgather` (see under Rejected for a communicator without one). With one rank nothing
  is sent, as before. `method`, and for `method="grid"` the type of `global_space`, are checked on
  every rank; any other error from computing the partition is raised on rank 0 as before, and
  every other rank raises `ValueError` "rank 0 could not compute the partition" instead of
  waiting in the collective. Which cut rank 0 computes with `method="graph"` is the one described
  under the spectral partitions above, so on most tensor-product graphs, symmetric or not (a few
  small ones, such as a quadratic one-dimensional space of five cells, are unchanged), it can
  differ from the previous release's, in the parts' labels or in the cut; `method="grid"` gives
  the previous release's partitions.
- **The message of `require_mpi`** no longer suggests `pip install mpi4py` alone, since an
  `mpi4py` communicator also needs `pantr-mpi`.
- **The distributed fits run in the compiled extension; some of their error messages, checks
  and call pattern change.** `from_dolfinx`'s inconsistent-gather message says `comm.size` where
  it said `mesh.comm.size`; it accepts a gather that returns a generator (the previous release
  raised `TypeError`), and a gather that returns `None`, a float `n_cells` such as `8.0` and an
  `n_cells` too large to allocate (up to 2**63 - 1) raise the same exception types with other
  messages; an `n_cells` of 2**63 or more raises `TypeError` where the previous release raised
  `ValueError`. In
  `interpolate_bspline_distributed` and `fit_bspline_distributed`, value blocks that cover more
  grid points than there are raise the "do not tile" `ValueError`
  (the previous release raised NumPy's broadcasting error, unless every row past the end of the
  grid arrived in a block of one row lying wholly past it, in which case it also reported "do not
  tile"), and a block with another number of
  components than the first raises `ValueError` naming the rank (the previous release raised
  NumPy's reshape or broadcasting error); a scalar first block followed by `(m, 1)` blocks, a 0-d
  gathered entry and list blocks are accepted, and in `fit_bspline_distributed` an own `values`
  block of three or more dimensions is refused (`ValueError`; the previous release accepted a
  trailing axis of 1). Both build the collocation system before the gather, so too many
  `boundary_derivatives` or nodes outside the domain raise before any `allgather` (the previous
  release raised after it). The distributed collocation and quasi-interpolation functions, and
  `from_dolfinx`, refuse a gather that
  returns another number of entries than `comm.size` (`ValueError` "allgather returned N entries
  but comm.size is M"; the previous release accepted it everywhere but in `from_dolfinx`). The
  quasi-interpolants refuse a gathered DOF that two ranks own, or outside the global range, with
  `ValueError` (the previous release kept the last duplicate, wrapped a negative index and raised
  NumPy's `IndexError` past the end), and their component-count mismatch message is "rank r sent
  k DOFs and c coefficients; expected n per DOF" (the previous release raised NumPy's reshape or
  broadcasting error, except that the THB quasi-interpolant gave an entry that NumPy broadcasts
  over the rank's DOFs, namely a 0-d array or one of shape `(1,)`, `(1, 1)`, `(1, c)` or `(c,)`,
  to all of that rank's DOFs); DOF ids gathered as a `(k, 1)` array are accepted (the previous
  release raised NumPy's broadcasting error), and the THB quasi-interpolant accepts a scalar
  coefficient entry shaped `(k, 1)` and a c-component entry flattened to `(k·c,)`, as the
  B-spline one already did (the previous release raised NumPy's broadcasting error). None of these arises with a correct
  communicator. `l2_project_bspline_distributed` calls `func` once per boundary trace for all
  components together, where the previous release called it once per trace and
  component; the values are the same. Its `comm.allreduce` payload is C-contiguous, where the
  previous release's was not for a space of two or more dimensions; dtype, shape and values are
  unchanged except as under Fixed.

### Removed
- **pantr no longer finds roots.** `pantr.bezier.find_roots` and `find_monotone_root`, and
  `pantr.bspline.find_roots`, are gone, with the private modules behind them
  (`pantr.bezier._find_roots`, `_root_finding`, `_root_finding_core`, `_yuksel_core`,
  `_clipping_core` and `_batch_core`, and `pantr.bspline._bspline_roots` and
  `_bspline_roots_core`). Code that calls them gets an `AttributeError` (an `ImportError` for
  `from pantr.bezier import find_roots`). Root finding will come back with the BeRF-FR provider,
  in a separate package; until then pantr has none of its own.

### Fixed
- **Inserting a knot into a space built with `snap_knots=False` keeps the knots in order** (issue
  #227). Such a space can hold several distinct knots within its tolerance of each other, and
  `reverse` can leave them in a space built with snapping. A value among them was always stored as
  the first. At or above the second, that left the knots out of order: `Bspline.insert_knots`
  refused with "knots must be non-decreasing" and the C++ `insert_knots_1d` returned unsorted knots
  with wrong control points. The value is now stored as the nearest of them, the lower on a tie, so
  one between two of them can give other knots, and control points for them, than before. Insertion
  into a space that holds no such knots is unchanged.
  A periodic direction is not fixed: closing it again after any insertion still stores such knots
  as the first of them, so the others are lost and the values of the spline at those knots can
  change by much more than rounding. Some values refused there before with "knots must be
  non-decreasing" are now accepted, with that effect. The refusal of a multiplicity above
  `degree + 1` now ends by listing the values inserted at such knots ("Inserted at the knots above
  the maximum: [...].").
- **`quasi_interpolate_thb_spline_distributed` gives the serial coefficients whatever the
  partition** (issue #225). Where two leaf cells were equally near a function's target point, a
  rank could sample another one than `quasi_interpolate_thb_spline` does, so a few coefficients
  differed from the serial ones by far more than rounding, without an error, and which ones
  depended on how the cells were split. Each rank now takes the functionals of the DOFs it owns
  from the global space: the coefficients of every DOF some rank owns agree up to rounding. `func`
  is called with the sample points of those DOFs only, no longer with those of every DOF of the
  rank's window, and not at all on a rank that owns cells but no DOF. The serial operator is
  unchanged. A `func` that returns values of no components, of shape `(M, 0)`, raises on every
  rank, though the serial operator accepts it.
- **`quasi_interpolate_bspline` and `quasi_interpolate_thb_spline` reproduce the space at high
  degree, or refuse it** (issue #212). Each coefficient was read from samples in one knot interval,
  an extrapolation whose rounding grows, on uniform knots, faster than exponentially with the
  degree, so both returned a spline far from a function of the space, without a word, from a
  moderate degree on. A coefficient is now read from as many intervals of the function's support as
  its rounding needs, and each coefficient of a spline of the space, sampled in double precision,
  comes back to within `2**-17` times the largest. Where no choice tried has a rounding bound within
  that, a `ValueError` names, approximately, the highest lower degree accepted on the same knots
  (near it the verdict depends on rounding); that is lower in several directions, and next to a
  refinement of a THB space, where some spaces of moderate degree that came out accurate are now
  refused (two directions of degrees 5 and 6, refined all but in one cell). At low degree one
  interval is enough and the sample points stay, so results change by rounding only; from the degree
  where it is not, lower in several directions than in one, `func` is sampled at other points, and
  at more of them. The distributed forms refuse the same spaces, on every rank, even where ranks on
  different CPUs judge a space near the limit differently; and where `func` raises on one rank, the
  others now raise too instead of waiting.
- **`Bspline.remove_knots` with an explicit `tol` removes the first copy of a knot whose removal
  moves the control net by less than `tol`, down to a stated rounding floor** (issue #213). The
  deviation it graded can be the net's rounding amplified by a factor exponential in the degree: in
  `float32` at degree 70, a knot just inserted at 1/4 of a clamped domain stayed for every `tol` up
  to 1000. Where a copy's deviation exceeds `tol`, the copies are now tried again with
  reconstructions that do not amplify rounding, each going when it moves the control net by no more
  than `tol` (the root sum of squares over the control points tested at once), and the attempt that
  removes more is kept. In `float64` too, near a clamped end or at a high degree, copies that are
  not exactly redundant now go within the `tol` given. No call removes fewer copies of a knot from
  the same net than before, and the default `tol=None`, an infinite `tol` and `reduce_degree` are
  graded as before.
- **`insert_knots`, `elevate_degree`, `reduce_degree`, `remove_knots` and `reverse` keep the
  tolerance of a non-periodic space** (issue #202). Each built its result at the tolerance the
  result's knots give, `8 eps` times their scale, rather than the space's own, which can be smaller:
  a space stored at a smaller tolerance (the unclamped direction of a product, or a pickled state)
  with two knots between the two had a valid result refused, as a knot repeated more than
  `degree + 1` times, or had one knot snapped onto the other. The result also keeps the space's
  knots as stored: a space built with `snap_knots=False` is no longer snapped by these operations,
  which compute the control points for the knots unsnapped. `reverse` stores the reflected knots
  unsnapped too, so two knots just over the tolerance apart can come within it after the
  reflection's rounding; it used to snap them, which could change the spline.
- **`to_periodic` gives the right verdict on a knot vector that is not clamped** (found with issue
  #176). An open knot vector without `degree + 1` equal knots at an end was converted with the
  matrix of its clamped form wherever the two held as many functions, and with a second change of
  basis otherwise: a periodic spline could be refused as not smooth enough at the seam, and a
  spline that is not periodic could be accepted and converted, without a warning, to a different
  function. The conversion now clamps the open form first (as `to_open_bspline` does), which leaves
  its spline unchanged, and converts the clamped form; its seam test now runs on every input. The
  C++ `to_periodic_1d` refuses a clamped vector with more than `degree + 1` copies of an end or with
  a distinct knot within the tolerance of one, as it refuses the same knots in a vector that is not
  clamped; no space holds either. It also refuses knots out of order, in a space's words (it
  converted most of them, some to a different spline and some to a knot vector no space holds), and
  an interior knot of more than `degree + 1` copies, in a space's words (it was refused with
  "Singular matrix"); and, in words of its own, a ghost knot of the periodic vector within the
  tolerance of the domain start, or of the domain end where that class then holds more than
  `degree` knots, which it converted to a vector no space holds.
- **`to_periodic` converts a periodic spline at any finite scale where its open form is exact**
  (found with issue #176). The periodic control points were solved and graded in the units of the
  input, so control points near the largest double could overflow inside the solve, and the
  tolerance of ones below about `2^-1034` underflowed to zero, refusing a conversion that was exact.
  Each coordinate is now solved and graded in units of a power of two near its own largest
  magnitude. A coordinate of finite control points whose periodic ones do not fit the type raises
  `ValueError` saying so; it was returned as infinities or NaN, which read as the policy for a
  non-finite input. An open form computed below the smallest normal number (by `to_open_bspline`,
  say) carries an absolute rounding that no budget relative to the net covers, and can still be
  refused.
- **`Bspline.elevate_degree` no longer amplifies rounding** (issue #163). Its kernel, Piegl and
  Tiller's algorithm A5.9, ended with inverse knot insertions whose weights leave [0, 1], and the
  error grew with the degree and with the ratios of neighboring knot spans: a degree-15 curve on
  uniform knots came back about 3e3 machine epsilons off, a degree-6 curve with one short interval
  off by 0.43, with no warning. At degree 10 and above, on some knot vectors where a knot is
  followed by one of at least two more copies, it also returned a different function (measured, on
  vectors of two interior knots: a simple knot before a triple one from degree 10, a triple knot
  before one of multiplicity 5 to 9 at degree 20; the cause is not traced). Each new control
  point is now an average of blossom values of one polynomial piece, formed by knot insertions with
  weights in [0, 1], and lies within `gamma_K * M` of the exact elevation (`K = 6 p t + 3 t^2 - t`
  for degree `p` and increment `t`, `M` the largest magnitude of the coordinate among the control
  points, `u = 2^-53`; derived, and tested against an exact elevation on graded, random,
  multiple-knot and nearly coincident knots), plus `2^-24 (1 + gamma_K) M + 2^-150` per direction
  for a `float32` result, the second term for a subnormal result. The bound assumes finite data, no
  overflow, `M` above `2^(k - 1022)` with `2^k >= p + t`, and gradual underflow: under
  flush-to-zero or denormals-are-zero, which a library built with fast-math can set at run time, it
  fails at small `M` without an error. A periodic direction's conversions to and from open form are
  outside it. The fix reaches
  `Bspline.derivative`'s degree-preserving path and `cad.join`, which elevate through the same
  kernel. On a space built with snapping, every knot of a non-periodic direction keeps its value bit
  for bit, its multiplicity raised. The cost is `O(p^2 log p)` per control point at degree `p`
  (issue #178), and the calls release the GIL from an estimate that counts it.
  The C++ `elevate_degree_1d` now refuses knots whose span is not finite, for which it returned
  NaN. The clamped-knot refusal message states its new reason. Its message for an elevated degree
  above the limit no longer says that binomial coefficients would wrap: the kernel computes none.
  (The limit itself, 61 here, is lifted by the issue #177 entry above.)
- **`Bspline.elevate_degree` forms each new control point in `O(p^2 log p)` blends, down from
  `O(p^3)`** (issue #178), and with it the degree-preserving `Bspline.derivative` and the
  constructions that elevate (`make_compat`, `join`, `create_ruled`). Each point averages about
  `(p + 1) / 2` blossom values, and each value came from a refinement that re-inserted every common
  knot; the refinements now share those insertions, a divide and conquer over the knot each one
  leaves out. Each blossom value is still a sequence of at most `p` insertions with weights in
  [0, 1] applied to exact copies of the window, so the issue #163 bound, `gamma_K M` with
  `K = 6 p t + 3 t^2 - t`, holds as before; results can move in the last bits. The estimate these
  calls release the GIL from now counts the kernel's work as the kernel does, the window rows it
  copies included, which no estimate counted before (issue #179): an elevation of a quadratic that
  took a sizable fraction of a second kept the GIL. A call refused before any work estimates none.
- **`remove_knots`, and the knot coarsening that ends `reduce_degree`, take time linear in the
  number of intervals at fixed degree** (issue #195), where each removal used to reclassify and
  copy the whole knot vector and control net, quadratic over many removals. The removals now run
  in place, each reading and writing only the knots and rows near its knot. The removal arithmetic
  and its tolerances are unchanged, and so are the results. The time is linear too under
  `tol=None` on nets with many first copies decided at the scale of the whole net, such as those
  with closely paired knots (issue #208): the first such copy reads the whole net, and the extents
  of the rows away from the knot are kept from one removal to the next. Values given out of order
  also pay for the rows they move across.
- **Converting a spline to periodic form takes time and memory linear in the number of control
  points** (issue #176), and with it `elevate_degree`, `insert_knots` and `subdivide` of a periodic
  direction and `to_periodic`; `reduce_degree` and the derivative of a periodic rational B-spline
  make the same conversion, but have larger costs of their own. The periodic control points solve a
  least-squares system, which was held as a dense matrix and factored by a dense QR, cubic in time
  and quadratic in memory. Its matrix is the identity but for one block of `2 g` rows and `g`
  columns, `g` at most the degree, whatever the number of control points: the rows of the identity
  are now copied and the block alone is factored, by the same Householder QR. The results agree
  with the previous ones to rounding. The tolerances are unchanged, so on a clamped knot vector of
  control points of normal magnitude what was refused still is, but for a residual within rounding
  of its tolerance; nets near the largest double or below the smallest normal one now convert (see
  the entry on scale under Fixed). The refusals of a clamped vector with more than `degree + 1`
  copies of an end, of a periodic vector of fewer than `degree + 1` functions and of periodic
  control points past the largest finite value are new; a knot within the tolerance of a domain
  end, held only by a space built with `snap_knots=False`, is refused in new words, those of
  `to_open_bspline` (for a vector that is not clamped, see the entry on `to_periodic` under Fixed).
- **`BsplineSpace1D.insert_knots` and `subdivide` keep a periodic space periodic** (issue #159).
  They returned a non-periodic space over the merged knots, with more basis functions (11 in place
  of 9 for one knot inserted into a periodic space of degree 2 with 8), and a knot inserted near
  the seam, among the ghost knots past either end, got no periodic copy across it. They now return
  the space `Bspline.insert_knots` gives a spline over the same space: periodic, with the seam
  copy. A non-periodic space is refined as before.
- **Knot insertion no longer moves the spline when a new knot is within the tolerance of an
  existing one** (issue #152). The control points were computed for the knots as merged, and the
  refined space then snapped them, so the curve moved by up to the tolerance times its slope,
  several percent of its size in float32 far from the origin. `compute_inserted_knot_vector`,
  and with it `Bspline.insert_knots`, `BsplineSpace1D.insert_knots`, subdivision and THB
  refinement, now stores such a knot as the existing one, its multiplicity raised; a class of new
  knots alone is stored as its first, and existing knots keep their values. A periodic direction's refined space keeps the input's tolerance rather
  than re-deriving it from the moved ghost knots, which could snap a run the control points kept
  apart.
- **Two Python threads of one rank making `pantr.mpi` distributed calls at
  `MPI_THREAD_SERIALIZED`** (issue #16) complete. The collectives release the GIL while a rank
  waits, so the two threads' calls were inside MPI at once, which that level forbids: a rank
  crashed or the job hung. At that level pantr-mpi now starts each collective nonblocking
  (`MPI_Iallgather`, `MPI_Iallgatherv`, `MPI_Iallreduce`) and polls it with `MPI_Test`, each of
  its MPI calls under one process-wide lock that is never held while waiting for the other ranks. Holding
  the GIL, or a lock, across the blocking call would deadlock two ranks that enter two
  communicators' collectives in different orders. `MPI_THREAD_MULTIPLE` and `MPI_THREAD_FUNNELED`
  keep the blocking calls. pantr's Python layer takes a communicator's rank and size from the
  table pantr-mpi made under that lock, rather than reading them through `mpi4py` (issue #141).
  So a `DistributedSpace` built directly on an `mpi4py` communicator now needs pantr-mpi and at
  least `MPI_THREAD_FUNNELED`, as the collectives already did.
- **`insert_knots`, `elevate_degree`, `reduce_degree` and the derivative of a rational periodic
  direction, when its domain lies far from the origin** (issue #129) return the result. The knots
  of a periodic space are periodic only to rounding of their absolute coordinates, so the spline
  over them has two end values that differ by about one unit in the last place of the offset over
  the knot spacing, times the control-point magnitude: far from the origin, more than the seam
  budget, a round-off floor in the control points alone. The four calls raised `ValueError` ("The
  B-spline is not periodic", or a residual beyond tolerance) on a spline they were given as
  periodic. The conversion back to periodic form now adds to its budgets the gap those knots imply,
  `32 degree E M / h` (`E` the largest defect of the periodic structure, `M` the control-point
  magnitude, `h` the smallest knot gap), from the periodic input of the call; a spline given in
  open form keeps the budgets it had, and a seam open by `1e-6 M` is still refused. For the
  derivative of a rational spline the expression is a heuristic, with the derivative's own degree
  and control-point magnitude, not a derived bound.
- **`insert_knots`, `elevate_degree` and `reduce_degree` of a periodic direction with very narrow
  knot intervals at its seam, and the derivative of a rational one** (issue #204) no longer refuse the spline as "not periodic" for the
  rounding of its knots. Stored knots can be off the period by less than a difference of rounded
  doubles shows. The allowance of issue #129 read such a defect as zero, while seam intervals near
  `1e-10` turned it into a gap between the two end values, so a valid spline raised `ValueError`
  ("The B-spline is not periodic"). The defect is now computed with the rounding errors of its
  differences.
- **`Bspline.reverse` of a periodic direction whose seam knot is repeated** (issue #128) returns the
  reversed spline. Such a space may start its domain on any copy of the seam knot and ends it on the
  first copy, and reflecting the knots reversed the order of the copies, so the reflected domain
  ended on a later copy, which the space refuses: `reverse` raised `ValueError` about a knot vector
  the caller had not built ("Keep only knots[0] to knots[8]"). The reflected knots are now moved by
  the number of copies after the domain start, and the control points rolled with them. A space
  whose domain starts on the last copy, as the periodic knot vectors the library builds do, is
  reversed as before.
- **A space built with `snap_knots=False` (or restored from a pickle) reads its stored knots value
  by value everywhere: its intervals, its Bézier pieces and its Bézier-like test follow
  `evaluate` and `slice`** (#107). Knots closer than the space's tolerance stay apart in such a
  space, and `evaluate` and `slice` read them as stored (#29, #34, #58): across a cluster the
  function moves from one control point to the next. Extraction read them by tolerance class
  instead, as one knot, so a piece of `to_beziers` (and the Bézier, Lagrange and cardinal
  extraction operators) evaluated inside or at the start of the cluster was off by order 1 from
  `evaluate` (`[-1, 0, 1e-15, 1, 2]` at degree 1, control points `[3, 1, 5]`: the piece gave 1 at
  `u = 0` where the curve is 3), with no exception. The interval queries now count one interval per
  pair of consecutive distinct stored knots, sub-tolerance ones included: `num_intervals`,
  `get_unique_knots_and_multiplicity` (whose knots are the distinct stored values and whose
  multiplicities count equal knots), `first_basis_per_interval`, `get_cardinal_intervals`, the
  extraction operators and `to_beziers` (that vector has two intervals now, `[0, 1e-15]` and
  `[1e-15, 1]`). An end is open, and a space Bézier-like, only where its `degree + 1` end knots
  are equal as stored: a space whose first `degree + 1` knots are within the tolerance without
  being equal (`[0, 0, 1.7e-15, 1, 1, 1]` at degree 2) is no longer Bézier-like, so `evaluate` and
  `tabulate_basis` take the Cox-de Boor recurrence on its stored knots, as `slice` does, where
  they took the Bernstein form on the domain and differed from `slice` by more than
  `8 (p + 1) u max|P|`; `has_left_end_open`, `has_right_end_open` and
  `has_open_knots` say false there. The tolerance still decides everything else: snapping, the
  domain test, the refusals at construction (a domain whose in-domain knots are all within the
  tolerance has no interval; a knot class of more than `degree + 1` knots) and the equal-length
  test of the cardinal flags. A snapped space stores one value per class, so both readings
  coincide and its results do not change. Where an unsnapped space's first or last `degree + 1`
  knots are within the tolerance but unequal, that end now reads as not open: `to_open_bspline()`
  converts the curve instead of refusing it as already open, and `multiply`, `create_ruled` and
  `make_compat` give different results there (`multiply` by a curve on the same space comes closer
  to the pointwise product, by other partners it varies, and either reading can exceed
  `8 (p + 1) u max|P|` on such clusters).
- **`insert_knots` at a periodic seam is served while the seam stays within the degree** (issue
  #106). A periodic direction whose seam repeats `m <= degree - 1` times takes one more copy, a
  value at either end of the domain being one copy of the seam, and the result is the same
  mapping in a periodic space with a less smooth seam. Before, every insertion at the seam
  raised `ValueError` ("Inserting these knots would exceed the maximum multiplicity of
  `degree + 1`"), because the direction is refined in its open form, which holds `degree + 1`
  copies of each end whatever the seam held. At `m = degree` the insertion raises `ValueError`
  with the seam rule's wording (a periodic space of degree `p` repeating its seam knot `p + 1`
  times), led by "insert_knots: with the inserted seam knots,".
- **`reduce_degree` of a periodic direction whose reduced space would have fewer than
  `degree + 1` basis functions names the reduction and the count** (issue #106). The minimal
  periodic cubic (its seam and its one interior breakpoint twice) reduces to a quadratic of two
  functions, short of the three a periodic space needs; the call raised the space's "Not enough
  knots for the specified degree", which names nothing the caller did. The message now gives the
  direction, the decrement, the reduced degree and the count, and points to reducing the open
  form.
- **The C++ `pantr::bspline::refine_to_common_space_1d`, and the private binding
  `pantr._pantr.bspline.refine_to_common_space_1d` (and `_f32`) over it, refuse a direction at or
  past the dimension and operands of different dimension** with `ValueError` ("direction must be in
  [0, dim), got N." and "Operands must have the same dimension. Got A and B."), before reading any
  space (issue #80). They indexed the per-direction spaces unchecked, so a direction outside either
  operand indexed past the end of a vector: a segfault, a `MemoryError`, or for some very large
  directions (`2**62 + 1` at dimensions 2 and 3) a silent run on a wrapped index. Operands of
  different dimension with a direction inside both (a surface and a curve in direction 0) were
  refined in that direction and returned, as the previous release's private
  `_refine_to_common_space_1d` did. No public Python route reached either: `Bspline.derivative`
  checks the direction first.
- **`Bspline.multiply` of a degree-0 spline whose first knot repeats** (#75) returns `f g`. Degree
  0 may repeat its first knot, as in `[0, 0, 0.5, 1]`, whose first basis function has empty
  support and is ignored by the space and by `evaluate`. The product read that function's
  coefficient for its first element and shifted every later element by one, an error of order 1
  with no exception. It now starts each element after the leading functions of empty support, in
  every direction, rational or not. The same shift hit an operand of any degree with a knot closer
  to the start than the other operand's tolerance (a space restored from its pickled state, or a
  window from `restrict`, can carry a wider one than its partner's): the product takes that knot
  into the start, and now reads the operand from past the function over it.
- **`Bspline.multiply` of two or more directions, one of them not periodic, of degree 0 in both
  operands, with a repeated knot** (#76), returns `f g` and, rational, the product's weights. When
  another direction needed the projection onto the product's minimal knots, every direction was
  projected, and in the degree-0 one the refinement matrix gives the function of empty support over
  the repeat the row of its live neighbor, so the least squares halved that neighbor's coefficient:
  values off by order 1, or, rational, right values with wrong weights. Only the directions whose
  minimal knots differ from their Bézier knots are now projected.
- **`Bspline.multiply` of two periodic degree-0 splines, one with a repeated interior knot**
  (#82), returns `f g` and, rational, the product's weights. The periodic product is fitted from
  its open form by least squares, and the refinement matrix of that fit gives the function of
  empty support over the repeat the row of its live neighbor, so the fit averaged that neighbor's
  coefficient with the zero of each such function (halved it for a double knot): values off by
  order 1 after the repeat, or, rational, right values with wrong weights. The fit now ignores the
  rows of functions of empty support. The Oslo matrix is unchanged.
- **`Bspline.multiply` of operands with knots closer than the tolerance but a few units in the
  last place apart** (#77) returns `f g`. The two knots become one breakpoint at their midpoint,
  and each operand's multiplicity there was looked up among its knots at or above the midpoint,
  which misses the lower knot of the pair once the rounded midpoint lies above it (from about 2
  units in the last place apart up to the tolerance, 16 units at 0.5 in either precision). The
  operand then took the midpoint as a new knot: at a simple knot the product was wrong by order 1
  with no exception, at a repeated one it was refused ("Inserting these knots would exceed the
  maximum multiplicity"). Each operand now keeps the multiplicity of the knot the merge paired
  into the breakpoint. Inherited from the previous release.
- **`Bspline.slice` and `Bspline.boundary` at the end of a domain only a few ulps wider than the
  space's tolerance** (a space built with `snap_knots=False`) return the curve's value at the end.
  The end was tested as `value <= start + tol`, and the rounded `start + tol` could reach the end,
  which was then taken for the start: the result was the start's value. Both end tests now compare
  the distance to the end with the tolerance.
- **`Bspline.remove_knots` with `tol=None` grades each later copy of a repeated knot against a
  floor grown with that copy's amplification of the net's rounding, up to the conservative tier**
  (issue #15). Each further copy of one knot removed in a call amplifies the rounding the control
  net already carries by a factor fixed by the knots, often much larger than the first copy's
  (about 22 and 42 times for the second and third of three copies of a knot a sixteenth from a
  clamped end at degree 5, with interior knots 1/4 and 3/4), and the round-off floor did not grow
  with it, so the default could keep one or two knots the spline does not need while an explicit
  `tol` removed them. The floor of a later copy is now the first copy's times that ratio, never
  less than the first copy's and at most the conservative tier `4096 * eps * scale * sqrt(n)`
  (below degree 512); a copy whose deviation exceeds that floor stays, as before. A single
  removal, and every removal under an explicit `tol`, is graded as before. The C++
  `pantr::bspline::remove_knot_1d` and `detail::remove_knot_kernel` take a defaulted
  `RemovalBudget` (`fixed`, the previous behavior, or `roundoff_floor`), and `cad::join`'s removal
  of the junction knots uses the grown floor too. A first copy is also graded on how far its
  removal moves the spline (next entry).
- **`Bspline.remove_knots` with `tol=None` removes a first copy of a knot whose removal moves the
  spline by no more than the round-off floor, close to the start of a clamped domain too** (issue
  #61). The deviation
  Algorithm A5.8 measures is the net's rounding sent through a map whose norm grows towards a
  clamped end, so there it exceeded the floor although the removal moved the curve far less: one
  copy of `1/64` inserted into a degree-4 curve with interior knots `1/4` and `3/4` stayed in most
  seeds. A first copy whose deviation exceeds the floor is now removed when the largest change of
  a control point, the knot inserted back into the result, is within the floor, up to the
  rounding of one re-insertion; the spline moves by no more than that, its basis being
  non-negative and summing to one. For a rational B-spline the bound and the floor bound the move
  of the homogeneous form only, not of the projected curve. The floor's magnitude,
  later copies, every removal under an explicit `tol` and the forced removal of
  `reduce_degree` are graded as before, and `cad::join`'s removal of the junction knots gains the
  same rule. A copy whose control net moves by more than the floor still stays, also where the
  spline itself moves by somewhat less (one copy of `1/1024` at degree 3, in some seeds). Close to
  the end of a clamped domain the same copy comes out too (next entry).
- **`Bspline.remove_knots` with `tol=None` gives a spline and its mirror image the same verdict
  near a clamped end: a single copy near the end of the domain comes out where the one near the
  start does** (#135). Algorithm A5.8's odd case builds two estimates of the control point where
  its two reconstructions meet and keeps a fixed one, which is the amplified one near the end of
  the domain: one copy of `1/64` inserted into a degree-4 curve with interior knots `1/4` and
  `3/4` came out in every seed of a 128-seed sweep, and its mirror at `63/64` (the same net
  reflected) stayed in 80 (non-rational) and 115 (rational). The kernel now keeps the estimate
  whose chain divides by the larger product of blending weights, so the removal at `63/64` moves
  the curve as little as the one at `1/64`, and more copies come out near the right end of a
  clamped domain. Which of the two estimates a removal keeps changes under an explicit `tol` too;
  whether a removal under an explicit `tol` is accepted, and the grading of later copies, do not.
- **A periodic B-spline whose knot vector starts its domain at the first copy of a repeated seam
  knot can be opened, restricted and split**, and refined, degree-elevated and differentiated with
  `keep_degree=True`, which open it first. The conversion to open form counted the copies of a
  domain end among the first or the last `degree + 1` knots only, so a copy inside the domain was
  missed (in such a periodic vector, `[-0.5, -0.25, 0, 0, 0.25, …]` at degree 2, or in a
  non-periodic one with `degree + 1` copies of an end beyond an external knot), one copy too many
  was inserted, and every call refused with "Inserting these knots would exceed the maximum
  multiplicity". The layout `create_uniform_periodic_knots` and `to_periodic` produce was not
  affected. The copies of an end are now counted wherever they lie, by the rule `restrict` uses for
  a bound (knots equal to it), so a non-periodic space built with `snap_knots=False` with an
  external knot within the tolerance of an end, and the other end not open, now opens
  clamped at that end, the domain the space reports; it was clamped at the external knot instead.
  A periodic space built with `snap_knots=False` holding, inside its domain, a knot distinct from
  the seam but within the tolerance of it now raises `ValueError` naming the seam and the knot and
  suggesting `snap_knots=True`, for every call that opens the direction, `restrict` included
  whatever the window. A domain end with more than `degree + 1` copies, which only a space of
  degree 0 now holds (a periodic one whose seam repeats, for one), now raises `ValueError` naming
  the end and its count; it raised the multiplicity error, or for a periodic direction opened into a
  space that refused the next knot insertion. The C++ `pantr::bspline::to_open_1d` and the functions
  built on it are the same.
- **`Bspline.restrict` and `Bspline.split` decide the knots at a bound by one rule**, so every
  end they cut has `degree + 1` equal knots and the value asked for. The bound is taken as a
  domain end or a knot within the space's tolerance of it, else as itself rounded to the storage
  type, and from there only knots equal to that value are at the bound. The previous release
  counted the bound's multiplicity and cut the knot vector by two different tests, and where they
  disagreed the result kept one knot too many and was not clamped at the bound (a bound just over
  the tolerance above a knot, or within the tolerance of a knot in `float64` but not once rounded
  to `float32`), or lost the knots at the bound and had a wrong domain, or refused with "knots
  must have at least 2*degree+2 elements" (a space built with `snap_knots=False` holding a knot
  within the tolerance of the bound). Where such a knot would end up inside a piece beside its
  clamped end, the call now raises `ValueError` naming the bound and the knot; restricting so
  that it falls outside the piece succeeds. Two bounds within the tolerance of each other now
  raise `ValueError` ("... enclose no interval"): the result keeps the space's tolerance (below),
  under which the window has no interval. A space built with `snap_knots=False` that holds an
  interior knot `degree + 1` times and a distinct knot within the tolerance of it (one class of
  `degree + 2` knots, which a space now holds only at degree 0) is now restricted and split away
  from that knot; the previous release refused any restriction or split of it ("would exceed the
  maximum multiplicity"). The C++ `pantr::bspline::restrict` and `split` are the same.
- **The spaces of `Bspline.restrict` and of both halves of `Bspline.split` keep the parent
  direction's `tolerance`**, as `BsplineSpace1D.restrict` does. They were built with a tolerance
  derived from their own knots, which can be smaller, so on a space built with
  `snap_knots=False` two knots that are one knot of the parent became two knots of the result,
  with one more interval and a different continuity there (the values were right). The C++
  `pantr::bspline::restrict` and `split` are the same.
- **`DistributedSpace` refuses a B-spline space with a function of empty support on every rank,
  including one that owns no cell.** The space's supports were checked only while building the
  local space, which a rank without cells skips: that rank constructed while the others raised
  `RuntimeError`, then waited forever in the next collective (a distributed quasi-interpolation's
  gather, for instance). Every rank now raises the same `RuntimeError` at construction, with no
  communication. `pantr.mpi.create_distributed_space` raises it on every rank before the partition
  is sent. Inherited from the previous release. The C++ `pantr::mpi::DistributedSpace`
  constructor, new in this release, raises `state_error` on every rank in the same case, and
  `pantr::mpi::create_distributed_space`, also new, checks the space (empty support, periodic
  direction) on every rank before the partitioner runs, so every rank raises the space's own error
  where a partitioner that fails on the space gave rank 0 the partitioner's error and the others
  `value_error` "rank 0 could not compute the partition".
- **B-spline basis derivatives from degree 21 on are correct at every order.** The row of order
  `k` was scaled by `degree! / (degree - k)!` formed as a 64-bit integer, which wraps once it
  passes `2^63`: from degree 21 (orders 19 to 21; at degree 25 orders 16 to 25) those rows were
  wrong by an arbitrary factor, sign included, with no error, in
  `BsplineSpace1D.tabulate_basis_derivatives` and everything built on it (B-spline derivatives,
  collocation with boundary derivatives, `locate`, THB derivatives). The factor is now accumulated
  in `double`. Rows of degree 20 and below differ from the previous release's in the last bits at
  most. The factor overflows a `double` from degree 171, where the top rows are `inf` or NaN with
  no error. Inherited from the previous release.
- **A point below the start, or at or above the end, of a domain beside an empty span is evaluated
  on the nearest non-empty span.** When the start knot is repeated past `degree + 1`
  (`[0, 0, 0, 0, 1, 1, 1]` at degree 2, which a space now refuses at construction; at degree 0,
  `[0, 0, 1]`) or the end knot reaches `degree + 1` before a trailing knot
  (`[0, 0, 0, 1, 2, 2, 2, 3, 3]`), the span search clamped a point within the tolerance below the
  start, or at or within the tolerance above the end, onto the empty span at that end: the basis
  there was all zeros, the spline evaluated to 0, and a derivative raised `ZeroDivisionError`. It
  now takes the first non-empty span below the start and the last one at or above the end (the
  limit from inside the domain), in `tabulate_basis`, `tabulate_basis_derivatives`,
  `Bspline.evaluate` and `evaluate_derivatives`, collocation and `locate`; a point outside the band
  with `validate=False` takes the same span. The C++ blossom (`pantr::bspline::blossom`) of a
  parameter within the tolerance below a clamped start used the last span, giving the blossom of
  the end of the curve; one below a start beside an empty first span (an external knot before a
  start repeated `degree + 1` times, `[-1, 0, 0, 0, 1, 1, 1]` at degree 2) did not use the first
  non-empty span and returned a wrong value (issue #7); and one at or past the end beside an empty
  span used that span, returning a control point. Each now uses the nearest non-empty span, and a
  NaN parameter gives NaN. Inherited from the previous release.
- **`quasi_interpolate_bspline` reproduces every spline of the space** (#9). Two families of spaces
  returned coefficients wrong by an error of order 1, mostly with no exception (some raised
  `IndexError`): a knot of multiplicity `degree + 1`, where a function bounded by the knot could be
  sampled on an interval outside its support; and periodic spaces, where function `j` was given the
  `j`-th entry of the wrapped and sorted Greville abscissae, another function's (the uniform
  periodic cubics of 6 and 12 intervals among them). Each function is now sampled on an interval
  of its own support: the one holding its own abscissa, or the nearest one of the support where
  the abscissa misses it. The sample points of periodic spaces change where the sorted order
  differed from the functions' own (every default, maximum-regularity space of degree 2 or more),
  so the quasi-interpolant of a function outside the space differs there by the approximation
  error; non-periodic spaces keep theirs, except where they had the defect. Inherited from the
  previous release.
- **`THBSplineSpace.tabulate_basis` sums to one at the bounds of a cell on a knot of multiplicity
  `degree + 1`** (#8), every new breakpoint of a space refined with `regularity=-1`. The 1D search
  is right-continuous at a knot, so at such a cell's upper bound it took the span to the right of
  the cell, where every function of the cell vanishes: the values, and the derivatives, were all
  zero. Where the grid's cell bound and the level's knot differ by rounding (a subdivision factor
  that is not a power of 2, a root whose knots are not dyadic refined more than once, a `float32`
  root) the same happened at a bound past its knot, lower bounds included. The cell's span at each
  level is now found from the cell's integer index, and a point the search places in a span
  sharing no function with it is evaluated on the cell's span: the limit from inside the cell. At
  a bound on a knot of lower multiplicity nothing changes: the values are the cell's limits
  already, and the derivatives of an order above the continuity there are those of the piece the
  search places the point in (to the right of an upper bound, and to the left of a lower bound
  that rounding puts below its knot). Points the search places inside the cell are untouched.
  Inherited from the previous release.
- **`Bspline.slice` and `Bspline.boundary` at the domain end agree with `Bspline.evaluate` when
  `degree + 2` or more knots up to the end are equal** (#29). For such a knot vector
  (`[0, 0, 1, 2, 2, 2, 3]` at degree 1, which a space now refuses at construction; at degree 0,
  `[0, 0.5, 1, 1]`) the slice or boundary at the end of the domain, and the end point of a curve,
  were the control points of a function with empty support, an error of order 1
  with no exception; `create_coons_surface` and `create_coons_volume`, which read the corners and
  edges of their inputs this way, inherited it. The end now takes the last span of non-zero
  length, as evaluation does. Also, in a space built with `snap_knots=False`, a knot closer to the
  end than the space's tolerance (`[0, 0, 1, 1 + 2.2e-15, 2]` at degree 1) was taken for a copy of
  the end, an error of order 1 as well; the end now takes no knot for a copy of it, as evaluation
  does outside a Bézier-like direction (one Bézier piece: non-periodic, ends open within the
  tolerance, `degree + 1` functions; `BsplineSpace1D.has_Bezier_like_knots`), whose evaluation
  takes the Bernstein form and ignores such an offset. A snapped double knot vector whose last span
  is non-empty keeps its slices bit for bit. A snapped float one does too, but for one case: a knot
  before the end whose distance to it is within the tolerance in exact arithmetic but not once
  rounded to float stays a knot of its own, and the end now takes it as one, where it used to be
  counted as a copy of the end. The first defect is inherited from the previous release.
- **`Bspline.slice` and `Bspline.boundary` at the domain start agree with `Bspline.evaluate` in a
  space built with `snap_knots=False`, outside a Bézier-like direction** (#34). A knot closer to
  the start than the space's tolerance (`[-1, 0, 1e-15, 1, 1]` at degree 1) was taken for a copy of
  the start, so the slice or boundary at the start, and the start point of a curve, read the wrong
  control points, an error of order 1 with no exception. The start now takes the span starting at
  the last knot equal to it, as evaluation does, and counts only knots equal to it as copies; a
  value within the tolerance of the start is still taken as the start. In a Bézier-like direction
  evaluation takes the Bernstein form, which ignores a knot offset within the tolerance, so the
  slice there differs from it by an amount that vanishes with the offset, at the start as at
  interior values; the start of such a direction with a knot offset used to match the Bernstein
  form, and now moves by that amount. Snapped double spaces keep their slices bit for bit. Snapped
  float spaces do too, but for one case: a knot before the start whose distance to it is within
  the tolerance in exact arithmetic but not once rounded to float stays a knot of its own, and the
  old slice counted it as a copy of the start; the slice now takes it as a knot of its own there,
  as it does at the end (at an interior value it still counts copies within the tolerance).
  The previous release got a knot after the start right; with a knot before the start as well
  (`[-1, -1e-15, 0, 1e-15, 1, 2, 2, 2]` at degree 2) it too counted the earlier knot as a copy of
  the start, so that case is inherited from it.
- **`Bspline.slice` at an interior value agrees with `Bspline.evaluate` inside a cluster of knots
  closer than the tolerance, in a space built with `snap_knots=False`** (#58). Such knots stay
  apart, and evaluation reads them as stored: across a cluster of `degree + 1` knots the function
  moves from one control point to the next. The slice counted the knots of the cluster at or
  below the value as copies of it, so with `degree + 1` knots in the cluster it erred by up to
  order 1 with no exception, returning a control point once the value was at or past the
  cluster's `degree`-th knot (knots `[0, 0, 0.5, 0.5 + 4e-16, 1, 1]` at degree 1, control points
  `[0, 1, 2, 3]`, at `0.5 + 2**-52` gave `1.0` for `1.5`), and with fewer it could err by more
  than rounding. The slice now reads such a cluster's knots as stored, as #34 did at the start:
  where the knot class of the value's span holds more than one value, only knots equal to the
  value count as copies. Where every class is one value, as snapping makes it, a value up to the
  tolerance above a knot is still taken as that knot, and snapped spaces, double and float, keep
  their slices bit for bit. The classes are cut on the step between knots formed in the knots'
  type, so two float knots whose exact distance is within the tolerance but whose rounded step is
  not are two classes, and a value between them is still taken as the lower one, where
  `evaluate` reads them apart: there the slice still differs from it, by order 1 at degree 1.
  `to_beziers`, the extraction operators and `get_cardinal_intervals` still read a cluster as one
  knot, so inside the cluster they disagree with `evaluate` as before.
- **`make_compat` gives B-splines whose interior knots differ by less than the tolerance the same
  number of knots** (#13). It matched each breakpoint of the union of the inputs only against the
  first knot of an input not below it, so for knots `0.5` and `0.5 + tol / 4` it inserted a knot
  in the input holding the lower one and none in the other, and returned B-splines with different
  numbers of control points with no error; `create_ruled`, `create_coons_surface`,
  `create_coons_volume` and `join` then refused them. The union is now grouped into classes the way
  a space groups its own knots, and an input lacking knots at a class gets them at its own knot
  there, or at the class's smallest one where it has none. The outputs have the same number of
  knots per interior class, whose values can differ within the class; the end classes are still
  not matched (an end class holding more knots in one input keeps its extra basis functions).
  Inputs whose breakpoints are equal or farther apart than the tolerance give the same result as
  before. Inherited from the previous release.
- **`BsplineSpace1D.restrict` gives a window with the parent's tolerance** (#5). The window took
  a tolerance derived from its slice of knots, which is smaller when the parent's is set by a knot
  outside the slice: in a space built with `snap_knots=False`, two knots that are one knot of the
  parent (`1` and `1 + 1e-12` beside a far knot `1e6`) were two in the window, which then had more
  intervals than requested and a different continuity there, with no error. The window now shares
  the parent's `tolerance`. A snapped space keeps its windows' knots, maps and interval counts.
  `build_local` over such a space, which raised `RuntimeError` ("Grid restriction ... and space
  restriction ... disagree") for those windows, now returns them. Inherited from the previous
  release.
- **`Bspline.restrict` and `Bspline.split` at a bound within the tolerance of a knot are the call
  at that knot** (#6). For `float32` knots, a bound a few units of the format's resolution from a
  knot (`0.5 + 2^-20 + 2e-8` beside the knot `0.5` on `[0, 1]`) was the knot to the count of its
  multiplicity and a different value to the cut of the knot vector, and both calls raised
  `ValueError: knots must have at least 2*degree+2 elements`; a bound closer to the knot
  (`0.5 - 2^-20`, for one) returned, with no error, a knot vector whose start was not clamped
  (for `restrict((0.5 - 2^-20, 0.9))`: two copies of the bound, then the knot `0.5`, then the upper
  bound `0.9` three times). Such a bound is now replaced by the knot, once, before the count, the
  insertion and the cut, judged by the comparison the count made. A `float64` bound within the tolerance of a knot, which succeeded, now also gives the
  result at the knot, where it inserted copies of the bound beside it. A `float32` split value
  that is a domain end by that comparison, though further than the tolerance from it in `double`,
  is refused as not strictly inside the domain, where it raised the same misleading error.
  Inherited from the previous release.
- **`Bspline.multiply` of two or more directions groups each direction's knots at that
  direction's tolerance** (#10). It grouped every direction at the largest tolerance of any
  direction, so knots of a short direction closer than a long direction's tolerance were merged
  into one knot, and the product was not `f g`, an error of order 1 with no exception: a `float32`
  direction `4e-6` long with knots `0.4e-6` apart beside the unit interval, or a `float64` one
  `4e-15` long. The domain check uses each direction's own tolerance too, so operands whose
  domains in a short direction differ by more than its own tolerance, and were accepted, are now
  refused ("must share the same parametric domain in direction ..."). Products whose directions
  share one tolerance are unchanged. Inherited from the previous release.
- **`Bspline.multiply` of two or more directions converts a periodic or unclamped direction as a
  product of one direction does** (#189). It regrouped the open product's knots at the operands'
  larger tolerance before the conversion, so two knots of the product farther apart than its own
  tolerance but closer than an operand's (large where that operand has far exterior knots) became
  one: the product missed `f g` near that knot with no exception, or, past `degree + 1` copies, was
  refused ("a knot may repeat at most ..."), where the product of the same operands in one
  direction is exact. The knots are now grouped at the product's own tolerance on every path, as
  in one direction, so such a product keeps both knots where its one-direction counterpart does,
  and its knot vector differs from the previous release's there. Products whose knots lie farther
  apart than both tolerances are unchanged. Inherited from the previous release.
- **`Bspline.multiply` no longer refuses a periodic or unclamped product whose open form is valid
  when two knots lie a few eps apart** (#193). The conversion of such a direction read the knots at
  tolerances other than the open product's: it counted the periodic basis and each operand's seam
  and end knots at the operands' larger tolerance, and built the converted space at a tolerance
  taken from its knot vector, which extends past the domain. Two knots that were separate in the
  open product, or in their operand, were then one class, and the call raised ("Got 13 control
  points and 12 basis functions", "a knot may repeat at most ...", or "the product's seam would
  repeat ..."). The converted space now carries the open product's tolerance and counts its own
  basis, and each operand's seam and end knots are counted at its own tolerance. Two visible
  changes follow. A product of unclamped operands where one has an exterior knot closer to the
  domain than the other operand's tolerance, but not closer than its own, now has fewer copies of
  that end, and fewer control points, than before: that knot was counted as a copy of the end. And
  every converted direction's `tolerance` is now the open product's; the previous release's was
  larger or equal, being set by the exterior knots. Products whose knots lie farther apart than
  every tolerance keep their knot vectors. Inherited from the previous release.
- **`Bspline.multiply` of periodic or unclamped directions counts each operand's end copies
  wherever its knot vector stores them** (#197). It counted them among the first and last
  `degree + 1` knots only, so an operand storing its seam's second copy after the first domain knot
  (`[-1, -0.5, 0, 0, 0.5, 1, 1, 1.5]` at degree 2, a layout the snapping constructor produces for a
  knot a few eps above the seam) gave a periodic product one seam copy too few, and its values
  missed `f g` with no exception. The end counts now also compare in `double`, as a space
  classifies its own knots: in `float32` they compared at the tolerance rounded to `float32`, which
  can round onto a knot gap the space keeps apart, so a knot that close to the seam counted as a
  seam copy and the product was refused ("the product's seam would repeat ... times"). An unclamped
  product's knot vector changes past an end whose count changes this way (an end copy stored past
  the first `degree + 1` knots now counts, and an exterior knot at the rounded tolerance no longer
  does); its number of control points does not. Inherited from the previous release.
- **`Bspline.multiply` gives each end of an unclamped product its own multiplicity** (#198). It
  gave both ends the smaller of the two, so where an operand repeats one end and has a knot a few
  eps inside it, the product's B-spline over that short last element was fitted with a coefficient
  that grows as the element shrinks, and the values near that end missed `f g` with no exception.
  The end that needs more copies now has them; where the two ends need the same number the product
  is unchanged, and elsewhere its knot vector differs from the previous release's past that end.
  Inherited from the previous release.
- **`create_uniform_periodic_knots` (and the periodic `create_uniform_space`) returns a periodic
  knot vector for every continuity.** For `1 <= continuity <= degree - 2` it extended the repeated
  interior knots past both ends by distinct, evenly spaced knots, so `K[i + n m] = K[i] + L` (`n`
  intervals, `m = degree - continuity`, `L` the period) failed and a periodic spline on it was
  discontinuous at the seam in the value and the derivatives up to order `continuity`, by amounts of
  order 0.1 to 100 for `degree >= 4`. Each knot past an end is now repeated like the interior ones
  (the farthest one fewer times when `continuity + 1` is not a multiple of `m`), so the vector for
  `(n, degree, continuity) = (2, 3, 1)` over `[0, 1]` is `[-0.5, -0.5, 0, 0, 0.5, 0.5, 1, 1, 1.5,
  1.5]`, where it was `[-1, -0.5, 0, 0, 0.5, 0.5, 1, 1, 1.5, 2]`. The vectors for maximal continuity,
  `continuity = 0` and `continuity = -1` are unchanged. Inherited from the previous release.
- **The Linux `pantr-mpi` wheels no longer bundle MPICH's `libmpicxx`.** The module uses only the
  MPI C API and now links `MPI::MPI_C`; CI checks that the wheel vendors no library and carries its
  licence files.
- **`Bezier.multiply` of `float32` Béziers of high degree** returns finite control points where
  the product is finite. It formed each coefficient `C(p, i) C(q, j) / C(p + q, i + j)` in
  `float32`, whose intermediate product of binomials overflows from about degree 66 per operand for
  a curve (lower per direction for a surface or a volume),
  so the product of two constants had infinite or NaN control points. The coefficients are now
  formed in `double` (and the tensor-product formula runs in `double`), so `float32` products
  can differ from the port's earlier build in the last bits; `float64` products do not (they differ
  from the previous release's in the last bits, as other Bézier operations do).
  Inherited from the previous release.
- **`Bezier.minimize_degree` keeps the degree of a Bézier with a NaN or infinite control point.**
  A trial reduction was rejected when its error reached `tol`, and a NaN error never does, so
  such a Bézier was reduced as far as it went (to degree 0 for a curve). Inherited from the
  previous release.
- **A knot vector whose first domain knot repeats past `knots[degree]`** (a non-clamped vector
  with `knots[degree] == knots[degree + 1]`, or a first knot repeated more than `degree + 1` times,
  which a space now holds only at degree 0) gets correct Bézier, Lagrange and cardinal extraction
  operators, `to_beziers` pieces, cardinal-interval flags (`get_cardinal_intervals`), and `slice` at
  the start of the domain. Each assumed the first interval started at `knots[degree]` rather than
  at the last copy of that knot, so the first interval's operator and Bézier piece were wrong (for
  the knots `[-0.5, -0.25, 0, 0, 0.5, 1, 1.25, 1.5]` at degree 2, a constant piece where the
  spline varies), the cardinal flags of the interior intervals were shifted, and `slice` at the
  domain start returned a control point the spline does not take there. Inherited from the
  previous release.
- **`quasi_interpolate_bspline_distributed` leaves a coefficient that no rank owns at `0`.** Such
  a DOF exists when `cell_active` excludes every cell of its support; the previous release
  assembled the global field with `numpy.empty` and left that coefficient uninitialized.
  `quasi_interpolate_thb_spline_distributed` did the same, and now leaves such a coefficient at
  `0` too.
- **`l2_project_bspline_distributed` on a `float64` space with a `float32` function** sums the
  ranks' loads in `float64`, the precision the serial `l2_project_bspline` computes in; the
  previous release reduced them in `float32`, so on one rank its coefficients differed from the
  serial ones by `float32` rounding, and now they are equal. On a `float32` space the distributed
  L2 coefficients differ from the previous release's by `float32` rounding.
- **`detect_interfaces` and `MultiPatch` of patches whose joint bounding box has a diagonal
  from about `1.34e154` (the square root of the largest double) up to the largest double** find
  the interfaces there are; beyond that the tolerance is infinite, as before. The previous release
  took the length of the patches' joint bounding box with `numpy.linalg.norm`, whose sum of
  squares overflowed to `inf`, so the tolerance became infinite and every face was matched with
  every face.
- **`detect_interfaces` and `MultiPatch` compare face corners whose differences are huge or tiny
  without overflow or underflow.** The previous release took each corner distance with
  `numpy.linalg.norm`, whose sum of squares overflowed to `inf` for a coordinate difference from
  about `1.34e154`, so corners of huge patches that coincide to rounding had no partner, and
  underflowed to zero for corners about `1e-170` apart, which then read as coincident under any
  tolerance. Such a sum, one that overflows, is subnormal or zero, or is NaN, now takes a chain of
  `hypot` calls. A finite normal sum still takes its square root, with its own roundings, so a pair
  whose distance is within a few units of rounding of the geometric tolerance may be classified
  differently from the previous release, in either direction, and differently on a target with
  fused multiply-add (the extension's x86-64-v3 and v4 rungs, arm64) than on x86-64 generic.
- **`detect_interfaces` and `MultiPatch` of a patch whose knot vector sits far from the origin
  relative to its span** find the interfaces there are. The knots are compared after mapping
  each vector onto `[0, 1]`, whose rounding grows with that ratio, against the bare relative
  tolerance: two patches sharing an edge exactly, one knot vector shifted by a few tens of its
  span or more (from `16` for knots at thirds of `[0, 1]`), had no interface. Each matched
  direction now adds its space's knot tolerance over its knot span (`8 eps` times the knot
  magnitude over the span, `eps` of the patch's own dtype, also in a list of both dtypes), which is
  also the comparison's resolution: a normalized knot moved by less than the sum of the two
  patches' is not seen. Inherited from the previous release.
- **`partition_graph` bisects graphs above 512 vertices along their Fiedler vector.** It asked
  ARPACK for the two smallest eigenpairs of the Laplacian and took the second, which is the
  Fiedler pair only if the first is the constant vector's (eigenvalue 0). The start vector is
  orthogonal to the constant vector, so in exact arithmetic ARPACK never finds it; in floating
  point rounding brings it in on some graphs and not on others, so the vector used was sometimes
  that of the third-smallest eigenvalue: the 32 x 27 grid graph was split along
  its short axis (35 edges cut) instead of its long one (27). The partitioner now solves for one
  eigenpair of the Laplacian with the constant direction deflated (moved above the rest of the
  spectrum), which is the Fiedler pair whatever the start vector holds. Partitions of graphs above
  512 vertices can change: they now follow the true Fiedler vector. This is a fix, not a
  consequence of the port.
- **`partition_graph` no longer reads outside its arrays on a `CouplingGraph` with an `adjncy`
  entry outside `[0, num_vertices)` or a decreasing `xadj`.** The previous release's outcome
  depended on the values and memory: it partitioned silently, raised an unrelated error, or ended
  the process (a segmentation fault, in scipy with the spectral backend or in pymetis with
  `backend="metis"`, or an abort). All of these raise `ValueError` now (see above).
- **`Bspline.multiply` no longer returns values that depend on memory it never wrote.** A
  breakpoint of the product of multiplicity above `degree + 1` (from an operand whose interior
  knot repeats more than `degree + 1` times, such as `[0, 0, 0.5, 0.5, 0.5, 1, 1]` at degree 1,
  which a space now refuses at construction; at degree 0, `[0, 0.5, 0.5, 1]`) leaves control
  points of the product's Bézier form that no element writes. In the previous release the
  cross-direction grouping of #10 (above) made such breakpoints, in `float32`, in a
  direction a few `1e-6` long beside one of length 1, and the product read them as `numpy.empty`
  left them, so the result could change from call to call on the same input, up to `1e37` or NaN.
  They are now zero and the result is repeatable. A product of positive degree now drops those
  from a degree-0 operand's repeat with their copies of the breakpoint, and refuses breakpoints
  that only chain within the tolerance (see the `BsplineSpace1D` entry on a knot repeated more
  than `degree + 1` times, above); one of degree 0 keeps them. The previous release could also raise
  `numpy.linalg.LinAlgError` ("SVD did not converge in Linear Least Squares") there; no such
  input raising it on the new release was found.
- **`SpanwiseElementExtraction`'s batch applications no longer race on an overlapping `out`.**
  A batch of cells whose operators are all the identity accepted any `out` overlapping the
  operand, and its cells then read entries other cells had written, so the result depended on the
  number of threads. Such a batch now overwrites its operand only when `out` is the operand
  itself; any other overlap is refused with the existing "out must not alias the operand"
  message.
- `AABB` can be pickled and copied (`pickle`, `copy.copy`, `copy.deepcopy`); each raised
  `AttributeError` from the immutability guard, which refused the state the default protocol
  restores.
- `AffineTransform(matrix)`, `AffineTransform.translation` and the other factories no longer make
  the caller's own float64 array read-only (the constructor set `writeable = False` on it when it
  needed no conversion); the C++ value holds its own copy.
- Multi-dimensional tabulations at zero points in three or more dimensions return an empty
  `(0, n_functions)` array; they raised a NumPy reshape error.
- `get_modified_chebyshev_nodes_1d` honors `dtype` when `n_pts` is a NumPy integer; it returned
  float64.
- High-order Bernstein derivatives (reached by `Bezier.evaluate_derivatives` and the
  Bezier-like B-spline paths) are now correct where the scaling `degree! / (degree - k)!`
  passes 2^63, for example from order 14 at degree 30. The scaling
  was an `int64` that wrapped; it now switches to double precision when it would overflow.
- `create_lagrange_points_lattice` given a one-shot iterable of counts (a generator) now
  builds the lattice it describes. The counts were read twice: the validation exhausted the
  generator, and the construction then saw no direction and raised "Points lattice must
  have at least 1 dimension".
- `reduce_degree` on a periodic B-spline now succeeds for a smooth spline. The closure
  step used to compare the reduction's own approximation error against round-off and
  refused nearly every case.
- `derivative()` of a periodic rational B-spline now works, for both values of
  `keep_degree`. It used to raise "Inserting these knots would exceed the maximum
  multiplicity" from deep inside the knot insertion.
- An `out` array in Fortran order (or any layout whose reshape is a copy) is now written.
  The basis and basis-derivative functions used to fill a copy and leave the caller's
  array as allocated.
- **A `BVH` built with a negative `n_cells` and no nodes** returns an empty array from
  `query_aabb`. The previous release read past its empty node arrays and returned a cell id taken
  from that memory.
- **`DistributedSpace` and `create_distributed_space` refuse a stale `THBSplineSpace` on every
  rank** (its grid modified after the space was built), a rank that owns no cell included, with the
  `RuntimeError` the ranks with cells raised before ("THBSplineSpace is stale: ..."), and
  `create_distributed_space` does so before the partition is sent. The previous release checked
  staleness only while building a rank's local space, so with a partition that left a rank without
  cells, that rank constructed while the others raised, and then waited forever in the next
  collective (#40).
- **`BsplineSpace1D.tabulate_Lagrange_extraction_operators` of a degree-0 space** returns one 1x1
  identity per interval, for every Lagrange variant, as the Bezier and cardinal extractions of the
  same space already did, and so does `SpanwiseElementExtraction` with the Lagrange target;
  `compute_lagrange_to_bernstein_1d(0)` and
  `compute_bernstein_to_lagrange_1d(0)` return `[[1.]]`. The previous release refused degree 0 in
  both Lagrange builders with "Degree must at least 1". A negative degree is refused with "Degree
  must be non-negative", the message of the other change-of-basis builders.
- **`Bspline.to_periodic`, and `elevate_degree` and `reduce_degree` of a periodic direction, keep
  the input space's tolerance** (#194). They built the result at the tolerance of the periodic knot
  vector itself. Where its ghost knots beyond the domain widen its span, that tolerance is larger
  than the input's, and knots the input keeps apart were merged, silently or behind a refusal:
  `to_periodic` refused a breakpoint just over one input tolerance from a domain end ("repeats its
  seam knot ... more than degree"), returned a seam of lower continuity than asked for when one
  lay that close to the seam, and merged two interior knots 1.5 tolerances apart; a periodic
  `reduce_degree`, whose result's ghost knots spread wider, merged a breakpoint that close to the
  seam into it. A periodic `elevate_degree` merged nothing, its vector's tolerance being the
  smaller. The result's `tolerance` is now the input's, as `restrict`, and `insert_knots` on a
  periodic direction, already kept it, so the reported `tolerance` of a periodic result of these
  three differs from before even where its knots and control points are unchanged. A periodic
  direction of `derivative` and a rational `derivative` is now built at the tolerance its knots
  were grouped at, as `to_periodic` builds: the input's for `derivative`, the open form's for a
  rational `derivative`, the input's again for a result of `to_periodic`, whose breakpoint near
  the seam they otherwise merged ("repeats its seam knot"); `multiply` builds at the open
  product's tolerance since #193. `reverse` of a periodic direction keeps its tolerance, where it
  refused such a result ("must end on the first copy of its end knot"). A breakpoint barely more
  than one tolerance from the domain start is still refused by these operations where the ghost
  knot one period past it rounds into the class of the domain end (#142).
- **`Bspline.to_periodic` refuses too few periodic basis functions for their count** (#194). A
  periodic function whose periodic form would hold fewer than `degree + 1` basis functions now
  raises "Not enough knots for the specified degree", where some such inputs raised "knots must be
  non-decreasing".

### Documentation
- **The `Bspline.remove_knots` docstring states what `tol=None` guarantees for a rational
  B-spline: round-off in the homogeneous form, not in the projected curve** (#136). The floor and
  the deviation it is compared with are taken on the homogeneous control net, where the weight
  column is graded against the same absolute floor as the coordinate columns, so the projected
  curve can move by more than round-off, by an amount that grows linearly with the coordinate
  scale over the weight (a degree-1 curve through `[0, X/2, X]` with unit weights and its middle
  weight off by just under the floor is removed, and its projected curve moves by about
  `X d / 2` for the weight error `d`). The floor itself is unchanged. Pass a `tol` for a bound
  in projected units.

## 0.7.0 (2026-08-19)

### Added
- `pantr.multipatch`: new subpackage for multi-patch topology. `Interface` and
  `MultiPatch` describe how patches meet; `detect_interfaces` finds the
  interfaces of a patch collection by enumerating candidate orientations and
  verifying them, which resolves the ambiguity a corner-matching rule leaves on
  symmetric faces; `match_face_cps` pairs the control points across an
  interface. Knots, coordinates and NURBS weights are compared against separate
  tolerances, since they are not the same kind of quantity.
- `pantr.bspline.find_roots`: every zero of a scalar univariate B-spline,
  computed on the spline's own knot vector by repeatedly inserting the zero of
  the control polygon (Mørken & Reimers, *Math. Comp.* 76, 2007). No Bézier
  extraction, no stitching of roots at segment boundaries, and about 8 times
  faster than extraction plus the Bernstein solver on a cubic with 1000
  elements.
- `Bspline.locate`: point inversion from physical to parametric coordinates,
  batched over all points, returning the cell and the parameters. The default
  tolerance scales with the coordinate magnitude, not only with the bounding-box
  diagonal, so a geometry far from the origin does not silently lose points, and it
  carries what the *parametrization* can resolve as well: one ulp of a parametric
  coordinate becomes a physical residual of about `eps * |xi|`, so a knot span far
  from the origin relative to its width was being held to a residual no representable
  parameter could reach, and every query on such a patch came back not found. That
  term grades acceptance only: the iteration stops at the image-only length, so the
  coordinate returned is as accurate as the geometry allows rather than as accurate
  as the bar it is certified against (see *Changed* below).
- `BsplineSpace.boundary_dofs`: the control-point indices of a boundary slab of
  chosen thickness, on a chosen face.
- `BsplineSpace.cell_supports` and `BsplineSpace1D.first_basis_per_interval`:
  which basis functions are supported on which cells, and the index of the first
  one per knot interval. Both are cached and computed in exact integer
  arithmetic, with no basis evaluation.
- `THBSplineSpace.prolongation_to_sparse`: the CSR counterpart of
  `prolongation_to`, assembled column by column so the dense operator is never
  built. Storage grows linearly with the coarse space where the dense form grows
  quadratically (measured over a refinement sweep: 12.9x against 120.6x).
- `THBSplineSpace.max_active_per_cell`, `HierarchicalGrid.export_cells` and
  `Grid.boundary_facets`: the largest number of active functions on any cell, a
  deduplicated vertex/cell export for downstream meshes, and the boundary facets
  of a grid, with an axis-aligned default on the base class.
- `SpanwiseElementExtraction.factors`: per-cell access to the univariate
  extraction factors, as views sharing memory with the stored operators.
- `pantr.change_basis`: `compute_legendre_to_cardinal_1d`,
  `compute_cardinal_to_legendre_1d` and
  `compute_cardinal_dual_legendre_coeffs_1d`, completing the Legendre-cardinal
  pair. The transforms are obtained from an LU solve on the cardinal matrix
  rather than from its Gram matrix, which would square the conditioning; the
  docstrings state the accuracy actually attainable per degree instead of
  promising a fixed bound.
- `pantr.bspline.dof_owner_windowed`: owner lookup restricted to a window of
  degrees of freedom, for the distributed layer.
- `Bezier.degree_reduction_error`: the exact $L^2$ norm of the error
  `Bezier.reduce_degree` would introduce, computed through the Bernstein mass
  matrix rather than by sampling.
- `HierarchicalGrid.coarsen_cells`: the cell-exact counterpart of `coarsen`. It groups the
  ids by parent and demotes a parent only when every one of its children is both an active
  leaf and named, so it can never destroy a cell the caller did not list, which the box
  `coarsen` can after two overlapping refines. The box form stays, and stays cheaper for a
  region known to be uniformly refined. `THBSplineSpace.coarsen` now runs on it and keeps
  only its admissibility guard, which has to stay a per-parent loop: evaluating it against
  the frozen input mesh instead of the evolving one changes the result on 94 of 600
  randomized meshes.
- `HierarchicalGrid.cell_id`: the flat id of an active leaf given its level and
  multi-index, or `None`. The inverse of `cell_level` and `cell_multi_index`, and how a
  caller re-resolves cells after a refine or a coarsen has reassigned ids.

### Rejected where it used to be accepted
- **Four Coons boundary curves that disagree in homogeneous data at a shared corner are
  refused.** The patch's corner check read its corners through `boundary()`, which
  *projects*, so both readings were physical points and agreed exactly whenever the
  geometry did; the weight never entered the comparison. But a homogeneous representation
  is unique only up to one constant scaling all of a patch's weights, so two curves can
  name the same point of space at a corner while supplying different `(w x, w y, w z, w)`
  there, and the three-term blend — formed homogeneously and projected only on evaluation
  — then fails to cancel. Measured on a unit square with a single rational boundary whose
  weights run 1 to 2: every corner matched to `1.1e-16` and the patch missed one of the
  four curves it had been handed by `1.7e-01`, 17% of the model. Corners are now compared
  as homogeneous coefficients, with the coordinate and weight columns in separate scale
  groups so a dimensionless weight is never graded against the model's length — the rule
  `_verify_shared_boundary` and the volume's edge check already apply to the same kind of
  comparison — and a disagreement raises a `ValueError` naming the corner and the column
  group that decided. Rescaling *every* curve's homogeneous coefficients by one constant
  is not a disagreement and is still accepted; it describes the same patch. Polynomial
  input is unaffected.
- **A weight disagreement between two rational Coons faces is refused at every model
  size.** The edge check took one magnitude over a homogeneous control row, which mixes
  coordinates (length times weight) with weights (dimensionless), so a weight error was
  graded against the model's *length* and passed unnoticed once the model was large: a
  weight off by four times the tolerance was accepted at every coordinate scale from 1e2
  up, and the volume then missed faces the caller had supplied correctly. Control-point
  columns are now split into groups that each share a physical dimension and each graded
  against their own magnitude. The rule lives in one place, shared with `join`.
- **A knot vector whose spacing is finer than its dtype resolves at its own coordinate
  magnitude is now refused at construction**, where it used to be accepted and then
  silently behave as if it had no intervals. `BsplineSpace1D` raises a `ValueError`
  naming the dtype, the coordinate magnitude, the merge tolerance in ulp and the closest
  pair of knots you supplied, and suggesting float64, a domain nearer the origin, or a
  coarser mesh. Concretely: float32 on `[1e6, 1e6 + 1]` with more than one interval. The
  ulp there is 0.0625, so a four-interval mesh spaces breakpoints 0.25 apart while
  telling two knots apart at that magnitude needs 0.48 — an interior knot computed by any
  route is uncertain by 6% of the window, and no tolerance both keeps the mesh and merges
  two routes to the same knot. The previous release kept the mesh only by never merging
  anything (its tolerance there was 1.6e-6 ulp), so the knots it stored were noise.
  Reachable in float64 too, but only from `|offset| / span ≈ 1.4e14` at four intervals,
  where the window is 8 ulp wide. Two things pass *this* check: a knot vector that was
  already a single repeated value, which is not this check's cause and gets the message
  below instead, and anything built with `snap_knots=False`, which bypasses the merging
  and this diagnosis together. Neither escapes the interval requirement below, which
  `snap_knots=False` could previously be used to evade.
- **A knot vector whose in-domain knots all fall in one class is refused at
  construction.** `BsplineSpace1D` accepted it, and each consumer then met the
  degeneracy on its own terms: `tensor_product_grid` named the breakpoints,
  `Bspline.locate` surfaced numpy's zero-size `min`, `tabulate_basis_derivatives`
  divided by zero, and `Bspline.evaluate`, `tabulate_basis` and `evaluate_derivatives`
  returned `0.0` or `NaN` without raising at all. Those last three are why the rule
  lives in the constructor rather than in each entry point: they return a value, so a
  survey of what *raises* would not have found them. The predicate is the interval
  count, not "every knot is the same value", because the family is wider than it looks:
  `[0, 1, 1, 1, 2]` at degree 1 holds three distinct values and still has a domain of
  `(1.0, 1.0)`, the domain running from `knots[degree]` to `knots[-degree-1]`. Counting
  intervals catches that case together with the flat one and adds no threshold of its
  own, the count being taken with the tolerance the space already uses everywhere else.
  `create_cardinal_knots` has always applied the same rule, as `num_intervals must be at
  least 1`; the direct constructor was the hole. The `ValueError` names both domain ends
  and the tolerance, and reports a *consecutive step* rather than the span between the
  ends: knot grouping splits on `knots[i] - knots[i-1] > tol` and therefore chains, so at
  float32 around 1e6, where the tolerance is 0.954, three knots 0.5 apart in turn merge
  although the ends are 1.0 apart, and a message claiming the ends are within tolerance
  would have been false there.

### Changed
- **`pantr.tolerance`'s presets are now dimensionless relative tolerances.**
  `get_strict`, `get_default` and `get_conservative` return `K * eps(dtype)` with
  `K` equal to 4, 64 and 4096 — an acknowledged safety factor, stated, a power of
  two, and the *same* in every precision. The previous table was a fixed value per
  dtype, and in units of that dtype's own epsilon it was neither constant nor
  ordered the same way: strict was 0.10 eps in float16, 0.84 in float32 and 4.5 in
  float64, so `get_strict` demanded bitwise equality in the two smaller formats
  while allowing four roundings in the largest. The module docstring called the
  presets absolute while `Bspline.locate` and both root finders were already
  multiplying them by a magnitude; that ambiguity is what this change removes. A
  preset is now unusable on its own — multiply it by the magnitude of the quantity
  being compared, and name that magnitude at the call site. Numerically:
  `get_default(float64)` moves from 1e-12 to 1.42e-14 and `get_conservative`
  from 1e-10 to 9.09e-13, while `get_strict(float32)` moves from 1e-7 to 4.77e-7.
  The per-dtype table and its platform branch on whether `longdouble` aliases
  `float64` are gone: reading the epsilon from the platform makes both unnecessary.
- **`BsplineSpace1D.tolerance` now carries the knot vector's own magnitude.** It is
  `8 * eps(dtype) * max(span, |knots[0]|, |knots[-1]|)` — the strict preset,
  doubled for one extra rounding upstream, scaled by the parametric magnitude every
  comparison in the B-spline layer is relative to. Previously it was the bare
  per-dtype constant, so the same absolute band meant four ulp on a unit domain,
  nothing at all from `|knot| ≈ 5` upward, and half the breakpoints of a
  twenty-interval float32 mesh on `[0, 1e-6]`, which then reported ten. Everything downstream that takes `space.tolerance` — domain membership,
  knot matching, cardinal interval lengths, knot insertion and removal, products,
  degree changes — becomes scale-covariant with it. `detect_interfaces` is the one
  caller that wanted the dimensionless factor instead and now takes it from
  `pantr.tolerance` directly, since none of the three quantities it compares is a
  parametric coordinate of a single patch.
- **The individual sites that still carried a bare constant now derive one.** The
  presets above made a tolerance mean something; these are the places that could not be
  re-derived until it did. Each grades a named quantity, scales by that quantity's own
  magnitude, and states its safety factor in an attribute docstring:
  - **The THB refinement gate** certified a candidate whenever the worst prolongation
    residual stayed under `1e-8 * (1 + max_coarse_value)`. The shape was right — the
    residual is compared against the size of the coarse column it reproduces — but the
    constant was wrong by seven decades, so an impostor whose residual landed anywhere in
    `[1e-14, 1e-8]` was certified and `prolongation_to` returned a matrix that does not
    prolong. It is now `4096 * eps * (1 + max_coarse_value)`, the conservative tier
    standing in for the backward-stability constant of the `gelsd` least-squares solve,
    which has no closed form. Measured over 132 configurations (1D/2D/3D, degrees 2–5,
    truncated and not, one and two refinement levels, three domain scales) the worst
    residual is 18.5 eps, so the gate keeps a safety factor of 443 while tightening
    1.1e4-fold. A `sqrt(M)` growth term was tried and dropped on measurement: `M` spans
    13 to 19683 with no trend in the residual.
  - **THB cell membership** allowed a fixed `1e-12` of slack at a cell boundary, which
    rejected a point one ulp outside once the parametric domain reached 1e6 and accepted
    some 9000 ulp of slop on `[0, 1]`. It is now `8 * eps * max(|lo|, |hi|, hi - lo)` per
    axis: the same rule, and the same number, the knot layer uses for the same question.
  - **The Coons corner check** decided a `ValueError` with `atol=1e-12, rtol=0`. Across
    twelve decades that rejects a one-ulp corner mismatch at model size 1e6 — a
    micron-unit model of a metre-scale part failing on a geometrically perfect patch —
    while accepting a 1e-9 *relative* gap at 1e-6. It is now `4096 * eps` times the
    largest absolute coordinate over **all eight** corner values, so the verdict does not
    depend on which corner sits at the origin.
  - **`Bspline.locate`'s geometric scale** no longer floors at 1.0. The floor held a
    millimetre-scale part to a thousand times the relative accuracy of a metre-scale one;
    the fallback to 1.0 now fires only for a geometry with no extent *at the origin*,
    which is the one case with no scale to read. The docstring's account of the default
    tier is corrected with it: the `60 * eps * scale` it cited as a six percent margin was
    a censored measurement, since the iteration stops at the threshold. Re-measured at six
    thresholds from 2 to 4096 epsilons over 9480 query points, the achieved residual
    tracks whatever threshold is set and nothing is lost even at `4 * eps * scale`, so the
    threshold is an accuracy contract rather than a safety margin, and loosening the tier
    would cost accuracy one for one.
  - **`multipatch`'s joint geometric tolerance** was `relative * diagonal`, which tracks
    how big the geometry is but not where it sits: two unit patches meeting at 1e6 were
    graded at 2.5e-18, eight orders below their own noise floor. It now takes
    `max(diagonal, largest |coordinate|)`.
  - **`Bspline.restrict`** gains no constant, which is its policy and is now written
    down: every comparison it makes is a knot-identity question that
    `BsplineSpace1D.tolerance` already answers, and the module docstring records the three
    properties making one number enough — insertion preserves the endpoints, the
    extraction offsets widen away from the interval, and the snapping invariant stops the
    widening over-collecting.
- **`Bspline.locate` stops at the accuracy it owes and accepts at what the map can
  attain.** One number used to do both jobs: the iteration halted as soon as the residual
  passed it, so the coordinate returned was only ever as accurate as the bar it was
  graded against. That cost nothing while the bar was small, but once the threshold
  gained the parametric-resolution term above, geometry parametrized far from the origin
  earns a legitimately larger bar and stopped early against it, on queries whose exact
  preimage is representable and whose accuracy was there for the taking. The two
  questions are now separate, and only one of them grows with the parametrization: the
  iteration stops at `get_default(dtype)` times the physical length, which is the
  accuracy contract, while a point is accepted at that same length maximized against
  what one ulp of a parametric coordinate moves the image, which is an attainability
  statement, so a query whose exact answer is unrepresentable is still found instead of
  lost. Neither introduces a constant. Measured on a warped unit patch whose second
  direction is parametrized on `[1e6, 1e6 + 1]`, 60 queries: the worst residual falls
  from 1.20e-08 to 4.99e-11 for targets that are exact images, and from 1.19e-08 to
  1.88e-10 for targets half an ulp off one, with none of the 60 lost either way, against
  4 of 60 and 60 of 60 lost by the tight threshold used alone. Ordinary geometry pays
  nothing for it: the two thresholds are the same float bit for bit for any knot vector
  spanning `[0, L]`, and a 2400-query sweep measures 1.000x map evaluations at physical
  offsets 0 and 1e6. An explicit `tol` still governs both, so a caller asking a proximity
  question is not charged for accuracy they did not ask for.
- **`Bspline.remove_knots` is now lossless by default.** `tol=None` used to mean an
  absolute `1e-10`, a geometric budget wearing no units: the same exactly-removable knot
  came out at geometry scale 1e-6, 1 and 1e3 and was silently refused at 1e6 and 1e9. It
  now means *remove only what is exact to round-off*, `8 * (degree + 1) * eps *
  max(bbox diagonal, largest |P_i|) * sqrt(n)`, which is the one default needing no
  arbitrary constant. Measured over 105 cases (degrees 1–7, ranks 1–3, geometry scales
  1e-6 to 1e9) by bisecting for the smallest budget that still removes a just-inserted
  knot: the largest distance observed is 0.84 eps × scale, and the tightest margin
  anywhere in the set is a factor of 48. The `sqrt(n)` is what the *other* directions
  add: on a surface or a volume the removal test is handed a slice with every other
  direction's control points flattened into it, so its single Euclidean distance spans
  `n` control points rather than one, and stacking `n` blocks each of norm at most `e`
  reaches `sqrt(n) · e`. Without that term the default silently refuses an exactly
  redundant knot once `n` is large enough — measured on a degree-3 volume, from
  `n = 124609` upward. **This is a behaviour change** — a knot whose removal costs up to
  1e-10 of geometry used to come out and no longer does. Trading geometry for a shorter
  knot vector is a price only the caller can set, so it has to be asked for.
- **A rational knot-removal budget is converted before it reaches the kernel.** The kernel
  measures a Euclidean distance over every column of the array it is given, which for a
  NURBS is the homogeneous `[w·x, w·y, w·z, w]`, while the caller's budget is a distance
  in projected space. Eq. (5.30) of Piegl & Tiller (2nd ed., 1997, p. 185),
  `TOL = d · w_min / (1 + |P|_max)`, is now applied. Without it a deviation carried by the
  **weight** column is graded as though it were a coordinate: sweeping a weight
  perturbation over sixteen decades with the coordinates at 1e6, the worst projected
  deviation an accepted removal produced was 7.4e5 times the requested budget; with the
  conversion, 0.32. A circle cannot show this, its weights being structurally tied to its
  coordinates, so the tests vary weights and coordinates independently.
- `pantr.grid.overlay` merges breakpoints closer than the default *relative*
  tolerance times the axis's own magnitude -- the intersection window and the
  coordinates bounding it -- instead of against a bare `float64` constant. A
  window of length 1 sitting at 1e6 resolves its breakpoints no better than
  `eps * 1e6` however short it is, and the merge verdict is now the same on
  `[0, 1]` as on any rescaling of it.
- The minimum supported SciPy is now 1.15, raised from 1.11. Lagrange tabulation
  seeds the node permutation SciPy's `BarycentricInterpolator` applies, and the
  `rng` argument that makes that possible arrived in 1.15. Earlier versions
  cannot be made reproducible through that class at all — 1.11 accepts neither a
  seed nor precomputed weights — so the previous floor was already untrue for
  this function rather than merely untested.
- Knot insertion runs the Oslo recurrence over the `degree + 1` band each row is
  supported on, instead of over the full row. Refining a spline with 10⁴ control
  points dyadically takes 1.9 ms where it took 1432 ms. The refinement matrix
  returned by the internal dense entry point is unchanged bit for bit, so the
  THB, spline-product and periodic-conversion paths are untouched; inserted
  control points sum the same products in a different order and can move in the
  last bit.
- `dof_owner` and `compute_halo` are compiled. Measured on 10⁶ control points in
  3D at degree 3: 68 ms and 168 ms. They stay single-threaded on purpose — the
  Numba workqueue threading layer is not threadsafe against the warmup thread
  the package starts at import.
- The span search shared by the basis and derivative kernels is fused into the
  parallel loop instead of running as a serial pass before it. It dominated the
  runtime, so multi-core speed-up was capped near 1.3x by Amdahl's law.
- `Bezier.reduce_degree` and `Bspline.reduce_degree` now interpolate the
  endpoints of every segment: among the lower-degree polynomials that reproduce
  the original at both ends of the parametric domain, the result is the closest
  in $L^2$. Reduced control points therefore differ from previous releases on
  any reduction that is not exact. In exchange, adjacent B-spline segments meet
  at breakpoints bit for bit and the previous averaging of the shared control
  point — which moved *both* segments off their own optima — is gone. Without
  the endpoint conditions the $L^2$ error would be a factor 1.1 (degree 16) to
  4.5 (reduction to a straight line) smaller. Reduction to degree 0 keeps no
  endpoint condition and still returns the mean of the control points.

### Fixed
- **A rational Coons patch carries the corner weight its curves agreed on.** The corner
  term of `create_coons_surface` was read through `boundary()` and then promoted with unit
  weights, so four curves agreeing homogeneously at every corner still produced a patch
  that missed them whenever the weight they agreed on was not 1: measured `2.2e-02` on a
  degree-2 model whose corner weights were all 2, with nothing refused, and the blend's
  corner weight came out as `2w - 1` instead of `w`. It is now read homogeneously and built
  by the same helper the volume's corner term uses (`_build_trilinear_volume` became
  `_build_multilinear_corner_term`, taking its dimension from the corners), so the two
  paths cannot drift apart again. Polynomial patches at float64 are byte-identical to
  before. At float32 they are byte-identical too *unless* the corner term needs degree
  elevation or knot insertion to meet the two ruled terms, in which case they differ by a
  couple of float32 ulps (measured: 2 ulps, `2.384e-07` at unit scale): the corner term
  used to be built at float64 whatever the model's dtype and rounded down once at the end,
  and it is now built in the curves' own precision like every other term. That is the
  no-promotion rule the previous release adopted for this function, applied to the one term
  that still escaped it.
- **A Coons patch from curves carrying two coordinates builds** instead of dying in NumPy
  with `operands could not be broadcast together with shapes (2,2,2) (2,2,3) (2,2,2)`,
  which named nothing the caller had supplied. The corner term no longer goes through
  `create_bilinear`, a public *geometric* primitive that zero-pads its corners to rank 3 —
  the same reason the volume never used `create_trilinear` for its own corner term.
- **`create_coons_volume` builds from rational faces** instead of failing with a NumPy
  shape error. The seven-term blend was already formed from homogeneous coefficients
  throughout; only the corner read left that space, through `boundary()`, which projects.
  Corners are now read homogeneously. The boundary property survives projection because
  projection is pointwise and therefore commutes with restriction to a face, provided the
  faces agree in *homogeneous* data, weights included, rather than merely projectively. A
  rational volume is additionally refused when its weight field is not certified positive:
  the blend is an inclusion-exclusion and subtracts three of its terms, so positive face
  weights do not imply a positive weight field inside, while `w(u) >= min_i w_i` over a
  non-negative partition of unity lets the result's own control weights bound it from
  below. That test is sufficient and not necessary, and says so where it refuses.
- **The Coons boundary checks are graded at the input's own precision.** The tier was read
  at float64 whatever the model's dtype, so a float32 patch whose corner is as close as
  the format allows was refused for a disagreement float32 cannot express, by a factor of
  `eps32 / (4096 eps64) = 2**17`. `create_coons_surface` also stops promoting a float32
  model to float64, matching `create_ruled` and `make_compat`.
- Knot snapping merged the wrong knots, and from `|knot| ≈ 5` upward merged none
  at all. `BsplineSpace1D._snap_knots` rounded onto a grid of width `tolerance`,
  which was an absolute per-dtype constant: at knot 1.0 the grid was 4.5 ulp wide
  and it narrowed relative to the knots as they grew, so two knots one ulp apart
  stopped merging at base 5 and the detected multiplicity dropped — a cubic asked
  for multiplicity 2 (C¹) silently became C². A rounding *grid* is also wrong in
  principle: two values one ulp apart can straddle a grid line and never merge,
  for any spacing. Knots are now grouped by relative gap — a class ends where the
  step to the next knot exceeds `8 * eps * max(span, |knots[0]|, |knots[-1]|)`,
  three roundings of an affine map of the span with 2.7x over it — and every
  member of a class takes the class's *first* knot. Choosing rather than averaging
  makes snapping idempotent and keeps the stored values ones the caller supplied;
  `np.mean` over `degree + 1` identical copies is not even the identity at large
  magnitude, and it was moving the reported domain (`1000001.0` came back as
  `1000000.875` in float32).
- `get_unique_knots_and_multiplicity` reported knots the space does not contain.
  The helper behind it rounded the knots onto the tolerance grid to decide which
  were the same and then returned the *rounded* values, although the indices it
  had built already pointed at the originals. On a float32 space over `[0, 1e-6]`
  with interior knots at 2.5e-7, 5.0e-7 and 7.5e-7 it answered 2.0e-7, 5.0e-7 and
  8.0e-7. `Bspline.multiply` builds the product's breakpoint mesh from this
  accessor, so squaring such a spline returned a curve wrong by 8% relative at
  points nowhere near a knot; `to_beziers`, knot insertion and removal and
  quasi-interpolation all read the same helper. The accessor now returns stored
  knots, and `_snap_knots` is implemented on top of it, so the space and its own
  accessor can no longer disagree about which knots are the same knot.
- `pantr.bspline.find_roots` returned values that are not roots, silently, on
  ordinary input: a clamped cubic on `[0, 1]` with control points alternating
  `+1, -1` gave back `0.375` and `0.625`, where the spline is `0.0208` rather
  than zero. Its residual test only ever ran on one of the four ways the
  tracking of a sign change can stop; on the other three the residual was
  hard-coded to zero and the value accepted unconditionally, and those are the
  branches that fire when the iteration is in trouble. Every exit now evaluates
  `|f(x)|` and the same test decides all of them, so a status records how the
  iteration stopped and never whether the value may be reported. Two further
  changes were needed to keep that from costing genuine roots. The stop on a
  repeated iterate now tests the hypothesis Mørken and Reimers actually state in
  their Corollary 14 — `degree - 1` active knots collapsed onto the iterate —
  rather than the bare repetition, which is also what a nearly horizontal
  control-polygon secant produces at a shallow non-zero minimum. And the
  threshold a tracked iterate is tested against now carries the term the
  parametric tolerance itself allows, `|f'| * 2 * tol * scale`, alongside the
  evaluation error: testing the evaluation error alone rejects the correctly
  located zeros of a steep spline. A side effect worth knowing: from degree 20 a
  double root came back as the two sign changes bracketing it, so a caller
  counting zeros got two where the answer is one. One of the pair was an
  uncertified budget-limited iterate and is now dropped, leaving the count right.
- The merge that collapses several reports of one zero could return a point
  between two distinct zeros. Reports are joined into a run on the *larger* of
  two merge radii, and the radius is capped at
  `domain_length * (degree! * zero_tol / coeff_scale) ** (1 / degree)`, which
  *grows* with degree — 0.114 at degree 9, 0.767 at 15, past the whole domain
  from 17 — so at high degree one radius joined every later root into its run.
  On a degree-15 spline with a C⁰ interior knot the three zeros found, each with
  a residual of 1e-17, came back as their midpoint alone, where the spline is
  `-0.64`. A merged midpoint is a value nobody tracked, so it now takes the same
  residual test as the reports it replaces, and a run whose midpoint fails is
  left as the separate roots it was. The radius policy itself is unchanged.
- Knot comparisons went through `np.isclose(a, b, atol=tol)` at 26 sites across
  seven modules. Setting `atol` does not clear `rtol`, which stays at NumPy's
  default `1e-5`, so the effective test was `|a - b| <= tol + 1e-5 * |b|`: on a
  domain of length 1 placed at `1e6` the tolerance was 10, not the `1e-15` the
  space reports. The consequences were a periodic space reporting the wrong
  number of basis functions, the in-domain gate admitting points ten domain
  lengths outside, `remove_knots` removing a different knot than the one asked
  for, `split` and `restrict` returning a piece that no longer interpolated its
  own end control point, and the exact extraction operator being discarded in
  favour of the identity on a knot vector that was near-uniform but not uniform.
  On a *translated* periodic domain it was also memory-unsafe: degree elevation
  indexed out of bounds, unchecked under `nopython`. All 26 now compare
  absolutely.
- Degree operations had no upper bound, while the exact-integer binomial
  recurrence they rely on overflows `int64` at `n = 62` — silently, since
  `nopython` does not trap it. `Bspline.elevate_degree`, `Bezier.elevate_degree`
  and Bézier composition returned corrupted control points from that degree on,
  where degree elevation must leave the curve pointwise unchanged. Two paths
  nobody would associate with degree elevation reach the same recurrence and are
  now capped too: `Bspline.derivative` on a rational spline, and
  `Bezier.minimize_degree`.
- Evaluating a 1D `Bspline` at points shaped `(n, 1)` — the shape the
  `(n_pts, dim)` convention implies, and the one this project's own docstring
  example uses — raised a Numba typing error from inside the kernel instead of
  being accepted. Points are now normalised before they reach any kernel, on all
  four entry points, and array-likes are coerced rather than failing on a
  missing `dtype` attribute.
- `SpanwiseElementExtraction.apply` and `apply_transpose` accepted an `out=`
  array aliasing their input and returned a silently wrong result; the alias
  check existed only for the two bilateral op kinds. `idx_map` was checked
  against its upper bound only, and only for non-identity entries, so a negative
  index reached the kernel and read out of bounds.
- `get_cardinal_intervals` on a degree-0 space read past the end of an empty
  array. `BVH` accepted node arrays deeper than the fixed traversal stack its own
  query kernels assume, and node arrays whose leaf markers and child pointers
  disagreed; both are rejected at construction now.
- `Bspline.reduce_degree` wrote past the end of its output buffers whenever the
  reduced Bézier form needed more control points than `len(knots)` allowed —
  from 13 elements on at degree 4, 8 at degree 5, 5 at degree 8, on the open,
  periodic and tensor-product paths alike. Unchecked under `nopython`, it
  surfaced as a control-point/basis-count mismatch from the `Bspline`
  constructor.
- The Bernstein evaluation recurrence seeded from `(1 - u)^p`, which underflows
  to zero for `u` close enough to 1 from degree 21 in float64 (degree 7 in
  float32); every later term is a positive multiple of the seed, so the basis
  summed to 0 instead of 1. The recurrence now starts from whichever endpoint
  keeps the seed above `0.5^p`. Degrees below the proven-safe bound keep the
  original branch-free loop, so the benchmark-gated tabulation is unaffected.
- The Cox-de Boor denominator guard compared a knot difference against an
  absolute tolerance, which is scale-dependent: on a small enough domain a
  genuinely non-empty knot span fell below it and was zeroed, breaking the
  partition of unity. The guard now tests against exact zero, which is
  scale-invariant by construction. What makes the exact test safe is the shape of
  the recurrence, not the knot vector: the denominator is the sum of the two
  non-negative terms the step then multiplies the quotient by, so the two weights
  are a convex combination and a tiny denominator cancels against an equally tiny
  numerator. (An earlier version of this entry justified it by claiming that knot
  snapping stores equal knots bitwise identical. Snapping does that, but the guard
  never needed it: with snapping off and two interior knots separated by 0 to
  64 ulp, `max|N|` is 1.0 exactly and the partition of unity holds to 6.7e-16.)
- `find_roots` reported a root at every interior knot of multiplicity
  `degree + 1` whose two straddling coefficients change sign, where the spline
  is C^-1 and jumps across the axis without ever reaching it. The tracking cited
  Mørken-Reimers Lemma 3, whose conclusion `c[a] = 0` rests on the iterate lying
  in the half-open interval between two consecutive Greville abscissae, and that
  interval is empty at precisely that multiplicity: the secant through the two
  coefficients is vertical there, so its zero is the knot for every `lambda` and
  nothing forces the coefficient to vanish. The fabricated root then took a real
  one with it, since reporting it split the spline at the jump and pinned the
  coefficient on the far side to zero as the split barrier, destroying the sign
  change that bracketed the next zero. On a quadratic split once at C^-1 the
  reported set was `[0.40269975, 0.5]` where the zeros are `0.40269975` and
  `0.61721778`. The lemma's hypothesis is now tested on the knot vector, which
  needs no tolerance, and a jump is rejected by the same residual test that
  already separates a tangential zero from a false sign change.
- `get_tanh_sinh_1d` returned `inf` for `1/sqrt(x)` — the integrand a
  double-exponential rule exists for — at every `n_pts >= 45`, and raising the
  point count therefore turned a correct answer into `inf`. A node whose
  distance to the endpoint had underflowed was moved *onto* the endpoint and
  kept, with a nonzero weight, and from `n_pts = 53` a second node landed on the
  same boundary and was returned twice. The rule is now truncated there instead:
  generation stops at the last node whose gap survives the mapping onto `[0, 1]`
  in the requested dtype, which is one machine epsilon. The discarded weight is
  at most `pi * cosh(t) * gap`, measured at `8.2e-15` against a weight sum of
  `2`, so a smooth integrand is unchanged; a singular one now converges to the
  truncation floor, `2e-8` for `x**-0.5` and `4e-15` for `log(x)`, both stated
  in the docstring. Returning fewer nodes than requested was already documented.
  In `float32` the cast onto `[0, 1]` collapsed a node onto `1.0` from
  `n_pts = 19`, which the dtype-aware threshold also closes.
- `QuadratureRule` claimed its factory-built rules integrate the constant `1`
  exactly. They do not, and cannot: dividing by a computed sum leaves the
  rescaled weights summing to `1` only up to rounding. Measured over Gauss-
  Legendre rules of 1 to 40 points per direction, `|sum - 1|` reaches 2 ulp in
  1D, 3 ulp in 2D and 4 ulp in 3D. The docstring now says that.
- Lagrange tabulation was not reproducible between processes. SciPy's
  `BarycentricInterpolator` permutes the nodes before forming the barycentric
  weights, which is Berrut and Trefethen's remedy against the product over- or
  underflowing, and it was built without the `rng` argument, so the permutation
  came from the unseeded global NumPy state. Two runs of the same call differed
  by 1.6e-16 to 1.5e-15 relative at degrees 3 to 12, by 4.18 absolute on a value
  scale of 3.75e7 at degree 62, and by `inf` against 1e16 evaluated outside
  `[0, 1]`. That is an unseeded generator, not floating-point nondeterminism
  with a bound. `tabulate_lagrange`, `compute_lagrange_to_bernstein_1d`,
  `tabulate_Lagrange_extraction_operators` and `SpanwiseElementExtraction` with
  a Lagrange target all inherited it. The permutation is now seeded from a
  recorded constant, which also makes the `degree + 1` cardinal functions share
  one set of weights instead of drawing their own.
- `Bspline.elevate_degree` and `Bspline.reduce_degree` were unusable on every
  float32 spline. Both kernels allocated the two halves of their return with
  different dtypes: the control points followed the input while the knot vector
  was hardcoded float64. On a clamped space the `Bspline` constructor then
  rejected the mismatched pair with a message about the *caller's* control
  points, at every degree and every knot count; on a periodic space the round
  trip through open form converted the control points as well, so the call
  succeeded and silently discarded the caller's choice of precision, doubling
  memory and halving throughput without a word. Both knot outputs now follow the
  input knot vector's dtype.
- `Bspline.reduce_degree` never returned on a degree-1 periodic spline. Degree
  reduction hands the periodic conversion `m_bdy - decrement` as the target
  boundary multiplicity, and a maximally smooth periodic space has `m_bdy = 1`,
  so the argument is 0 at every degree; the conversion documents
  `1 <= m_bdy <= degree` and nothing checked it. The ghost-knot builder then had
  a per-period tile of total multiplicity 0 and its right-hand loop, which
  appends until it has enough ghost knots, could append nothing and incremented
  its shift forever. Degrees 2 and 3 escaped only because the C^0 seam check a
  few lines earlier rejected them first, so the trigger's narrowness was an
  accident of check ordering rather than anything about degree 1. The
  precondition is now enforced, so every degree refuses in under 10 ms with a
  message naming the actual problem; the loop's termination argument is written
  down beside it. Reducing a periodic spline to degree 0 has no answer in this
  representation, an empty `[1, degree]` meaning no ghost knots and nothing to
  wrap; `to_open_bspline().reduce_degree(1)` does it in the open form.
- `Bspline.multiply` built the product space from `max(m_f + q, m_g + p)` at a
  breakpoint both operands share and from a hardcoded `p + q` at one only a
  single operand carries. The second form assumes the present operand has
  multiplicity `p`, a hypothesis the module never stated, and it is wrong in both
  directions. Against a discontinuous operand (multiplicity `degree + 1`, which
  `subdivide(n, regularity=-1)` produces) the knot vector came out one knot
  short, the intermediate Bézier space did not contain the product, and the
  underdetermined Oslo system returned a least-squares vector unrelated to it:
  multiplying such a spline by the constant 1 gave a different function.
  Exhaustive over `p, q <= 3` with multiplicities up to `degree + 1`, 45 of 81
  configurations were wrong, every one of them with a discontinuous operand.
  Below multiplicity `p` the same line asked for up to `p - m_f` knots more than
  the product needs, so the ordinary continuous case now yields a smaller space
  as well: degree 4 times degree 1 across a C^3 knot builds 8 control points
  where it built 11. The rule that replaces both, minimal by Curry-Schoenberg, is
  `(p + q) - min(s_f, s_g)` with `s = degree - m` the smoothness of an operand
  there and `s = +inf` where it has no knot at all. It now lives in one function
  that the 1D and tensor-product paths both call.
- `Bspline.elevate_degree` returned control points and a knot vector that
  disagreed on how many basis functions the elevated space has, by one per
  interior knot of multiplicity `degree + 1`. Piegl-Tiller A5.9 starts each
  segment at its second elevated coefficient because the segment before it
  already wrote the shared junction value; where the spline is discontinuous the
  two segments share nothing and that coefficient was dropped. At degree 0 a
  second cause compounded it: the segment sweep relied on the closing block of
  `degree + 1` equal knots to reach the end of the knot vector, which at degree 0
  is a single knot, so the last segment and the closing knots were never written
  and the elevated spline came back on a domain collapsed to a point, without an
  error.
- `Bspline.derivative(direction, keep_degree=True)` raised
  `ValueError: The number of control points must be a multiple of the number of
  basis functions` for every spline with a C⁰ interior knot, which is the
  ordinary Bézier-element mesh rather than an exotic input. It differentiates to
  `degree - 1` and elevates back, so a knot of multiplicity `degree` becomes one
  of multiplicity `(degree - 1) + 1` in the space handed to the elevation kernel:
  the discontinuous case fixed above. It now returns the derivative, which is
  itself discontinuous there, carrying multiplicity `degree + 1`.
- `Bspline.reduce_degree` fitted a discontinuous knot into a C^0 space. Reduction
  preserves smoothness, so multiplicity `m` becomes `m - t`; the target was
  clamped at `new_degree`, one short of the `new_degree + 1` a jump needs, and
  the kernel underneath merged the two sides of every junction into one control
  point on the strength of an endpoint-interpolation argument that holds only
  where the original spline is continuous. On input built to be exactly
  reducible, the reduced curve now reproduces it to 4.4e-16 or better at degrees
  2 to 4, where the errors were 5.7e-01, 1.0e+00 and 4.9e-01.
- `Bspline.reduce_degree` on a maximally smooth periodic spline asked the
  periodic conversion for a seam multiplicity of `m_bdy - decrement`, which is 0,
  while interior breakpoints three lines away were already floored at 1. It now
  uses the same floor, which asks for less smoothness than the seam already has
  and is therefore always representable, and a maximally smooth periodic
  quadratic reduces to degree 1. From degree 3 the call still fails, because the
  segment-wise reduction does not preserve C^1 across the seam, but on the
  residual test that says so rather than on the knot vector. The degree-0
  rejection above is unaffected and now fires only where its reasoning applies.

### Documentation
- **Every docstring example in `src/pantr` runs, and CI runs them.** `make doctest` is a
  new target (`pytest --doctest-modules src/pantr`, with `NUMBA_DISABLE_JIT=1`), wired
  into `make pre-pull-request` and into the CI test job on the full Python matrix, since
  an example can drift from the code on any version and a numpy release that prints a
  value differently breaks it on one leg only. Disabling the JIT keeps the run clear of
  the warmup thread the package starts at import, and takes 0.9 s against 24 s cold.
  Twenty-one Example blocks across `Bezier` and `Bspline` were pseudo-code over names
  that never existed, so every one of them raised `NameError` the moment it was run;
  each now builds its own geometry in a line or two and asserts a characterizing fact.
  No example matches a printed numpy array any more: values go through `np.allclose`
  against a short literal and index arrays through `.tolist()`, the convention
  `change_basis` already used, so a formatting change in numpy cannot break the
  documentation. Three examples were showing wrong *values* rather than wrong
  formatting: all three of `BsplineSpace1D.get_cardinal_intervals` (doctest reports only
  the first failure, which masked the other two) and one in the cardinal tabulation
  kernel, which also called itself by a name that does not exist in its module. The code
  was right in each case, and is untouched; `get_cardinal_intervals` now states the rule
  it implements and why its window is the right one.

## 0.6.0 (2026-06-24)

### Added
- `pantr.mpi.configure_threads`: explicitly set the per-rank Numba thread count
  for hybrid MPI + threads runs (optionally also limiting BLAS/LAPACK thread
  pools via `threadpoolctl`). Calling it disables the default MPI
  thread policy.

### Changed
- MPI-engaging entry points (`pantr.mpi.DistributedSpace`,
  `pantr.mpi.from_dolfinx`) now apply a process-level default on first use: the
  Numba thread pool is limited to one thread per rank (flat MPI), preventing
  `n_ranks x n_cores` thread oversubscription when running under `mpiexec`.
  Explicit configuration always wins (`NUMBA_NUM_THREADS`,
  `pantr.set_num_threads`, `pantr.num_threads`, or
  `pantr.mpi.configure_threads`), and the policy is applied at most once per
  process, so raising the count afterwards sticks.

### Removed
- Dropped the `THIRD_PARTY_NOTICES` file and its `pyproject.toml` `license-files`
  entry. The routines that previously followed algoim — Bézier/B-spline degree
  reduction, Bernstein interpolation, the Bernstein L2 norm and degree
  minimization, and the tanh–sinh rule with its Lambert W step — were
  reimplemented clean-room from public references (The NURBS Book; Farouki &
  Rajan, *CAGD* 1988; Golub & Van Loan; Takahasi & Mori 1974; SciPy), with no
  change in public API or numerical results, so the third-party attribution is
  no longer required.

## 0.5.1 (2026-06-03)

### Added
- `pantr.grid.overlay`: build the coarsest `TensorProductGrid` that refines two
  input tensor-product grids — its per-axis breakpoints are the union of both
  inputs' breakpoints restricted to their domain overlap, so every overlay cell
  lies inside one cell of each input. Defined for any `ndim >= 1`. The
  background-grid bridge for immersed / unfitted quadrature.

## 0.5.0 (2026-06-03)

### Added
- `pantr.grid`: new structured-grid layer. `Grid` is an abstract base class
  defining the grid contract (cell bounds, point location, facet neighbours)
  with axis-aligned box defaults for facets, reference maps, neighbour lists,
  batch point location, and AABB queries. `TensorProductGrid` is a concrete,
  low-footprint tensor-product grid of axis-aligned boxes with per-axis
  breakpoints and row-major (C-order) cell ids matching
  `SpanwiseElementExtraction`. Factories `uniform_grid` and `tensor_product_grid`
  build a uniform grid and a B-spline knot-span grid respectively. `BVH` is a
  bounding-volume hierarchy over cell AABBs (lazily built, backing
  `Grid.query_aabb`), and `CellTags` / `FacetTags` are sparse, dolfinx-style
  named tag registries for cells and facets.
- `pantr.grid.HierarchicalGrid`: hierarchical refinement grid with a fixed
  per-direction subdivision factor (octree = the dyadic case). Active cells are
  stored as rectangular blocks per level (no per-cell storage); supports
  `refine(level, lo, hi)` with union semantics, automatic single-level balance,
  `refine_cells`, and `hanging_neighbors` for hanging-node facets. Built with the
  `hierarchical_grid(root, factor)` factory.
- `pantr.viz.grid_to_pyvista`: export a 1-D/2-D/3-D `Grid` to a pyvista
  `UnstructuredGrid` (lines / quads / hexahedra).
- `pantr.quad.QuadratureRule`: immutable d-dimensional quadrature rule on the
  unit cube `[0, 1]^ndim`, with `tensor_product_quadrature` (tensor product of
  per-axis 1-D rules) and `gauss_legendre_quadrature` (isotropic or anisotropic
  Gauss-Legendre) factories.
- `pantr.grid.cell_quadrature`: map a reference `QuadratureRule` from the unit
  cube onto a grid's cells (or a subset), returning per-cell points
  `(num_cells, num_points, ndim)` and weights `(num_cells, num_points)` via the
  per-cell affine map with volume-scaled weights. The uncut/background-cell
  quadrature bridge for immersed / unfitted discretizations.

## 0.4.0 (2026-06-02)

### Added
- `pantr.geometry`: new module exposing `AABB`, an immutable, general-*d*
  axis-aligned bounding box (#153). Shared domain primitive for spline-space
  parametric domains and grid-cell bounds; decoupled from any concrete affine
  transform via a structural `_AffineMap` protocol.

### Changed
- `pantr.transform.AffineTransform`: stricter input validation (reject
  zero / non-finite scaling factors; validate rotation-axis and mirror-normal
  finiteness and the `center` shape), a cached `inverse`, and C-contiguous
  stored arrays (#154). Enables a downstream consumer to adopt pantr's `AffineTransform` and
  drop its local copy.

## 0.3.0 (2026-05-06)

### Added
- `SpanwiseElementExtraction` class providing a unified interface for element-wise
  extraction operators across B-spline spaces (#143).
- Batch apply methods on `SpanwiseElementExtraction` for vectorized evaluation (#145).
- Numba-callable Kronecker kernels backing tensor-product extraction (#140).
- Structural identity predicate for Bezier and Lagrange extraction operators (#147).
- Numba-callable struct-view of `SpanwiseElementExtraction` for downstream JIT code (#149).
- Python 3.13 and 3.14 are now officially supported (#151).
- User guide for `SpanwiseElementExtraction` (#146).

### Changed
- `nD` Bezier extraction is now routed through `SpanwiseElementExtraction`,
  unifying the 1D and multi-dimensional code paths (#144).

### Performance
- Compact storage for identity-heavy extraction spaces (#148).
- CI pipeline and test suite sped up (#150).

## 0.2.0 (2026-04-19)

### Added
- `pantr.bezier`: mask / boolean-array operations (#112), Sylvester and Bezout matrix
  construction (#113), determinant and rank via Givens-rotation QR (#115),
  `Bezier.interpolate` / `Bezier.fit` classmethods (#118, #120),
  resultant / discriminant / `minimize_degree` (#121), pure-Numba implicit quadrature
  module (#128, #130, #131), implicit domain reparameterization with Lagrange cells
  (#132).
- `pantr.bspline`: interpolation, fitting, and L2 projection (#122, #124).
- `pantr.quad`: modified Chebyshev nodes for Bernstein interpolation (#114),
  tanh–sinh quadrature rule (#116).
- `pantr.root_finding`: Bernstein polynomial root-finding module, with a unified
  single / batch API (#111, #123). First contribution by @DavorDobrota.

### Changed
- Public function renames in `bspline`, `bezier`, and `cad` for clarity (#125, #126).
- Conversion classmethods extracted as standalone module functions in `bspline`
  and `bezier` (#127).
- `change_basis`: added `compute_monomial_to_bernstein_1d`, reused across
  `bezier` and `bezier.implicit` (#135).
- `bezier`: `_gauss_legendre_01` now delegates to `pantr.quad` (#133).
- Layer 2 validation helpers consolidated and shared across `bezier` / `bspline`
  (#138, #139).
- `bezier.implicit`: legacy algoim engine moved out to a downstream consumer,
  and dead algoim-era modules dropped (#136, #137).

### Documentation
- Added algoim attribution and third-party notice for the implicit quadrature
  module (#134).

## 0.1.0 (2026-03-24)

- Initial release: project scaffolding, tooling configuration, and
  documentation skeleton, plus the core `basis`, `bspline`, `bezier`, `quad`,
  `change_basis`, `cad`, and `viz` modules.
