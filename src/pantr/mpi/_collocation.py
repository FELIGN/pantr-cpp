"""Distributed collocation interpolation / fitting onto tensor-product B-spline spaces.

Provides :func:`interpolate_bspline_distributed` and :func:`fit_bspline_distributed`, the
MPI-parallel counterparts of :func:`~pantr.bspline.interpolate_bspline` and
:func:`~pantr.bspline.fit_bspline`.  The collocation solve itself is a cheap sequence of
1D SVD solves on small ``n_dofs_i x n_dofs_i`` systems; the bottleneck that motivates
parallelism is evaluating ``func`` on the tensor-product Greville-node grid (whose size is
the global DOF count).  Each rank therefore evaluates ``func`` on its block-assigned chunk
of the flattened grid, a single ``allgather`` assembles the full value field, and the
Kronecker solve runs **replicated** on every rank.  The result is a
:class:`~pantr.mpi.DistributedFunction` whose global coefficient field equals the serial
:func:`~pantr.bspline.interpolate_bspline` result (and whose
:attr:`~pantr.mpi.DistributedFunction.local` reproduces it over the rank's owned cells).
With a single block (``n_parts=1``) and a batch-invariant ``func`` the agreement is exact;
across multiple ranks it is exact up to floating-point reassociation of the per-block
evaluation (the tests assert it within a tight ``atol``).

Both entry points operate on tensor-product (lattice / Greville) nodes -- the case the
distributed algorithm parallelizes.  Scattered-node inputs fall back to a fully replicated
evaluation on every rank (no parallel speedup, but a correct result); this is documented
per function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._ext import ext
from .._interpolation_utils import check_svd_tolerance, resolve_svd_tolerance
from ..bspline import Bspline, BsplineSpace, fit_bspline
from ..bspline._bspline_interpolate import (
    _is_scattered_nodes,
    _resolve_nodes,
    _tag,
    _tensor_collocation,
)
from ..quad import PointsLattice
from ._comm import as_communicator
from ._distributed_function import DistributedFunction
from ._distributed_space import DistributedSpace
from ._thread_policy import _ensure_default_thread_policy

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt


_cpp: Any = ext.mpi
"""The compiled distributed algorithms (private)."""


def _evaluate_block(
    func: Callable[[npt.NDArray[np.float64]], npt.ArrayLike],
    all_points: npt.NDArray[np.float64],
    start: int,
    stop: int,
) -> npt.NDArray[np.float64]:
    """Evaluate ``func`` on a contiguous block of the flattened grid points.

    Here ``rank`` denotes ``func``'s vector output dimension (the number of value
    components), not the MPI rank.

    Args:
        func (Callable): Function called on a flat ``(M, dim)`` point array; must return
            ``(M,)`` (scalar) or ``(M, rank)`` (vector-valued).
        all_points (npt.NDArray[np.float64]): The full ``(n_total, dim)`` flattened grid.
        start (int): Inclusive start index of this rank's block.
        stop (int): Exclusive stop index of this rank's block.

    Returns:
        npt.NDArray[np.float64]: This rank's values, shape ``(stop - start,)`` (scalar) or
        ``(stop - start, rank)`` (vector); always ``float64`` and C-contiguous.

    Raises:
        ValueError: If ``func`` returns an array whose ndim is not 1 or 2, or whose leading
            dimension does not equal this block's point count (``stop - start``).

    Note:
        This validation fires identically on every rank (each knows its own block length),
        so a bad ``func`` raises on all ranks symmetrically -- no collective asymmetry or
        deadlock.  Only the leading-dimension / ndim contract is checked here; the
        cross-block consistency of the rank dimension is enforced by the assembly step.
    """
    block = np.ascontiguousarray(all_points[start:stop])
    values = np.asarray(func(block), dtype=np.float64)
    expected = stop - start
    if values.ndim not in (1, 2) or values.shape[0] != expected:
        raise ValueError(
            f"func returned shape {values.shape} for a block of {expected} points; "
            f"expected ({expected},) (scalar) or ({expected}, rank) (vector-valued), "
            f"where rank is func's vector output dimension."
        )
    return np.ascontiguousarray(values)


def _collocate(  # noqa: PLR0913 -- the solve, its nodes and constraints, the data, the comm
    space: BsplineSpace,
    node_arrays: list[npt.NDArray[np.float32 | np.float64]],
    boundary_derivatives: Sequence[tuple[int, ...] | None] | None,
    local_values: npt.NDArray[np.float64],
    comm: Any,  # noqa: ANN401 -- an mpi4py.MPI.Comm or a duck-typed one
    tol: float | None,
) -> Bspline:
    """Gather every rank's value block and run the replicated tensor-product solve.

    The collocation system is built from the nodes before the collective, so an
    inconsistent node set raises on every rank before any rank enters it. The gathered
    blocks are concatenated in rank order (their component count read from the first
    non-empty block), rounded to ``space.dtype``, and solved by the same compiled
    tensor-product solve as the serial :func:`~pantr.bspline.interpolate_bspline`.

    Args:
        space (BsplineSpace): The global target space.
        node_arrays (list[npt.NDArray]): Per-direction tensor-product nodes.
        boundary_derivatives (Sequence[tuple[int, ...] | None] | None): Per-direction
            ``(n_left, n_right)`` boundary-derivative constraints, or ``None``.
        local_values (npt.NDArray[np.float64]): This rank's block, ``(m,)`` or
            ``(m, rank)``, C-contiguous.
        comm (Any): The communicator.
        tol (float | None): SVD truncation tolerance; ``None`` for ``100 * eps``.

    Returns:
        Bspline: The global B-spline, control points in ``space.dtype``.

    Raises:
        ValueError: The nodes are inconsistent with the space, the gathered blocks do not
            tile the flattened grid, or ``tol`` is NaN, infinite or negative.
    """
    system, mat_dtype = _tensor_collocation(space, node_arrays, boundary_derivatives)
    resolved = float(resolve_svd_tolerance(mat_dtype, tol))
    collocate = getattr(_cpp, f"collocate_{_tag(mat_dtype)}_{_tag(np.dtype(space.dtype))}")
    ctrl = collocate(as_communicator(comm), system, local_values, resolved)
    return Bspline(space, np.asarray(ctrl).astype(space.dtype, copy=False))


def interpolate_bspline_distributed(
    func: Callable[[npt.NDArray[np.float64]], npt.ArrayLike],
    distributed_space: DistributedSpace,
    *,
    nodes: (
        Literal["greville"]
        | PointsLattice
        | npt.NDArray[np.floating[Any]]
        | Sequence[npt.NDArray[np.floating[Any]]]
        | None
    ) = None,
    boundary_derivatives: Sequence[tuple[int, ...] | None] | None = None,
    tol: float | None = None,
) -> DistributedFunction:
    """Interpolate a callable onto a distributed tensor-product B-spline space.

    The MPI-parallel counterpart of :func:`~pantr.bspline.interpolate_bspline`.  The
    collocation solve is a cheap sequence of small 1D SVD solves; the cost that motivates
    parallelism is evaluating ``func`` on the tensor-product node grid (whose size is the
    global DOF count).  Each rank evaluates ``func`` on its block-assigned chunk of the
    flattened grid, a single ``allgather`` assembles the full value field, and the
    Kronecker solve runs **replicated** on every rank.  The returned
    :class:`~pantr.mpi.DistributedFunction` carries the global coefficient field (identical
    on every rank, equal to the serial result) and its
    :attr:`~pantr.mpi.DistributedFunction.local` reproduces the serial interpolant over the
    rank's owned cells.

    Unlike serial :func:`~pantr.bspline.interpolate_bspline`, whose ``func`` receives a
    :class:`~pantr.quad.PointsLattice`, here ``func`` receives a **flat** ``(M, dim)`` point
    array -- a contiguous chunk of the grid is not itself a tensor product, so a flat array
    is the natural distributed convention (and matches the distributed quasi-interpolants).

    Construction requires one MPI collective (``comm.allgather``) after each rank's local
    evaluation.

    In ``(M, rank)`` shapes below, ``rank`` is ``func``'s vector output dimension (the
    number of value components), not the MPI rank.

    Args:
        func (Callable): Function to interpolate.  Called on a flat ``(M, dim)`` point
            array; must return ``(M,)`` (scalar) or ``(M, rank)`` (vector-valued).  On a
            rank with no assigned points it is called on an empty ``(0, dim)`` block and
            must return a correspondingly empty ``(0,)`` / ``(0, rank)`` result.
        distributed_space (DistributedSpace): The distributed space to interpolate onto.
            Its ``global_space`` must be a :class:`~pantr.bspline.BsplineSpace`.
        nodes: Interpolation node selection, identical to
            :func:`~pantr.bspline.interpolate_bspline`.

            - ``None`` or ``"greville"`` (default): Greville abscissae.
            - A :class:`~pantr.quad.PointsLattice`: custom tensor-product grid.
            - A 1D ``ndarray``: custom nodes for a 1D space.
            - A sequence of 1D ``ndarray`` values: per-direction custom nodes.
        boundary_derivatives (Sequence[tuple[int, ...] | None] | None): Per-direction
            ``(n_left, n_right)`` boundary-derivative constraints (set to zero), or
            ``None``.  Defaults to ``None``.
        tol (float | None): SVD truncation tolerance for the collocation solve.  If
            ``None``, defaults to ``100 * machine_epsilon``.  Defaults to ``None``.

    Returns:
        DistributedFunction: A distributed function whose
        :attr:`~pantr.mpi.DistributedFunction.global_function` holds the full assembled
        global coefficient field (identical on every rank), and whose
        :attr:`~pantr.mpi.DistributedFunction.local` interpolates ``func`` over this rank's
        owned cells.

    Raises:
        TypeError: If ``distributed_space.global_space`` is not a
            :class:`~pantr.bspline.BsplineSpace`.
        ValueError: If ``nodes`` is inconsistent with the space, ``func`` returns an
            output with an invalid shape, or ``tol`` is NaN, infinite or negative.

    Note:
        Tensor-product (lattice / Greville) nodes are the parallelized path.  All internal
        computation uses ``float64``; the global control points are cast to
        ``global_space.dtype`` before assembly, consistent with serial
        :func:`~pantr.bspline.interpolate_bspline`.

    Example:
        Needs a live MPI communicator and several ranks, so it is not run as a doctest.

        >>> from mpi4py import MPI  # doctest: +SKIP
        >>> import numpy as np  # doctest: +SKIP
        >>> from pantr.bspline import create_uniform_space  # doctest: +SKIP
        >>> from pantr.mpi import create_distributed_space  # doctest: +SKIP
        >>> from pantr.mpi import interpolate_bspline_distributed  # doctest: +SKIP
        >>> space = create_uniform_space([2, 2], [8, 8])  # doctest: +SKIP
        >>> ds = create_distributed_space(space, MPI.COMM_WORLD)  # doctest: +SKIP
        >>> dfn = interpolate_bspline_distributed(  # doctest: +SKIP
        ...     lambda p: np.sin(p[:, 0]) * np.cos(p[:, 1]), ds
        ... )
    """
    _ensure_default_thread_policy()

    global_space = distributed_space.global_space
    if not isinstance(global_space, BsplineSpace):
        raise TypeError(
            f"distributed_space.global_space must be a BsplineSpace; "
            f"got {type(global_space).__name__!r}."
        )

    node_arrays = _resolve_nodes(global_space, nodes)
    lattice = PointsLattice(node_arrays)

    comm = distributed_space.comm
    # The space's own, read at its construction: no MPI call outside the communicator table's lock.
    n_parts = distributed_space.n_parts
    rank = distributed_space.rank

    # Refuse a bad tol before the callable is sampled: it may be costly or have side effects.
    check_svd_tolerance(tol)
    all_points = np.ascontiguousarray(lattice.get_all_points(order="C"), dtype=np.float64)
    n_total = all_points.shape[0]
    start, stop = _cpp.block_bounds(n_total, n_parts, rank)
    local_values = _evaluate_block(func, all_points, start, stop)

    global_bspline = _collocate(
        global_space, node_arrays, boundary_derivatives, local_values, comm, tol
    )
    return DistributedFunction(global_bspline, distributed_space)


def fit_bspline_distributed(
    values: npt.ArrayLike,
    nodes: (
        PointsLattice | npt.NDArray[np.floating[Any]] | Sequence[npt.NDArray[np.floating[Any]]]
    ),
    distributed_space: DistributedSpace,
    *,
    values_distributed: bool = False,
    tol: float | None = None,
) -> DistributedFunction:
    """Construct a distributed B-spline from pre-evaluated sample values at known nodes.

    The MPI-parallel counterpart of :func:`~pantr.bspline.fit_bspline`.  The collocation
    solve is cheap (small 1D SVD solves); for tensor-product nodes the value field is the
    only large object, so this function supports values that **arrive already distributed**
    (one contiguous block of the flattened grid per rank), gathered with a single
    ``allgather`` before the replicated Kronecker solve.

    Two value layouts are supported via ``values_distributed``:

    - ``values_distributed=False`` (default, *replicated*): every rank passes the full
      value field (shape ``(*n_pts_per_dir)`` or ``(*n_pts_per_dir, rank)``), exactly as
      serial :func:`~pantr.bspline.fit_bspline`.  No ``allgather`` is needed; each rank
      solves locally.
    - ``values_distributed=True`` (*pre-distributed*): each rank passes only its
      block-assigned chunk of the **C-flattened** grid values, shape ``(block_len,)`` or
      ``(block_len, rank)``.  The blocks are concatenated (one ``allgather``) into the full
      field before the solve.  The per-rank split must match
      :func:`interpolate_bspline_distributed` (contiguous blocks of the C-order flattened
      grid, the first ``n_total % n_parts`` blocks one element longer).

    Args:
        values (npt.ArrayLike): Sample values.  Full tensor-product field when
            ``values_distributed`` is ``False``; this rank's flattened block when ``True``.
        nodes: Tensor-product interpolation nodes (identical on every rank).

            - A :class:`~pantr.quad.PointsLattice`: tensor-product grid.
            - A 1D ``ndarray``: 1D tensor-product (single direction).
            - A sequence of 1D ``ndarray`` values: N-D tensor-product.
        distributed_space (DistributedSpace): The distributed space to fit onto.  Its
            ``global_space`` must be a :class:`~pantr.bspline.BsplineSpace`.
        values_distributed (bool): Whether ``values`` is this rank's flattened block
            (``True``) or the full replicated field (``False``).  Defaults to ``False``.
        tol (float | None): SVD truncation tolerance.  If ``None``, defaults to
            ``100 * machine_epsilon``.  Defaults to ``None``.

    Returns:
        DistributedFunction: A distributed function whose
        :attr:`~pantr.mpi.DistributedFunction.global_function` holds the full assembled
        global coefficient field (identical on every rank), and whose
        :attr:`~pantr.mpi.DistributedFunction.local` reproduces the fit over the rank's
        owned cells.

    Raises:
        TypeError: If ``distributed_space.global_space`` is not a
            :class:`~pantr.bspline.BsplineSpace`.
        ValueError: If ``nodes`` are scattered (a 2D ``ndarray``) while
            ``values_distributed`` is ``True`` (scattered points have no tensor-product
            block layout), if ``nodes`` / ``values`` are inconsistent with the space, or if
            ``tol`` is NaN, infinite or negative.

    Note:
        Scattered nodes (a 2D ``ndarray`` of shape ``(n_pts, dim)``) are only supported in
        the replicated path (``values_distributed=False``); they fall back to the serial
        :func:`~pantr.bspline.fit_bspline` solve run identically on every rank (correct,
        but with no parallel speedup).  The output dtype follows
        ``global_space.dtype``.

    Example:
        Needs a live MPI communicator and several ranks, so it is not run as a doctest.

        >>> from mpi4py import MPI  # doctest: +SKIP
        >>> from pantr.bspline import create_greville_lattice  # doctest: +SKIP
        >>> from pantr.bspline import create_uniform_space  # doctest: +SKIP
        >>> from pantr.mpi import create_distributed_space  # doctest: +SKIP
        >>> from pantr.mpi import fit_bspline_distributed  # doctest: +SKIP
        >>> space = create_uniform_space([2, 2], [8, 8])  # doctest: +SKIP
        >>> ds = create_distributed_space(space, MPI.COMM_WORLD)  # doctest: +SKIP
        >>> lat = create_greville_lattice(space)  # doctest: +SKIP
        >>> vals = (lat.get_all_points()[:, 0] ** 2)  # full field on every rank  # doctest: +SKIP
        >>> dfn = fit_bspline_distributed(vals, lat, ds)  # doctest: +SKIP
    """
    _ensure_default_thread_policy()

    global_space = distributed_space.global_space
    if not isinstance(global_space, BsplineSpace):
        raise TypeError(
            f"distributed_space.global_space must be a BsplineSpace; "
            f"got {type(global_space).__name__!r}."
        )

    if not values_distributed:
        # Replicated path: every rank holds the full field; delegate to the serial solve.
        global_bspline = fit_bspline(values, nodes, global_space, tol=tol)
        return DistributedFunction(global_bspline, distributed_space)

    if _is_scattered_nodes(nodes):
        raise ValueError(
            "values_distributed=True is only supported for tensor-product nodes; "
            "scattered (2D ndarray) nodes have no block layout. Pass the full value "
            "field with values_distributed=False instead."
        )

    node_arrays = _resolve_nodes(global_space, nodes)
    local_block = np.ascontiguousarray(values, dtype=np.float64)
    global_bspline = _collocate(
        global_space, node_arrays, None, local_block, distributed_space.comm, tol
    )
    return DistributedFunction(global_bspline, distributed_space)


__all__ = ["fit_bspline_distributed", "interpolate_bspline_distributed"]
