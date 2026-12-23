"""Distributed quasi-interpolation onto THB-spline spaces.

Provides :func:`quasi_interpolate_thb_spline_distributed`, the MPI-parallel counterpart
of :func:`~pantr.bspline.quasi_interpolate_thb_spline`.  Each rank computes the
coefficients of the active DOFs it *owns* with the functionals the serial operator uses
for them, so it samples ``func`` on the same leaf cells whatever the partition.  Those
cells lie in the support of an owned DOF, which the rank's *windowed* local space covers.
A single ``allgather`` collective assembles the full global coefficient field.  The
result is a :class:`~pantr.mpi.DistributedFunction` whose global coefficients agree with
the serial ones up to rounding, for every DOF some rank owns: a DOF supported on inactive
cells only has no owner, and its coefficient is 0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, get_args

import numpy as np

from .._ext import ext
from ..bspline import THBSpline, THBSplineSpace
from ..bspline._bspline_quasi_interpolation import QIKind
from ..bspline._thb_quasi_interpolation import _coefficients, _functionals
from ._comm import as_communicator
from ._distributed_function import DistributedFunction
from ._distributed_space import DistributedSpace
from ._thread_policy import _ensure_default_thread_policy

_cpp: Any = ext.mpi
"""The compiled distributed algorithms (private)."""

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt


def quasi_interpolate_thb_spline_distributed(
    func: Callable[[npt.NDArray[np.float64]], npt.ArrayLike],
    distributed_space: DistributedSpace,
    *,
    kind: QIKind = "llm",
) -> DistributedFunction:
    """Quasi-interpolate a callable onto a distributed THB-spline space.

    The MPI-parallel counterpart of
    :func:`~pantr.bspline.quasi_interpolate_thb_spline`.  Each rank computes the
    coefficients of the DOFs it *owns*, sampling ``func`` on the leaf cells the serial
    routine samples for them, whatever the partition; a single ``allgather`` at the end
    assembles the global coefficient field.  Its coefficients agree with the serial ones up
    to rounding, not exactly, for every DOF some rank owns.  A DOF supported only on cells
    the partition marks inactive has no owner, and its coefficient is 0.

    The windowed local space covers the support of every owned DOF, so those leaf cells
    always lie inside the rank's windowed parametric domain.  No rank ever evaluates
    ``func`` outside that domain.  Construction requires one MPI collective
    (``comm.allgather``) after the local computation.

    Args:
        func (Callable): Function to quasi-interpolate.  Called once, on a flat
            ``(M, dim)`` point array, on each rank that owns a DOF; must return ``(M,)``
            (scalar) or ``(M, rank)`` (vector-valued).
        distributed_space (DistributedSpace): The distributed space to interpolate onto.
            Its ``global_space`` must be a :class:`~pantr.bspline.THBSplineSpace`.
        kind (QIKind): Quasi-interpolant kind.  Only ``"llm"`` (Lee-Lyche-Mørken) is
            currently supported.  Defaults to ``"llm"``.

    Returns:
        DistributedFunction: A distributed function whose
        :attr:`~pantr.mpi.DistributedFunction.local` quasi-interpolates ``func`` over
        this rank's owned cells, and whose
        :attr:`~pantr.mpi.DistributedFunction.global_function` holds the full assembled
        global coefficient field (identical on every rank after the ``allgather``).

    Raises:
        TypeError: If ``distributed_space.global_space`` is not a
            :class:`~pantr.bspline.THBSplineSpace`.
        ValueError: If ``kind`` is not recognized; if the serial quasi-interpolant refuses the
            global space for its degree, before ``func`` is called; if another rank raised, in
            ``func`` say, and this one did not; or if ``func`` returns an output with an
            invalid shape (0-D, more than 2-D, wrong leading dimension, or no components).

    Note:
        Scalar vs. vector kind is preserved (a scalar ``func`` yields a scalar
        :class:`~pantr.bspline.THBSpline`).  Like the serial
        :func:`~pantr.bspline.quasi_interpolate_thb_spline`, the result is always
        ``float64``: :class:`~pantr.bspline.THBSpline` coerces its coefficients to
        ``float64`` on construction, regardless of ``global_space.dtype``.

    Example:
        Needs a live MPI communicator and several ranks, so it is not run as a doctest.

        >>> from mpi4py import MPI  # doctest: +SKIP
        >>> import numpy as np  # doctest: +SKIP
        >>> from pantr.bspline import create_uniform_space, create_thb_space  # doctest: +SKIP
        >>> from pantr.mpi import create_distributed_space  # doctest: +SKIP
        >>> from pantr.mpi import quasi_interpolate_thb_spline_distributed  # doctest: +SKIP
        >>> thb = create_thb_space(create_uniform_space([2, 2], [8, 8]))  # doctest: +SKIP
        >>> thb = thb.refine_region(0, [0, 0], [4, 4])  # doctest: +SKIP
        >>> ds = create_distributed_space(thb, MPI.COMM_WORLD)  # doctest: +SKIP
        >>> dfn = quasi_interpolate_thb_spline_distributed(  # doctest: +SKIP
        ...     lambda p: np.sin(p[:, 0]) * np.cos(p[:, 1]), ds
        ... )
        >>> local = dfn.local  # rank-local THBSpline on the windowed space  # doctest: +SKIP
    """
    _ensure_default_thread_policy()

    global_space = distributed_space.global_space
    if not isinstance(global_space, THBSplineSpace):
        raise TypeError(
            f"distributed_space.global_space must be a THBSplineSpace; "
            f"got {type(global_space).__name__!r}."
        )
    if kind not in get_args(QIKind):
        valid = ", ".join(repr(v) for v in get_args(QIKind))
        raise ValueError(f"Unknown kind {kind!r}; expected one of {valid}.")

    # A rank that raises still enters the gather below, where the others then raise too. It can be
    # alone in that: ``func`` is the caller's, and ranks whose builds round differently can disagree
    # on a space near the degree limit.
    try:
        # Refuses a space of too high a degree, on every rank.
        whole = _functionals(global_space)

        local = distributed_space.local
        owned = np.empty(0, dtype=np.int64)
        if local is not None:
            owned = np.ascontiguousarray(
                local.local_to_global_dof[local.owned_dof_mask], dtype=np.int64
            )
        cp = np.empty(0, dtype=np.float64)
        # A rank can own cells and no DOF: the first cell of each DOF there is another rank's.
        if owned.size > 0:
            # (n,) for a scalar func and (n, rank) otherwise, as the serial quasi-interpolant.
            cp = np.ascontiguousarray(_coefficients(func, whole.of_functions(owned)))
            if cp.size == 0:  # `gather_owned` would refuse it before its collective.
                raise ValueError("func returned values of no components, of shape (M, 0).")
    except Exception:
        _cpp.announce_failure(as_communicator(distributed_space.comm))
        raise

    # One collective: every rank sends its owned (global DOF, coefficient) pairs.  THBSpline
    # always stores float64, so the global control points are float64 whatever
    # global_space.dtype is (consistent with the serial quasi-interpolant).
    global_cp, _ = _cpp.gather_owned(
        as_communicator(distributed_space.comm),
        global_space.num_total_basis,
        owned,
        np.ones(owned.size, dtype=np.bool_),
        cp,
    )
    global_thb = THBSpline(global_space, np.asarray(global_cp))
    return DistributedFunction(global_thb, distributed_space)


__all__ = ["quasi_interpolate_thb_spline_distributed"]
