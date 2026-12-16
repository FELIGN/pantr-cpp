"""Shared checks of the real-number arguments and restriction bounds of Layer 1 wrappers.

The C++ library validates values; these helpers keep what is Python's: refusing an argument
whose Python type cannot be a real number, or a bound that is not a ``(lower, upper)`` pair,
before ``float`` would quietly accept it. All helpers are private (not part of the public API).

- :func:`_real` — a real-number argument as a Python float.
- :func:`_restrict_bounds` — the ``bounds`` of a ``restrict`` method as one pair or ``None``
  per direction.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _real(x: Any) -> float:  # noqa: ANN401
    """Get a real-number argument as a Python float.

    Args:
        x (Any): A Python or NumPy real number (a 0-d array too).

    Returns:
        float: ``x`` as a float.

    Raises:
        TypeError: If ``x`` is a string or bytes (``float()`` would parse it).
    """
    if isinstance(x, str | bytes):
        raise TypeError(f"expected a real number, got {type(x).__name__}")
    return float(x)


def _bound_pair(bound: Any, direction: int | None) -> tuple[float, float]:  # noqa: ANN401
    """Get the bound of one direction, given to a ``restrict`` method, as two floats.

    Args:
        bound (Any): The bound as the caller gave it.
        direction (int | None): The direction the messages name, or ``None`` for a 1D
            geometry, whose messages name none.

    Returns:
        tuple[float, float]: ``(lower, upper)``.

    Raises:
        TypeError: If ``bound`` is not a sequence (text and bytes do not count as one) or an array
            of at least one dimension; if it holds a ``None``, whatever its length, since
            ``None`` is the "keep this direction" of the multi-dimensional form rather than a
            number too few or too many; or if one of its two entries is not a real number.
        ValueError: If ``bound`` holds no ``None`` and has other than two entries, or an entry is
            an integer beyond the range of a float, which lies outside any domain.
    """
    where = "" if direction is None else f" for direction {direction}"
    expected = f"The bound{where} must be a (lower, upper) pair of real numbers"
    is_sequence = isinstance(bound, Sequence) and not isinstance(bound, str | bytes | bytearray)
    if not is_sequence and not (isinstance(bound, np.ndarray) and bound.ndim > 0):
        raise TypeError(f"{expected}, got {type(bound).__name__}.")
    if any(entry is None for entry in bound):
        raise TypeError(f"{expected}, got a None entry.")
    if len(bound) != 2:  # noqa: PLR2004
        raise ValueError(f"{expected}, got a sequence of length {len(bound)}.")
    for entry in bound:
        # `float` drops the imaginary part of a NumPy complex number, and in some NumPy versions
        # converts an array of one entry.
        if isinstance(entry, np.ndarray | np.generic) and (
            entry.ndim > 0 or entry.dtype.kind == "c"
        ):
            raise TypeError(f"{expected}, got an entry of type {type(entry).__name__}.")
    try:
        return _real(bound[0]), _real(bound[1])
    except TypeError as error:
        raise TypeError(f"{expected}: {error}.") from error
    except OverflowError as error:
        raise ValueError(f"{expected} within the range of a float: {error}.") from error


def _restrict_bounds(bounds: Any, dim: int) -> list[tuple[float, float] | None]:  # noqa: ANN401
    """Get the ``bounds`` given to a ``restrict`` method as one pair, or ``None``, per direction.

    Checks the form alone; whether a pair restricts, lies in the domain or is ordered is the
    compiled call's to check.

    Args:
        bounds (Any): For a 1D geometry, one ``(lower, upper)`` pair; otherwise a sequence of
            ``dim`` entries, each a pair or ``None``, as the caller gave it.
        dim (int): The geometry's parametric dimension.

    Returns:
        list[tuple[float, float] | None]: ``dim`` entries, each ``(lower, upper)`` as floats or
        ``None`` (multi-dim only) for a direction kept whole.

    Raises:
        TypeError: As :func:`_bound_pair`, for ``bounds`` (1D) or an element of it other than
            ``None`` (multi-dim); and if ``bounds`` is not iterable (multi-dim).
        ValueError: As :func:`_bound_pair`, for the same; and if the sequence length does not
            match ``dim`` (multi-dim).
    """
    if dim == 1:
        return [_bound_pair(bounds, None)]
    try:
        entries = iter(bounds)
    except TypeError as error:
        raise TypeError(
            "bounds must be a sequence of one (lower, upper) pair or None per direction, "
            f"got {type(bounds).__name__}."
        ) from error
    seq = list(entries)
    if len(seq) != dim:
        raise ValueError(f"bounds sequence length ({len(seq)}) must match dim ({dim}).")
    return [None if b is None else _bound_pair(b, i) for i, b in enumerate(seq)]
