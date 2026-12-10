"""Probe (#19 AC2): a skipped test under tests/mpi fails the pantr-mpi wheel job's MPI run."""

import pytest


def test_probe_skip() -> None:
    """Skip on every rank, which ``tools/wheel_test.py --mpiexec`` counts as a failure."""
    pytest.skip("probe: a skipped MPI test fails the wheel job")
