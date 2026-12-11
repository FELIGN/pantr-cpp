"""Keep the adversarial sweep alive as a test.

The sweep proper lives in ``tools/adversarial_sweep/`` and exists because pantr's kernels are
compiled code with no bounds checking of their own: an out-of-range write corrupts memory
silently and integer arithmetic overflows untrapped. The whole suite already runs clean, so
everything the sweep finds comes from inputs the suite does not contain. This test runs the
sweep's bounded ``smoke`` profile and fails when it finds something that is not already pinned
by a regression test.

It runs in a subprocess, so that a sanitizer's abort or a hard crash in a case fails this test
instead of taking the pytest process with it, and it is opt-in: following the precedent of
``tests/mpi/``, it is gated on an environment variable and marked ``slow``, so the default suite
pays nothing. CI runs it in a job of its own against an extension built with AddressSanitizer,
UndefinedBehaviorSanitizer and libstdc++'s assertions, which is what turns an out-of-range access
in a kernel into a failure; against an ordinary build, the sweep grades exceptions, non-finite
results and declared invariants only.

Run it with::

    PANTR_RUN_SWEEP=1 pytest tests/test_adversarial_sweep.py

The tests after it are not gated: they check, in process, that the ``full`` profile's basis
probes grade the library's documented refusals as refusals, by running the cases of those probes
rather than the profile.
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import sys
import warnings
from functools import partial
from importlib import import_module
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from tests._tree_env import subprocess_env

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import numpy.typing as npt

# Imported by name, so that the type check of `tests` does not follow into `tools/`, which it
# does not cover.
_probes_basis: Any = import_module("tools.adversarial_sweep._probes_basis")
_sweep_core: Any = import_module("tools.adversarial_sweep._core")
Profile: Any = import_module("tools.adversarial_sweep._axes").Profile
Verdict: Any = _sweep_core.Verdict
run_case: Any = _sweep_core.run_case

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_LAUNCHER = _ROOT / "tools" / "sweep.py"

_ENV_FLAG = "PANTR_RUN_SWEEP"
"""Set it to run the sweep. Absent, the test skips and the suite costs nothing."""

_MIN_CASES = 400
"""Floor on the smoke profile's case count.

Guards the failure mode a verdict-based assertion cannot see: a probe module that stops
yielding cases (an import error swallowed by a generator, a profile guard inverted) makes
the sweep pass by running almost nothing. The smoke profile yields a little over 500
cases; this floor leaves room to prune without becoming a maintenance chore.
"""

_KNOWN_FINDINGS = frozenset(
    {
        # `_degree_elevate_1d_core` returns a knot vector and a control-point array that
        # disagree once an interior knot reaches multiplicity degree + 1. Pinned by
        # `test_sweep_regressions.py::test_degree_elevation_outputs_are_mutually_consistent`.
        "elevate_degree_d0_m1_float64_random",
        "elevate_degree_d1_m2_float64_random",
    }
)
"""Findings the smoke profile is expected to reproduce.

The assertion is containment, not equality: a **new** finding fails the test, while fixing
a known one merely shrinks the set. Every entry must be *tracked*, not merely *seen* --
each is either pinned by an ``xfail(strict=True)`` test in ``test_sweep_regressions.py``,
which is what fails when the bug is fixed, or recorded above as a deliberate
contract-boundary probe. An entry with neither would make this list a way to silence a
finding, which is the one thing it must not become.

Two entries were removed when ``fix(bspline,grid): … (#289)`` landed: the degree-0
cardinal extraction reads out of bounds no longer occur, so the sweep stopped reporting
``cardinal_intervals_d0_m1_float64`` and ``extraction_build_d0_m1_float64_cardinal``.
Containment would have tolerated leaving them, but a stale entry misdescribes the state of
the code.

Six more went the same way when the knot-vector factories were made to refuse
``num_intervals=0``: the six ``create_uniform_{open,periodic}_knots_d{0,1,3}_float64_[0,1]_n0``
cases now decline the input, and the probe asserts that refusal with ``must_reject``.
"""


def _sanitizer_expected() -> bool:
    """Say whether this run is meant to be sanitized.

    It is when the extension under test carries AddressSanitizer's instrumentation (it calls the
    runtime's ``__asan_report`` functions, which no ordinary build does) or the runtime is
    preloaded into the test process, as the CI job does. Neither is read from the sweep, whose
    report is what is checked against it.

    Returns:
        bool: ``True`` when the extension is instrumented or the ASan runtime is preloaded.
    """
    from pantr._ext import ext  # noqa: PLC0415

    instrumented = b"__asan_report" in pathlib.Path(ext.__file__).read_bytes()
    return instrumented or "libasan" in os.environ.get("LD_PRELOAD", "")


def _run_sweep(journal: pathlib.Path) -> subprocess.CompletedProcess[str]:
    """Run the smoke profile in a child process.

    Args:
        journal (pathlib.Path): File to receive the per-case JSONL records.

    Returns:
        subprocess.CompletedProcess[str]: The finished process, with output captured.
    """
    # Fixed argv, no shell, in-repo launcher.
    return subprocess.run(
        [sys.executable, str(_LAUNCHER), "--profile", "smoke", "--journal", str(journal)],
        capture_output=True,
        text=True,
        env=subprocess_env(),
        check=False,
    )


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get(_ENV_FLAG) != "1",
    reason=f"set {_ENV_FLAG}=1 to run the adversarial sweep",
)
def test_smoke_sweep_finds_nothing_new(tmp_path: pathlib.Path) -> None:
    journal = tmp_path / "sweep.jsonl"

    result = _run_sweep(journal)

    # 0 is clean, 1 is findings, and anything else is an incomplete run, a crash or a
    # signal (a sanitizer's abort among them). Only the first two may be interpreted.
    assert result.returncode in (0, 1), (
        f"the sweep did not complete (exit {result.returncode}):\n"
        f"{result.stdout[-2000:]}\n{result.stderr[-4000:]}"
    )

    # The canary. A clean verdict is worth something only if an out-of-range access in a kernel
    # would have been seen, and the sweep reports whether the sanitizer's runtime is in its
    # process: the report must be there, and where this run is meant to be sanitized it must say
    # the runtime is loaded. (The old canary's two deliberately out-of-range kernels are gone with
    # the Python kernels; CI separately checks that the extension is instrumented.)
    reports = [
        line
        for line in result.stderr.splitlines()
        if line.startswith("[sweep]") and "AddressSanitizer" in line
    ]
    assert len(reports) == 1, (
        f"the sweep did not report its sanitizer state:\n{result.stderr[:2000]}"
    )
    if _sanitizer_expected():
        assert "AddressSanitizer is loaded" in reports[0], (
            "this run is meant to be sanitized, but the sweep says otherwise (a clean result "
            f"would be blind to out-of-range access): {reports[0]}"
        )

    records = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert len(records) >= _MIN_CASES, f"only {len(records)} cases ran, expected >= {_MIN_CASES}"

    found = {r["label"] for r in records if r["verdict"] == "BUG"}
    new = found - _KNOWN_FINDINGS
    details = "\n".join(
        f"  {r['group']}/{r['label']} [{r['kind']}]\n    {r['detail'].splitlines()[0]}"
        for r in records
        if r["verdict"] == "BUG" and r["label"] in new
    )
    assert not new, f"the sweep found {len(new)} finding(s) not in _KNOWN_FINDINGS:\n{details}"


# The `full` profile's basis group, checked in process. These tests run the cases of the
# probes they concern, not the profile: CI runs only the smoke profile.


def test_full_basis_enumeration_calls_no_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    # A builder called while the cases are built, rather than inside a case, ends the group's
    # generator on its first refusal and drops every case after it. Every public builder
    # computes through `_build`, looked up when it is called, so patching it there reaches the
    # builders the probes hold in their tables too. Calls are recorded, not only raised, so a
    # call inside a handler is seen as well.
    calls: list[tuple[object, ...]] = []

    def refuse(*args: object, **kwargs: object) -> None:
        calls.append(args)
        raise AssertionError("a change-of-basis builder ran")

    monkeypatch.setattr(import_module("pantr.change_basis"), "_build", refuse)

    assert len(list(_probes_basis.cases(Profile.FULL))) > 0
    assert calls == []

    # The patch is live for every builder the probes hold.
    variant = _probes_basis.LagrangeVariant.EQUISPACES
    builders: list[Callable[[], object]] = [
        partial(func, 1, np.float64) for _, func, _ in _probes_basis._SQUARE_BUILDERS
    ]
    builders += [
        partial(func, 1, variant, np.float64)
        for _, func, _ in _probes_basis._LAGRANGE_PAIR_BUILDERS
    ]
    builders += [
        partial(func, 1, np.float64)
        for pair in _probes_basis._ROUND_TRIPS
        for func in (pair.forward, pair.backward)
    ]
    for call in builders:
        with pytest.raises(AssertionError, match="a change-of-basis builder ran"):
            call()
    assert len(calls) == len(builders)


@pytest.mark.parametrize(
    "generator",
    [
        _probes_basis._change_basis_square_cases,
        _probes_basis._change_basis_lagrange_pair_cases,
        _probes_basis._round_trip_cases,
    ],
    ids=["square", "lagrange_pair", "round_trip"],
)
def test_full_change_of_basis_cases_find_nothing(
    generator: Callable[[Any], Iterator[Any]],
) -> None:
    # The library decides what it refuses: a degree past a builder's supported domain is
    # refused with the documented ValueError, and a case that expects the opposite of what the
    # library does is graded BUG, in either direction.
    outcomes = [run_case(i, case) for i, case in enumerate(generator(Profile.FULL))]
    assert outcomes

    findings = [
        f"{o.case.label} [{o.verdict.name}]: {o.detail.splitlines()[0]}"
        for o in outcomes
        if o.verdict in (Verdict.BUG, Verdict.UNDOCUMENTED_REJECTION)
    ]
    assert not findings, "\n".join(findings)

    # A refusal grades as documented whether or not the case is marked `must_reject`, so the
    # grading alone cannot tell a past-domain case built to be refused from one left
    # unclassified: every case the library refuses must be one built to be refused, or a builder
    # that starts accepting a past-domain degree would go unreported.
    refused = [o.case for o in outcomes if o.verdict is Verdict.DOCUMENTED_REJECTION]
    assert refused
    unexpected = [case.label for case in refused if not case.must_reject]
    assert not unexpected, "\n".join(unexpected)


def test_full_cardinal_extraction_cases_find_nothing() -> None:
    # `tabulate_cardinal_extraction_operators` inherits the cardinal-to-Bernstein matrix's
    # degree domain, so the bspline group grades a degree past it as built to be refused, the
    # domain read from the same limit object the basis group reads.
    probes_bspline: Any = import_module("tools.adversarial_sweep._probes_bspline")
    cases = [
        case
        for case in probes_bspline._space_operation_cases(Profile.FULL)
        if case.label.startswith("cardinal_extraction_")
    ]
    outcomes = [run_case(i, case) for i, case in enumerate(cases)]

    findings = [
        f"{o.case.label} [{o.verdict.name}]: {o.detail.splitlines()[0]}"
        for o in outcomes
        if o.verdict in (Verdict.BUG, Verdict.UNDOCUMENTED_REJECTION)
    ]
    assert not findings, "\n".join(findings)
    # Both sides of the domain are swept: the full profile reaches degrees 15 and 62.
    refused = [o.case for o in outcomes if o.verdict is Verdict.DOCUMENTED_REJECTION]
    assert any(o.verdict is Verdict.OK for o in outcomes)
    assert refused
    unexpected = [case.label for case in refused if not case.must_reject]
    assert not unexpected, "\n".join(unexpected)


def _accepts(func: Callable[..., Any], degree: int, dtype: np.dtype[Any]) -> bool:
    """Say whether a builder returns, rather than refusing the degree as outside its domain."""
    try:
        func(degree, dtype)
    except ValueError as exc:
        if "outside the supported domain" not in str(exc):
            raise
        return False
    return True


def test_probes_read_each_builder_domain_at_its_edge() -> None:
    # The full profile's degrees straddle few domain edges, so the probes' reading of each
    # domain is checked here against the library itself, at both dtypes' last supported degree
    # and the one after it, for every table the probes read a domain from.
    dtypes = (np.dtype(np.float32), np.dtype(np.float64))
    checked = 0
    disagreements = []
    single: list[tuple[str, Callable[..., Any], Any]] = [
        (name, func, limit) for name, func, limit in _probes_basis._SQUARE_BUILDERS
    ]
    single += [
        (
            f"{name}_{variant.value}",
            (lambda degree, dtype, func=func, variant=variant: func(degree, variant, dtype)),
            limits[variant],
        )
        for name, func, limits in _probes_basis._LAGRANGE_PAIR_BUILDERS
        if limits is not None
        for variant in limits
    ]
    for name, build, limit in single:
        if limit is None:  # no documented limit; refusal past one is checked by the sweep
            continue
        checked += 1
        for degree in (limit.float32, limit.float32 + 1, limit.float64, limit.float64 + 1):
            for dtype in dtypes:
                probe = _probes_basis._supports(limit, degree, dtype)
                if probe != _accepts(build, degree, dtype):
                    disagreements.append(f"{name} degree {degree} {dtype.name}: probe says {probe}")
    for pair in _probes_basis._ROUND_TRIPS:
        checked += 1
        degrees = {d for limit in pair.limits for d in (limit.float32, limit.float64)}
        for degree in sorted(degrees | {d + 1 for d in degrees}):
            for dtype in dtypes:
                probe = _probes_basis._round_trip_case(pair, degree, dtype).must_succeed
                library = _accepts(pair.forward, degree, dtype) and _accepts(
                    pair.backward, degree, dtype
                )
                if probe != library:
                    disagreements.append(
                        f"roundtrip_{pair.label} degree {degree} {dtype.name}: probe says {probe}"
                    )
    # Four limited square builders, bernstein_to_lagrange per variant, three round trips.
    assert checked == 4 + 5 + 3
    assert not disagreements, "\n".join(disagreements)


def test_full_nd_rejections_are_documented() -> None:
    # Graded against the `Raises:` of the tabulator the probe calls, not of the probe's adapter.
    suffixes = ("_nd_empty_degrees", "_nd_dim_mismatch", "_nd_negative_degree")
    cases = []
    for case in _probes_basis.cases(Profile.FULL):
        if case.label.endswith(suffixes):
            cases.append(case)
        if len(cases) == 9:  # three tabulators, three rejections each
            break

    assert len(cases) == 9
    verdicts = {case.label: run_case(0, case).verdict for case in cases}
    assert verdicts == dict.fromkeys(verdicts, Verdict.DOCUMENTED_REJECTION)


def _round_trip_tolerance(pair: Any, degree: int, dtype: np.dtype[Any]) -> float:
    """Return the round-trip tolerance ``16 (d + 1) cond(A) eps`` of one case.

    The formula restates the check's tolerance on purpose: it pins the factor ``16 (d + 1)``,
    so a tolerance review that changes the factor updates this helper and the scales below.
    """
    from pantr.tolerance import get_machine_epsilon  # noqa: PLC0415

    forward = np.asarray(pair.forward(degree, dtype), dtype=np.float64)
    return 16.0 * (degree + 1) * float(np.linalg.cond(forward)) * get_machine_epsilon(dtype)


def test_round_trip_past_a_unit_tolerance_is_not_verifiable() -> None:
    # cardinal_bernstein at degree 8 in float32 is inside both builders' domains and its
    # tolerance reaches 1 (asserted below): max|AB - I| <= tol then says nothing about the
    # identity, so the case must not read as verified. It grades NOT_VERIFIABLE, naming its
    # tolerance.
    pair = next(p for p in _probes_basis._ROUND_TRIPS if p.label == "cardinal_bernstein")
    dtype = np.dtype(np.float32)
    tol = _round_trip_tolerance(pair, 8, dtype)
    assert tol >= 1.0
    case = _probes_basis._round_trip_case(pair, 8, dtype)
    assert case.must_succeed
    outcome = run_case(0, case)
    assert outcome.verdict is Verdict.NOT_VERIFIABLE, (outcome.verdict.name, outcome.detail)
    assert f"{tol:.3e}" in outcome.detail


def _in_domain_round_trips() -> Iterator[tuple[Any, int, np.dtype[Any]]]:
    """Yield every in-domain round trip ``(pair, degree, dtype)``, of degree 0 to 62.

    Every pair's supported domain ends below degree 63 in both dtypes (asserted), so this is
    every in-domain degree, wider than the full profile's.
    """
    for pair in _probes_basis._ROUND_TRIPS:
        for dtype in (np.dtype(np.float32), np.dtype(np.float64)):
            assert not all(_probes_basis._supports(lim, 63, dtype) for lim in pair.limits)
            for degree in range(63):
                if all(_probes_basis._supports(lim, degree, dtype) for lim in pair.limits):
                    yield pair, degree, dtype


def test_in_domain_round_trips_grade_by_their_tolerance() -> None:
    # Issue #90. Every in-domain round trip grades NOT_VERIFIABLE where its tolerance reaches 1
    # and OK below it: never BUG, since the builders meet what they document. Each `B` is `A`
    # inverted by LU against the identity, which bounds the right residual `A B - I` at the
    # `cond(A) eps` tier the check's tolerance is built on; the left residual `B A - I` is bounded
    # only at a `cond(A)^2 eps` tier, and grading it reported BUG for bernstein_lagrange in
    # float64 at high degree.
    unit = 0
    for pair, degree, dtype in _in_domain_round_trips():
        tol = _round_trip_tolerance(pair, degree, dtype)
        outcome = run_case(0, _probes_basis._round_trip_case(pair, degree, dtype))
        where = (pair.label, degree, dtype.name, tol, outcome.verdict.name, outcome.detail)
        if tol >= 1.0:
            unit += 1
            assert outcome.verdict is Verdict.NOT_VERIFIABLE, where
        else:
            assert outcome.verdict is Verdict.OK, where
    assert unit > 0


def test_bernstein_lagrange_round_trip_at_degree_27_grades_ok() -> None:
    # Issue #90's reproduction, a degree at which grading `B A - I` reported BUG. Its tolerance is
    # below 1, so the grade is OK.
    pair = next(p for p in _probes_basis._ROUND_TRIPS if p.label == "bernstein_lagrange")
    dtype = np.dtype(np.float64)
    assert _round_trip_tolerance(pair, 27, dtype) < 1.0
    outcome = run_case(0, _probes_basis._round_trip_case(pair, 27, dtype))
    assert outcome.verdict is Verdict.OK, (outcome.verdict.name, outcome.detail)


def _scaled(backward: npt.NDArray[Any], step: float) -> npt.NDArray[Any]:
    """Return ``backward`` scaled by ``1 + step``: ``A B`` becomes ``(1 + step) A B``.

    Its diagonal moves by about ``step``, every other entry by ``step`` times the residual.
    """
    return backward * (1.0 + step)


def _off_diagonal(backward: npt.NDArray[Any], step: float) -> npt.NDArray[Any]:
    """Return ``backward`` plus ``step`` times its column 0 in column 1.

    That is ``B (I + step E01)``, so ``A B`` becomes ``A B (I + step E01)``: its off-diagonal
    entry ``(0, 1)`` moves by about ``step``, every other entry by ``step`` times the residual.
    """
    out = np.array(backward, copy=True)
    out[:, 1] += step * out[:, 0]
    return out


@pytest.mark.parametrize("step", [1e-6, -1e-6], ids=["up", "down"])
@pytest.mark.parametrize("perturb", [_scaled, _off_diagonal], ids=["scaled", "off_diagonal"])
@pytest.mark.parametrize("pair", _probes_basis._ROUND_TRIPS, ids=lambda p: p.label)
def test_round_trip_catches_a_wrong_inverse(
    pair: Any, perturb: Callable[[npt.NDArray[Any], float], npt.NDArray[Any]], step: float
) -> None:
    # A backward builder off by `step` (scaled by `1 + step`, or one column sheared) moves an
    # entry of `A B - I` by about `|step|`, of either sign, plus `|step|` times the true residual,
    # so the check must grade it BUG wherever its tolerance is well below that (asserted at
    # degree 3 in float64).
    dtype = np.dtype(np.float64)
    assert _round_trip_tolerance(pair, 3, dtype) < 1e-3 * abs(step)

    def wrong_backward(degree: int, dt: Any) -> Any:
        return perturb(np.asarray(pair.backward(degree, dt)), step)

    wrong = pair._replace(backward=wrong_backward)
    outcome = run_case(0, _probes_basis._round_trip_case(wrong, 3, dtype))
    assert outcome.verdict is Verdict.BUG, (outcome.verdict.name, outcome.detail)
    assert outcome.kind == "invariant:round-trip-identity"


def test_round_trip_grades_the_right_residual_not_the_left() -> None:
    # Which product is graded, pinned on exact data rather than on a builder's rounding. With
    # `A = [[1, s], [0, 1]]`, `s = 2**20`, and `B = A^-1 (I + R)`, `R = 2**-20 E10`, every entry
    # is a power of two, so `A B = I + R` and `B A = I + A^-1 R A` are exact: the right residual
    # is `2**-20`, far below the tolerance (`cond(A)` is about `2**40`), and the left one is
    # `2**20`, far above it. Grading `B A` would report this `B` as a BUG.
    s = 2.0**20
    forward = np.array([[1.0, s], [0.0, 1.0]])
    back = np.array([[0.0, -s], [1.0 / s, 1.0]])
    pair = _probes_basis._RoundTrip(
        "shear", lambda _d, _t: forward, lambda _d, _t: back, lambda _d, _t: back, ()
    )
    outcome = run_case(0, _probes_basis._round_trip_case(pair, 1, np.dtype(np.float64)))
    assert outcome.verdict is Verdict.OK, (outcome.verdict.name, outcome.detail)


def _diagonal_round_trip(scale: float, backward: npt.NDArray[np.float64] | None = None) -> Any:
    """Build a degree-1 float64 round trip whose forward matrix is ``diag(1, scale)``.

    Its condition number is ``scale`` exactly, so its tolerance is
    ``16 * 2 * scale * 2**-52 = scale / 2**47``. ``backward`` defaults to the exact inverse.
    """
    forward = np.diag([1.0, scale])
    back = np.diag([1.0, 1.0 / scale]) if backward is None else backward
    pair = _probes_basis._RoundTrip(
        "diagonal", lambda _d, _t: forward, lambda _d, _t: back, lambda _d, _t: back, ()
    )
    return _probes_basis._round_trip_case(pair, 1, np.dtype(np.float64))


_UNIT_SCALE = 2.0**47
"""The ``scale`` of :func:`_diagonal_round_trip` whose tolerance is exactly 1."""


@pytest.mark.parametrize(
    ("scale", "expected"),
    [
        pytest.param(np.nextafter(_UNIT_SCALE, 0.0), "OK", id="one-ulp-below-unit-tolerance"),
        pytest.param(_UNIT_SCALE, "NOT_VERIFIABLE", id="exactly-unit-tolerance"),
        pytest.param(np.nextafter(_UNIT_SCALE, np.inf), "NOT_VERIFIABLE", id="one-ulp-above"),
    ],
)
def test_round_trip_grade_switches_at_a_tolerance_of_exactly_one(
    scale: float, expected: str
) -> None:
    # No in-domain case need sit near a tolerance of 1, so the boundary itself is
    # constructed: `>` for `>=`, or a threshold moved off 1, fails here.
    from pantr.tolerance import get_machine_epsilon  # noqa: PLC0415

    assert get_machine_epsilon(np.float64) == 2.0**-52
    assert np.linalg.cond(np.diag([1.0, scale])) == scale  # the construction holds here
    outcome = run_case(0, _diagonal_round_trip(scale))
    assert outcome.verdict.name == expected, (outcome.verdict.name, outcome.detail)


def test_round_trip_outside_a_unit_tolerance_is_a_bug() -> None:
    # tol = 8; AB = diag(1, 20), so max|AB - I| = 19 exceeds even a bound that verifies nothing.
    scale = 2.0**50
    outcome = run_case(0, _diagonal_round_trip(scale, np.diag([1.0, 20.0 / scale])))
    assert outcome.verdict is Verdict.BUG, (outcome.verdict.name, outcome.detail)
    assert outcome.kind == "invariant:round-trip-identity"


def test_round_trip_outside_a_tolerance_past_cond_eps_one_is_a_bug() -> None:
    # cond * eps = 4 (tol = 128): even where the condition number alone leaves no correct digit,
    # a result outside the bound, AB = diag(1, 1281), is a BUG.
    scale = 2.0**54
    outcome = run_case(0, _diagonal_round_trip(scale, np.diag([1.0, 1281.0 / scale])))
    assert outcome.verdict is Verdict.BUG, (outcome.verdict.name, outcome.detail)
    assert outcome.kind == "invariant:round-trip-identity"


def test_non_finite_round_trip_past_a_unit_tolerance_is_a_bug() -> None:
    # The round-trip check itself grades the NaN, not only the generic finiteness check.
    outcome = run_case(0, _diagonal_round_trip(2.0**50, np.full((2, 2), np.nan)))
    assert outcome.verdict is Verdict.BUG, (outcome.verdict.name, outcome.detail)
    assert outcome.kind == "invariant:round-trip-identity"


def _case_with(*results: Any) -> Any:
    """Build a case returning a finite array, whose invariants return ``results`` in order."""
    checks = tuple((lambda _result, r=r: r) for r in results)
    return _sweep_core.Case("g", "synthetic", len, lambda: np.zeros(2), invariants=checks)


_HELD = _sweep_core.InvariantResult("held", None)
_UNVERIFIED = _sweep_core.InvariantResult("unverified", None, "the tolerance is too wide")
_UNVERIFIED_TOO = _sweep_core.InvariantResult("unverified-too", None, "another reason")
_BROKEN = _sweep_core.InvariantResult("broken", "it broke")


@pytest.mark.parametrize(
    ("results", "verdict", "kind", "detail"),
    [
        pytest.param([_HELD], "OK", "ok", "", id="held"),
        pytest.param(
            [_UNVERIFIED, _HELD],
            "NOT_VERIFIABLE",
            "not-verifiable:unverified",
            "the tolerance is too wide",
            id="unverifiable-then-held",
        ),
        pytest.param(
            [_UNVERIFIED, _UNVERIFIED_TOO],
            "NOT_VERIFIABLE",
            "not-verifiable:unverified",
            "the tolerance is too wide",
            id="first-unverifiable-reported",
        ),
        pytest.param(
            [_UNVERIFIED, _BROKEN], "BUG", "invariant:broken", "it broke", id="unv-then-broken"
        ),
        pytest.param(
            [_BROKEN, _UNVERIFIED], "BUG", "invariant:broken", "it broke", id="broken-then-unv"
        ),
    ],
)
def test_run_case_grades_an_unverifiable_invariant(
    results: list[Any], verdict: str, kind: str, detail: str
) -> None:
    outcome = run_case(0, _case_with(*results))
    assert (outcome.verdict.name, outcome.kind, outcome.detail) == (verdict, kind, detail)


def test_run_sweep_lists_not_verifiable_cases_apart() -> None:
    cases = [_case_with(_HELD), _case_with(_UNVERIFIED)]
    summary = _sweep_core.run_sweep(cases, journal=io.StringIO(), progress=io.StringIO())
    assert summary.counts["NOT_VERIFIABLE"] == 1
    assert summary.counts["OK"] == 1
    assert [o.case.label for o in summary.not_verifiable] == ["synthetic"]
    assert not summary.findings


def test_run_sweep_keeps_a_warning_on_a_not_verifiable_case() -> None:
    def warn_and_return() -> Any:
        warnings.warn("overflow encountered", RuntimeWarning, stacklevel=1)
        return np.zeros(2)

    checks = ((lambda _result: _UNVERIFIED),)
    case = _sweep_core.Case("g", "warned", len, warn_and_return, invariants=checks)
    summary = _sweep_core.run_sweep([case], journal=io.StringIO(), progress=io.StringIO())
    assert [o.verdict.name for o in summary.warned] == ["NOT_VERIFIABLE"]


def test_report_lists_not_verifiable_cases_with_their_detail() -> None:
    sweep_main: Any = import_module("tools.adversarial_sweep.__main__")
    cases = [_case_with(_HELD), _case_with(_UNVERIFIED)]
    summary = _sweep_core.run_sweep(cases, journal=io.StringIO(), progress=io.StringIO())
    stream = io.StringIO()
    sweep_main._report(summary, stream)
    report = stream.getvalue()
    assert "--- NOT VERIFIABLE (1)" in report
    assert "g/synthetic" in report
    assert "the tolerance is too wide" in report
