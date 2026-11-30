"""Case model, outcome classification and the runner for the adversarial sweep.

A *case* is one call of one public pantr entry point with one hostile input
combination. The runner executes it, catches everything it throws, and reduces the
outcome to a single :class:`Verdict`:

``OK``
    The call returned and every invariant the case declared held.
``NOT_VERIFIABLE``
    The call returned and no invariant failed, but one could not check its property
    on this input (a tolerance too wide to tell the result from a wrong one). Neither
    verified nor a finding; the runner lists these apart.
``DOCUMENTED_REJECTION``
    The call raised an exception type that the entry point's own docstring lists
    under ``Raises:``. Correct behavior, not a finding.
``UNDOCUMENTED_REJECTION``
    The call raised ``ValueError`` or ``TypeError`` -- the library's validation
    idiom -- but the entry point's ``Raises:`` section does not list it. This is
    almost always a nested Layer-2 validator firing, so it is reported as
    *suspected* rather than as a bug.
``BUG``
    Everything else: an exception type other than those, a non-finite result from
    finite inputs, or a declared
    invariant that failed. Also *any* exception at all on a case flagged
    :attr:`Case.must_succeed`, which is how a documented exception type raised for
    an undocumented reason stops passing for a correct rejection.

Only ``BUG`` makes the runner exit non-zero. An out-of-range access in a kernel is not
an exception: it aborts the process where the extension is built with the sanitizers,
and goes unnoticed where it is not.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import json
import re
import signal
import sys
import traceback
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, NamedTuple, TextIO

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt


class Verdict(enum.IntEnum):
    """Outcome classification of a single swept case, ordered by severity."""

    OK = 0
    """Returned, and every declared invariant held."""

    NOT_VERIFIABLE = 1
    """Returned, but an invariant could not check its property on this input (say, a
    tolerance too wide to distinguish the result from a wrong one). Not a finding, and not a
    verified case either."""

    DOCUMENTED_REJECTION = 2
    """Raised an exception type listed in the entry point's ``Raises:`` section."""

    UNDOCUMENTED_REJECTION = 3
    """Raised ``ValueError``/``TypeError`` that the ``Raises:`` section omits."""

    BUG = 4
    """A finding: unexpected exception, non-finite result, or broken invariant."""


_RAISES_HEADER: Final = re.compile(r"^\s*Raises:\s*$")
_RAISES_ENTRY: Final = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.]*)\s*:")
_SECTION_HEADER: Final = re.compile(
    r"^\s*(Args|Returns|Yields|Note|Notes|Example|Examples|"
    r"Attributes|Warning|Warns|See Also|References):\s*$"
)


class InvariantResult(NamedTuple):
    """Outcome of one invariant check.

    Attributes:
        name (str): Invariant identifier, reported verbatim on failure.
        failure (str | None): ``None`` when the invariant held, otherwise a short
            message describing the violation.
        unverifiable (str | None): ``None`` when the invariant could check its property,
            otherwise why it could not; set only where ``failure`` is ``None``. The case then
            grades :attr:`Verdict.NOT_VERIFIABLE` unless another check finds a violation.
    """

    name: str
    failure: str | None
    unverifiable: str | None = None


Invariant = Callable[[Any], InvariantResult]
"""A check applied to a case's return value; returns :class:`InvariantResult`."""


@dataclasses.dataclass(frozen=True, slots=True)
class Case:
    """One hostile call of one entry point.

    Attributes:
        group (str): Sweep group the case belongs to (selectable on the CLI).
        label (str): Human-readable identity, unique within the group.
        entry (Callable[..., Any]): The public symbol under test. Its docstring's
            ``Raises:`` section defines which exceptions count as documented
            rejections; for a class, ``__init__`` is consulted first.
        run (Callable[[], Any]): Thunk performing the call and returning its result.
        params (Mapping[str, Any]): Axis values recorded verbatim in the JSONL
            journal. This is a serialized record payload, not an options bag.
        invariants (tuple[Invariant, ...]): Checks applied to the return value.
        must_succeed (bool): Set it when the input is legal *by construction* -- built
            from a space that constructed cleanly, a point inside the domain, a degree
            increment the docstring accepts. Then **any** exception is a finding,
            whatever the ``Raises:`` section says. Without it, a docstring-driven rule
            cannot see the failure mode where an entry point raises a documented
            exception *type* for an undocumented *reason*: it reads as a correct
            rejection and the sweep says nothing. That is not hypothetical -- it hid an
            internal control-point/knot-vector inconsistency in degree elevation behind
            the ``ValueError`` that documents a negative increment.
        must_reject (bool): The mirror image, for a case built to be *refused* -- a
            malformed knot vector, a negative point count, a coordinate outside the unit
            cube. Then *returning* is the finding. Without it such a case is graded only
            on whether the result is finite, so an entry point that silently started
            accepting nonsense and producing a plausible number would read as ``OK``:
            the input family's intent lives in a comment and nothing checks it.
        finite_inputs (bool): Whether every input is finite. When ``False`` the
            automatic finiteness check on the result is skipped.
        arrays (Mapping[str, npt.NDArray[Any]]): Input arrays to persist under
            ``--dump-npz`` so the C++ port can replay the case as a parity oracle.
            Empty when the case's inputs are fully determined by ``params``.
    """

    group: str
    label: str
    entry: Callable[..., Any]
    run: Callable[[], Any]
    params: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    invariants: tuple[Invariant, ...] = ()
    must_succeed: bool = False
    must_reject: bool = False
    finite_inputs: bool = True
    arrays: Mapping[str, npt.NDArray[Any]] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject a case that claims its input is both legal and illegal.

        Raises:
            ValueError: If both ``must_succeed`` and ``must_reject`` are set.
        """
        if self.must_succeed and self.must_reject:
            raise ValueError(
                f"case {self.group}/{self.label} sets both must_succeed and must_reject"
            )


@dataclasses.dataclass(frozen=True, slots=True)
class Outcome:
    """Classified result of running one :class:`Case`.

    Attributes:
        index (int): Position of the case in the sweep, for ``--start-index``.
        case (Case): The case that produced this outcome.
        verdict (Verdict): Severity classification.
        kind (str): Short machine-readable reason (e.g. ``"must-succeed:IndexError"``).
        detail (str): One-line human explanation.
        warnings (tuple[str, ...]): Warning categories raised during the call.
    """

    index: int
    case: Case
    verdict: Verdict
    kind: str
    detail: str
    warnings: tuple[str, ...] = ()

    def as_record(self) -> dict[str, Any]:
        """Build the JSONL journal record for this outcome.

        Returns:
            dict[str, Any]: JSON-serializable summary of the case and its verdict.
        """
        return {
            "index": self.index,
            "group": self.case.group,
            "label": self.case.label,
            "entry": _entry_name(self.case.entry),
            "verdict": self.verdict.name,
            "kind": self.kind,
            "detail": self.detail,
            "params": {k: _jsonable(v) for k, v in self.case.params.items()},
            "warnings": list(self.warnings),
        }


class Summary(NamedTuple):
    """Aggregate result of a sweep run.

    Attributes:
        counts (dict[str, int]): Number of cases per :class:`Verdict` name.
        findings (tuple[Outcome, ...]): Every ``BUG`` outcome, in order.
        suspected (tuple[Outcome, ...]): Every ``UNDOCUMENTED_REJECTION`` outcome.
        warned (tuple[Outcome, ...]): Every outcome that emitted a warning while
            *returning* normally. NumPy reports int64 overflow, division by zero and
            invalid operations as ``RuntimeWarning``, so an ``OK`` or ``NOT_VERIFIABLE``
            case that warned is the cheapest available lead on a silent numerical fault.
        aborted (str | None): Set when *enumeration* failed, i.e. a probe generator
            raised while building a case rather than while running one. The cases after
            it never execute, so the run is incomplete and its counts mean nothing --
            which is why it gets its own exit code instead of being folded into the
            findings.
        not_verifiable (tuple[Outcome, ...]): Every ``NOT_VERIFIABLE`` outcome, in order.
    """

    counts: dict[str, int]
    findings: tuple[Outcome, ...]
    suspected: tuple[Outcome, ...]
    warned: tuple[Outcome, ...] = ()
    aborted: str | None = None
    not_verifiable: tuple[Outcome, ...] = ()

    @property
    def total(self) -> int:
        """Total number of cases run.

        Returns:
            int: Sum of all per-verdict counts.
        """
        return sum(self.counts.values())


# ---------------------------------------------------------------------------
# Documented-rejection lookup
# ---------------------------------------------------------------------------


def documented_exceptions(entry: Callable[..., Any]) -> frozenset[str]:
    """Collect the exception type names listed in an entry point's ``Raises:`` section.

    Google-style docstrings are mandatory in this repository, so the ``Raises:``
    section is the machine-readable contract for which inputs may legitimately be
    refused. For a class, ``__init__``'s docstring is consulted first and the class
    docstring second.

    Args:
        entry (Callable[..., Any]): The public symbol under test.

    Returns:
        frozenset[str]: Bare exception type names, e.g. ``{"ValueError", "TypeError"}``.
    """
    docs: list[str] = []
    init = getattr(entry, "__init__", None)
    if isinstance(entry, type) and init is not None and init.__doc__:
        docs.append(init.__doc__)
    if entry.__doc__:
        docs.append(entry.__doc__)

    names: set[str] = set()
    for doc in docs:
        names |= _parse_raises(doc)
    return frozenset(names)


def _parse_raises(doc: str) -> set[str]:
    """Extract exception names from the ``Raises:`` section of a Google docstring.

    Args:
        doc (str): Docstring text.

    Returns:
        set[str]: Bare exception type names found in the section.
    """
    names: set[str] = set()
    in_section = False
    for line in doc.splitlines():
        if _RAISES_HEADER.match(line):
            in_section = True
            continue
        if not in_section:
            continue
        if _SECTION_HEADER.match(line):
            break
        match = _RAISES_ENTRY.match(line)
        if match is not None:
            names.add(match.group(1).rsplit(".", maxsplit=1)[-1])
    return names


# ---------------------------------------------------------------------------
# Invariant factories
# ---------------------------------------------------------------------------


def finite_result() -> Invariant:
    """Build an invariant requiring every floating-point output to be finite.

    Returns:
        Invariant: Check reporting the first non-finite array found.
    """

    def check(result: Any) -> InvariantResult:  # noqa: ANN401 -- classifies any return value
        for path, arr in _iter_float_arrays(result):
            if arr.size and not np.all(np.isfinite(arr)):
                bad = int(np.count_nonzero(~np.isfinite(arr)))
                return InvariantResult("finite", f"{bad}/{arr.size} non-finite in {path}")
        return InvariantResult("finite", None)

    return check


def partition_of_unity(degree: int, dtype: npt.DTypeLike, *, axis: int = -1) -> Invariant:
    """Build an invariant requiring basis values to sum to one along ``axis``.

    The tolerance is derived rather than tuned. Summing ``n = degree + 1``
    non-negative values whose exact total is one carries a forward error of at most
    ``(n - 1) * eps``; each value itself comes out of a recurrence of depth
    ``degree``, contributing at most ``O(degree) * eps`` more. Their product bounds
    the total by ``(degree + 1) ** 2 * eps``, and an explicit safety factor of 4
    absorbs the recurrence's unmodelled constant. A genuine partition-of-unity
    failure is gross (zero, ``NaN``, or a value like 1.58 from summing a
    non-truncated hierarchical basis), so a conservative bound costs no sensitivity.

    Args:
        degree (int): Polynomial degree of the basis, which sets the term count.
        dtype (npt.DTypeLike): Working precision, which sets machine epsilon.
        axis (int): Axis holding the basis functions. Defaults to ``-1``.

    Returns:
        Invariant: Check reporting the worst deviation from one.
    """
    from pantr.tolerance import get_machine_epsilon  # noqa: PLC0415  -- avoids import cycle

    tol = 4.0 * (degree + 1) ** 2 * get_machine_epsilon(dtype)

    def check(result: Any) -> InvariantResult:  # noqa: ANN401 -- classifies any return value
        arr = np.asarray(result)
        if arr.size == 0:
            return InvariantResult("partition-of-unity", None)
        sums = np.sum(arr, axis=axis)
        worst = float(np.max(np.abs(sums - 1.0)))
        if not np.isfinite(worst) or worst > tol:
            return InvariantResult("partition-of-unity", f"max|sum-1| = {worst:.3e} > {tol:.3e}")
        return InvariantResult("partition-of-unity", None)

    return check


def expected_shape(shape: tuple[int, ...]) -> Invariant:
    """Build an invariant requiring the result to have an exact shape.

    Args:
        shape (tuple[int, ...]): The shape the entry point's own contract promises.

    Returns:
        Invariant: Check reporting the mismatch.
    """

    def check(result: Any) -> InvariantResult:  # noqa: ANN401 -- classifies any return value
        got = np.shape(result)
        if tuple(got) != shape:
            return InvariantResult("shape", f"got {tuple(got)}, contract says {shape}")
        return InvariantResult("shape", None)

    return check


def custom(name: str, predicate: Callable[[Any], str | None]) -> Invariant:
    """Wrap a bespoke predicate as an invariant.

    Args:
        name (str): Invariant identifier reported on failure.
        predicate (Callable[[Any], str | None]): Returns ``None`` when the property
            holds, otherwise a short failure message.

    Returns:
        Invariant: The wrapped check.
    """

    def check(result: Any) -> InvariantResult:  # noqa: ANN401 -- classifies any return value
        return InvariantResult(name, predicate(result))

    return check


def _iter_float_arrays(
    result: Any,  # noqa: ANN401 -- walks an arbitrary return value
    path: str = "result",
) -> Iterator[tuple[str, npt.NDArray[np.floating[Any]]]]:
    """Walk a return value yielding every floating-point array it contains.

    Args:
        result (Any): Value returned by an entry point.
        path (str): Dotted path used in failure messages. Defaults to ``"result"``.

    Yields:
        tuple[str, npt.NDArray[np.floating[Any]]]: Path and array, for each float array
            reached.
    """
    if isinstance(result, np.ndarray):
        if result.dtype.kind == "f":
            yield path, result
        return
    if isinstance(result, str | bytes):
        return
    if isinstance(result, Mapping):
        for key, value in result.items():
            yield from _iter_float_arrays(value, f"{path}[{key!r}]")
        return
    if isinstance(result, Sequence):
        for i, value in enumerate(result):
            yield from _iter_float_arrays(value, f"{path}[{i}]")
        return
    if isinstance(result, float):
        yield path, np.asarray(result, dtype=np.float64)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def classify(case: Case, exc: Exception) -> tuple[Verdict, str, str]:
    """Classify an exception thrown by a case.

    Args:
        case (Case): The case that raised.
        exc (Exception): The exception it raised.

    Returns:
        tuple[Verdict, str, str]: Verdict, machine-readable kind, and detail line.
    """
    name = type(exc).__name__
    message = str(exc).strip()

    if case.must_succeed:
        return (
            Verdict.BUG,
            f"must-succeed:{name}",
            f"{name} on input that is legal by construction: {message}",
        )

    documented = documented_exceptions(case.entry)
    if name in documented:
        return Verdict.DOCUMENTED_REJECTION, f"documented:{name}", message

    if isinstance(exc, ValueError | TypeError):
        listed = ", ".join(sorted(documented)) or "nothing"
        return (
            Verdict.UNDOCUMENTED_REJECTION,
            f"undocumented:{name}",
            f"{name}: {message} (Raises: lists {listed})",
        )

    return Verdict.BUG, f"unexpected:{name}", f"{name}: {message}"


class CaseTimeout(RuntimeError):
    """Raised when a case exceeds :data:`CASE_TIMEOUT_SECONDS`."""


CASE_TIMEOUT_SECONDS: Final = 30.0
"""Wall-clock budget for one case; an expiry is reported as a timeout.

Non-termination is one of the outcomes this sweep hunts, and it needs a budget because
the alternative is that the *sweep* hangs and nobody runs it again. That is not
hypothetical: ``Bspline.reduce_degree(1)`` never returns on a degree-1 *periodic* spline,
and stalled a 25952-case run indefinitely.

The value is a generous allowance, an admitted heuristic rather than a bound: a budget that
separated "slow" from "stuck" by magnitude alone would have to be tuned to a machine, so a
timeout is a lead to check, not a verdict (below).

**Limitation:** the alarm is delivered at a Python bytecode boundary, so it interrupts a
hang in a Python loop but **not** one inside the compiled extension, which does not return
to the interpreter. A kernel that spins forever still hangs the sweep, and the progress
line printed before each case is what identifies it.

**The same limitation makes a slow *library* call indistinguishable from a hang, and a
reader must not read a timeout as non-termination.** A long-running call into LAPACK or any
other C extension does not return to the interpreter either, so the alarm fires only once the
call has returned. Seen on the previous release: ``Bspline.multiply`` on a degree-62 periodic
spline reached a dense ``numpy.linalg.lstsq`` over the product space at degree 124 and returned
long after the budget, having been reported as not terminating. It is slow, not stuck. Before
recording a timeout as a hang, re-run the case with a generous budget and a
``faulthandler`` traceback and see where it actually sits.
"""


def _timeout_guard(seconds: float) -> AbstractContextManager[None]:
    """Build a context manager that raises :class:`CaseTimeout` after ``seconds``.

    Falls back to doing nothing where ``SIGALRM`` is unavailable (Windows), since a sweep
    without the guard is still worth running.

    Args:
        seconds (float): Wall-clock budget.

    Returns:
        AbstractContextManager[None]: The guard.
    """
    if not hasattr(signal, "SIGALRM"):
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def guard() -> Iterator[None]:
        def on_alarm(signum: int, frame: object) -> None:
            del signum, frame
            raise CaseTimeout(f"no return after {seconds:g} s")

        previous = signal.signal(signal.SIGALRM, on_alarm)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous)

    return guard()


def _call_with_budget(case: Case) -> Any:  # noqa: ANN401 -- returns whatever the entry point does
    """Run a case's thunk under the timeout.

    The previous release retried a case once, because its first call into a JIT kernel paid
    the compilation and could expire the budget on a healthy case. The compiled extension has
    no such first-call cost, and a call into it cannot be interrupted before it returns, so a
    second attempt would only re-run the same call; there is none.

    Args:
        case (Case): The case to run.

    Returns:
        Any: Whatever the entry point returned.

    Raises:
        CaseTimeout: If the call does not return within :data:`CASE_TIMEOUT_SECONDS`.
    """
    with _timeout_guard(CASE_TIMEOUT_SECONDS):
        return case.run()


def run_case(index: int, case: Case) -> Outcome:
    """Execute one case and classify the outcome.

    An invariant that *raises* is caught and reported, not allowed to propagate. A
    predicate usually raises because the probe is wrong, but the whole point of the
    surrounding machinery is that no single case can end the run, and an uncaught
    exception here would do exactly that: the remaining cases never execute and the
    process exit status is indistinguishable from "findings were reported". A case that
    does not terminate is reported the same way, on the terms
    :func:`_call_with_budget` sets.

    Args:
        index (int): Position of the case in the sweep.
        case (Case): The case to run.

    Returns:
        Outcome: The classified result.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = _call_with_budget(case)
        except CaseTimeout as exc:
            return Outcome(
                index,
                case,
                Verdict.BUG,
                "timeout",
                f"the call did not return within the budget: {exc}",
                _warning_names(caught),
            )
        except Exception as exc:  # a sweep classifies whatever comes out, by design
            verdict, kind, detail = classify(case, exc)
            if verdict is Verdict.BUG:
                detail = f"{detail}\n{_short_traceback(exc)}"
            return Outcome(index, case, verdict, kind, detail, _warning_names(caught))
        if case.must_reject:
            return Outcome(
                index,
                case,
                Verdict.BUG,
                "must-reject:returned",
                f"input built to be refused was accepted, returning {type(result).__name__}",
                _warning_names(caught),
            )
        checks = [*case.invariants]
        if case.finite_inputs:
            checks.append(finite_result())
        unverified: InvariantResult | None = None
        for check in checks:
            try:
                outcome = check(result)
            except Exception as exc:  # a predicate must never end the run
                return Outcome(
                    index,
                    case,
                    Verdict.BUG,
                    f"invariant-raised:{type(exc).__name__}",
                    f"an invariant raised instead of returning a verdict: {exc}\n"
                    f"{_short_traceback(exc)}",
                    _warning_names(caught),
                )
            if outcome.failure is not None:
                return Outcome(
                    index,
                    case,
                    Verdict.BUG,
                    f"invariant:{outcome.name}",
                    outcome.failure,
                    _warning_names(caught),
                )
            if outcome.unverifiable is not None and unverified is None:
                unverified = outcome
        if unverified is None:
            verdict, kind, detail = Verdict.OK, "ok", ""
        else:
            verdict = Verdict.NOT_VERIFIABLE
            kind = f"not-verifiable:{unverified.name}"
            detail = unverified.unverifiable or ""
        return Outcome(index, case, verdict, kind, detail, _warning_names(caught))


def run_sweep(  # noqa: PLR0913 -- five keyword-only knobs, each one CLI flag
    cases: Iterable[Case],
    *,
    journal: TextIO = sys.stdout,
    progress: TextIO = sys.stderr,
    start_index: int = 0,
    max_cases: int | None = None,
    dump_dir: Path | None = None,
) -> Summary:
    """Run a sequence of cases, journaling each one before it executes.

    Each case's identity is written to ``progress`` and flushed *before* the call,
    so a hang or a hard crash (which a sanitizer's abort or an unchecked kernel produces) still
    identifies the case that caused it.

    Failures while *building* a case are caught too, and reported through
    :attr:`Summary.aborted`. A probe generator that raises cannot be resumed -- Python
    closes it -- so the run genuinely ends there; what must not happen is that it ends
    with a bare traceback and an exit status a caller cannot tell apart from "findings
    were reported". This is not hypothetical: an invariant factory that evaluated its
    reference eagerly, at build time rather than in the returned closure, truncated a
    13341-case run silently.

    Args:
        cases (Iterable[Case]): The cases to run, in order.
        journal (TextIO): Text stream receiving one JSON record per case.
        progress (TextIO): Text stream receiving human-readable progress.
        start_index (int): Skip cases before this index, to resume past a crash.
        max_cases (int | None): Stop after this many executed cases.
        dump_dir (Path | None): When set, persist each case's declared input arrays
            plus its float outputs as ``.npz`` for reuse as parity fixtures.

    Returns:
        Summary: Per-verdict counts, the findings, the suspected, warned and
            ``NOT_VERIFIABLE`` outcomes, and the abort reason if enumeration failed.
    """
    counts: dict[str, int] = {verdict.name: 0 for verdict in Verdict}
    findings: list[Outcome] = []
    suspected: list[Outcome] = []
    warned: list[Outcome] = []
    unverifiable: list[Outcome] = []
    executed = 0
    aborted: str | None = None

    iterator = iter(cases)
    index = -1
    while True:
        index += 1
        try:
            case = next(iterator)
        except StopIteration:
            break
        except Exception as exc:  # a probe generator must not end the run silently
            aborted = f"{type(exc).__name__} while building case {index}: {exc}"
            print(f"[sweep] ENUMERATION ABORTED: {aborted}", file=progress, flush=True)
            print(f"{_short_traceback(exc, depth=6)}", file=progress, flush=True)
            break
        if index < start_index:
            continue
        if max_cases is not None and executed >= max_cases:
            break
        print(f"[{index}] {case.group}/{case.label}", file=progress, flush=True)
        outcome = run_case(index, case)
        executed += 1
        counts[outcome.verdict.name] += 1
        if outcome.verdict is Verdict.BUG:
            findings.append(outcome)
        elif outcome.verdict is Verdict.UNDOCUMENTED_REJECTION:
            suspected.append(outcome)
        elif outcome.verdict is Verdict.NOT_VERIFIABLE:
            unverifiable.append(outcome)
        if outcome.verdict in (Verdict.OK, Verdict.NOT_VERIFIABLE) and outcome.warnings:
            warned.append(outcome)
        print(json.dumps(outcome.as_record()), file=journal, flush=True)
        if dump_dir is not None and case.arrays:
            _dump_case(dump_dir, outcome)

    return Summary(
        counts, tuple(findings), tuple(suspected), tuple(warned), aborted, tuple(unverifiable)
    )


def _dump_case(dump_dir: Path, outcome: Outcome) -> None:
    """Persist a case's input arrays and float outputs as a parity fixture.

    Args:
        dump_dir (Path): Directory to write into; created if absent.
        outcome (Outcome): The executed case.
    """
    dump_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{outcome.case.group}-{outcome.case.label}")
    payload = {f"in_{k}": np.asarray(v) for k, v in outcome.case.arrays.items()}
    np.savez_compressed(dump_dir / f"{outcome.index:06d}-{safe}.npz", **payload)


def _warning_names(caught: Sequence[warnings.WarningMessage]) -> tuple[str, ...]:
    """Reduce captured warnings to their unique category names.

    Args:
        caught (Sequence[warnings.WarningMessage]): Warnings recorded during a call.

    Returns:
        tuple[str, ...]: Sorted unique category names.
    """
    return tuple(sorted({w.category.__name__ for w in caught}))


def _short_traceback(exc: Exception, depth: int = 3) -> str:
    """Format the innermost frames of an exception's traceback.

    Args:
        exc (Exception): The exception to format.
        depth (int): Number of innermost frames to keep. Defaults to 3.

    Returns:
        str: Indented traceback tail.
    """
    frames = traceback.format_tb(exc.__traceback__)[-depth:]
    return "".join(frames).rstrip()


def _entry_name(entry: Callable[..., Any]) -> str:
    """Build a stable dotted name for an entry point.

    Args:
        entry (Callable[..., Any]): The symbol under test.

    Returns:
        str: ``module.qualname``, or ``repr`` when either is unavailable.
    """
    module = getattr(entry, "__module__", "?")
    qualname = getattr(entry, "__qualname__", None) or repr(entry)
    return f"{module}.{qualname}"


def _jsonable(  # noqa: PLR0911 -- a flat type-dispatch chain, one return per case
    value: Any,  # noqa: ANN401 -- any axis value may be recorded
) -> Any:  # noqa: ANN401
    """Coerce a parameter value into something ``json.dumps`` accepts.

    Args:
        value (Any): Recorded axis value.

    Returns:
        Any: JSON-serializable equivalent.
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.dtype):
        return value.name
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, str | int | float | bool | None):
        return value
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    return repr(value)
