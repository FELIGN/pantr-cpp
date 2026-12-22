# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Non-negotiable rules

- **Never run `git push` without first running the full check suite** (ruff, ruff format, mypy, import-lint, pytest, docs build). This applies every time — new PRs, review fixes, hotfixes, everything. `make pre-pull-request` runs all of it; the individual commands are in the Commands section below.
- **Run every check on the whole repo, not on single files.** Checking one file while skipping a repo-wide check has let real failures through.
- Always run commands in the `pantr-cpp` conda environment, as `conda run -n pantr-cpp <command>`. Do not use `conda activate` — shell state does not persist between tool calls, so an `activate` in one call is gone by the next. Add `--no-capture-output` for anything long or interactive: by default `conda run` holds stdout until the process exits and does not pass stdin, so a slow command looks hung and a heredoc reaches it empty. Not the `pantr` environment: its editable install belongs to the FELIGN/pantr checkout, so `import pantr` there loads a different tree without any error.
- Always use git worktrees for implementing changes (via the `EnterWorktree` tool or `git worktree add`). `pytest.ini` sets `pythonpath = src`, so tests import the worktree's own source without a per-worktree reinstall.

## Commands

All of these assume the `pantr-cpp` env, i.e. prefix with `conda run -n pantr-cpp`.

```bash
make ext                                                    # build the extension into src/pantr (needed before any pytest)
make stubs                                                  # regenerate the committed extension stubs after a binding change
make pre-pull-request                                       # the full check suite CI runs
pytest                                                      # run tests (no coverage)
make doctest                                                # run the docstring examples under src/pantr
pytest tests/test_basis.py::test_name -v                    # single test
pytest tests/ -k "keyword" -v                               # filtered tests
pytest -m "not slow"                                        # skip the slow-marked tests
pytest --cov=src/pantr --cov-report=xml                     # coverage
ruff check .                                                # lint
ruff format .                                               # format
mypy --config-file mypy.ini src tests                       # type check
make import-lint                                            # import boundaries (core must not import pantr.mpi)
make dependency-check                                       # no numba/threadpoolctl; scipy only in its boundary modules
make docs SPHINXOPTS="-W --keep-going -j 8"                 # docs build (CI passes -j auto; locally auto reads the machine's CPU count, not the affinity mask)
make install                                                # dev env: every extra + build tools, then make ext (no editable install)
pip install "pantr[mpi]"                                    # opt in to MPI (pantr.mpi + mpi4py)
PANTR_RUN_MPI=1 mpiexec -n 2 python -m pytest tests/mpi/    # MPI smoke tests (needs mpi4py + MPI launcher)
python tools/ac1_ledger.py main..HEAD                       # changed test assertions, for a stage's AC1 ledger
```

The C++ library (`include/pantr`, tests in `cpp/tests`) builds with CMake presets
(`CMakePresets.json`: `gcc-release`, `clang-release`, `gcc-scalar`, `{gcc,clang}-asan-ubsan`,
`{gcc,clang}-tsan`), each in `build/<preset>`:

```bash
cmake --preset gcc-release && cmake --build --preset gcc-release && ctest --preset gcc-release
```

> The presets share fetched dependency sources in `build/_deps`, so configure one preset at a time.
> `make ext` (build dir `build/dev`) builds what a wheel ships: abi3 modules for every ISA rung,
> plus the test-only twin modules. `PANTR_ISA=generic|v3|v4` picks one rung and raises if it is
> missing. Importing two rungs in one process registers their classes twice: test a rung in a
> subprocess. A source edit after the last `make ext` stops the test session at start (conftest).
> The `pantr-cpp` env's Clang has no sanitizer runtime (conda's `compiler-rt` is not installed), so
> the `clang-asan-ubsan` and `clang-tsan` presets fail to link locally; the GCC ones work.

> `tests/mpi/` holds real-MPI smoke tests; they are **skipped** unless `PANTR_RUN_MPI` is set
> (and run under `mpiexec`). The default `pytest` run collects and skips them. CI runs them in a
> dedicated `mpi` job (installs OpenMPI, builds `mpi4py` from source, `mpiexec -n {2,3}`), and the
> Linux `pantr-mpi` wheel jobs run them under the MPICH wheel's `mpiexec -n 2` against the installed
> wheels, failing on any skip (`tools/wheel_test.py --mpiexec`).
> The level MPI provides is fixed when `mpi4py.MPI` is first imported, so a test cannot choose
> it: `MPI4PY_RC_THREAD_LEVEL=serialized` in the launching environment gives `SERIALIZED`, where
> the table's collectives take their nonblocking path (the CI job runs `tests/mpi/` both ways).
> Under Intel MPI, a rank ended by the tests' `faulthandler` watchdog prints no traceback; only
> `BAD TERMINATION` and the 60 s wall time show it was a hang.

> Coverage is **opt-in**: `pytest.ini`'s `addopts` is only `--strict-config --strict-markers`, so a
> plain `pytest` run carries no coverage overhead and `--no-cov` is unnecessary. The `coverage.toml`
> threshold (`fail_under = 85`, branch coverage) applies only with `--cov-config=coverage.toml`:
> coverage.py does not read that file on its own. The `coverage` make target passes it, and the CI
> `tests` job runs that target.

> **A test against an older commit** (to see it fail before a fix) runs in a worktree of that
> commit with its own `make ext`. Do not point another tree's pytest at it: `pytest.ini`'s
> `pythonpath = src` wins over `PYTHONPATH`, and the conftest refuses an extension older than its
> headers. Reuse this checkout's fetched dependencies rather than copying `build/_deps` (a copied
> `*-subbuild` breaks configure): `make ext EXT_CMAKE_ARGS="-DFETCHCONTENT_FULLY_DISCONNECTED=ON
> -DFETCHCONTENT_SOURCE_DIR_PANTR_<NAME>=<this checkout>/build/_deps/pantr_<name>-src ..."` for
> each of `boost_config`, `boost_multiprecision`, `eigen`, `mdspan`, `spectra`. Those are what
> `make ext` needs. The C++ test presets also need `doctest`, which `build/_deps` need not hold
> (only a test preset fetches it), so configure them without `FETCHCONTENT_FULLY_DISCONNECTED` and
> let it fetch. An `ON` once passed there stays in that preset's CMake cache, and leaving the option
> out does not clear it: pass `-DFETCHCONTENT_FULLY_DISCONNECTED=OFF` in `CPP_CMAKE_ARGS`. This
> checkout's own extension is whatever its last `make ext` built, not
> necessarily `main`: to learn what `main` does, build a worktree of `main` the same way.
> The stale-source check reads mtimes, not content: a comment-only header edit, or a `git
> checkout` that restores a header in such a worktree, stops the next pytest until `make ext`.

> **A GIL estimate counts the kernel's work, not its output.** `ReleaseIfLong` reads the `*_ops`
> estimate in `bindings/src`; one counting output scalars (as degree elevation's once did) holds
> the GIL through a kernel whose work grows faster than its output (elevation's, by
> `O(p^2 log p)` blends per new control point). A long case in `tests/test_gil_release.py` at a
> high degree, seen failing first, is what catches it.

> **A test filter that matches nothing passes.** doctest's `-tc` splits its argument on commas, so
> a test name containing one selects nothing; `ctest -R` is a case-sensitive regex (`-R thb` skips
> the `THBSplineSpace:` tests). Check the reported test count, not just the exit status.

> **The shared C++ test nets cannot exercise round-off.** `values()` in
> `cpp/tests/bspline_test_support.hpp` returns multiples of 1/64, so with dyadic knots an
> insertion or removal is exact and a test of a round-off floor passes before the fix as after
> it. Scale the net (by 1/3, say) or use a non-dyadic knot, and see the test fail first.

## Local green is not CI green

The local suite passing is necessary but not sufficient. Known traps:

- **`make pre-pull-request` runs CI's clang-format check and compiles the C++ tests with Clang,
  but only CI builds with MSVC and with Clang at the x86-64-v3 and scalar ISA settings.** `make
  clang-format-check`, which CI's lint job runs too, checks the files of the `Makefile`'s
  `CLANG_FORMAT_PATTERNS` (the one list; `make msvc-macro-check` reads it as well) with the
  `clang-format` the `dev` extra pins (`pyproject.toml`), and refuses any other version, since the
  output differs by major version. An env built before that pin resolves `clang-format` to
  whatever system one is on `PATH`: rerun `make install`, or install the pinned one into a venv and
  pass `CLANG_FORMAT=<venv>/bin/clang-format`. `make cpp-clang` refuses a `CLANG_CXX` (default
  `clang++`) whose major version is not the one of CI's clang leg, read from `ci.yaml`, configures
  `clang-release` with `-DPANTR_WARNINGS_AS_ERRORS=ON` and builds without running the tests; `make
  cpp` configures `gcc-release` the same way. Both then check the cache holds the flag, and
  configure once more where a change of compiler reset it (the `Makefile` says why). In a
  worktree, `CPP_CMAKE_ARGS` passes the `FETCHCONTENT_SOURCE_DIR_*` of the paragraph on older
  commits above to both C++ presets.
- **mypy runs on a Python matrix (3.12, 3.13, 3.14)** while the installed *numpy stub* version is
  whatever is local. Be defensive with numpy typing: never a bare `np.ndarray`, and wrap the result
  of `np.einsum` / `np.tensordot` with `np.asarray(..., dtype=np.float64)` where the dtype matters —
  those return `Any` in some stub versions and the annotation silently degrades.
- **Local numpy *behavior* also differs from the CI matrix, not just the stubs.** Anything IEEE 754
  leaves unspecified can differ by numpy version, and the test matrix will find it. Measured:
  `np.minimum(-0.0, 0.0)` returns `-0.0` on numpy 2.4.6 but `+0.0` on the 3.14 job, so a test
  asserting the sign of a min/max tie passes locally and fails there. Never assert that sign — and
  note the tie cannot be forced, since `-0.0` and `+0.0` always compare equal. To exercise a
  signed-zero path deterministically, give *both* operands the same `-0.0`: the minimum of two
  equal values is that value on any implementation.
- **`fail-fast` makes one failing matrix leg look like three.** When a leg genuinely fails, its
  siblings are canceled, and `gh pr checks` prints cancellations as `fail` too. Before concluding
  there are N defects, check each job's steps
  (`gh api repos/FELIGN/pantr/actions/jobs/<id> --jq '.steps[]'`) and find the one that actually
  failed. This is a different trap from the `cancel-in-progress` one below, which comes from
  pushing twice.
- **The CI test job is headless.** pyvista/VTK tests must never call `.show()` or `pantr.viz.plot()`
  (`src/pantr/viz/_scene.py:292`) — they force a render and segfault without a display. Build the
  scene with `Scene.to_plotter()` (`src/pantr/viz/_scene.py:187`) instead. One segfault takes
  down the whole run, coverage included.
- **The `msvc-cpp` job compiles the C++ tests against the Windows SDK headers**, where `near` and
  `far` are empty macros: a variable of that name compiles locally and fails there (PR #36). `min` and
  `max` are macros too unless `NOMINMAX` is defined; pantr's own `windows.h` include
  (`include/pantr/parallel/affinity.hpp`) defines it only around itself, and a consumer may include
  `windows.h` first without it, so spell `(std::max)(a, b)` in headers. `make msvc-macro-check`
  (in the gate and CI's lint job) finds both before the push.
- **A missing optional dependency skips tests silently.** If `pyvista` or `mpi4py` is absent
  locally, the tests that need them skip without complaint — install them before trusting a local
  green.
- **`pythonpath = src` covers pytest only.** Anything that imports `pantr` outside the pytest
  process — `lint-imports`, a test that spawns a subprocess — resolves the *installed* package
  instead. Two consequences: those commands need `PYTHONPATH=src` to see the current worktree, and a
  stale editable install (one pointing at a deleted worktree) makes them fail with
  `ModuleNotFoundError` while the rest of the suite passes. Repair it with `pip uninstall pantr`:
  the C++ port has no editable install to point anywhere else.
- **The local suite cannot see a result that depends on the BLAS implementation.** macOS
  links numpy against Accelerate while CI runs OpenBLAS, so any quantity round-off
  dominates can differ between them by orders of magnitude. Measured here: the relative
  error of one degree-13 matrix inverse was `9.56` locally and `0.0335` on CI, and the
  local sequence was not even monotone in degree, which is the giveaway that the number is
  noise rather than error. A threshold fitted to a measurement taken on one machine is not
  a threshold. Derive the bound from exact arithmetic (conditioning, epsilon, degree) and
  it transfers; measure it and CI will disagree with you.
- **`PYTHONPATH=src` relative is not safe under `conda run`.** It resolves against the
  working directory `conda run` gives the process, which can be the main checkout rather
  than your worktree, so the command silently exercises the *installed* package instead of
  the branch — seen as 21 phantom failures against code that was already fixed. Use
  `PYTHONPATH="$(pwd)/src"`. Plain `pytest` is unaffected, since `pytest.ini`'s
  `pythonpath = src` resolves against the rootdir.
- **`python -I` ignores `PYTHONPATH`.** Isolated mode drops every `PYTHON*` variable, so a probe
  run with it imports whatever `pantr` the environment resolves, not the worktree's, and gives
  no error. Run probes without `-I`, and assert `pantr.__file__` points into your worktree.
- **Launch ad-hoc MPI scripts as `mpiexec -n N python -m mpi4py script.py`.** With a plain
  `python script.py`, an exception on one rank ends that rank only, and the others wait in their
  next collective for good; seen with Intel MPI. `-m mpi4py` aborts every rank on an unhandled
  exception. `benchmarks/compare.py` launches this way.
- **The GIL timing tests (`tests/test_gil_release.py`) can fail on a loaded host.** They measure
  how long a ticker thread is blocked, so a busy machine can starve the ticker or the call. Before
  reading a failure there as a regression, wait for the host to quiet down and rerun the file
  alone.
- **A failed build can leave the previous binary in place.** `make ext` removes the installed
  modules under `src/pantr` while it rebuilds them, so a pytest run started meanwhile in the same
  tree imports a half-installed package; and a C++ test binary whose rebuild fails (a mutant that
  breaks `-Werror`, say) is still on disk from the last good build, so running it tests the old
  code. Run tests only after the build has exited 0, and check that exit status before reading a
  mutation result.
- **Nothing local lints a workflow's meaning.** pre-commit's `check-yaml` only parses the YAML; no
  local check reads the expressions, job keys or `run:` scripts under `.github/workflows/`. Lint a
  change there with actionlint: `pip install actionlint-py shellcheck-py` into a scratch venv and
  run it with that venv's `bin` first on `PATH`, so each `run:` script goes through shellcheck too.
- **CI is the finish line, not the push.** After creating a PR, watch it (`gh pr checks <n> --watch`)
  and do not report the work as done until every required check passes. Avoid pushing twice in quick
  succession: `ci.yaml` sets `cancel-in-progress: true`, so a second push cancels the first run's
  jobs and the canceled run reads as a failure. Confirm a job was *canceled* before reacting to it.

## Commit conventions

Use **conventional commits** with the format:

```
<type>(<scope>): <imperative summary>
```

- **Types**: `feat`, `fix`, `refactor`, `test`, `docs`, `style`, `perf`, `chore`
- **Scope**: the module or area affected (e.g., `bspline`, `basis`, `quad`, `docs`)
- First line: imperative mood, lowercase, no trailing period
- One logical change per commit — do not bundle unrelated changes
- Branch names follow the same convention: `<type>/<short-kebab-description>`

## Workflow

This repository has **no local skills of its own**. The development process comes from the shared
toolkit in `~/.claude` (agents, commands, and skills), and this file supplies the project-specific
facts that toolkit discovers — the check suite above, the layer architecture below, the conventions.
Do not reintroduce a repo-local workflow skill: it drifts from the shared one and then silently
contradicts it.

Pick the entry point by the shape of the work:

| Situation | Use |
|---|---|
| A feature from a loose idea | `/forge` — map, interview, architecture, plan, build, review, spec |
| An open GitHub issue | `/implement-ticket` |
| Several unblocked issues at once | `/run-wave` — clusters them by file footprint |
| Something is broken | Just say what broke; the `fix` skill fires on its own (reproduce, pin with a failing test *before* the fix, fix, record as a numbered `B` with its own commit) |
| Ready to commit | The `commit` skill — it discovers this project's toolchain from the `Makefile` and this file |
| Review before merging | `/light-review` by default; `/deep-review` when the change carries new numerical content or new public surface |
| Converged research code needs cleaning up | `/formalize` |
| Turning a finding into a ticket | The `file-bug` skill. **Never `gh issue create` by hand.** |

Specialist agents are dispatched by asking in plain language ("run the tolerance-hunter over this
file", "have a scout map the extraction layer"). The ones that come up most here: `engineer` for
judgment-heavy work, `implementer` for pinned execution, `scout` for a code map, `tolerance-hunter`
for any new tolerance, `test-writer` and `test-architect` for the suite, `verifier` for a claim that
one run or quote would settle.

One project-specific rule the shared toolkit cannot know: **a separate, not-yet-public downstream
consumer imports pantr *private* symbols** (kernels and helpers under a leading underscore). Before
deleting or reshaping any symbol, public or private, check that consumer's repository — pantr's
own CI cannot see breakage there.

## Architecture

**PaNTr** is a polynomial and NURBS toolkit for geometric modeling and numerical analysis (Python 3.12–3.14).

### Layers

**Layer 1 — Public Python API** (`pantr.basis`, `pantr.bspline`, `pantr.bezier`, `pantr.quad`, …):
- Python types and functions that keep the public names, signatures, defaults and docstrings; a
  public class holds its C++ value in `_h`.
- Normalizes arguments (dtype dispatch, `np.asarray`, contiguity, `out=`) and calls a private
  binding; the rules are in `design/python_wrappers.md`.

**Layer 2 — Bindings** (`bindings/src/*.cpp`, the private `pantr._pantr` submodules):
- Flat nanobind functions over already-normalized arguments, one per dtype; most release the GIL
  around work large enough to reach the pool (`ReleaseIfParallel`), and around a call that never
  reaches it only when its estimated work reaches `gil_release_min_ops` (`ReleaseIfLong`, both in
  `bindings/src/arrays.hpp`).

**Layer 3 — The C++ library** (`include/pantr`, header-only, `pantr::pantr`):
- Validates its inputs once, with the messages the suite matches; `detail` kernels behind it
  validate nothing, and their docstrings say so.
- Parallel loops run on pantr's own thread pool (`include/pantr/parallel/`, `design/threading.md`):
  capacity from the affinity mask, lowered by `PANTR_NUM_THREADS`; per-thread setting
  (`pantr.set_num_threads`).
- A 1D space's intervals, unique knots, extraction operators, open ends and Bezier-likeness read
  its stored knots exactly (`stored_knots_class_tol` in `include/pantr/bspline/knots.hpp`), as
  `evaluate` and `slice` do; the tolerance governs snapping, the domain test, the construction
  refusals and `num_basis`. An unsnapped space can therefore have sub-tolerance intervals.

### Optional MPI layer (`pantr.mpi`)

`pantr.mpi` hosts the optional MPI-parallel distribution code (and the dolfinx bridge). It is kept strictly separate from the serial core:

- **The serial core never imports `pantr.mpi`.** This is enforced by an import-linter contract (`make import-lint`, run in CI) and a grimp-based test. New core modules are covered automatically by the test.
- **MPI imports are lazy.** `import pantr.mpi` succeeds even without `mpi4py`; only `pantr.mpi.require_mpi()` imports it (raising a clear error if absent).
- **`mpi4py` is an opt-in dependency**, declared in the `mpi` extra. A plain `pip install pantr` is serial-only and MPI-free; `pip install "pantr[mpi]"` adds `mpi4py` (and needs an MPI library). The `dev` extra lists `mpi4py` itself rather than `pantr[mpi]` (whose `pantr-mpi` pin is on no index before a release; `make ext` builds the module in the tree), so contributor installs always get it and `pip install ".[dev]"` resolves.

Other private modules: `_ext.py` (loads the extension's ISA rung and refuses one built for another interface version), `_parallel.py` (thread control), `_basis_utils.py` (`out` validators), `_testing.py` (test helpers).

> **Only pytest refuses an extension older than its sources.** The import guard in `_ext.py`
> checks the interface version alone; the source-age check (`stale_sources`) runs in
> `tests/conftest.py`. A plain script or a `python -c` probe loads a stale extension without a
> word, so after pulling or switching branches, run `make ext` before probing.

### Input validation policy

- Values are validated once, in C++ (Layer 3). The Python wrapper keeps only what is Python's:
  `isinstance` checks, messages that spell a Python type or a NumPy dtype, and `out=` handling.
- `_basis_utils.py` provides the `out` validators (`_validate_out_array`,
  `_allocate_or_validate_out`) for the wrappers that take one.

### `out` parameter convention (NumPy style)

Public functions accept an optional `out` argument for the result array:

- If `out=None`, a fresh array with the correct shape and dtype is allocated.
- If `out` is provided, the wrapper validates its shape, dtype, and writability before use.
- Some functions expose multiple output arguments (e.g. `out_basis` + `out_first_basis` in `BsplineSpace1D.tabulate_basis()`).
- Kernels always receive a pre-validated, correctly shaped array — they write directly into it with no further checks.

### Performance notes

- Change-of-basis matrices and unique knots are cached to avoid recomputation across calls
- Kernels run on pantr's thread pool; chunking depends on the problem only, so results do not
  depend on the thread count

## Code conventions

- Strict mypy (`strict=True`); all public and private functions must be fully typed
- Ruff with Google-style docstrings, line length 100, target Python 3.12
- Warnings are treated as errors in pytest
- C++ hot loops: GCC 14 with `-ffp-contract=on` (the flag `pantr::pantr` sets) leaves a loop scalar when its contracted `fma` sits in a body that may throw, such as a `parallel_for` chunk lambda (`-fopt-info-vec-missed`: "statement can throw an exception: .FMA"). Put the loop in a `noexcept` function of its own, as `bezier/detail/kernels_1d.hpp` `lerp_rows` does.

## Documentation guidelines

All code must use **Google-style docstrings** (enforced by Ruff's `pydocstyle` rule set).

### What to document

| Symbol | Required |
|---|---|
| Module / package `__init__.py` | Yes — multi-line summary + bullet list of main exports |
| Class | Yes — summary + `Attributes:` for every instance variable |
| Public function / method | Yes — full `Args:`, `Returns:`, `Raises:` |
| Private function / method (`_foo`) | Yes — same as public; private doesn't mean undocumented |
| Property | Yes — one-line summary + `Returns:` with type and description |
| Class attribute annotation | Yes — inline docstring (`"""…"""` on the line below) or in class `Attributes:` |
| Type alias | Yes — one-line docstring describing the alias |
| C++ (`include/pantr`) | Yes — Google style in `///` comments; a `detail` kernel that validates nothing says so in a `Note:` |

### Required sections per symbol

**Modules** — opening summary paragraph; bullet list of key exports when helpful.

**Classes**:
```
"""Short summary.

Longer description if needed.

Attributes:
    attr_name (type): Description.
"""
```

**Functions / methods**:
```
"""Short summary (imperative mood, ≤ 1 line).

Optional extended description.

Args:
    param_name (type): Description. Defaults to X.

Returns:
    type: Description. Omit if return type is None.

Raises:
    ExceptionType: When/why it is raised.

Example:
    >>> call_example()
    expected_output
"""
```

**Properties** — include `Returns:` even though there are no `Args:`:
```python
@property
def foo(self) -> int:
    """Get the foo value.

    Returns:
        int: Description.
    """
```

### Layer-specific rules

- **Layer 1 (public API)**: Full docstrings with examples where useful. Docstring is the user-facing contract.
- **Layer 2 (bindings)**: a one-line docstring per binding (it becomes the stub's).
- **Layer 3 (C++)**: Full docstrings. A kernel that validates nothing includes a `Note:` section:

  ```
  Note:
      Inputs are assumed to be correct (no validation performed).
      For general use, call <validating counterpart> instead.
  ```

### Style rules

- First line: imperative mood, ≤ 100 characters, ending in a period (ruff's D415, under the Google
  convention, requires closing punctuation).
- Wrap long lines at 100 characters (matching `line-length` in `ruff.toml`).
- Use backticks for code references: `` `out` ``, `` `np.float64` ``, `` :class:`BsplineSpace1D` ``.
- Do not repeat the function signature in the docstring body.
- Type annotations in `Args:` / `Returns:` should match the function signature exactly.
