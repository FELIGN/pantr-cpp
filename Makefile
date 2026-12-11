.PHONY: help ext stubs stubs-check cpp cpp-clang clang-format-check msvc-macro-check test doctest coverage clean install ruff-lint ruff-format ruff-format-check type-check import-lint dependency-check pre-pull-request docs

help:
	@echo "Commands:"
	@echo "  ext       : build the compiled extension modules and install them into src/pantr."
	@echo "  stubs     : regenerate the committed type stubs of the extension modules."
	@echo "  stubs-check: fail when the committed stubs differ from the current build's."
	@echo "  cpp       : build and run the C++ test suite (gcc-release preset)."
	@echo "  cpp-clang : compile the C++ test suite with Clang, warnings as errors (clang-release preset)."
	@echo "  clang-format-check: check the C++ sources' formatting with the pinned clang-format."
	@echo "  msvc-macro-check: no C++ name that the Windows SDK headers define as a macro (near, far, min, max)."
	@echo "  test      : run the test suite."
	@echo "  doctest   : run the docstring examples in src/pantr."
	@echo "  coverage  : generate a coverage report."
	@echo "  clean     : remove build artifacts."
	@echo "  install   : install project with dev extras."
	@echo "  ruff-lint : run Ruff linter."
	@echo "  ruff-format : check Ruff formatting changing files."
	@echo "  ruff-format-check : check Ruff formatting without changing files."
	@echo "  type-check: run mypy static type checker."
	@echo "  import-lint: check import boundaries (core must not import pantr.mpi)."
	@echo "  dependency-check: no numba or threadpoolctl; scipy only in its boundary modules."
	@echo "  docs      : build the documentation."
	@echo "  pre-pull-request: check the C++ formatting and Windows macro names, compile the C++ suite with Clang, build the extension, check its stubs, build and run the C++ suite with GCC, then lint, format, format check, type check, import lint, tests, coverage, and docs."

# Build the compiled extension and install it into src/pantr, where pytest.ini's `pythonpath = src`
# finds it: no editable install, so every worktree runs its own build (design/packaging.md). The
# defaults build what a wheel ships (stable ABI, every ISA rung), plus the test-only modules.
# Modules of a previous build are removed first: Python prefers a version-specific suffix over
# `.abi3`, so a leftover module would shadow the new one. The installed modules are then touched:
# install keeps the build's timestamps, and a source edit that changed no object (a comment, a
# header nothing includes) must still clear the test session's staleness check (tests/conftest.py).
EXT_BUILD_DIR ?= build/dev
EXT_STABLE_ABI ?= ON
EXT_MULTI_ISA ?= ON
EXT_CMAKE_ARGS ?=
ext:
	cmake -S . -B $(EXT_BUILD_DIR) -G Ninja -DCMAKE_BUILD_TYPE=Release \
	  -DPython_EXECUTABLE="$$(python -c 'import sys; print(sys.executable)')" \
	  -DFETCHCONTENT_BASE_DIR="$(CURDIR)/build/_deps" \
	  -DPANTR_BUILD_PYTHON=ON -DPANTR_BUILD_TESTS=OFF -DPANTR_INSTALL=OFF \
	  -DPANTR_NATIVE_ARCH=OFF -DPANTR_STABLE_ABI=$(EXT_STABLE_ABI) \
	  -DPANTR_MULTI_ISA=$(EXT_MULTI_ISA) -DPANTR_BUILD_PYTHON_TEST_MODULES=ON $(EXT_CMAKE_ARGS)
	cmake --build $(EXT_BUILD_DIR)
	find src/pantr -maxdepth 1 -name '_pantr*.so' -delete
	cmake --install $(EXT_BUILD_DIR) --component python --prefix "$(CURDIR)/src"
	cmake --install $(EXT_BUILD_DIR) --component testing --prefix "$(CURDIR)/src"
	find src -maxdepth 2 -path 'src/pantr_mpi/*' -name '_pantr_mpi*.so' -delete
	cmake --install $(EXT_BUILD_DIR) --component mpi --prefix "$(CURDIR)/src"
	find src/pantr -maxdepth 1 -name '_pantr*.so' -exec touch {} +

# Regenerate the stubs mypy reads (committed; the CI tests job fails when they differ from the
# build's). Needs a current `make ext`. `_pantr` is a module with a submodule, so its stub is a
# package directory (src/pantr/_pantr/__init__.pyi); the compiled module still wins at import, as
# a directory without __init__.py is only a namespace candidate. PANTR_ISA=generic: importing pantr
# must load the same rung stubgen reads, or the rung's classes register twice.
STUBGEN = PANTR_ISA=generic PYTHONPATH="$(CURDIR)/src" python -W error -m nanobind.stubgen -q -P \
  --exclude-values -p tools/stubgen_patterns.txt
stubs:
	$(STUBGEN) -r -m pantr._pantr -O src/pantr
	$(STUBGEN) -m pantr._pantr_cpu -o src/pantr/_pantr_cpu.pyi
	ruff check --fix-only -q src/pantr/_pantr src/pantr/_pantr_cpu.pyi
	ruff format -q src/pantr/_pantr src/pantr/_pantr_cpu.pyi

# Regenerate the stubs and fail if that changed the committed ones (a binding changed without
# `make stubs`).
STUB_PATHS = src/pantr/_pantr src/pantr/_pantr_cpu.pyi
stubs-check: stubs
	git diff --exit-code -- $(STUB_PATHS)
	test -z "$$(git ls-files --others --exclude-standard -- $(STUB_PATHS))"

# Extra configure arguments for the C++ presets of `cpp` and `cpp-clang`, e.g. the
# FETCHCONTENT_SOURCE_DIR_* of another checkout's fetched dependencies in a worktree (CLAUDE.md).
CPP_CMAKE_ARGS ?=

# Configure preset $(1) with PANTR_WARNINGS_AS_ERRORS=ON and the extra arguments $(2), then check
# the cache holds it. The preset sets it and the configure passes it again, but when the compiler
# differs from the cached one (even a symlink to the same binary) CMake deletes the cache and
# re-runs without the command-line definitions or the preset's variables, which can leave it OFF
# (#24). The compiler then matches the cache, so one more configure applies both; the gate fails
# only if the flag is still OFF after it.
werror-cached = grep -q '^PANTR_WARNINGS_AS_ERRORS:BOOL=ON$$' build/$(1)/CMakeCache.txt
define configure-werror
cmake --preset $(1) $(2) -DPANTR_WARNINGS_AS_ERRORS=ON $(CPP_CMAKE_ARGS)
@$(call werror-cached,$(1)) || { \
  echo "$@: the configure reset build/$(1)/CMakeCache.txt and left PANTR_WARNINGS_AS_ERRORS OFF;"; \
  echo "configuring once more with it."; \
  cmake --preset $(1) $(2) -DPANTR_WARNINGS_AS_ERRORS=ON $(CPP_CMAKE_ARGS); }
@$(call werror-cached,$(1)) || { \
  echo "$@: build/$(1)/CMakeCache.txt still does not hold PANTR_WARNINGS_AS_ERRORS=ON:"; \
  grep '^PANTR_WARNINGS_AS_ERRORS:' build/$(1)/CMakeCache.txt; \
  exit 1; }
endef

# The C++ suite under the release preset (the sanitizer presets: CLAUDE.md).
cpp:
	$(call configure-werror,gcc-release,)
	cmake --build --preset gcc-release
	ctest --preset gcc-release

# The C++ suite compiled with Clang under warnings as errors, as CI's baseline-ISA clang leg builds
# it, so a warning only Clang emits (-Wdouble-promotion, say) fails here rather than in CI. CI's
# x86-64-v3 and scalar clang legs, which compile the other SIMD paths, are not reproduced. Compiling
# is what catches the warnings, so the tests are not run. CLANG_CXX names the compiler, and one
# whose major version is not CI's is refused, since another major emits other warnings. CI's major
# is read from the case label that picks the compiler of the clang leg of ci.yaml's cpp job.
CLANG_CXX ?= clang++
# In a variable of its own: the `)` of the case label would close a $(shell ...) written inline.
CLANG_LEG_SED := s/^ *clang-\([0-9][0-9]*\)) preset=clang-release;.*/\1/p
CLANG_MAJOR := $(shell sed -n '$(CLANG_LEG_SED)' .github/workflows/ci.yaml)
cpp-clang:
	@[ "$(words $(CLANG_MAJOR))" = 1 ] || { \
	  echo "cpp-clang: expected one 'clang-<major>) preset=clang-release' line in"; \
	  echo ".github/workflows/ci.yaml to read CI's Clang major from; found [$(CLANG_MAJOR)]."; \
	  exit 1; }
	@command -v $(CLANG_CXX) >/dev/null 2>&1 || { \
	  echo "cpp-clang: no $(CLANG_CXX) on PATH. The gate compiles the C++ tests with Clang, as CI does."; \
	  echo "Install Clang $(CLANG_MAJOR) (conda install -c conda-forge clangxx=$(CLANG_MAJOR), or the"; \
	  echo "system packages), or name the compiler: make pre-pull-request CLANG_CXX=clang++-$(CLANG_MAJOR)."; \
	  exit 1; }
	@$(CLANG_CXX) --version | head -n 1
	@major="$$($(CLANG_CXX) --version | sed -n 's/.*clang version \([0-9][0-9]*\).*/\1/p' | head -n 1)"; \
	[ "$$major" = "$(CLANG_MAJOR)" ] || { \
	  echo "cpp-clang: $(CLANG_CXX) is $${major:+Clang }$${major:-not a Clang this gate can read}, but CI builds with Clang $(CLANG_MAJOR)."; \
	  echo "Name a Clang $(CLANG_MAJOR): make pre-pull-request CLANG_CXX=clang++-$(CLANG_MAJOR)."; \
	  exit 1; }
	$(call configure-werror,clang-release,-DCMAKE_CXX_COMPILER=$(CLANG_CXX))
	cmake --build --preset clang-release

# The formatting check, which CI's lint job runs too: these patterns are the one list of the C++
# files checked, and the clang-format the dev extra pins (pyproject.toml) is the one checked with,
# since its output differs between versions. Another version refuses rather than checks.
# CLANG_FORMAT names the binary, e.g. one installed into a virtual environment.
CLANG_FORMAT ?= clang-format
CLANG_FORMAT_PATTERNS = 'include/*.h' 'include/*.hpp' 'cpp/*.h' 'cpp/*.hpp' 'cpp/*.cpp' \
  'bindings/*.h' 'bindings/*.hpp' 'bindings/*.cpp' 'providers/*.h' 'providers/*.hpp' \
  'providers/*.cpp'
clang-format-check:
	@pin="$$(python tools/requirements.py dev | sed -n 's/^clang-format==//p')"; \
	[ -n "$$pin" ] || { \
	  echo "clang-format-check: the dev extra (pyproject.toml) pins no clang-format==<version>."; \
	  exit 1; }; \
	got="$$($(CLANG_FORMAT) --version 2>/dev/null)"; \
	if ! printf '%s\n' "$$got" | grep -Eq "version $$pin([^0-9.]|$$)"; then \
	  echo "clang-format-check: '$(CLANG_FORMAT)' is \"$${got:-not found}\", but CI checks with clang-format==$$pin."; \
	  echo "Get that version into a virtual environment and point the gate at it:"; \
	  echo "  python -m venv <dir> && <dir>/bin/pip install clang-format==$$pin"; \
	  echo "  make pre-pull-request CLANG_FORMAT=<dir>/bin/clang-format"; \
	  echo "(or pip install clang-format==$$pin into this environment, ahead of any system one on PATH)."; \
	  exit 1; \
	fi
	git ls-files -- $(CLANG_FORMAT_PATTERNS) | xargs $(CLANG_FORMAT) --dry-run --Werror

# Only CI's MSVC jobs (msvc-cpp, msvc-ext) compile with the Windows SDK headers, whose macros
# `near`, `far`, `min` and `max` break code GCC and Clang accept; this finds them before the push
# (tools/check_msvc_macros.py, over the files of CLANG_FORMAT_PATTERNS).
msvc-macro-check:
	python tools/check_msvc_macros.py $(CLANG_FORMAT_PATTERNS)

# Run the test suite. PYTEST_WORKERS defaults to 8, not auto:
# pytest-xdist sizes `auto` from os.cpu_count(), which ignores the process affinity mask,
# so on a shared many-core machine it starts far more workers than the CPUs allowed. CI
# runners are sized for their job, so CI passes PYTEST_WORKERS=auto explicitly.
PYTEST_WORKERS ?= 8
# The extension loads the highest ISA rung the CPU supports, so a second pass pins the
# generic rung (no FMA): a result that depends on the rung otherwise shows only in CI's wheels.
test:
	pytest -n $(PYTEST_WORKERS)
	PANTR_ISA=generic pytest -n $(PYTEST_WORKERS)

# Run the docstring examples shipped in the package sources. Kept out of `test`
# because `testpaths = tests` in pytest.ini deliberately excludes src/, and a plain
# `pytest` run should stay the fast inner loop. No coverage and no xdist: the set is
# small, and worker startup would dominate.
doctest:
	pytest --doctest-modules src/pantr

# Generate an XML coverage report. The data file is coverage's default, `.coverage` in this tree
# (ignored by git, removed by `clean`): a shared path would merge the data of two trees'
# runs that overlap. coverage.py reads only `.coveragerc`, `setup.cfg`, `tox.ini` and
# `pyproject.toml` on its own, so `--cov-config` names `coverage.toml`, which holds the
# threshold and branch measurement.
coverage:
	pytest -m "not slow" --cov=src/pantr --cov-config=coverage.toml --cov-report=term-missing --cov-report=xml

# Remove build artifacts
clean:
	rm -rf .pytest_cache .coverage coverage.xml htmlcov/

# Install the development dependencies (every extra and the build requirements, not pantr itself:
# there is no editable install, design/packaging.md), then build the extension into src/pantr
install:
	python -m pip install --upgrade pip
	python tools/requirements.py dev build | python -m pip install -r /dev/stdin
	$(MAKE) ext

# Ruff linting
ruff-lint:
	ruff check .

# Ruff formatting check (changes performed)
ruff-format:
	ruff format .

# Ruff formatting check (no changes written)
ruff-format-check:
	ruff format --check .

# Static type checking
type-check:
	mypy --config-file mypy.ini src tests

# Import boundary checks: serial core must not import pantr.mpi.
# PYTHONPATH pins the analysis to this checkout's source: import-linter resolves `pantr`
# through sys.path, so without it the contract is checked against whatever the editable
# install points at, which in a git worktree is a different tree entirely. The path is
# absolute because a relative one resolves against whatever working directory the command
# is given (`conda run` may give another checkout's), and `tests._tree_env` first proves
# that `pantr` resolves to this tree.
import-lint:
	PYTHONPATH="$(CURDIR)/src" python -m tests._tree_env
	PYTHONPATH="$(CURDIR)/src" lint-imports

# Retired dependencies (numba, threadpoolctl) stay out of every manifest and module, and scipy is
# imported only where a public function returns a scipy object (tools/check_dependencies.py).
dependency-check:
	python tools/check_dependencies.py

# Build documentation
docs:
	$(MAKE) -C docs html SPHINXOPTS="$(SPHINXOPTS)"

# Aggregate target to run all checks before creating a pull request
pre-pull-request: clang-format-check msvc-macro-check cpp-clang ext stubs-check cpp ruff-lint ruff-format ruff-format-check type-check import-lint dependency-check test doctest coverage docs
