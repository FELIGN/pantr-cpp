# Contributing to PaNTr

Thanks for your interest in contributing to PaNTr. This guide covers the
development setup and the conventions the project follows.

## Development setup

PaNTr targets Python 3.12–3.14. Clone the repository, install the development
and optional-feature dependencies, and build the extension:

```bash
git clone https://github.com/FELIGN/pantr.git
cd pantr
make install          # the dev extra and the build tools, then make ext
pre-commit install
```

There is no editable install (`pip install -e .` is not supported): `make ext`
compiles the C++ extension into `src/pantr`, where `pytest.ini`'s
`pythonpath = src` finds it. It needs a C++20 compiler, CMake 3.28 or later and
Ninja. Run `make ext` again after changing anything under `include/`,
`bindings/` or `providers/`; the test session refuses a module older than those
sources.

The `dev` extra pulls in every optional feature (`mpi`, `metis`, `viz`, `docs`)
so the full test suite runs with nothing silently skipped. For `mpi` it lists
`mpi4py` itself: the `pantr-mpi` distribution of `pantr[mpi]` is built by
`make ext` in the tree, and no index holds it before a release is published.

`make install` is the supported route. A direct `pip install ".[dev]"` resolves
too, but it also compiles and installs a copy of pantr, which the tests do not
import (`pythonpath = src` puts the tree first) and which no later `make ext`
updates.

## Running the checks

All of the following must pass before a pull request is merged (CI enforces
them):

```bash
ruff check .                             # lint
ruff format --check .                    # formatting
mypy --config-file mypy.ini src tests    # static types (strict)
PYTHONPATH=src lint-imports              # import-boundary contracts
pytest                                   # tests
```

`make pre-pull-request` runs all of them in one go, plus the docs build.

Build the documentation the same way CI does:

```bash
make docs SPHINXOPTS="-W --keep-going -j auto"
```

> Coverage is opt-in: a plain `pytest` run carries none. To run the coverage gate
> locally: `make coverage`, which passes `--cov-config=coverage.toml` and so
> applies its threshold of 85% (coverage.py does not read that file on its own).

The optional MPI smoke tests under `tests/mpi/` are skipped unless
`PANTR_RUN_MPI` is set and run under a launcher:

```bash
PANTR_RUN_MPI=1 mpiexec -n 2 python -m pytest tests/mpi/
```

## Code conventions

- **Types**: strict mypy; all public and private functions must be fully typed.
- **Docstrings**: Google-style, enforced by Ruff's `pydocstyle` rules. Private
  functions are documented too, and so is the C++ (Google style in `///` comments).
- **Style**: Ruff, line length 100, target Python 3.12.
- **Layering**: the public Python API is a thin wrapper over private bindings of
  the C++ library, which validates its inputs once; see `design/python_wrappers.md`
  before adding code.

## Commits and branches

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <imperative summary>
```

- **Types**: `feat`, `fix`, `refactor`, `test`, `docs`, `style`, `perf`, `chore`.
- **Scope**: the affected module (e.g. `bspline`, `bezier`, `grid`, `docs`).
- One logical change per commit; branch names follow the same convention
  (`<type>/<short-kebab-description>`).

Changes are merged via pull requests, not direct pushes to `main`.

## Releasing

Releases are automated: pushing a `v*` tag publishes to PyPI (via trusted
publishing) and cuts a GitHub Release. The full maintainer runbook — version
bump, changelog, tagging, and the one-time PyPI / Read the Docs setup — is in
[`RELEASING.md`](RELEASING.md).

## License

By contributing, you agree that your contributions are licensed under the
project's [MIT License](LICENSE).
