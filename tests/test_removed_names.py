r"""Check that every name the changelog lists as removed is absent.

The Unreleased section of ``docs/changelog.md`` says, in prose, which modules and names are gone.
``tests/data/removed_names.json`` is that prose as data: under ``removed``, each backticked name of
the changelog (the key, spelled as the changelog spells it) with the targets it denotes, a module
(``pantr.bezier._bezier_eval``) or a name in one (``pantr.geometry:_BOUNDS_NDIM``, a dotted name
for a class attribute); under ``not_removed``, the names the same sentences mention without
removing them, each with the reason. Each target was present at 11ab436, the last tree before the
port, so none of them is absent because it is misspelled. Under ``removed_on_instances``, the
attributes the changelog removes from instances (``Bezier._control_points`` and the like), which
are checked on an instance, since a class-level check cannot see them. At a release the list
describes that release and a new one starts.

The census is :func:`_census`: every ``pantr.``-qualified or underscore-prefixed backticked name
in a sentence of the Unreleased section that contains "gone", "removed" or "no longer", or that
stands under its ``### Removed`` heading. Print it from the repository root with::

    python -c "from tests.test_removed_names import _census; print(*sorted(_census()), sep='\n')"

:func:`test_census_is_covered` re-runs it, so a new removal written in the changelog fails this
file until the list carries it.
"""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_CHANGELOG = _ROOT / "docs" / "changelog.md"
_LIST = Path(__file__).resolve().parent / "data" / "removed_names.json"

_REMOVAL = re.compile(r"\b(gone|removed|no longer)\b", re.IGNORECASE)
"""A sentence that removes something says so with one of these (every sentence under a
``### Removed`` heading counts too)."""


def _load() -> tuple[dict[str, list[str]], dict[str, str]]:
    """Read the list.

    Returns:
        tuple[dict[str, list[str]], dict[str, str]]: The removed names with their targets, and the
        mentioned names that are not removals with their reasons.
    """
    data = json.loads(_LIST.read_text(encoding="utf-8"))
    return data["removed"], data["not_removed"]


def _unreleased(changelog: Path = _CHANGELOG) -> str:
    """Return the Unreleased section of the changelog.

    Args:
        changelog (Path): The changelog to read. Defaults to ``docs/changelog.md``.

    Returns:
        str: From its heading to the next release's heading.

    Raises:
        LookupError: If the changelog has no ``## Unreleased`` section (renamed at a release).
    """
    text = changelog.read_text(encoding="utf-8")
    start = text.find("## Unreleased")
    if start < 0:
        # At a release the section is renamed: the list then describes that release, and a new
        # one (empty) starts for the next Unreleased section.
        raise LookupError(f"{changelog} has no '## Unreleased' section; roll {_LIST.name} over")
    return text[start : text.index("\n## ", start + 1)]


def _sentences(section: str) -> list[str]:
    """Split a changelog section into sentences, never inside a backticked span.

    A paragraph or a bullet is joined onto one line, then cut after a ``.``, ``!`` or ``?`` that
    is followed by a space and a capital, a backtick, ``*`` or ``(``. A semicolon does not end a
    sentence, so a list of removals joined by semicolons stays one sentence.

    Args:
        section (str): Markdown text.

    Returns:
        list[str]: The sentences.
    """
    out: list[str] = []
    for block in re.split(r"\n\s*\n|\n(?=\s*[-*] )", section):
        current = ""
        pieces = re.split(r"(`[^`]*`)", " ".join(block.split()))
        for i, piece in enumerate(pieces):
            if piece.startswith("`"):
                current += piece
                continue
            # The next piece's first character (a backtick) decides a cut at this piece's end,
            # so it is looked at here and taken off again.
            after = pieces[i + 1][:1] if i + 1 < len(pieces) else ""
            # Not after "e.g." or "i.e.", which a backticked name often follows mid-sentence.
            parts = re.split(r"(?<=[.!?])(?<!\be\.g\.)(?<!\bi\.e\.)\s+(?=[A-Z*(`])", piece + after)
            parts[-1] = parts[-1][: len(parts[-1]) - len(after)]
            current += parts[0]
            for part in parts[1:]:
                out.append(current)
                current = part
        out.append(current)
    return out


def _census(changelog: Path = _CHANGELOG) -> set[str]:
    """Return the names the Unreleased section's removal sentences mention.

    Args:
        changelog (Path): The changelog to read. Defaults to ``docs/changelog.md``.

    Returns:
        set[str]: Every backticked name starting with ``pantr.``, or with ``_`` in itself or in
        a dotted part (``Bezier._control_points``), in a sentence that contains "gone",
        "removed" or "no longer" (in any case), or that stands under the section's
        ``### Removed`` heading.
    """
    names: set[str] = set()
    for part in re.split(r"\n(?=### )", _unreleased(changelog)):
        under_removed = part.startswith("### Removed")
        for sentence in _sentences(part):
            if under_removed or _REMOVAL.search(sentence):
                names.update(
                    name
                    for name in re.findall(r"`([^`]+)`", sentence)
                    if name.startswith("pantr.") or re.search(r"(^|\.)_", name)
                )
    return names


def _targets() -> list[str]:
    """Return every target of the list.

    Returns:
        list[str]: The targets, in the list's order.
    """
    removed, _ = _load()
    return [target for targets in removed.values() for target in targets]


@pytest.mark.parametrize("target", _targets())
def test_removed_name_is_absent(target: str) -> None:
    """A removed module does not import; a removed name is missing from a module that does."""
    module_name, _, attribute = target.partition(":")
    try:
        obj = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        # The module itself is missing, not a package above it (that would be a misspelling).
        assert exc.name == module_name, f"{target}: {exc}"
        return
    assert attribute, f"{module_name} still imports"
    parts = attribute.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
    assert not hasattr(obj, parts[-1]), f"{target} is still there"


def test_listed_names_are_in_the_changelog() -> None:
    """Every name of the list appears in backticks in the Unreleased section."""
    removed, not_removed = _load()
    on_instances = json.loads(_LIST.read_text(encoding="utf-8"))["removed_on_instances"]
    backticked = set(re.findall(r"`([^`]+)`", _unreleased()))
    assert sorted(set(removed) - backticked) == []
    assert sorted(set(not_removed) - backticked) == []
    assert sorted(set(on_instances) - backticked) == []


def test_census_is_covered() -> None:
    """Every name the census finds is in the list, as removed or as mentioned and kept."""
    removed, not_removed = _load()
    on_instances = json.loads(_LIST.read_text(encoding="utf-8"))["removed_on_instances"]
    census = _census()
    assert sorted(census - set(removed) - set(not_removed) - set(on_instances)) == []
    # A kept name the census no longer finds is stale.
    assert sorted(set(not_removed) - census) == []
    assert set(removed).isdisjoint(not_removed)


def test_every_listed_name_has_a_target() -> None:
    """A name listed with no target is pinned by no test."""
    removed, _ = _load()
    assert sorted(name for name, targets in removed.items() if not targets) == []


def test_every_target_ends_in_a_name_the_changelog_spells() -> None:
    """A target spelled wrongly is "absent" for the wrong reason, so its last name must be one.

    The last name of every target ends a backticked name of the Unreleased section, but the one
    the changelog abbreviates (``_impl``).
    """
    tails = {name.rsplit(".", 1)[-1] for name in re.findall(r"`([^`]+)`", _unreleased())}
    abbreviated = {"pantr.bspline._bspline_knots:_get_Bspline_cardinal_intervals_1D_impl"}
    stray = [
        target
        for target in _targets()
        if (target.partition(":")[2] or target).rsplit(".", 1)[-1] not in tails
        and target not in abbreviated
    ]
    assert stray == []


def test_removed_instance_attributes_are_absent() -> None:
    """The removed attributes are not set on an instance (a class-level check misses that)."""
    # Imported here, so that the census command of the module docstring needs no built pantr.
    from pantr.bezier import Bezier  # noqa: PLC0415
    from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D  # noqa: PLC0415

    space = BsplineSpace1D(np.array([0, 0, 0, 1, 1, 1.0]), 2)
    instances = {
        "Bezier": Bezier(np.array([0.0, 1.0, 3.0])),
        "Bspline": Bspline(BsplineSpace([space]), np.arange(3.0)),
        "BsplineSpace1D": space,
    }
    on_instances = json.loads(_LIST.read_text(encoding="utf-8"))["removed_on_instances"]
    if not on_instances:
        # Empty right after a release rolls the list over (RELEASING.md), until a later
        # changelog entry removes an instance attribute again.
        pytest.skip("no instance attribute is listed as removed")
    for target in on_instances.values():
        cls, _, attribute = target.partition(".")
        assert not hasattr(instances[cls], attribute), f"a {cls} instance has {attribute}"


@pytest.mark.parametrize(
    ("section", "found"),
    [
        pytest.param("### Changed\n\n- `pantr._a` is gone.\n", {"pantr._a"}, id="gone"),
        pytest.param("### Changed\n\n- `_b` was Removed.\n", {"_b"}, id="removed-any-case"),
        pytest.param("### Changed\n\n- `_c` is no longer exported.\n", {"_c"}, id="no-longer"),
        pytest.param("### Removed\n\n- `Foo._d`.\n", {"Foo._d"}, id="removed-heading"),
        pytest.param("### Changed\n\n- `_e` is faster. `pantr.f` is kept.\n", set(), id="none"),
        pytest.param("### Changed\n\n- `_g` is new. `_h` is gone.\n", {"_h"}, id="per-sentence"),
        pytest.param(
            "### Changed\n\n- Helpers are removed, e.g. `_i` and `_j`.\n",
            {"_i", "_j"},
            id="no-cut-after-e.g.",
        ),
    ],
)
def test_census_finds_each_removal_wording(tmp_path: Path, section: str, found: set[str]) -> None:
    """Each wording the census reads as a removal is found, and only in its own sentence."""
    changelog = tmp_path / "changelog.md"
    changelog.write_text(f"# Changelog\n\n## Unreleased\n\n{section}\n## 1.0\n", "utf-8")
    assert _census(changelog) == found
