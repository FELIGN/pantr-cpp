r"""Check that every name the changelog lists as removed is absent.

The Unreleased section of ``docs/changelog.md`` says, in prose, which modules and names are gone.
``tests/data/removed_names.json`` is that prose as data: under ``removed``, each backticked name of
the changelog (the key, spelled as the changelog spells it) with the targets it denotes, a module
(``pantr.bezier._bezier_eval``) or a name in one (``pantr.geometry:_BOUNDS_NDIM``, a dotted name
for a class attribute); under ``not_removed``, the names the same sentences mention without
removing them, each with the reason. Each target was present at 11ab436, the last tree before the
port, so none of them is absent because it is misspelled.

The census is :func:`_census`: every ``pantr.``-qualified or underscore-prefixed backticked name
in a sentence of the Unreleased section that contains "gone", "removed" or "no longer". Print it
from the repository root with::

    python -c "from tests.test_removed_names import _census; print(*sorted(_census()), sep='\n')"

:func:`test_census_is_covered` re-runs it, so a new removal written in the changelog fails this
file until the list carries it.
"""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_CHANGELOG = _ROOT / "docs" / "changelog.md"
_LIST = Path(__file__).resolve().parent / "data" / "removed_names.json"

_REMOVAL = re.compile(r"\b(gone|removed|no longer)\b")
"""A sentence that removes something says so with one of these."""


def _load() -> tuple[dict[str, list[str]], dict[str, str]]:
    """Read the list.

    Returns:
        tuple[dict[str, list[str]], dict[str, str]]: The removed names with their targets, and the
        mentioned names that are not removals with their reasons.
    """
    data = json.loads(_LIST.read_text(encoding="utf-8"))
    return data["removed"], data["not_removed"]


def _unreleased() -> str:
    """Return the Unreleased section of the changelog.

    Returns:
        str: From its heading to the next release's heading.
    """
    text = _CHANGELOG.read_text(encoding="utf-8")
    start = text.index("## Unreleased")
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
        for piece in re.split(r"(`[^`]*`)", " ".join(block.split())):
            if piece.startswith("`"):
                current += piece
                continue
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z*(`])", piece)
            current += parts[0]
            for part in parts[1:]:
                out.append(current)
                current = part
        out.append(current)
    return out


def _census() -> set[str]:
    """Return the names the Unreleased section's removal sentences mention.

    Returns:
        set[str]: Every backticked name starting with ``pantr.`` or ``_`` in a sentence that
        contains "gone", "removed" or "no longer".
    """
    names: set[str] = set()
    for sentence in _sentences(_unreleased()):
        if _REMOVAL.search(sentence):
            names.update(
                name
                for name in re.findall(r"`([^`]+)`", sentence)
                if name.startswith(("pantr.", "_"))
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
    backticked = set(re.findall(r"`([^`]+)`", _unreleased()))
    assert sorted(set(removed) - backticked) == []
    assert sorted(set(not_removed) - backticked) == []


def test_census_is_covered() -> None:
    """Every name the census finds is in the list, as removed or as mentioned and kept."""
    removed, not_removed = _load()
    census = _census()
    assert sorted(census - set(removed) - set(not_removed)) == []
    # A kept name the census no longer finds is stale.
    assert sorted(set(not_removed) - census) == []
    assert set(removed).isdisjoint(not_removed)
