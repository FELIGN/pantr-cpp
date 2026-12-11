"""Repair a Windows wheel with the MSVC toolset's own C++ runtime, then check the one it bundles.

Usage::

    python tools/msvc_runtime.py repair -w DEST_DIR WHEEL   # cibuildwheel's Windows repair command
    python tools/msvc_runtime.py check DIR                  # check every wheel in DIR

delvewheel bundles every DLL an extension module needs, the C++ runtime ``msvcp140.dll``
included, taking each from the first directory on ``PATH`` that holds it. On the GitHub Windows
runner that was a JDK's ``bin`` directory, not the Visual Studio installation that compiled the
module (#19). The bundled copy is the one the module loads (delvewheel renames it
``msvcp140-<hash>.dll``), and Microsoft's rule for the runtime, from "C++ binary compatibility
2015-2026" (https://learn.microsoft.com/en-us/cpp/porting/binary-compat-2015-2017), is:

    "The Redistributable your app uses has a similar binary-compatibility restriction. When you mix
    binaries built by different supported versions of the build tools, the Redistributable version
    must be at least as new as the latest build tools used by any app component."

The rule binds pantr's wheel even with one toolset: its modules are all compiled by the runner's
build tools and load the private ``msvcp140*.dll`` copies delvewheel bundles, so those copies must
be at least as new as those tools. The ``vcruntime140*.dll`` the modules share with CPython (whose
binaries another toolset built) is neither bundled (delvewheel leaves it to the interpreter) nor
checked here. The threshold is a proxy for "the latest build tools": the Redistributable Microsoft
ships with the compiling build tools, whose file version is the Redistributable's, not the build
tools' own; the tool prints both versions.

``repair`` runs ``delvewheel repair`` with that toolset's redistributable directory passed as
``--add-path``, which delvewheel puts ahead of ``PATH``, then ``check``. ``check`` reads the file
version of every ``msvcp140*.dll`` a wheel bundles under ``<package>.libs/`` and of the toolset's
copy of the same name, both with ``pefile`` (which delvewheel installs), and fails when a bundled
one is older, has no toolset copy to compare with, or when the wheel bundles none: the modules link
the C++ runtime dynamically, so a wheel without it was repaired some other way.

The toolset is the latest Visual Studio installation with the x64 C++ tools, found with ``vswhere``,
whose default build tools and redistributable versions are named in its
``VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt`` and
``Microsoft.VCRedistVersion.default.txt``. Windows only.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Final

Version = tuple[int, int, int, int]
"""A PE file version, as its four 16-bit fields."""

RUNTIME: Final[re.Pattern[str]] = re.compile(
    r"^[^/]+\.libs/(?P<name>msvcp140[^/-]*?)(?:-[0-9a-f]{32})?\.dll$", re.IGNORECASE
)
"""A bundled C++ runtime DLL in a repaired wheel, with the name delvewheel mangled it from."""

REDIST_ARCH: Final[dict[str, str]] = {"win_amd64": "x64"}
"""The redistributable's architecture directory for each Windows platform tag pantr builds."""

VC_TOOLS: Final[str] = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
"""The Visual Studio component holding the x64 C++ tools, as ``vswhere -requires`` names it."""


def toolset_crt_dir(arch: str) -> Path:
    """Return the directory of the C++ runtime DLLs the latest Visual Studio toolset redistributes.

    Prints the installation and its default build tools and redistributable versions.

    Args:
        arch (str): The redistributable's architecture directory, such as ``x64``.

    Returns:
        Path: The ``Microsoft.VC*.CRT`` directory holding ``msvcp140.dll``.

    Raises:
        RuntimeError: When no installation, or not exactly one such directory, is found.
        OSError: When the installation lacks either default version file.
    """
    vswhere = (
        Path(os.environ["PROGRAMFILES(X86)"])
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe"
    )
    found = subprocess.run(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            VC_TOOLS,
            "-property",
            "installationPath",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not found:
        raise RuntimeError(f"vswhere found no Visual Studio installation with {VC_TOOLS}")
    vc = Path(found) / "VC"
    build = vc / "Auxiliary" / "Build"
    tools = (build / "Microsoft.VCToolsVersion.default.txt").read_text().strip()
    version = (build / "Microsoft.VCRedistVersion.default.txt").read_text().strip()
    print(f"== toolset {found}: build tools {tools}, redistributable {version}", flush=True)
    dirs = sorted((vc / "Redist" / "MSVC" / version / arch).glob("Microsoft.VC*.CRT"))
    if len(dirs) != 1:
        raise RuntimeError(f"expected one Microsoft.VC*.CRT directory, found {dirs} under {vc}")
    return dirs[0]


def file_version(data: bytes) -> Version:
    """Return the file version a PE image's version resource records.

    Args:
        data (bytes): The DLL's contents.

    Returns:
        Version: The four fields of ``VS_FIXEDFILEINFO``'s ``FileVersion``.

    Raises:
        RuntimeError: When the image has no version resource.
    """
    import pefile  # noqa: PLC0415  (delvewheel's dependency, present where the repair runs)

    pe = pefile.PE(data=data, fast_load=True)
    pe.parse_data_directories(
        directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"]]
    )
    infos = getattr(pe, "VS_FIXEDFILEINFO", None)
    if not infos:
        raise RuntimeError("the DLL has no version resource")
    high, low = infos[0].FileVersionMS, infos[0].FileVersionLS
    return (high >> 16, high & 0xFFFF, low >> 16, low & 0xFFFF)


def runtime_problems(bundled: dict[str, Version], toolset: dict[str, Version]) -> list[str]:
    """List the bundled runtime DLLs older than the toolset's, or with no toolset copy.

    Args:
        bundled (dict[str, Version]): The version of each bundled DLL, by its unmangled name in
            lower case.
        toolset (dict[str, Version]): The version of each DLL of the toolset's directory, likewise.

    Returns:
        list[str]: One line per problem; empty when every bundled DLL is at least as new.
    """
    if not bundled:
        return ["the wheel bundles no msvcp140*.dll"]
    problems: list[str] = []
    for name, have in sorted(bundled.items()):
        want = toolset.get(name)
        if want is None:
            problems.append(f"{name}: the toolset redistributes no such DLL to compare with")
        elif have < want:
            problems.append(
                f"{name}: bundled {_dotted(have)} is older than the toolset's {_dotted(want)}"
            )
    return problems


def check(wheel: Path, crt_dir: Path) -> list[str]:
    """Compare the C++ runtime a repaired wheel bundles with the toolset's, printing both versions.

    Args:
        wheel (Path): The repaired wheel.
        crt_dir (Path): The toolset's ``Microsoft.VC*.CRT`` directory.

    Returns:
        list[str]: The problems ``runtime_problems`` finds, each prefixed by the wheel's name.
    """
    bundled: dict[str, Version] = {}
    with zipfile.ZipFile(wheel) as archive:
        for entry in archive.namelist():
            if match := RUNTIME.match(entry):
                name = f"{match['name'].lower()}.dll"
                bundled[name] = file_version(archive.read(entry))
                print(f"== {wheel.name}: {entry} is {name} {_dotted(bundled[name])}")
    toolset: dict[str, Version] = {}
    for name in bundled:
        path = crt_dir / name
        if path.is_file():
            toolset[name] = file_version(path.read_bytes())
            print(f"== toolset: {path} is {_dotted(toolset[name])}")
    return [f"{wheel.name}: {problem}" for problem in runtime_problems(bundled, toolset)]


def wheel_crt_dir(wheel: Path) -> Path:
    """Return the toolset's runtime directory for the platform a wheel's name carries.

    Args:
        wheel (Path): A wheel whose platform tag ``REDIST_ARCH`` lists.

    Returns:
        Path: The toolset's ``Microsoft.VC*.CRT`` directory for that architecture.

    Raises:
        RuntimeError: When the wheel's platform tag is not one pantr builds for Windows.
    """
    platform = wheel.stem.rsplit("-", 1)[-1]
    if platform not in REDIST_ARCH:
        raise RuntimeError(f"{wheel.name}: no redistributable architecture for {platform}")
    return toolset_crt_dir(REDIST_ARCH[platform])


def _dotted(version: Version) -> str:
    """Return a version as dotted text.

    Args:
        version (Version): The four fields.

    Returns:
        str: Such as ``14.44.35211.0``.
    """
    return ".".join(map(str, version))


def main() -> int:
    """Repair a wheel and check it, or check the wheels of a directory.

    Returns:
        int: 0 when every checked wheel bundles a runtime no older than the toolset's, else 1, or
        delvewheel's exit code when the repair fails.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    repair = commands.add_parser("repair", help="run delvewheel with the toolset's runtime first")
    repair.add_argument("-w", "--wheel-dir", type=Path, required=True, help="output directory")
    repair.add_argument("wheel", type=Path, help="the wheel to repair")
    checker = commands.add_parser("check", help="check every wheel in a directory")
    checker.add_argument("directory", type=Path, help="the directory of repaired wheels")
    args = parser.parse_args()
    if args.command == "repair":
        crt_dir = wheel_crt_dir(args.wheel)
        print(f"== toolset runtime: {crt_dir}", flush=True)
        command = [sys.executable, "-m", "delvewheel", "repair", "--add-path", str(crt_dir)]
        command += ["-w", str(args.wheel_dir), "-v", str(args.wheel)]
        status = subprocess.run(command, check=False).returncode
        if status != 0:
            return status
        directory: Path = args.wheel_dir
    else:
        directory = args.directory
    wheels = sorted(directory.glob("*.whl"))
    if not wheels:
        print(f"msvc runtime: no wheel in {directory}", file=sys.stderr)
        return 1
    problems = [p for wheel in wheels for p in check(wheel, wheel_crt_dir(wheel))]
    for problem in problems:
        print(f"msvc runtime: {problem}", file=sys.stderr)
    if not problems:
        print("== msvc runtime: every bundled msvcp140*.dll is at least as new as the toolset's")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
