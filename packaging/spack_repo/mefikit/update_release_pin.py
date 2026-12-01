#!/usr/bin/env python3
"""Keep the mefikit-ffi Spack pin in sync with the mefikit release tags.

The recipe in ``packages/mefikit_ffi/package.py`` keeps its pinned versions in
a small managed block between ``# BEGIN release pins`` and ``# END release
pins``.  Run this script with ``--from-cargo`` while preparing the release PR,
or with an explicit ``--tag``.  It replaces the block with the matching
``version("<version>", tag="v<version>")`` entry and drops any pre-release
commit pin.

``--check`` fails when the requested tag is not pinned (used by CI on release
PRs) and ``--print-pin`` writes the newest pin as ``<kind> <version> <ref>``
(used by the Spack CI workflow).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PACKAGE = (
    Path(__file__).resolve().parent / "packages" / "mefikit_ffi" / "package.py"
)
CARGO_MANIFEST = REPO_ROOT / "crates" / "mefikit" / "Cargo.toml"

BEGIN = re.compile(r"^(?P<indent>[ \t]*)# BEGIN release pins.*$", re.MULTILINE)
END = re.compile(r"^(?P<indent>[ \t]*)# END release pins.*$", re.MULTILINE)
VERSION_ENTRY = re.compile(
    r'version\(\s*"([^"]+)"\s*,\s*(tag|commit)="([^"]+)"\s*,?\s*\)'
)
TAG = re.compile(r"^v(?P<version>[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?)$")


def cargo_version() -> str:
    """Return the ``[package]`` version of the mefikit crate."""
    in_package = False
    for line in CARGO_MANIFEST.read_text().splitlines():
        stripped = line.strip()
        if stripped == "[package]":
            in_package = True
            continue
        if in_package and stripped.startswith("["):
            break
        match = re.match(r'\s*version\s*=\s*"([^"]+)"', line)
        if match:
            return match.group(1)
    raise SystemExit(f"cannot find the package version in {CARGO_MANIFEST}")


def version_key(version: str) -> tuple:
    """Sort versions newest first, treating a release as newer than its RCs."""
    core, _, pre = version.partition("-")
    numbers = tuple(int(part) for part in core.split("."))
    return (*numbers, 0 if pre else 1, pre)


def parse_block(text: str) -> tuple[list[tuple[str, str, str]], str]:
    """Return the version pins and the block indentation."""
    begin = BEGIN.search(text)
    if begin is None:
        raise SystemExit("missing '# BEGIN release pins' marker")
    end = END.search(text, begin.end())
    if end is None:
        raise SystemExit("missing '# END release pins' marker")
    if begin.group("indent") != end.group("indent"):
        raise SystemExit("release pin markers use different indentation")

    entries = VERSION_ENTRY.findall(text[begin.end() : end.start()])
    for version, kind, reference in entries:
        if kind == "tag" and reference != f"v{version}":
            raise SystemExit(
                f"pinned version {version!r} does not match tag {reference!r}"
            )
    return entries, begin.group("indent")


def render(entries: list[tuple[str, str, str]], indent: str) -> str:
    unique = {}
    for version, kind, reference in entries:
        if kind == "tag":
            unique[version] = reference
    lines = [f"{indent}# BEGIN release pins (managed by update_release_pin.py)"]
    for version in sorted(unique, key=version_key, reverse=True):
        lines.append(f'{indent}version("{version}", tag="{unique[version]}")')
    lines.append(f"{indent}# END release pins")
    return "\n".join(lines) + "\n"


def replace_block(text: str, entries: list[tuple[str, str, str]]) -> str:
    begin = BEGIN.search(text)
    end = END.search(text)
    assert begin is not None and end is not None
    block = render(entries, begin.group("indent"))
    return text[: begin.start()] + block + text[end.end() :].removeprefix("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tag",
        help="release tag to pin, for example v0.8.0",
    )
    parser.add_argument(
        "--from-cargo",
        action="store_true",
        help="derive the tag from crates/mefikit/Cargo.toml",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail unless the tag is already pinned",
    )
    parser.add_argument(
        "--print-pin",
        dest="show",
        action="store_true",
        help="print the newest pin as '<kind> <version> <ref>'",
    )
    parser.add_argument(
        "--package",
        type=Path,
        default=DEFAULT_PACKAGE,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    if args.tag and args.from_cargo:
        parser.error("use either --tag or --from-cargo, not both")

    entries, _ = parse_block(args.package.read_text())

    if args.show:
        tagged = [entry for entry in entries if entry[1] == "tag"]
        candidates = tagged or entries
        if not candidates:
            raise SystemExit("no pinned version in the release pin block")
        kind, version, reference = max(
            candidates, key=lambda item: version_key(item[0])
        )
        print(f"{kind} {version} {reference}")
        return 0

    if args.from_cargo:
        tag = f"v{cargo_version()}"
    elif args.tag:
        tag = args.tag
    else:
        parser.error("pass --tag, --from-cargo, --check or --print-pin")

    match = TAG.match(tag)
    if match is None:
        raise SystemExit(f"unsupported release tag {tag!r}; expected vX.Y.Z")
    version = match.group("version")

    if args.check:
        if any(entry == (version, "tag", tag) for entry in entries):
            return 0
        raise SystemExit(
            f"{args.package} does not pin {tag}; run "
            f"'python3 {Path(__file__).relative_to(REPO_ROOT)} --tag {tag}'"
        )

    kept = [entry for entry in entries if entry[1] == "tag" and entry[0] != version]
    kept.append((version, "tag", tag))
    updated = replace_block(args.package.read_text(), kept)
    if updated != args.package.read_text():
        args.package.write_text(updated)
    return 0


if __name__ == "__main__":
    sys.exit(main())
