#!/usr/bin/env python3
"""Reject tools-layer dependencies in the mesh core.

The mesh core (crates/mefikit/src/mesh) must stay independent of crate::tools.
Algorithms that need the tools layer are implemented as extension traits or
free functions in crates/mefikit/src/tools instead.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_CFG_TEST = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")


def production_lines(path: Path):
    """Yield line numbers and text outside test modules and line comments.

    Test modules are conventionally the last item in a Rust file, so everything
    after the first ``#[cfg(test)]`` is treated as test code.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    in_test = False
    for number, line in enumerate(lines, start=1):
        if _CFG_TEST.search(line):
            in_test = True
        if in_test:
            continue
        if line.lstrip().startswith("//"):
            continue
        yield number, line


def main(paths: list[str]) -> int:
    failed = False
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            continue
        for number, line in production_lines(path):
            if "crate::tools" in line:
                print(
                    f"{path}:{number}: mesh core must not depend on crate::tools",
                    file=sys.stderr,
                )
                print(f"  {line.strip()}", file=sys.stderr)
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
