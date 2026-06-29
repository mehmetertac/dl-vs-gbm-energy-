"""Verify the active interpreter matches the pinned DL stack (Python 3.11–3.12)."""

from __future__ import annotations

import sys

MIN_MINOR = 11
MAX_MINOR = 12


def python_version_ok(version: tuple[int, ...] | None = None) -> bool:
    """Return True when ``version`` is within the supported 3.11–3.12 range."""
    v = version if version is not None else sys.version_info[:3]
    major, minor = int(v[0]), int(v[1])
    return major == 3 and MIN_MINOR <= minor <= MAX_MINOR


def version_message(version: tuple[int, ...] | None = None) -> str:
    """Human-readable guidance when the interpreter is unsupported."""
    v = version if version is not None else sys.version_info[:3]
    return (
        f"Unsupported Python {v[0]}.{v[1]}.{v[2]}. "
        f"This repo pins torch<2.5 and numpy<2.0, which require Python "
        f"3.{MIN_MINOR}–3.{MAX_MINOR} wheels. "
        "Install Python 3.11 (winget install Python.Python.3.11) and run "
        "scripts/setup.ps1."
    )


def main() -> int:
    """Exit 0 when the interpreter is supported, 1 otherwise."""
    if python_version_ok():
        return 0
    print(version_message(), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
