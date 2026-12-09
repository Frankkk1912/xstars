"""``python -m xstars.contract``: check the installed XSTARS against the contract."""

from __future__ import annotations

import sys

from . import CONTRACT_VERSION, check_analyses, check_fingerprints


def main() -> int:
    from .. import __version__

    problems = check_fingerprints() + check_analyses()
    for problem in problems:
        print(problem)
    status = "FAILED" if problems else "OK"
    print(f"XSTARS {__version__} contract {CONTRACT_VERSION}: {status}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
