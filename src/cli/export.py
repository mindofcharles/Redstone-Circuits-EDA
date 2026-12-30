"""Shortcut module for ``python -m cli.export <target> --out <dir>``."""

from __future__ import annotations

import sys

from cli.commands import main as cli_main


def main(argv: list[str] | None = None) -> int:
    """Forward ``python -m cli.export ...`` to ``rsceda export ...``."""
    rest = list(sys.argv[1:] if argv is None else argv)
    return cli_main(["export", *rest])


if __name__ == "__main__":
    sys.exit(main())
