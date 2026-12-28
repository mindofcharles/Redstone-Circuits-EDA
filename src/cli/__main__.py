"""Unified CLI dispatcher for ``python -m cli <subcommand> ...``."""

from __future__ import annotations

import sys

from cli.export import main as export_main


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print("usage: python -m cli <command> [args...]")
        print()
        print("commands:")
        print("  export    Generate a Minecraft Java Edition 1.21.1 Anvil world save from presets")
        return 0
    cmd, rest = args[0], args[1:]
    if cmd == "export":
        return export_main(rest)
    print(f"error: unknown command '{cmd}' (available: export)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
