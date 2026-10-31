#!/usr/bin/env python3
"""
CLI entrypoint when running `python3 -m yue_metal`.
Supports `python3 -m yue_metal [render|clean|setup] [options]`.
Defaults to render if no subcommand is given.
"""
from __future__ import annotations

import sys
from yue_metal.cli import clean_cli, render_cli, setup_cli


def main() -> int:
    args = sys.argv[1:]
    if args and args[0] in ("clean", "master"):
        return clean_cli(args[1:])
    elif args and args[0] in ("setup", "bootstrap"):
        return setup_cli(args[1:])
    elif args and args[0] in ("render", "generate"):
        return render_cli(args[1:])
    else:
        return render_cli(args)


if __name__ == "__main__":
    sys.exit(main())
