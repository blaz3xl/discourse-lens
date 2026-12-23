"""Entry point of ``discourselens-mcp``: the tools for linguists over stdio.

``--toolset full`` starts the previous server, with every low-level tool and its HTTP options.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ..versioning import software_version


def _legacy(arguments: list[str]) -> None:
    from ..mcp_server import main as legacy_main

    sys.argv = [sys.argv[0], *arguments]
    legacy_main()


def _without_toolset(arguments: list[str]) -> list[str]:
    kept, skip = [], False
    for argument in arguments:
        if skip:
            skip = False
        elif argument == "--toolset":
            skip = True
        elif not argument.startswith("--toolset="):
            kept.append(argument)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(prog="discourselens-mcp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default=os.environ.get("DISCOURSELENS_PROJECT_DIR") or str(Path.home() / "DiscourseLens"),
                        help="Workspace folder. It is created if it does not exist (default: %(default)s).")
    parser.add_argument("--read-only", action="store_true", help="Do not allow the assistant to add or change anything.")
    parser.add_argument("--language", help="Language of the tool names and messages: es or en.")
    parser.add_argument("--toolset", choices=("linguist", "full"), default="linguist")
    parser.add_argument("--version", action="version", version=f"DiscourseLens MCP {software_version()}")
    arguments, rest = parser.parse_known_args()
    if arguments.toolset == "full" or rest:
        # An option this server does not have belongs to the previous one: old configurations keep working.
        _legacy(_without_toolset(sys.argv[1:]))
        return

    from ..project import Project
    from .mcp_tools import build_server

    root = Path(arguments.project).expanduser().resolve()
    if not (root / ".discourselens" / "project.sqlite").exists():
        Project.init(root).close()
    elif not arguments.read_only:
        Project.open(root).close()  # updates a workspace from an earlier version
    language = arguments.language or os.environ.get("DISCOURSELENS_LANGUAGE") or os.environ.get("LANG", "")
    build_server(lambda: root, read_only=lambda: arguments.read_only, language=language, log_level="WARNING").run()


if __name__ == "__main__":
    main()
