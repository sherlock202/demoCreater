"""Launch the GUI with no arguments, otherwise run the CLI."""

from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) == 1:
        from vocal_extractor.gui import main as gui_main

        return gui_main()
    from vocal_extractor.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
