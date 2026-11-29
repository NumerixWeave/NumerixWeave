"""Execute :mod:`nw_capabilities` as a command-line application."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":  # pragma: no branch - module entry point
    raise SystemExit(main())
