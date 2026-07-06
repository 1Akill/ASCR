#!/usr/bin/env python
"""ASCR trajectory-level Global/Local synthesis CLI wrapper."""

from __future__ import annotations

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from dmgr_medical.ascr_pipeline import main


if __name__ == "__main__":
    main()
