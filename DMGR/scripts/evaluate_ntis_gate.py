#!/usr/bin/env python
"""Compatibility wrapper for the NTIS validation gate."""

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.ntis_gate import main


if __name__ == "__main__":
    main()
