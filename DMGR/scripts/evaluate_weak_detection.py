#!/usr/bin/env python
"""Compatibility wrapper for dmgr_medical.evaluation.weak_detection."""

from __future__ import annotations

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.weak_detection import *  # noqa: F401,F403
from dmgr_medical.evaluation.weak_detection import main


if __name__ == "__main__":
    main()
