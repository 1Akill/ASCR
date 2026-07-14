#!/usr/bin/env python
"""Export locked-threshold normal-test false positives for manual review."""

from __future__ import annotations

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.export_false_positives import main


if __name__ == "__main__":
    main()
