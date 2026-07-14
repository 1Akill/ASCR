#!/usr/bin/env python
"""Run the validation-only Paired-ASCR gate."""

from __future__ import annotations

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.paired_ascr_gate import main


if __name__ == "__main__":
    main()
