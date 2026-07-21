#!/usr/bin/env python
"""Audit anatomy, lesion realism, and off-support fidelity for ASCR ablations."""

from __future__ import annotations

try:
    from scripts import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    import _bootstrap  # noqa: F401

from dmgr_medical.evaluation.mechanism_audit import main


if __name__ == "__main__":
    main()
