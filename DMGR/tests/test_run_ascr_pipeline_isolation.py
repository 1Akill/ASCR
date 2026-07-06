from __future__ import annotations

import builtins
import importlib
import sys


def test_run_ascr_pipeline_imports_generation_from_library(monkeypatch) -> None:
    original_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "scripts.sample_global_local_rectified" or (
            name == "scripts" and "sample_global_local_rectified" in fromlist
        ):
            raise AssertionError(
                "run_ascr_pipeline must not import scripts.sample_global_local_rectified"
            )
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    sys.modules.pop("run_ascr_pipeline", None)
    sys.modules.pop("scripts.sample_global_local_rectified", None)

    module = importlib.import_module("run_ascr_pipeline")

    assert module.run_ascr_generation.__module__ == "dmgr_medical.ascr_pipeline"
