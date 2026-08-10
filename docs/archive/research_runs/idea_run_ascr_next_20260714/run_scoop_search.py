"""Run Scoop-Check's three novelty queries with the Paper-Search backend."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


SEARCH_PATH = Path("/root/.codex/skills/paper_search/scripts/search_papers.py")
OUTPUT = Path("/root/code/docs/archive/research_runs/idea_run_ascr_next_20260714/scoop_search_results.json")
QUERIES = (
    "synthetic data selection false positive constrained lesion detection",
    "bilevel influence function synthetic sample selection validation risk",
    "normal score tail constrained data augmentation medical imaging",
)


def load_search_module():
    sys.path.insert(0, str(SEARCH_PATH.parent))
    spec = importlib.util.spec_from_file_location("paper_search_backend_scoop", SEARCH_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SEARCH_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    module = load_search_module()
    results = {}
    for query in QUERIES:
        results[query] = module.search_papers(
            query=query,
            start_year=2021,
            end_year=2026,
            max_results=7,
        )
    OUTPUT.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({q: {s: len(v) for s, v in by.items()} for q, by in results.items()}, indent=2))


if __name__ == "__main__":
    main()
