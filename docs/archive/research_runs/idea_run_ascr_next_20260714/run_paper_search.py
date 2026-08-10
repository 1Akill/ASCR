"""Run the three Scoop-Check queries through the Paper-Search backend."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


SEARCH_PATH = Path("/root/.codex/skills/paper_search/scripts/search_papers.py")
OUTPUT = Path("/root/code/docs/archive/research_runs/idea_run_ascr_next_20260714/paper_search_results.json")
QUERIES = (
    "microcalcification synthesis augmentation false positives",
    "medical image generative augmentation lesion detection",
    "false-positive constrained synthetic sample selection",
)


def load_search_module():
    sys.path.insert(0, str(SEARCH_PATH.parent))
    spec = importlib.util.spec_from_file_location("paper_search_backend", SEARCH_PATH)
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
            start_year=2024,
            end_year=2026,
            max_results=7,
        )
    OUTPUT.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    counts = {
        query: {source: len(papers) for source, papers in grouped.items()}
        for query, grouped in results.items()
    }
    print(json.dumps(counts, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
