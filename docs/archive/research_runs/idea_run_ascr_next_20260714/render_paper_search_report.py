"""Render the complete Paper-Search result set and required summary."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import re
from pathlib import Path


ROOT = Path("/root/code/docs/archive/research_runs/idea_run_ascr_next_20260714")
INPUT = ROOT / "paper_search_results.json"
OUTPUT = ROOT / "paper_search_report.md"
SOURCE_ORDER = ("semantic_scholar", "open_alex", "arxiv", "openreview", "crossref", "dblp")
SOURCE_NAMES = {
    "semantic_scholar": "Semantic Scholar",
    "open_alex": "OpenAlex",
    "arxiv": "arXiv",
    "openreview": "OpenReview",
    "crossref": "Crossref",
    "dblp": "DBLP",
}


def clean(value: object) -> str:
    return str(value or "—").replace("|", "\\|").replace("\n", " ")


def month(item: dict) -> str:
    value = str(item.get("publication_date") or "")
    return value[:7] if len(value) >= 7 else str(item.get("year") or "—")


def main() -> None:
    results = json.loads(INPUT.read_text())
    lines = ["# Paper-Search：ASCR 下一步多源检索", ""]
    all_unique: dict[str, dict] = {}
    source_unique: dict[str, dict[str, dict]] = defaultdict(dict)
    for query, grouped in results.items():
        lines += [f"## Query: `{query}`", ""]
        for source in SOURCE_ORDER:
            papers = grouped.get(source, [])
            lines += [f"### {SOURCE_NAMES[source]} ({len(papers)} papers)", ""]
            if not papers:
                lines += ["No matches returned in the 2024–2026 window.", ""]
                continue
            lines += ["| # | Title | Date | Venue | Citations |", "|---:|---|---:|---|---:|"]
            for index, item in enumerate(papers, 1):
                title = clean(item.get("title"))
                url = clean(item.get("url"))
                lines.append(
                    f"| {index} | [{title}]({url}) | {month(item)} | "
                    f"{clean(item.get('venue'))} | {int(item.get('citation_count') or 0)} |"
                )
                key = " ".join(str(item.get("title", "")).lower().split())
                all_unique.setdefault(key, item)
                source_unique[source].setdefault(key, item)
            lines.append("")
    lines += ["### Model Knowledge (0 papers)", "", "No additional 2024–2026 papers were added from memory; uncertain titles were excluded.", ""]

    papers = list(all_unique.values())
    lines += ["## Summary of all searched results", "", "### 1. Overview", ""]
    lines.append(
        f"Three complementary queries covering microcalcification false positives, medical generative augmentation, "
        f"and false-positive-constrained sample selection were searched for 2024–2026. The APIs returned "
        f"{sum(len(ps) for by in results.values() for ps in by.values())} source records and {len(papers)} unique titles."
    )
    lines += ["", "OpenAlex failed with SSL errors, OpenReview had no usable matches/credentials, and DBLP returned no matches; arXiv, Crossref, and Semantic Scholar supplied the usable corpus.", ""]
    lines += ["### 2. Trends", ""]
    lines += [
        "The literature is moving from generic synthetic-data generation toward task-aware selection, detector-guided generation, and operating-point-specific error control. Medical papers remain dominated by segmentation, broad synthesis, and classification; direct lesion-level fixed-FP evaluation is rare. The closest 2025 work synthesizes detector false positives adversarially for polyp detection, while adjacent non-medical work selects or samples synthetic data according to downstream task behavior.",
        "",
        "### 3. Key themes",
        "",
        "1. **Detector-guided false-positive synthesis:** generate or replay model-specific false alarms rather than generic negatives (Targeted False Positive Synthesis; False Positive Sampling-based Data Augmentation).",
        "2. **Downstream-task-oriented synthetic selection:** select generators or samples by downstream utility instead of image fidelity alone (Downstream Task-Oriented Generative Model Selections).",
        "3. **Medical generative augmentation:** use GAN/diffusion synthesis for lesion detection, segmentation, or domain adaptation (test-time augmentation, skin/prostate/pathology synthesis).",
        "4. **Medical image fidelity metrics:** radiomic distance and augmentation audits question whether conventional realism metrics predict clinical utility.",
        "5. **Low-false-positive operating regimes:** several domains optimize explicitly for false alarms, but few combine that constraint with mammographic lesion synthesis.",
        "",
        "### 4. Keywords frequency",
        "",
    ]
    tokens = Counter()
    terms = {
        "synthetic/synthesis": r"synthe|synthesis",
        "augmentation": r"augment",
        "false positive": r"false.?positive",
        "medical/image": r"medical|image",
        "detection": r"detect",
    }
    corpus = [str(p.get("title", "")) + " " + str(p.get("abstract", "")) for p in papers]
    for label, pattern in terms.items():
        tokens[label] = sum(bool(re.search(pattern, text, re.I)) for text in corpus)
    lines += ["| Keyword | Count |", "|---|---:|"]
    for label, count in tokens.most_common(5):
        lines.append(f"| {label} | {count} |")

    accepted = [p for p in papers if p.get("venue") and str(p.get("venue")).lower() != "arxiv"]
    accepted.sort(key=lambda p: int(p.get("citation_count") or 0), reverse=True)
    lines += ["", "### 5. Most cited by accepted paper", "", "| Rank | Title | Year | Citations |", "|---:|---|---:|---:|"]
    for rank, item in enumerate(accepted[:5], 1):
        lines.append(f"| {rank} | {clean(item.get('title'))} | {clean(item.get('year'))} | {int(item.get('citation_count') or 0)} |")

    authors: dict[str, dict[str, object]] = {}
    for item in papers:
        names = item.get("authors") or []
        if not names:
            continue
        first = str(names[0])
        record = authors.setdefault(first, {"papers": 0, "citations": 0})
        record["papers"] = int(record["papers"]) + 1
        record["citations"] = int(record["citations"]) + int(item.get("citation_count") or 0)
    ranked_authors = sorted(authors.items(), key=lambda pair: (int(pair[1]["citations"]), int(pair[1]["papers"])), reverse=True)
    lines += ["", "### 6. Most cited by first author", "", "| Rank | Author | Papers in set | Total citations |", "|---:|---|---:|---:|"]
    for rank, (author, values) in enumerate(ranked_authors[:5], 1):
        lines.append(f"| {rank} | {clean(author)} | {values['papers']} | {values['citations']} |")

    lines += [
        "",
        "### 7. Recommendations for reading",
        "",
        "1. **Targeted False Positive Synthesis via Detector-guided Adversarial Diffusion Attacker for Robust Polyp Detection** — closest mechanism-level precedent for generating detector-specific false alarms.",
        "2. **False Positive Sampling-based Data Augmentation for Enhanced 3D Object Detection Accuracy** — adjacent evidence that false-positive replay can improve a detector without requiring medical synthesis.",
        "3. **Downstream Task-Oriented Generative Model Selections on Synthetic Data Training for Fraud Detection Models** — closest precedent for selecting synthetic generators by downstream utility.",
        "4. **Test-time generative augmentation for medical image segmentation** — current medical example of prediction-time use of generative variability.",
        "5. **Fréchet Radiomic Distance (FRD)** — useful for separating radiomic similarity from downstream fixed-FP utility.",
        "",
    ]
    OUTPUT.write_text("\n".join(lines))
    print(f"wrote {OUTPUT}: {len(papers)} unique papers")


if __name__ == "__main__":
    main()
