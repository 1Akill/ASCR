"""Render the seven Scoop-Check artifacts for the proposed next experiment."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re


ROOT = Path("/root/code/docs/archive/research_runs/idea_run_ascr_next_20260714")
SEARCH = ROOT / "scoop_search_results.json"
REPORT = ROOT / "scoop_check_report.md"
PROBLEM = (
    "Synthetic microcalcification augmentation improves recalibrated lesion-level FROC sensitivity, "
    "but produces seed-unstable false positives at a locked canonical threshold; direct hard-negative "
    "addition and lesion-context pair losses did not solve the trade-off."
)
NOVELTY = (
    "Normal-Tail Influence Selection (NTIS): cross-fit each synthetic positive's signed influence on "
    "two operating-point-specific functionals—low-FP lesion sensitivity surrogate and CVaR of scores "
    "on real normal patches—and retain or weight only samples whose influence is Pareto-safe across "
    "seeds/folds."
)


def norm(title: str) -> str:
    return " ".join(title.lower().split())


def sentence(text: str, index: int, fallback: str) -> str:
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if part.strip()]
    return parts[index] if len(parts) > index else fallback


def domain(title: str, abstract: str) -> str:
    text = f"{title} {abstract}".lower()
    if (
        any(word in text for word in ("medical", "lesion", "mri", "mamm", "polyp", "clinical"))
        or re.search(r"\bct\b", text)
    ):
        return "medical imaging or clinical detection"
    if "3d object" in text or "point cloud" in text:
        return "3D object detection"
    if "fraud" in text or "intrusion" in text:
        return "tabular fraud/security detection"
    return "general machine learning or an adjacent application"


def overlap(title: str, abstract: str) -> int:
    text = f"{title} {abstract}".lower()
    axes = 0
    if ("synthe" in text or "augment" in text) and ("false positive" in text or "detect" in text):
        axes += 1
    if any(term in text for term in ("sample selection", "reweight", "influence function", "downstream task-oriented")):
        axes += 1
    if any(term in text for term in ("validation", "performance constraint", "false-positive constraint", "decision boundary")):
        axes += 1
    if any(term in text for term in ("medical", "lesion", "mamm", "polyp", "lung nodule")):
        axes += 1
    return min(axes, 4)


def paper_records() -> list[dict]:
    raw = json.loads(SEARCH.read_text())
    records: dict[str, dict] = {}
    for query, grouped in raw.items():
        for source, papers in grouped.items():
            for paper in papers:
                title = str(paper.get("title") or "")
                key = norm(title)
                if not key:
                    continue
                item = records.setdefault(key, dict(paper))
                item.setdefault("queries", []).append(query)
                item.setdefault("sources_seen", []).append(source)
    recalled = [
        {
            "title": "Learning to Reweight Examples for Robust Deep Learning",
            "authors": ["Mengye Ren", "Wenyuan Zeng", "Bin Yang", "Raquel Urtasun"],
            "year": 2018,
            "abstract": "Uses a small clean validation set and meta-gradients to assign online example weights according to validation loss.",
            "url": "https://arxiv.org/abs/1803.09050",
            "venue": "ICML 2018",
            "source": "model-recall; full text verified",
        },
        {
            "title": "Understanding Black-box Predictions via Influence Functions",
            "authors": ["Pang Wei Koh", "Percy Liang"],
            "year": 2017,
            "abstract": "Uses influence functions to estimate the effect of individual training examples on model parameters and test predictions.",
            "url": "https://arxiv.org/abs/1703.04730",
            "venue": "ICML 2017",
            "source": "model-recall; bibliographic record verified, PDF fetch failed",
        },
    ]
    for item in recalled:
        records.setdefault(norm(item["title"]), item)
    return list(records.values())


def structured_papers(records: list[dict]) -> str:
    blocks = []
    for item in records:
        title, abstract = str(item.get("title") or "—"), str(item.get("abstract") or "")
        score = overlap(title, abstract)
        blocks.append(
            "\n".join(
                [
                    f"- **{title}**",
                    f"  - Date: {item.get('publication_date') or item.get('year') or 'unknown'}",
                    f"  - Problem framing: {sentence(abstract, 0, 'Insufficient abstract metadata; triaged from title only.')} ",
                    f"  - Core mechanism: {sentence(abstract, 1, 'Mechanism not exposed in retrieved metadata.')} ",
                    f"  - Key insight: {sentence(abstract, 2, 'Key insight not exposed in retrieved metadata.')} ",
                    f"  - Application domain: {domain(title, abstract)}",
                    f"  - Overlap score: {score}/4",
                    f"  - Source: {item.get('url') or item.get('source') or 'unknown'}",
                ]
            )
        )
    return "\n\n".join(blocks)


def write_step(number: int, name: str, content: str) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    (ROOT / f"step{number}.md").write_text(
        f"# Step {number} — {name}\n\nTimestamp: {timestamp}\n\n{content.strip()}\n"
    )


def main() -> None:
    records = paper_records()
    axes = f"""- **Problem framing:** {PROBLEM}
- **Core mechanism:** Cross-fitted sample-level influence on a low-FP positive surrogate and normal-score-tail CVaR, followed by Pareto-safe selection/weighting.
- **Key insight:** A synthetic positive is useful only if its training gradient helps lesion detection without pushing the locked-threshold normal tail upward; generic validation loss hides this two-sided effect.
- **Application domain:** Lesion-level microcalcification detection with FP per 256×256 evaluation patch and a new independent confirmation design."""
    write_step(1, "Decompose the Novelty", axes)
    queries = "\n".join(
        [
            "1. `synthetic data selection false positive constrained lesion detection`",
            "2. `bilevel influence function synthetic sample selection validation risk`",
            "3. `normal score tail constrained data augmentation medical imaging`",
        ]
    )
    write_step(2, "Search and Deduplicate", f"Queries:\n\n{queries}\n\nDeduplicated records: {len(records)}. Two landmark papers were added from model recall and marked accordingly.")
    structured = structured_papers(records)
    write_step(3, "Abstract-Level Triage", structured)
    candidates = """1. **Targeted False Positive Synthesis via Detector-guided Adversarial Diffusion Attacker for Robust Polyp Detection** — same medical lesion-detection/false-positive problem and a detector-guided generator.
2. **False Positive Sampling-based Data Augmentation for Enhanced 3D Object Detection Accuracy** — directly replays model false positives and analyzes the precision–recall boundary.
3. **Learning to Reweight Examples for Robust Deep Learning** — closest mechanism precedent for validation-gradient example weighting.
4. **Downstream Task-Oriented Generative Model Selections on Synthetic Data Training for Fraud Detection Models** — selects synthetic generators by downstream performance constraints.
5. **Exploring synthetic datasets for computer-aided detection: a case study using phantom scan data for enhanced lung nodule false positive reduction** — same medical CADe/FROC motivation with synthetic lesions.
6. **Generative AI-Enhanced Microcalcification Detection in Full-Field Digital Mammography: Reducing False Positives with High Sensitivity** — exact application title; retained because method details were unavailable and could hide close overlap."""
    write_step(4, "Identify High-Potential Candidates", candidates)
    deep = """## Verified full-text findings

### Targeted False Positive Synthesis (MICCAI 2025)

- Problem: reduce false positives in polyp detection by generating challenging negative samples.
- Mechanism: a background-only DDPM plus DADA; detector gradients perturb each denoising step toward a user-defined illusory positive box, with local inpainting preserving context (Method §§2.1–2.3).
- Scope: Kvasir and an in-house polyp dataset; F1 improvements are reported. It generates negatives, not sample-level selection among synthetic positives, and does not optimize locked-FP FROC/CVaR.

### False Positive Sampling (IEEE Access 2024/arXiv)

- Problem: ground-truth sampling in 3D detection raises false positives.
- Mechanism: periodically collect predicted IoU-zero false-positive point-cloud crops into a database and insert them as negative training samples (Method §III-A).
- Scope: KITTI and Waymo. The paper explicitly reports that FP sampling alone is insufficient and works best combined with GT sampling. It does not estimate validation influence or a normal-tail functional.

### Learning to Reweight Examples (ICML 2018)

- Problem: robust learning under label noise and class imbalance.
- Mechanism: a one-step meta-gradient assigns non-negative example weights to minimize loss on a small clean validation set (Method §3.1, Eqs. 1–2).
- Scope: generic classification. It is the strongest mechanism overlap, but uses one aggregate validation loss rather than a two-coordinate operating-point influence vector with a Pareto constraint.

## Abstract/metadata-level fallbacks

- **Downstream Task-Oriented Generative Model Selections:** selects generator families for fraud detection under model-performance/interpretability constraints; PDF retrieval failed, so no sample-level mechanism claim is attributed.
- **Lung phantom synthetic CADe:** uses manufactured nodules plus augmentation and unlabeled clinical CT for false-positive reduction; full PDF endpoint returned HTML, so assessment is abstract-level.
- **Generative AI-Enhanced Microcalcification Detection:** exact mammography/microcalcification title, but Research Square PDF retrieval failed and no abstract was returned. It remains a novelty risk requiring manual retrieval before publication claims."""
    write_step(5, "Full-Paper Deep Dive", deep)
    comparison = """- **Proposed work — Normal-Tail Influence Selection**
  - Problem framing: synthetic positives improve recalibrated CPM but can harm locked-threshold normal-tail risk.
  - Core mechanism: cross-fitted two-coordinate sample influence followed by Pareto-safe selection.
  - Key insight: positive utility and normal-tail harm must be estimated separately at the target operating point.
  - Application domain: microcalcification lesion detection.

- **Targeted False Positive Synthesis**
  - Matches: problem framing, application domain (2 axes).
  - Differs: generates adversarial negatives; no sample influence/Pareto selection.
  - Level 3 — Medium Overlap.

- **False Positive Sampling**
  - Matches: problem framing (1 axis).
  - Differs: model-output replay in point clouds; no validation influence or medical domain.
  - Level 4 — Low Overlap.

- **Learning to Reweight Examples**
  - Matches: core mechanism, key insight (2 axes).
  - Differs: one aggregate clean-validation loss; no fixed-FP positive/normal-tail decomposition or medical detection.
  - Level 3 — Medium Overlap.

- **Downstream Task-Oriented Generative Model Selections**
  - Matches: problem framing, key insight (2 axes).
  - Differs: generator-family choice in fraud detection, not sample-level influence.
  - Level 3 — Medium Overlap.

- **Lung phantom synthetic CADe**
  - Matches: problem framing, application domain (2 axes).
  - Differs: physical phantom augmentation rather than influence-constrained selection.
  - Level 3 — Medium Overlap.

- **Generative AI-Enhanced Microcalcification Detection**
  - Matches confirmed from title: problem framing, application domain (2 axes); mechanism unknown.
  - Level 3 provisionally; could fall to Level 2 or 1 after full-text retrieval."""
    write_step(6, "Compare Against the Proposed Novelty", comparison)
    delta = (
        "Unlike Ren et al.'s validation-loss meta-reweighting and Zhou et al.'s detector-guided synthesis of adversarial negatives, "
        "NTIS assigns each existing synthetic positive a cross-fitted two-coordinate influence vector at a locked FROC operating point "
        "and admits it only when lesion utility improves without increasing real-normal tail CVaR."
    )
    verdict = "**Level 3 — Medium Overlap.** The closest mechanism is validation-gradient reweighting, while the closest problem/domain work generates or replays false-positive negatives. The combination is defensible only if the two-coordinate influence and its causal negative control are load-bearing; a generic weighted-ASCR implementation would be incremental."
    write_step(7, "Articulate the Delta", f"## Delta\n\n> {delta}\n\n## Verdict\n\n{verdict}")
    report = f"""# Verdict

{verdict}

# Delta

> {delta}

# Decomposed claim

{axes}

# Structured papers

{structured}

# Comparison result

{comparison}
"""
    REPORT.write_text(report)
    print(f"wrote {REPORT}; structured papers={len(records)}")


if __name__ == "__main__":
    main()
