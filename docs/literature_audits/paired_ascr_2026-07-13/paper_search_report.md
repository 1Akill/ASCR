# Paired-ASCR Paper Search Report

Date: 2026-07-13 UTC

## Search coverage

Three queries searched arXiv, DBLP, OpenAlex, OpenReview, Semantic Scholar, and Crossref for 2024–2026 work. There were 50 source records before deduplication. DBLP failed with an SSL EOF error; OpenAlex timed out on two queries; OpenReview returned no matches and rate-limit retries. IdeaSpark's earlier run additionally covered 35 literature-table papers and 108 collision records.

## Most relevant results

| Paper | Date | Venue/source | Citations reported | Relevance |
|---|---:|---|---:|---|
| Counterfactual contrastive learning: robust representations via causal image synthesis | 2024-09 | arXiv/MICCAI extension | 0 in arXiv result | Paired causal counterfactuals in mammography |
| A multi-architecture study of specificity refinement and false-positive mechanism analysis in prostate MRI | 2026-06 | arXiv | — | FP mechanism, perilesional context, preserved sensitivity, five architectures |
| False Positive Sampling-based Data Augmentation for Enhanced 3D Object Detection Accuracy | 2024-03 | arXiv / IEEE IV 2025 | 1 | Augmentation explicitly driven by false positives |
| Shape Over Intensity: Directional Topological Encoding for False Positive Reduction in Intracranial Aneurysm Detection | 2026-07 | arXiv | — | FP reduction at high sensitivity using structural context |
| NeighborNet: Learning Intra- and Inter-Image Pixel Neighbor Representation for Breast Lesion Segmentation | 2024 | IEEE JBHI | 6 | Breast-lesion neighbor representation |
| RadHop-Net: A Lightweight Radiomics-to-Error Regression for False Positive Reduction in MRI Prostate Cancer Detection | 2025 | IEEE ISBI | 4 | Lightweight medical FP refinement |
| Deep learning-based breast cancer diagnosis with multiview mammography screening to reduce false positive recall rate | 2024 | Turkish J. EECS | 12 | Mammography FP reduction, different task/mechanism |
| Positive Predictive Values of Abnormality Scores from Commercial AI CAD for Mammography | 2024 | Korean J. Radiology | 16 | Clinical operating characteristics, not mechanism |

## Trends and themes

Recent work clusters around post-hoc refinement heads, mined hard negatives, causal counterfactual representation learning, and explicit topology/context descriptors. Paired causal image synthesis exists, including in mammography, but is used for domain invariance rather than lesion-context FP mediation. Medical FP-reduction papers often preserve sensitivity through matched thresholds, making Paired-ASCR's non-inferiority design important but not independently novel.

## Frequent concepts

| Concept | Approximate frequency among high-signal records |
|---|---:|
| false-positive reduction | 6 |
| augmentation / synthetic data | 4 |
| local or perilesional context | 3 |
| preserved sensitivity | 3 |
| counterfactual pairing | 1 |

## Recommended reading path

1. Counterfactual contrastive learning — closest mechanism precedent.
2. Multi-architecture specificity refinement — closest evaluation and contextual-FP precedent.
3. False Positive Sampling — strongest augmentation-based alternative explanation.
4. Shape Over Intensity — demonstrates a structurally different high-sensitivity FP solution.

## Summary

No exact collision was found for the full Paired-ASCR claim. The novelty is compositional and mechanism-specific, not ingredient-level: same-source lesion-local generative pairing + attraction-margin intervention + fixed-threshold FP/image + separate-dataset CPM non-inferiority.
