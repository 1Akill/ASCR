# Paper-search combined record

Timestamp: 2026-08-03 UTC

## Queries

1. `diffusion synthetic microcalcification mammography lesion detection augmentation`
2. `mammography lesion synthesis diffusion model microcalcification`
3. `dual manifold gradient rectification diffusion sampling`

Search window: 2018–2026. The three queries produced 38 title-deduplicated records after one model-recall addition (RePaint). Full structured records are in `step3.md`; raw and merged machine-readable records are in `search_merged.json` and `triage_records.json`.

## Source coverage

- arXiv and Crossref returned records for all three queries.
- Semantic Scholar returned structured results for queries 1–2; query 3 timed out.
- DBLP and OpenReview returned zero records for all three queries.
- OpenAlex returned no captured records because all query calls timed out.

## Search failures

- `Six-source query 1: command timed out after 120018 milliseconds`
- `Five-source query 1 without OpenReview: command timed out after 180013 milliseconds`
- `OpenAlex queries 1-3: command timed out after 90016 milliseconds; no results captured`
- `Semantic Scholar query 3: command timed out after 90070 milliseconds; no results captured`

## Main themes and reading order

The closest mechanism paper is DMGR; the closest controllable mammography generator is GCDM; the closest medical background-preserving generator is LeFusion; the closest exact-support medical repainting paper is MSRepaint; and the two Van Camp papers are the closest microcalcification-domain evidence. Read these six before broader lesion-synthesis, mammography-generation and diffusion-sampling papers.

## Search conclusion

The literature supports a Level 2 high-overlap verdict. The safest contribution framing is not generic dual-manifold rectification, but mammography-specific anatomy/microcalcification specialization with exact support preservation, real-reference strength calibration and locked downstream FROC/FP evaluation.
