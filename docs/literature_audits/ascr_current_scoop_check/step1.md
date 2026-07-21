# Step 1 — Decompose the novelty

Timestamp: 2026-07-13 UTC

- Problem framing: Generate scarce mammographic lesion patches for training and evaluate them by lesion-detection CPM and FP/image on CBIS-DDSM and external INbreast.
- Core mechanism: Rectify a global/local DDPM sampling trajectory inside a lesion support with contrast, high-frequency, DC/intensity, and boundary-continuity constraints, then calibrate lesion signal before detector training.
- Key insight: A synthetic lesion must preserve lesion evidence and local anatomical continuity at the same time; visual plausibility alone is not the target.
- Application domain: Mammographic lesion detection under limited positive samples.
