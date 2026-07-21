# Step 6 — Comparison Against Proposed Novelty

Timestamp: 2026-07-20 UTC

- **Proposed work**
  - Title: ASCR for mammographic microcalcification synthesis
  - Date: 2026
  - Source: `/root/code/DMGR`
  - Problem framing: synthesize microcalcification patches while preserving anatomy and spatial support, then evaluate patient-disjoint frozen FROC.
  - Core mechanism: Global anatomy and Local lesion diffusion priors coupled during sampling by gradient/score rectification plus support-exterior hard projection.
  - Key insight: anatomy topology and sparse high-frequency lesion texture require separate priors and controlled trajectory coupling.
  - Application domain: mammographic microcalcification synthesis and patch-level detection.

- **Prior work A**
  - Title: Dual-Manifold Gradient Rectification: Reconciling Topology and Texture in Industrial Anomaly Synthesis
  - Date: 2026
  - Source: DOI `10.1109/ACCESS.2026.3661342`
  - Problem framing: anomaly synthesis under topology–texture conflict.
  - Core mechanism: dual-manifold diffusion trajectory gradient rectification.
  - Key insight: structured topology and stochastic high-frequency anomaly texture should be separately modeled and dynamically reconciled.
  - Application domain: industrial inspection.
  - Axes matching: 3/4; Level 2 — High Overlap (*one axis differs*).

- **Prior work B**
  - Title: Joint Holistic and Lesion Controllable Mammogram Synthesis via GCDM
  - Date: 2025
  - Source: arXiv `2507.19201`; DOI `10.1145/3746027.3755292`
  - Problem framing: jointly synthesize mammogram anatomy and localized lesions.
  - Core mechanism: one latent diffusion model with soft semantic mask and gated radiomic/geometric conditioning.
  - Key insight: global anatomy and fine lesion properties need separate conditioning channels.
  - Application domain: VinDr-Mammo mass synthesis.
  - Axes matching: 3/4; Level 2 — High Overlap (*one axis differs*).

- **Prior work C**
  - Title: LeFusion
  - Date: 2024/2025
  - Source: arXiv `2403.14066`; ICLR 2025 Spotlight
  - Problem framing: background-preserving controllable lesion synthesis.
  - Core mechanism: lesion-focused diffusion objective, forward-noised background replacement and histogram/mask control.
  - Key insight: normal anatomy should be preserved rather than regenerated.
  - Application domain: lung CT and cardiac MRI.
  - Axes matching: 2/4; Level 3 — Medium Overlap (*two axes differ*).

- **Prior work D**
  - Title: Blended Diffusion
  - Date: 2022
  - Source: CVPR 2022
  - Problem framing: mask-local image editing with exact background preservation.
  - Core mechanism: CLIP-gradient diffusion guidance plus per-step source-exterior blending.
  - Key insight: gradient guidance requires hard spatial preservation.
  - Application domain: natural images.
  - Axes matching: 2/4; Level 3 — Medium Overlap (*two axes differ*).

- **Prior work E**
  - Title: Bi-Directional MS Lesion Filling and Synthesis
  - Date: 2024/2025
  - Source: arXiv `2410.05027`; SPIE Medical Imaging
  - Problem framing: add/remove lesions while preserving patient anatomy.
  - Core mechanism: one mask-conditioned DDPM/DDIM with separate target and repaint masks.
  - Key insight: separate edit intent from editable spatial support.
  - Application domain: brain MRI.
  - Axes matching: 2/4; Level 3 — Medium Overlap (*two axes differ*).

- **Prior work F**
  - Title: Synthetic microcalcification clusters for CEM
  - Date: 2022
  - Source: DOI `10.1117/12.2621195`
  - Problem framing: synthesize microcalcification clusters for mammography detector training.
  - Core mechanism: 3D voxel simulation and insertion.
  - Key insight: clinically matched cluster morphology supports useful augmentation.
  - Application domain: mammographic microcalcifications.
  - Axes matching: 3/4; Level 2 — High Overlap (*one axis differs*).

- **Prior work G**
  - Title: RePaint
  - Date: 2022
  - Source: CVPR 2022; arXiv `2201.09865`
  - Problem framing: arbitrary-mask inpainting.
  - Core mechanism: unconditional prior plus known-region replacement and resampling.
  - Key insight: inference-time spatial conditioning can preserve known content without retraining.
  - Application domain: natural images.
  - Axes matching: 1/4; Level 4 — Low Overlap (*three axes differ*).

Overall level is the minimum across prior works: **Level 2 — High Overlap**.

