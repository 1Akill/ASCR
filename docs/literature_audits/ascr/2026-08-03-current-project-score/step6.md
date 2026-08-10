# Step 6 — Structured four-axis comparison

Timestamp: 2026-08-03 UTC

- **Proposed work**
  - Title: ASCR: anatomy–microcalcification dual-prior score rectification
  - Date: Current project state, 2026-08-03
  - Source: `/root/code/CURRENT_STATUS.md`
  - Problem framing: Generate positive mammographic microcalcification patches for patient-disjoint lesion detection, evaluated by five-seed frozen FROC and fixed-threshold external transfer with realized normal-patch FP burden.
  - Core mechanism: Separate frozen Global anatomy and Local microcalcification diffusion priors, couple them through lesion-support score/predicted-x0 rectification, preserve the exact support exterior, and in v3 calibrate residual strength to a real-reference conditional distribution.
  - Key insight: Generic visual fidelity is insufficient; anatomy and sparse lesion texture should be represented separately and judged by downstream utility plus false-positive transfer.
  - Application domain: Patch-level microcalcification synthesis/detection in mammography; no validated clinical full-mammogram claim.

- **Prior work A**
  - Title: Dual-Manifold Gradient Rectification: Reconciling Topology and Texture in Industrial Anomaly Synthesis
  - Date: 2026
  - Source: https://doi.org/10.1109/ACCESS.2026.3661342
  - Problem framing: Synthesize anomalies without corrupting structured normal topology.
  - Core mechanism: Rectify diffusion trajectories using topology and texture manifold gradients.
  - Key insight: Structured topology and stochastic high-frequency anomaly texture conflict in a monolithic trajectory.
  - Application domain: Industrial anomaly synthesis.
  - Axes matching: 3/4 (problem, mechanism, insight); domain differs.
  - Level: **Level 2 — High Overlap**.

- **Prior work B**
  - Title: Joint Holistic and Lesion Controllable Mammogram Synthesis via Gated Conditional Diffusion Model
  - Date: 2025-07-25
  - Source: http://arxiv.org/abs/2507.19201v1
  - Problem framing: Joint complete-mammogram and localized lesion synthesis.
  - Core mechanism: A single latent diffusion model with a soft breast/lesion/background mask and gated geometric/radiomic conditioning.
  - Key insight: Global semantics and local lesion controls must be represented jointly.
  - Application domain: Mammographic mass synthesis on VinDr-Mammo.
  - Axes matching: 3/4 (problem, insight, mammography domain); mechanism differs.
  - Level: **Level 2 — High Overlap**.

- **Prior work C**
  - Title: LeFusion: Controllable Pathology Synthesis via Lesion-Focused Diffusion Models
  - Date: 2024-03-21
  - Source: http://arxiv.org/abs/2403.14066v2
  - Problem framing: Lesion synthesis in real normal backgrounds for downstream utility.
  - Core mechanism: A single lesion-focused diffusion model with stepwise forward-diffused background replacement and histogram/mask controls.
  - Key insight: Do not spend model capacity regenerating normal anatomy; preserve it and focus generation on lesions.
  - Application domain: Lung CT and cardiac MRI lesion synthesis.
  - Axes matching: 2/4 (problem, insight); mechanism and narrow domain differ.
  - Level: **Level 3 — Medium Overlap**.

- **Prior work D**
  - Title: MSRepaint: Multiple Sclerosis Repaint with Conditional Denoising Diffusion Implicit Model for Bidirectional Lesion Filling and Synthesis
  - Date: 2024-10-07
  - Source: http://arxiv.org/abs/2410.05027v1
  - Problem framing: Insert or remove lesions while preserving anatomy outside an editable support.
  - Core mechanism: One mask-conditioned diffusion model with a separate repaint support and stepwise noisy-source exterior replacement.
  - Key insight: Explicit spatial projection preserves subject anatomy while permitting lesion editing.
  - Application domain: Multiple-sclerosis brain MRI.
  - Axes matching: 2/4 (problem, insight); mechanism and narrow domain differ.
  - Level: **Level 3 — Medium Overlap**.

- **Prior work E**
  - Title: Impact of synthetic data on training a deep learning model for lesion detection and classification in contrast-enhanced mammography
  - Date: 2025-04-28
  - Source: https://doi.org/10.1117/1.JMI.12.S2.S22006
  - Problem framing: Use synthetic microcalcifications to improve patient-level separated CEM lesion detection/classification and test externally.
  - Core mechanism: Radiomics/texture-based cluster simulation and insertion into real lesion-free CEM, followed by Mask R-CNN training on real/synthetic mixtures.
  - Key insight: Synthetic microcalcifications help most under real-data scarcity and create a sensitivity–precision/false-positive trade-off.
  - Application domain: CEM microcalcification detection.
  - Axes matching: 3/4 (problem, insight, domain); mechanism differs.
  - Level: **Level 2 — High Overlap**.

- **Prior work F**
  - Title: Synthetic data of simulated microcalcification clusters to train and explain deep learning detection models in contrast-enhanced mammography
  - Date: 2022
  - Source: https://doi.org/10.1117/12.2621195
  - Problem framing: Simulate microcalcification clusters for CEM detector training and explanation.
  - Core mechanism: Morphology-matched 3D voxel-cluster simulation and image insertion.
  - Key insight: Clinically meaningful cluster size/count distributions enable controllable augmentation.
  - Application domain: CEM microcalcification detection.
  - Axes matching: 3/4 (problem, insight, domain); mechanism differs.
  - Level: **Level 2 — High Overlap**.

The minimum level is **Level 2 — High Overlap**. No verified paper matches all four axes, but four candidates match three axes, so the novelty is defensible only through a narrow, explicit delta.
