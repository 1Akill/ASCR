# Step 5 — Full-paper deep dive

Timestamp: 2026-08-03 UTC

## 1. Dual-Manifold Gradient Rectification (DMGR)

- **Problem framing (verified as far as accessible):** industrial anomaly synthesis under a topology–texture conflict, where stochastic defect texture must not corrupt structured backgrounds.
- **Core mechanism (verified as far as accessible):** deterministic rectification of a diffusion trajectory using topology and texture manifold gradients rather than monolithic inpainting or heuristic blending.
- **Key insight:** structured background topology and high-frequency anomaly texture conflict when represented by one generation trajectory.
- **Application domain / venue:** industrial anomaly synthesis; IEEE Access, 2026; DOI `10.1109/ACCESS.2026.3661342`.
- **Assumptions and scope:** industrial defects rather than medical lesions; accessible material provides no patient-disjoint FROC, mammographic morphology or clinical external-validation evidence.
- **Closest-passage evidence:** the accessible abstract uses the phrases “topological–textural conflict”, “deterministic trajectory rectification”, and contrasts the method with “heuristic blending or monolithic inpainting”.
- **Evidence limitation:** Crossref verified title, authors, venue and DOI. `fetch_paper.sh` failed on the IEEE PDF with HTTP 418, so this is explicitly not represented as a completed full-PDF read.
- **Refined overlap:** problem framing = match at the general anomaly-synthesis level; core mechanism = match; key insight = match; domain = differ. **Three axes match.**

## 2. GCDM

- **Problem framing (verified):** synthesize complete mammograms with localized, controllable masses while retaining breast–lesion anatomical coherence.
- **Core mechanism (verified):** one latent diffusion model concatenates a blurred three-channel breast/lesion/background mask with the noisy latent; a gated top-k branch cross-attends to selected geometric and 67-dimensional radiomic lesion features.
- **Key insight (verified):** global semantic masks provide coarse anatomical consistency, while gated geometric/radiomic conditions provide fine lesion control.
- **Application domain / venue:** VinDr-Mammo mass synthesis at 256×256 in the main experiments; ACM Multimedia 2025; arXiv `2507.19201`, DOI `10.1145/3746027.3755292`.
- **Assumptions and scope:** masses rather than microcalcifications; one holistic latent model; no exact equality guarantee outside an insertion support; evaluation emphasizes FID, PA, Breast IoU and Mass IoU rather than downstream patient-disjoint microcalcification FROC.
- **Closest-passage evidence:** Introduction contributions; §3.2–3.3 and Eqs. 5–8 define soft-mask concatenation and gated geometric/radiomic conditioning; §4 reports VinDr-Mammo FID and IoU endpoints.
- **Refined overlap:** problem = match; core = differ; key insight = match; domain = match at mammography level. **Three axes match.**

## 3. LeFusion

- **Problem framing (verified):** synthesize lesion–mask pairs from lesion-free scans while preserving complex normal anatomy and improve downstream segmentation.
- **Core mechanism (verified):** a lesion-focused diffusion loss predicts masked lesion noise; every reverse step replaces the exterior with the corresponding forward-diffused real background; histogram and mask conditioning control lesion texture and geometry.
- **Key insight (verified):** regenerating normal anatomy wastes capacity and risks corruption in data-limited medical settings, so generation should focus on the lesion region.
- **Application domain / venue:** lung nodule CT and cardiac lesion MRI; ICLR 2025 Spotlight; arXiv `2403.14066`.
- **Assumptions and scope:** one lesion generator for 3D volumes; no independent global-anatomy diffusion prior and no gradient coupling between two frozen priors; downstream endpoint is segmentation rather than mammographic microcalcification FROC.
- **Closest-passage evidence:** §3.1 Eq. 1 combines reverse-diffused foreground and forward-diffused background, Eq. 2 masks the training loss, and §3.2 Eq. 3 adds histogram cross-attention; §4 reports nnU-Net and SwinUNETR improvements.
- **Refined overlap:** problem = match; core = partial/differ; key insight = match; domain = partial medical match. **Two axes match.**

## 4. MSRepaint

- **Problem framing (verified):** insert or remove MS lesions in T1/FLAIR while preserving subject anatomy.
- **Core mechanism (verified):** a mask-conditioned DDPM/DDIM uses a target pathology mask and a separate repaint mask; at each reverse step Eq. 1 replaces all exterior pixels with a forward-noised source image.
- **Key insight (verified):** a conditional model can support both lesion filling and synthesis, while a separate repaint support preserves unedited anatomy.
- **Application domain / venue:** brain MRI; SPIE Medical Imaging 2025 / arXiv `2410.05027`.
- **Assumptions and scope:** 66 training subjects, 15 lesion-filling test subjects, and synthesis using 10 healthy subjects plus masks from 10 MS subjects; no independent anatomy/lesion priors; downstream augmentation remained future work in this version.
- **Closest-passage evidence:** §2.1 defines the target mask; §2.2 Eq. 1 states that pixels outside the repaint mask are preserved; §3 reports a synthesis-mask DSC of 0.832±0.049 over 10 test subjects and labels downstream work as future evaluation.
- **Refined overlap:** problem = match; core = partial; key insight = match; domain = partial medical match. **Two axes match.**

## 5. Van Camp et al. 2025

- **Problem framing (verified):** test whether simulated microcalcification clusters can improve lesion detection/classification in contrast-enhanced mammography (CEM).
- **Core mechanism (verified):** image-specific microcalcification clusters are simulated in lesion-free low-energy images using local texture/radiomic features, paired enhancement is inserted into recombined images, and Mask R-CNN is trained on varying real/synthetic mixtures.
- **Key insight (verified):** tailored synthetic data can improve rare-lesion sensitivity when real data are scarce, but the amount and class distribution control a sensitivity–precision trade-off.
- **Application domain / venue:** CEM; Journal of Medical Imaging 12(S2), 2025; DOI `10.1117/1.JMI.12.S2.S22006`.
- **Assumptions and scope:** 782 lesion-free patients for synthesis, 850 real training patients, 212 internal-validation and 279 external-validation patients; ROI-level detection/classification; above 40% real training data the synthetic-data benefit plateaued; normals without suspicious findings were not included in final validation.
- **Closest-passage evidence:** Abstract reports that adding synthetic data improved sensitivity but decreased precision; §2.1 gives patient-disjoint splits; §4.2 states that benefits plateau above 40% real data and that broader multi-centre/vendor validation including normal breasts remains needed.
- **Refined overlap:** problem = match; core = differ; key insight = match; domain = match. **Three axes match.**

## 6. Van Camp et al. 2022

- **Problem framing (verified from publisher metadata/abstract):** simulate microcalcification clusters for CEM detector training and explanation.
- **Core mechanism:** 3D voxel-cluster simulation followed by image insertion; the accessible record does not indicate diffusion or trajectory-gradient rectification.
- **Key insight:** matching real cluster count and size distributions can create controlled, useful augmentation.
- **Application domain / venue:** CEM microcalcifications; SPIE Medical Imaging 2022; DOI `10.1117/12.2621195`.
- **Assumptions and scope:** accessible abstract reports 500 simulated clusters; full paper was blocked by the publisher's Incapsula page.
- **Closest-passage evidence:** the abstract reports that the size and calcification-count ranges of the 500 simulations followed real-cluster distributions.
- **Evidence limitation:** the SPIE PDF and HTML page were inaccessible, so mechanism and scope are based only on verified metadata and abstract; no full-PDF claim is made.
- **Refined overlap:** problem = match; core = differ; key insight = match; domain = match. **Three axes match.**

## Retrieval failures retained for audit

- DMGR: `curl: (22) The requested URL returned error: 418` and `FAILED: download error for https://xplorestaging.ieee.org/ielx8/6287639/11323511/11372704.pdf?arnumber=11372704`.
- Van Camp et al. 2022: SPIE returned an Incapsula block page; the invalid HTML-as-PDF cache was removed after the failure was logged.
- Van Camp et al. 2025: the direct PMC PDF endpoint returned HTML, so the complete PMC HTML article was used instead; the invalid HTML-as-PDF cache was removed.
