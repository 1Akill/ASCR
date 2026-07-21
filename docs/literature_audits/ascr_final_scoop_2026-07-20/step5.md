# Step 5 — Full-Paper Deep Dive

Timestamp: 2026-07-20 UTC

## 1. Dual-Manifold Gradient Rectification

- **Problem framing (verified as far as accessible)**: industrial anomaly synthesis under a topology–texture conflict, where stochastic defects must not corrupt structured backgrounds.
- **Core mechanism**: dual-manifold gradient rectification during a diffusion trajectory. The accessible abstract explicitly contrasts the method with heuristic blending and monolithic inpainting.
- **Key insight**: structured background topology and high-frequency anomaly texture are incompatible if modeled as one trajectory.
- **Application domain / venue**: industrial anomaly synthesis; IEEE Access 2026; DOI `10.1109/ACCESS.2026.3661342`.
- **Assumptions and scope**: industrial defects, not medical lesions; no evidence in the accessible metadata of patient-disjoint FROC, microcalcification morphology, or clinical external evaluation.
- **Evidence limitation**: Crossref and DBLP verified title, authors, venue and DOI. Both IEEE PDF endpoints returned HTTP 418 through `fetch_paper.sh`; Semantic Scholar supplied the abstract but then rate-limited exact-title metadata retrieval. This record is not presented as a completed full-PDF read.
- **Closest passage evidence**: the abstract describes a “topological–textural conflict” and a “deterministic trajectory rectification” alternative to “heuristic blending or monolithic inpainting.”
- **Refined overlap**: problem framing = match at the general anomaly-synthesis level; core mechanism = match; key insight = match; domain = differ. Three axes match.

## 2. GCDM

- **Problem framing (verified)**: synthesize complete mammograms with localized, controllable masses while retaining breast–lesion anatomical coherence.
- **Core mechanism (verified)**: one latent diffusion model concatenates a blurred three-channel breast/lesion/background mask with the noisy latent; a gated top-k branch cross-attends to selected geometric and 67-dimensional radiomic lesion features.
- **Key insight (verified)**: global semantic masks provide coarse anatomical consistency, while gated geometric/radiomic conditions provide fine lesion control.
- **Application domain / venue**: VinDr-Mammo mass synthesis; ACM Multimedia 2025; DOI `10.1145/3746027.3755292`, arXiv `2507.19201`.
- **Assumptions and scope**: mass rather than microcalcification synthesis; one trained holistic latent model; no hard guarantee that support-exterior pixels equal the input; paper evaluation emphasizes FID, PA, Breast IoU and Mass IoU.
- **Closest passage evidence**: Introduction contributions and §3.2–3.3; Eq. 5 concatenates `E(G(M))`, while Eqs. 6–8 define gated top-k radiomic/geometric conditioning.
- **Refined overlap**: problem = match; core mechanism = differ; key insight = match; application = partial/match at mammography level. Three axes counted as matching.

## 3. LeFusion

- **Problem framing (verified)**: synthesize lesion–mask pairs from lesion-free scans while preserving complex normal anatomy.
- **Core mechanism (verified)**: a lesion-focused diffusion loss predicts only masked lesion noise; each reverse step replaces the exterior with the corresponding forward-diffused real background; histogram conditioning controls lesion texture and mask diffusion controls location/shape.
- **Key insight (verified)**: in data-limited settings, regenerating normal anatomy wastes capacity and risks corruption; train the model only on lesion regions.
- **Application domain / venue**: lung nodule CT and cardiac lesion MRI; ICLR 2025 Spotlight; arXiv `2403.14066`.
- **Assumptions and scope**: a single lesion generator, 3D volumes, histogram-derived texture modes; no independent global anatomy diffusion prior and no loss-gradient coupling between two frozen priors.
- **Closest passage evidence**: §3.1 Eq. 1 combines reverse-diffused foreground with forward-diffused background; Eq. 2 masks the training loss; §3.2 Eq. 3 adds histogram cross-attention.
- **Refined overlap**: problem = match; core = partial/differ; key insight = match; domain = partial medical match. Two axes counted as matching.

## 4. Blended Diffusion

- **Problem framing (verified)**: edit a user-specified region of a real natural image while preserving the rest.
- **Core mechanism (verified)**: compute CLIP guidance gradients through predicted clean images, then at each diffusion step blend the guided latent with a correctly noised source-image exterior.
- **Key insight (verified)**: a soft background loss does not ensure exact preservation; spatial blending at every noise level does.
- **Application domain / venue**: natural-image text editing; CVPR 2022.
- **Assumptions and scope**: one unconditional natural-image DDPM and one CLIP objective; not lesion synthesis and not dual medical priors.
- **Closest passage evidence**: §4.1 defines gradient-guided local diffusion; §4.2 and Algorithm 2 define stepwise noisy-source blending and exact final exterior preservation.
- **Refined overlap**: problem = partial; core = match at gradient guidance plus projection; key insight = match; domain = differ. Two axes match.

## 5. Bi-Directional MS Lesion Repainting

- **Problem framing (verified)**: insert or remove MS lesions in T1/FLAIR while preserving subject anatomy.
- **Core mechanism (verified)**: a mask-conditioned DDPM/DDIM uses `M_target` for desired pathology and `M_repaint` for the editable region; Eq. 1 replaces all exterior pixels with a forward-noised source at each reverse step.
- **Key insight (verified)**: one conditional model can support lesion filling and synthesis; a separate repaint mask gives exact spatial preservation.
- **Application domain / venue**: brain MRI; SPIE Medical Imaging 2025 / arXiv `2410.05027`.
- **Assumptions and scope**: preliminary synthesis test on 10 healthy subjects; no independent anatomy and lesion priors; downstream augmentation remained future work in the paper.
- **Closest passage evidence**: §2.1 defines `M_target`; §2.2 Eq. 1 guarantees pixels outside `M_repaint` are preserved; Discussion labels results preliminary.
- **Refined overlap**: problem = match; core = partial; key insight = match; domain = partial medical match. Two axes match.

## 6. Simulated Microcalcification Clusters for CEM

- **Problem framing (verified from publisher metadata/abstract)**: construct simulated microcalcification clusters with realistic count and size distributions, insert them into mammograms, and use them for detector training/explanation.
- **Core mechanism**: 3D voxel cluster simulation followed by image insertion; no diffusion or trajectory-gradient mechanism appears in the accessible record.
- **Key insight**: matching clinically meaningful cluster morphology can create useful controlled augmentation.
- **Application domain / venue**: contrast-enhanced mammography microcalcifications; SPIE Medical Imaging 2022; DOI `10.1117/12.2621195`.
- **Assumptions and scope**: publisher PDF was unavailable in the local cache; mechanism judgment is limited to abstract and metadata.
- **Closest passage evidence**: abstract reports 500 simulated clusters whose size and calcification-count ranges follow real-cluster distributions.
- **Refined overlap**: problem = match; core = differ; key insight = match; domain = match. Three axes match.

## 7. RePaint

- **Problem framing (verified)**: free-form image inpainting under arbitrary masks.
- **Core mechanism (verified)**: use an unconditional DDPM for unknown pixels and samples from the forward-noised source for known pixels; repeated forward/backward jumps improve harmonization.
- **Key insight (verified)**: inference-time conditioning can reuse an unconditional prior without mask-specific training.
- **Application domain / venue**: CelebA-HQ and ImageNet; CVPR 2022.
- **Assumptions and scope**: no lesion prior, task loss, or medical downstream evaluation.
- **Closest passage evidence**: §4.1 Eq. 8 combines known and unknown regions; §4.2 introduces resampling.
- **Refined overlap**: problem = partial; core = partial; key insight = partial; domain = differ. One axis counted as matching.
