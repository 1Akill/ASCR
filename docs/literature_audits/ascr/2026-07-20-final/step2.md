# Step 2 — Search and Deduplicate

Timestamp: 2026-07-20 UTC

## Queries

1. Original-Problem: `mammography microcalcification lesion synthesis diffusion detection augmentation`
2. Broad-Domain: `medical image lesion synthesis diffusion inpainting`
3. Method-Signature: `dual prior diffusion gradient guidance anatomy texture rectification`

Window: 2020–2026. Sources: Semantic Scholar, OpenAlex, arXiv, OpenReview, Crossref, DBLP. Each query requested at most five results per source.

## Search errors

- OpenAlex: `[open_alex] Error: HTTPSConnectionPool(host='api.openalex.org', port=443): Max retries exceeded ... (Caused by SSLError(SSLEOFError(8, '[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol (_ssl.c:1000)')))`.
- DBLP on Query 2: `[dblp] Error: 500 Server Error: Internal Server Error for url: https://dblp.org/search/publ/api?q=medical+image+lesion+synthesis+diffusion+inpainting&format=json&h=5&f=0`.
- Semantic Scholar repeatedly returned `Rate limited. Waiting 3 seconds...`. Completed calls were retained; one later exact-title metadata call was cancelled after persistent 429 responses.
- OpenReview returned zero papers for all three queries.

No blind retry was performed after the OpenAlex and DBLP failures.

## Deduplicated search set

After normalizing case and whitespace, 37 unique titles remained from the three planned queries:

1. Using deep learning to construct microcalcification clusters in a mammography prediction model
2. Controllable synthesis of dermoscopic images using diffusion models for enhanced computer aided diagnosis and detection
3. Targeted False Positive Synthesis via Detector-guided Adversarial Diffusion Attacker for Robust Polyp Detection
4. Advancing Neurodiagnostic with Generative AI: Synthetic Data-Driven Lesion Detection in MRI
5. Synthetic data of simulated microcalcification clusters to train and explain deep learning detection models in contrast-enhanced mammography
6. Unsupervised Lesion Detection via Image Restoration with a Normative Prior
7. Accurate Detection of Mediastinal Lesions with nnDetection
8. Lesion detection in contrast enhanced spectral mammography
9. Maximum-Likelihood Estimation of Glandular Fraction for Mammography and its Effect on Microcalcification Detection
10. Brain Lesion Synthesis via Progressive Adversarial Variational Auto-Encoder
11. Generative AI-Enhanced Microcalcification Detection in Full-Field Digital Mammography: Reducing False Positives with High Sensitivity
12. Applying Multiple Instance Learning for Breast Cancer Lesion Detection in Mammography Images
13. Contrastive Learning in Lesion Detection for Mammography Screening Programs Explained with XAI
14. Patterns of Microcalcification in Mammography Done In Benign and Malignant Breast Lesions
15. Detection of Suspicious Microcalcification Clusters in Mammography: A Patch Classification Approach
16. Improving Diagnostic Accuracy for Oral Cancer with inpainting Synthesis Lesions Generated Using Diffusion Models
17. Bi-Directional MS Lesion Filling and Synthesis Using Denoising Diffusion Implicit Model-based Lesion Repainting
18. LeFusion: Controllable Pathology Synthesis via Lesion-Focused Diffusion Models
19. MED-INPAINT: Medical Image Synthesis Using Multi-Level Conditional Inpainting with a Denoising Diffusion Probabilistic Model and Adaptive Contrast Priors
20. Enhancing Lesion Segmentation via Medical Image-Mask Pair Synthesis using Phenotype-Conditioned Diffusion Models
21. Fréchet Radiomic Distance (FRD): A Versatile Metric for Comparing Medical Imaging Datasets
22. TransMorph: Transformer for unsupervised medical image registration
23. Data synthesis and adversarial networks: A review and meta-analysis in cancer imaging
24. Cross-dimensional transfer learning in medical image segmentation with deep learning
25. GAN-GA: A Generative Model based on Genetic Algorithm for Medical Image Generation
26. High-Fidelity Image Synthesis from Pulmonary Nodule Lesion Maps using Semantic Diffusion Model
27. DSFace: Conditional Diffusion Inpainting for Sketch-to-Face Synthesis
28. Lesion region inpainting: an approach for pseudo-healthy image synthesis in intracranial infection imaging
29. Dual-Manifold Gradient Rectification: Reconciling Topology and Texture in Industrial Anomaly Synthesis
30. Simple Guidance Mechanisms for Discrete Diffusion Models
31. Generating Non-Stationary Textures using Self-Rectification
32. DDGM: Solving inverse problems by Diffusive Denoising of Gradient-based Minimization
33. Token Perturbation Guidance for Diffusion Models
34. Dual Diffusion Architecture for Fisheye Image Rectification: Synthetic-to-Real Generalization
35. Hrdreamer: High-Resolution Texture Generation with Multi-Scale Hierarchical Diffusion Guidance
36. Dual-Branch Wavelet Diffusion Models with Dual-Prior Refinement for Underwater Image Enhancement
37. Diffusion rectification for texture-faithful ultrasound to histology virtual biopsy

## Live-search augmentation and model recall

- Live exact-title augmentation: `Joint Holistic and Lesion Controllable Mammogram Synthesis via Gated Conditional Diffusion Model` (GCDM), ACM Multimedia 2025, DOI `10.1145/3746027.3755292`, arXiv `2507.19201`.
- Model recall, subsequently verified from local full text: `Blended Diffusion for Text-driven Editing of Natural Images`, CVPR 2022.
- Model recall, subsequently verified from local full text: `RePaint: Inpainting using Denoising Diffusion Probabilistic Models`, CVPR 2022.

Combined corpus size: 40 unique papers.

