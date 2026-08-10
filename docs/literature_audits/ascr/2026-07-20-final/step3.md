# Step 3 — Abstract-Level Triage

Timestamp: 2026-07-20 UTC

Overlap is the number of plausibly matching axes among problem framing, core mechanism, key insight, and application domain. Scores are triage signals, not final verdicts.

1. **Using deep learning to construct microcalcification clusters in a mammography prediction model**
   - Date: 2025; Problem framing: microcalcification detection/segmentation; Core mechanism: U-Net/V-Net discriminative prediction; Key insight: improve tiny-calcification localization; Application domain: mammography; Overlap score: 2; Source: Semantic Scholar `8d80f87d5815a078bda62adc1d48c7af41153e3a`.
2. **Controllable synthesis of dermoscopic images using diffusion models for enhanced CAD**
   - Date: 2026; Problem framing: controllable lesion synthesis for augmentation; Core mechanism: text-to-image diffusion, dynamic prompts and region-aware tuning; Key insight: attribute-rich control improves synthetic utility; Application domain: dermoscopy; Overlap score: 1; Source: Semantic Scholar `651d9941280661b0d0d0af242ce03e73516d383c`.
3. **Targeted False Positive Synthesis via Detector-guided Adversarial Diffusion Attacker for Robust Polyp Detection**
   - Date: 2025; Problem framing: synthesize difficult negatives to improve a detector; Core mechanism: negative-centric diffusion plus detector-guided adversarial attack; Key insight: target FP modes rather than only lesion diversity; Application domain: colonoscopy; Overlap score: 1; Source: Semantic Scholar `5aafe5b4dafe79909b5fc97aa5a0b41eae9c8aa5`.
4. **Advancing Neurodiagnostic with Generative AI: Synthetic Data-Driven Lesion Detection in MRI**
   - Date: 2025; Problem framing: review of synthetic data for lesion detection; Core mechanism: survey of GAN/diffusion methods; Key insight: synthesis may mitigate scarcity; Application domain: brain MRI; Overlap score: 1; Source: Semantic Scholar `a574d6e29428457e03babe9c54bc7dac690c80c2`.
5. **Synthetic data of simulated microcalcification clusters to train and explain deep learning detection models in contrast-enhanced mammography**
   - Date: 2022; Problem framing: insert realistic simulated clusters for detector training; Core mechanism: 3D voxel cluster simulation and image insertion; Key insight: match real cluster count/size distributions; Application domain: CEM microcalcifications; Overlap score: 3; Source: Semantic Scholar `e74a0ba266cfd56b9136d5034654037f7ca83061` / DOI `10.1117/12.2621195`.
6. **Unsupervised Lesion Detection via Image Restoration with a Normative Prior**
   - Date: 2020-05; Problem framing: detect lesions as deviations from healthy reconstruction; Core mechanism: normative latent-variable restoration; Key insight: healthy anatomy is a useful prior; Application domain: medical images; Overlap score: 1; Source: arXiv `2005.00031`.
7. **Accurate Detection of Mediastinal Lesions with nnDetection**
   - Date: 2023-03; Problem framing: supervised lesion detection; Core mechanism: adapted nnDetection; Key insight: pseudo masks and large patches improve localization; Application domain: CT; Overlap score: 0; Source: arXiv `2303.11214`.
8. **Lesion detection in contrast enhanced spectral mammography**
   - Date: 2022-07; Problem framing: detect/classify CESM lesions; Core mechanism: discriminative CAD; Key insight: multi-centre training; Application domain: mammography; Overlap score: 1; Source: arXiv `2207.09692`.
9. **Maximum-Likelihood Estimation of Glandular Fraction for Mammography and its Effect on Microcalcification Detection**
   - Date: 2023-04; Problem framing: estimate glandular fraction and assess calcification detection; Core mechanism: physical maximum-likelihood model; Key insight: local density affects detectability; Application domain: mammography; Overlap score: 1; Source: arXiv `2304.09272`.
10. **Brain Lesion Synthesis via Progressive Adversarial Variational Auto-Encoder**
   - Date: 2022-08; Problem framing: lesion synthesis for scarce-data segmentation; Core mechanism: progressive adversarial VAE; Key insight: synthesize lesion-containing training cases; Application domain: brain MRI; Overlap score: 1; Source: arXiv `2208.03203`.
11. **Generative AI-Enhanced Microcalcification Detection in FFDM: Reducing False Positives with High Sensitivity**
   - Date: 2026; Problem framing: refine calcification segmentation to reduce FP while retaining sensitivity; Core mechanism: generative removal/reconstruction with segmentation structural prior; Key insight: generated calcification-free counterfactuals can reject FP; Application domain: full mammography; Overlap score: 2; Source: DOI `10.21203/rs.3.rs-7839897/v1`.
12. **Applying Multiple Instance Learning for Breast Cancer Lesion Detection in Mammography Images**
   - Date: 2024; Problem framing: mammographic lesion detection; Core mechanism: multiple-instance learning; Key insight: weak bag supervision; Application domain: mammography; Overlap score: 1; Source: DOI `10.5220/0012689500003699`.
13. **Contrastive Learning in Lesion Detection for Mammography Screening Programs Explained with XAI**
   - Date: 2026; Problem framing: mammography lesion detection; Core mechanism: contrastive representation learning and XAI; Key insight: representation separation; Application domain: mammography; Overlap score: 1; Source: DOI `10.5220/0014720400004015`.
14. **Patterns of Microcalcification in Mammography Done In Benign and Malignant Breast Lesions**
   - Date: 2020; Problem framing: characterize calcification patterns; Core mechanism: observational analysis; Key insight: morphology relates to pathology; Application domain: mammography; Overlap score: 1; Source: DOI `10.18535/jmscr/v8i12.17`.
15. **Detection of Suspicious Microcalcification Clusters in Mammography: A Patch Classification Approach**
   - Date: 2025; Problem framing: patch-based microcalcification detection; Core mechanism: patch classifier; Key insight: local patch evidence identifies clusters; Application domain: mammography; Overlap score: 2; Source: DOI `10.23919/fruct67853.2025.11239086`.
16. **Improving Diagnostic Accuracy for Oral Cancer with Inpainting Synthesis Lesions Generated Using Diffusion Models**
   - Date: 2025; Problem framing: lesion inpainting for classifier augmentation; Core mechanism: fine-tuned diffusion inpainting; Key insight: realistic inserted lesions improve diagnosis; Application domain: oral images; Overlap score: 1; Source: Semantic Scholar `c718dab3b55a69bc95b6dd2c18f7b8a90a494bf6`.
17. **Bi-Directional MS Lesion Filling and Synthesis Using DDIM-based Lesion Repainting**
   - Date: 2024/2025; Problem framing: add or remove lesions while preserving patient anatomy; Core mechanism: mask-conditioned DDPM/DDIM with RePaint replacement; Key insight: one model can support lesion filling and synthesis; Application domain: brain MRI; Overlap score: 2; Source: Semantic Scholar `32f32dcf4524746d8b46b602e1317704a3773875` / SPIE DOI `10.1117/12.3047407`.
18. **LeFusion: Controllable Pathology Synthesis via Lesion-Focused Diffusion Models**
   - Date: 2024; Problem framing: insert controllable lesions into normal scans; Core mechanism: lesion-focused loss, forward-diffused background replacement, histogram and mask control; Key insight: do not spend model capacity regenerating healthy anatomy; Application domain: 3D CT/MRI lesion synthesis; Overlap score: 3; Source: arXiv `2403.14066`, ICLR 2025 Spotlight.
19. **MED-INPAINT**
   - Date: 2023; Problem framing: deterministic medical image inpainting; Core mechanism: multi-level conditional DDPM with adaptive contrast priors; Key insight: contrast priors accelerate and stabilize lesion-region synthesis; Application domain: pelvic MRI; Overlap score: 2; Source: DOI `10.1109/medai59581.2023.00061`.
20. **Enhancing Lesion Segmentation via Medical Image-Mask Pair Synthesis using Phenotype-Conditioned Diffusion Models**
   - Date: 2026; Problem framing: image-mask pair synthesis for segmentation augmentation; Core mechanism: phenotype-conditioned diffusion; Key insight: phenotype balancing improves diversity; Application domain: medical lesion segmentation; Overlap score: 1; Source: Semantic Scholar `c4895fa0d9176628b359a9a79f996d6e03d616fd`.
21. **Fréchet Radiomic Distance (FRD)**
   - Date: 2024-12; Problem framing: compare medical image distributions; Core mechanism: Fréchet distance over standardized radiomics; Key insight: natural-image embeddings miss anatomy; Application domain: medical image generation evaluation; Overlap score: 1; Source: arXiv `2412.01496`.
22. **TransMorph**
   - Date: 2021-11; Problem framing: unsupervised medical registration; Core mechanism: transformer registration; Key insight: long-range correspondence; Application domain: medical imaging; Overlap score: 0; Source: arXiv `2111.10480`.
23. **Data synthesis and adversarial networks: A review and meta-analysis in cancer imaging**
   - Date: 2021-07; Problem framing: synthesis for cancer imaging; Core mechanism: review/meta-analysis; Key insight: synthesis addresses scarcity and shift; Application domain: cancer imaging; Overlap score: 1; Source: arXiv `2107.09543`.
24. **Cross-dimensional transfer learning in medical image segmentation with deep learning**
   - Date: 2023-07; Problem framing: transfer 2D models to 2D/3D segmentation; Core mechanism: cross-dimensional transfer; Key insight: reuse natural-image supervision; Application domain: medical segmentation; Overlap score: 0; Source: arXiv `2307.15872`.
25. **GAN-GA**
   - Date: 2023/2024; Problem framing: generate medical images under data scarcity; Core mechanism: GAN optimized with genetic algorithm; Key insight: evolutionary optimization may improve GAN generation; Application domain: medical imaging; Overlap score: 1; Source: arXiv `2401.00314`.
26. **High-Fidelity Image Synthesis from Pulmonary Nodule Lesion Maps using Semantic Diffusion Model**
   - Date: 2023; Problem framing: lesion-map-conditioned CT synthesis; Core mechanism: semantic diffusion; Key insight: masks provide controllable pathology layout; Application domain: lung CT; Overlap score: 1; Source: DOI `10.33140/jeee.02.04.12`.
27. **DSFace: Conditional Diffusion Inpainting for Sketch-to-Face Synthesis**
   - Date: 2025; Problem framing: sketch-to-face synthesis; Core mechanism: conditional diffusion inpainting; Key insight: spatial condition controls face completion; Application domain: natural faces; Overlap score: 0; Source: DOI `10.1109/icip55913.2025.11084626`.
28. **Lesion region inpainting: pseudo-healthy image synthesis in intracranial infection imaging**
   - Date: 2024; Problem framing: remove lesions while preserving subject identity; Core mechanism: lesion-region GAN inpainting; Key insight: restrict changes to pathology; Application domain: brain imaging; Overlap score: 1; Source: DOI `10.3389/fmicb.2024.1453870`.
29. **Dual-Manifold Gradient Rectification: Reconciling Topology and Texture in Industrial Anomaly Synthesis**
   - Date: 2026; Problem framing: synthesize defects without violating structured backgrounds; Core mechanism: dual-manifold diffusion trajectory rectification; Key insight: topology and stochastic defect texture conflict and must be coupled during sampling; Application domain: industrial anomaly synthesis; Overlap score: 3; Source: DOI `10.1109/ACCESS.2026.3661342`, IEEE Access.
30. **Simple Guidance Mechanisms for Discrete Diffusion Models**
   - Date: 2024-12; Problem framing: controllable discrete diffusion; Core mechanism: classifier/free guidance derivations; Key insight: uniform noise improves guidability; Application domain: discrete data; Overlap score: 0; Source: arXiv `2412.10193`.
31. **Generating Non-Stationary Textures using Self-Rectification**
   - Date: 2024-01; Problem framing: refine edited target textures; Core mechanism: pretrained diffusion and self-attention rectification; Key insight: align synthesis with a reference while retaining target structure; Application domain: natural textures; Overlap score: 1; Source: arXiv `2401.02847`.
32. **DDGM: Diffusive Denoising of Gradient-based Minimization**
   - Date: 2023-07; Problem framing: solve inverse problems with a denoiser prior; Core mechanism: alternate gradient minimization, noise injection and denoising; Key insight: combine data fidelity with a learned prior without backpropagating through the denoiser; Application domain: inverse problems; Overlap score: 1; Source: arXiv `2307.04946`.
33. **Token Perturbation Guidance for Diffusion Models**
   - Date: 2025-06; Problem framing: training-free diffusion guidance; Core mechanism: norm-preserving token perturbation; Key insight: internal representations can supply condition-agnostic guidance; Application domain: natural image generation; Overlap score: 1; Source: arXiv `2506.10036`.
34. **Dual Diffusion Architecture for Fisheye Image Rectification**
   - Date: 2023-01; Problem framing: synthetic-to-real fisheye rectification; Core mechanism: paired synthetic and unlabeled real dual diffusion; Key insight: common noise space improves domain transfer; Application domain: fisheye images; Overlap score: 1; Source: arXiv `2301.11785`.
35. **Hrdreamer: High-Resolution Texture Generation with Multi-Scale Hierarchical Diffusion Guidance**
   - Date: 2025/2026; Problem framing: high-resolution texture generation; Core mechanism: hierarchical multi-scale diffusion guidance; Key insight: multiple scales preserve global structure and texture; Application domain: natural textures; Overlap score: 1; Source: DOI `10.2139/ssrn.5338599`.
36. **Dual-Branch Wavelet Diffusion Models with Dual-Prior Refinement for Underwater Image Enhancement**
   - Date: 2024/2025; Problem framing: underwater restoration; Core mechanism: wavelet dual branches and dual priors; Key insight: separate structure and detail restoration; Application domain: underwater imaging; Overlap score: 1; Source: SSRN DOI family `10.2139/ssrn.4766632`.
37. **Diffusion rectification for texture-faithful ultrasound to histology virtual biopsy**
   - Date: 2026; Problem framing: preserve texture in cross-modality synthesis; Core mechanism: diffusion rectification; Key insight: rectify synthesis for histologic texture; Application domain: ultrasound/histology; Overlap score: 1; Source: DOI `10.1117/12.3119186`.
38. **Joint Holistic and Lesion Controllable Mammogram Synthesis via GCDM**
   - Date: 2025-07; Problem framing: holistic mammogram and localized mass synthesis; Core mechanism: soft semantic mask plus gated top-k radiomic/geometric conditioning; Key insight: jointly model breast–lesion relationships and lesion attributes; Application domain: VinDr-Mammo mass synthesis; Overlap score: 3; Source: arXiv `2507.19201`, DOI `10.1145/3746027.3755292`.
39. **Blended Diffusion for Text-driven Editing of Natural Images**
   - Date: 2022; Problem framing: local mask-based image editing; Core mechanism: CLIP gradient guidance plus stepwise blending of correctly noised source exterior; Key insight: gradient guidance needs exact spatial background preservation; Application domain: natural images; Overlap score: 2; Source: model-recall, verified CVPR 2022 full text.
40. **RePaint: Inpainting using Denoising Diffusion Probabilistic Models**
   - Date: 2022; Problem framing: arbitrary-mask image inpainting; Core mechanism: combine generated unknown pixels with forward-noised known pixels and resample; Key insight: inference-time conditioning can reuse an unconditional prior; Application domain: natural images; Overlap score: 1; Source: model-recall, verified CVPR 2022 full text.
