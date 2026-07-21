# 第 2 步——检索与去重

时间：2026-07-15 UTC

## 检索式

1. 原始问题：`mammography microcalcification synthetic lesion generation anatomy preservation`
2. 宽领域：`medical image lesion synthesis diffusion`
3. 方法特征：`dual diffusion priors gradient guidance sampling lesion insertion preserve background`

年份范围：2020–2026。首次统一调用 Semantic Scholar、OpenAlex、arXiv、OpenReview、Crossref 和 DBLP 时，因持续限流等待和 SSL 失败而终止。随后使用 arXiv、Crossref 和 DBLP 完成了三条必要检索式；DBLP 没有返回匹配结果。Semantic Scholar、OpenAlex 和 OpenReview 覆盖不完整属于检索限制，不能作为“没有相关先前工作”的证据。

## 去重方法

先将题目统一为小写并合并多余空白，再合并 DOI/预印本不同版本造成的重复记录。在线检索得到 42 条唯一记录，随后补充两篇高置信度模型记忆文献：RePaint 和 Blended Diffusion。

## 合并后的文献集合（44 篇）

1. FFPDG: Fast, Fair and Private Data Generation
2. MammoWise: Multi-Model Local RAG Pipeline for Mammography Report Generation
3. Synthetic Generation and Latent Projection Denoising of Rim Lesions in Multiple Sclerosis
4. Privacy Measurement in Tabular Synthetic Data: State of the Art and Future Research Directions
5. On LLMs-Driven Synthetic Data Generation, Curation, and Evaluation: A Survey
6. Spatial Matching of 2D Mammography Images and Specimen Radiographs
7. Lesion-Aware Generative Artificial Intelligence for Virtual Contrast-Enhanced Mammography in Breast Cancer
8. Unsupervised Lesion Detection via Image Restoration with a Normative Prior
9. Evaluation of microcalcification contrast in clinical images for digital mammography and synthetic mammography
10. Patterns of Microcalcification in Mammography Done In Benign and Malignant Breast Lesions
11. Improving Mammography Classification in Multicenter Federated Learning through Synthetic Data Generation
12. Synthetic Data Generation Through Image Translation for Improving Out-of-domain MRI Lesion Segmentation
13. The creation of a large set of realistic synthetic microcalcification clusters for simulation in mammography images
14. GRACE: synthetic data generation with row-geometry preservation and target covariance alignment
15. Optimization of microcalcification cluster detection in digital breast tomosynthesis and synthetic mammography
16. Fréchet Radiomic Distance (FRD)
17. TransMorph
18. Data synthesis and adversarial networks: A review and meta-analysis in cancer imaging
19. Cross-dimensional transfer learning in medical image segmentation
20. GAN-GA
21. Test-time generative augmentation for medical image segmentation
22. Test-Time Adaptable Neural Networks for Robust Medical Image Segmentation
23. Uncertainty-aware multi-view co-training for semi-supervised medical image segmentation
24. High-Fidelity Image Synthesis from Pulmonary Nodule Lesion Maps using Semantic Diffusion Model
25. Bi-Directional MS Lesion Filling and Synthesis Using DDIM-based Lesion Repainting
26. OSASIS-Transformer
27. Enhancing Lesion Segmentation via Medical Image-Mask Pair Synthesis using Phenotype-Conditioned Diffusion Models
28. Pseudo-healthy image synthesis via location-guided diffusion models for focal cortical dysplasia
29. Conditional Diffusion Models for Semantic 3D Medical Image Synthesis (Med-DDPM)
30. Simple Guidance Mechanisms for Discrete Diffusion Models
31. Weak Diffusion Priors Can Still Achieve Strong Inverse-Problem Performance
32. Self-Rectifying Diffusion Sampling with Perturbed-Attention Guidance
33. Improving Sample Quality of Diffusion Models Using Self-Attention Guidance
34. Token Perturbation Guidance for Diffusion Models
35. GradCheck
36. Gradient-Free Classifier Guidance for Diffusion Model Sampling
37. Infrared Monocular Depth Estimation Based on Radiation Field Gradient Guidance
38. DiGCHyNet
39. Flexible Bayesian Last Layer Models Using Implicit Priors and Diffusion Posterior Sampling
40. Divide-and-Conquer Posterior Sampling for Denoising Diffusion Priors
41. Diffusion posterior sampling for tomographic reconstruction with mixed resolution priors
42. Super-Sparse-Sampling Photoacoustic Microscopy Boosted by Generative Diffusion Priors
43. RePaint: Inpainting using Denoising Diffusion Probabilistic Models——来源：模型记忆，已通过 arXiv:2201.09865 核验
44. Blended Diffusion for Text-driven Editing of Natural Images——来源：模型记忆，已通过 arXiv:2111.14818 核验
