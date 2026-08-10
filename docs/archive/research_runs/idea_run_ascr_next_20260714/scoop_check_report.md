# Verdict

**Level 3 — Medium Overlap.** The closest mechanism is validation-gradient reweighting, while the closest problem/domain work generates or replays false-positive negatives. The combination is defensible only if the two-coordinate influence and its causal negative control are load-bearing; a generic weighted-ASCR implementation would be incremental.

# Delta

> Unlike Ren et al.'s validation-loss meta-reweighting and Zhou et al.'s detector-guided synthesis of adversarial negatives, NTIS assigns each existing synthetic positive a cross-fitted two-coordinate influence vector at a locked FROC operating point and admits it only when lesion utility improves without increasing real-normal tail CVaR.

# Decomposed claim

- **Problem framing:** Synthetic microcalcification augmentation improves recalibrated lesion-level FROC sensitivity, but produces seed-unstable false positives at a locked canonical threshold; direct hard-negative addition and lesion-context pair losses did not solve the trade-off.
- **Core mechanism:** Cross-fitted sample-level influence on a low-FP positive surrogate and normal-score-tail CVaR, followed by Pareto-safe selection/weighting.
- **Key insight:** A synthetic positive is useful only if its training gradient helps lesion detection without pushing the locked-threshold normal tail upward; generic validation loss hides this two-sided effect.
- **Application domain:** Lesion-level microcalcification detection with FP per 256×256 evaluation patch and a new independent confirmation design.

# Structured papers

- **AeroGen: Enhancing Remote Sensing Object Detection with Diffusion-Driven Data Generation**
  - Date: 2024-11-23
  - Problem framing: Remote sensing image object detection (RSIOD) aims to identify and locate specific objects within satellite or aerial imagery. 
  - Core mechanism: However, there is a scarcity of labeled data in current RSIOD datasets, which significantly limits the performance of current detection algorithms. 
  - Key insight: Although existing techniques, e.g., data augmentation and semi-supervised learning, can mitigate this scarcity issue to some extent, they are heavily dependent on high-quality labeled data and perform worse in rare object classes. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 1/4
  - Source: http://arxiv.org/abs/2411.15497v3

- **Privacy Measurement in Tabular Synthetic Data: State of the Art and Future Research Directions**
  - Date: 2023-11-29
  - Problem framing: Synthetic data (SD) have garnered attention as a privacy enhancing technology. 
  - Core mechanism: Unfortunately, there is no standard for quantifying their degree of privacy protection. 
  - Key insight: In this paper, we discuss proposed quantification approaches. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: http://arxiv.org/abs/2311.17453v1

- **Downstream Task-Oriented Generative Model Selections on Synthetic Data Training for Fraud Detection Models**
  - Date: 2024-01-01
  - Problem framing: Devising procedures for downstream task-oriented generative model selections is an unresolved problem of practical importance. 
  - Core mechanism: Existing studies focused on the utility of a single family of generative models. 
  - Key insight: They provided limited insights on how synthetic data practitioners select the best family generative models for synthetic training tasks given a specific combination of machine learning model class and performance metric. 
  - Application domain: tabular fraud/security detection
  - Overlap score: 3/4
  - Source: http://arxiv.org/abs/2401.00974v1

- **TerraGen: A Unified Multi-Task Layout Generation Framework for Remote Sensing Data Augmentation**
  - Date: 2025-10-24
  - Problem framing: Remote sensing vision tasks require extensive labeled data across multiple, interconnected domains. 
  - Core mechanism: However, current generative data augmentation frameworks are task-isolated, i.e., each vision task requires training an independent generative model, and ignores the modeling of geographical information and spatial constraints. 
  - Key insight: To address these issues, we propose \textbf{TerraGen}, a unified layout-to-image generation framework that enables flexible, spatially controllable synthesis of remote sensing imagery for various high-level vision tasks, e.g., detection, segmentation, and extraction. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 1/4
  - Source: http://arxiv.org/abs/2510.21391v1

- **Synthetic Generation and Latent Projection Denoising of Rim Lesions in Multiple Sclerosis**
  - Date: 2025-05-29
  - Problem framing: Quantitative susceptibility maps from magnetic resonance images can provide both prognostic and diagnostic information in multiple sclerosis, a neurodegenerative disease characterized by the formation of lesions in white matter brain tissue. 
  - Core mechanism: In particular, susceptibility maps provide adequate contrast to distinguish between "rim" lesions, surrounded by deposited paramagnetic iron, and "non-rim" lesion types. 
  - Key insight: These paramagnetic rim lesions (PRLs) are an emerging biomarker in multiple sclerosis. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 2/4
  - Source: http://arxiv.org/abs/2505.23353v1

- **Synthetic Data in MR Spectroscopy: Current Practices, Applications, and Considerations**
  - Date: 2026-02-26
  - Problem framing: The use of synthetic data has emerged as an essential tool in Magnetic Resonance Spectroscopy (MRS) research and applications, providing advantages for optimization of acquisition, software validation, deep learning applications, and enhanced reproducibility. 
  - Core mechanism: Importantly, synthetic data addresses challenges of limited training data availability, particularly for clinical populations, and offers controlled solutions for investigating uncertainties and unexplained variance with in vivo data. 
  - Key insight: This work provides a review and evaluation of current practices in the use and generation of synthetic data within the MRS field. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: http://arxiv.org/abs/2602.23463v2

- **FFPDG: Fast, Fair and Private Data Generation**
  - Date: 2023-06-30
  - Problem framing: Generative modeling has been used frequently in synthetic data generation. 
  - Core mechanism: Fairness and privacy are two big concerns for synthetic data. 
  - Key insight: Although Recent GAN [\cite{goodfellow2014generative}] based methods show good results in preserving privacy, the generated data may be more biased. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: http://arxiv.org/abs/2307.00161v1

- **Automatic Breast Lesion Detection and False-Positive Reduction in Ultrafast MRI for Breast Cancer Screening**
  - Date: unknown
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: https://doi.org/10.26226/m.630643c2fa816f364423c771

- **Imbalanced Multiclass Intrusion Detection on Cicids2017 Under Low False-Positive Constraints: Tstr-Selected Synthetic Augmentation with Model Benchmarking**
  - Date: 2026-04-10
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: tabular fraud/security detection
  - Overlap score: 2/4
  - Source: https://doi.org/10.1109/iccraids67816.2026.11519701

- **False Positive &amp; False Negative Mitigation in ML-Based Threat Detection**
  - Date: 2026
  - Problem framing: <jats:p>Machine learning has become an important part of cybersecurity for detecting malware, fraud, intrusions, phishing, and multiple other threats. 
  - Core mechanism: The ML systems also face challenges with false alarms (false positives) and missing detections (false negatives), which can significantly impact the effectiveness of the Security Operations Centers (SOCs). 
  - Key insight: In this paper, a detailed analysis is done of the challenges that are associated with false positives and false negatives in ML-based threat detection, while exploring the root causes and the possible mitigation strategies. 
  - Application domain: tabular fraud/security detection
  - Overlap score: 0/4
  - Source: https://doi.org/10.63282/3050-9262.ijaidsml-v7i2p111

- **False-Positive Bone Pitfall Lesion and Collateral Circulation**
  - Date: 2024-08
  - Problem framing: <jats:title>Abstract</jats:title> <jats:p>We report the case of a patient followed up for squamous cell carcinoma of the buccal floor with lymph node involvement. 
  - Core mechanism: The initial staging PET/CT revealed bone foci that were not definitively pathological in the context of a regional collateral circulation secondary to a defibrillator. 
  - Key insight: A new monitoring examination, conducted due to the rapid local progression, revealed a dissociated evolution of the bone uptake adjacent to the collateral circulation, some confirming false-positives, but one indicating a real metastasis. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: https://doi.org/10.1097/rlu.0000000000005304

- **Anomaly Detection with Improved Data Accuracy and False Positive Reduction in Distributed Wireless Sensor Network**
  - Date: unknown
  - Problem framing: <title>Abstract</title> <p>The authors have requested that this preprint be removed from Research Square.</p> 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: https://doi.org/10.21203/rs.3.rs-1230801/v1

- **5 Pilot HIV false positive classifier: synthetic data to facilitate inter-institutional data sharing**
  - Date: 2025-11-01
  - Problem framing: <jats:title>Abstract</jats:title> <jats:p>Developing clinically validated models across institutions is limited by data-sharing restrictions and risks of breaches. 
  - Core mechanism: Models trained at one institution often require retraining at others due to differences in populations and data distributions. 
  - Key insight: Synthetic datasets offer a promising solution by simulating original data without compromising patient privacy, enabling model development with larger, more diverse datasets. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: https://doi.org/10.1093/ajcp/aqaf121.432

- **QryptaShield: Quantum-Inspired Feature Selection and RL-Calibrated Federated Learning for Low-False-Positive IoT Intrusion Detection**
  - Date: 2025-10-31
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: tabular fraud/security detection
  - Overlap score: 0/4
  - Source: https://doi.org/10.14445/23488549/ijece-v12i10p115

- **Evaluation of Machine Learning Classification Models for False-Positive Reduction in Prostate Cancer Detection Using MRI Data**
  - Date: 2024-08-01
  - Problem framing: In this work, several machine learning (ML) algorithms, both classical ML and modern deep learning, were investigated for their ability to improve the performance of a pipeline for the segmentation and classification of prostate lesions using MRI data. 
  - Core mechanism: The algorithms were used to perform a binary classification of benign and malignant tissue visible in MRI sequences. 
  - Key insight: The model choices include support vector machines (SVMs), random decision forests (RDFs), and multi-layer perceptrons (MLPs), along with radiomic features that are reduced by applying PCA or mRMR feature selection. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: https://www.semanticscholar.org/paper/e98b2206cb5fe75942752a6f7f2e94ebc2b86cff

- **Exploring synthetic datasets for computer-aided detection: a case study using phantom scan data for enhanced lung nodule false positive reduction**
  - Date: 2024-07-01
  - Problem framing: Abstract. 
  - Core mechanism: Purpose Synthetic datasets hold the potential to offer cost-effective alternatives to clinical data, ensuring privacy protections and potentially addressing biases in clinical data. 
  - Key insight: We present a method leveraging such datasets to train a machine learning algorithm applied as part of a computer-aided detection (CADe) system. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 2/4
  - Source: https://www.semanticscholar.org/paper/9491da91c9a2397acbd5fe6825ed535a72ebc493

- **Prompt-guided synthetic data generation to mitigate domain shift in periapical lesion detection**
  - Date: 2026-02-04
  - Problem framing: Domain shift—the mismatch between training and deployment distributions—degrades deep learning at inference. 
  - Core mechanism: Vision–language foundation models (VLMs) like ChatGPT-4o generalize out-of-distribution and enable controllable image-to-image synthesis, but direct clinical use is costly and, when closed-source, raises privacy concerns. 
  - Key insight: We instead use a VLM to guide synthetic data generation, strengthening smaller deployable detectors without task-specific retraining—a controllable substitute for generative adversarial network (GAN)/diffusion augmentation, which typically requires large domain-specific datasets and unstable training. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 3/4
  - Source: https://www.semanticscholar.org/paper/e84176dd6323d127bb28a02e92fc51e15ca44d2c

- **A Comprehensive Benchmark of Resampling and Feature Selection for Imbalanced IoT Intrusion Detection on the CICIoT2023 Dataset**
  - Date: 2025-11-14
  - Problem framing: The rapid growth of the Internet of Things (IoT) has led to significant cybersecurity challenges, resulting in highly unbalanced network traffic. 
  - Core mechanism: The CICIoT2023 dataset has a high data imbalance, with benign traffic accounting for only 2.3%, making the reduction of false positives a primary challenge. 
  - Key insight: This study presents a comprehensive benchmark of resampling and feature selection techniques for robust threat detection using the CICIoT2023 dataset. 
  - Application domain: tabular fraud/security detection
  - Overlap score: 1/4
  - Source: https://www.semanticscholar.org/paper/1cad08c28c14d1a129b8a1038471a84a71d7479e

- **False Alarm Prevention Through Domain Knowledge-Driven Machine Learning: Leakage Detection in Water Distribution Networks**
  - Date: 2024-10-01
  - Problem framing: Effective management of water distribution networks (WDNs) is critical for conserving water and reducing financial losses. 
  - Core mechanism: This study addresses the problem of false alarms in WDNs’ acoustic loggers, often triggered by electrical transformer noise. 
  - Key insight: We propose a false alarm prevention framework that features a transformer noise-based frequency selection (TNFS) method, utilizing domain knowledge of the system. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 1/4
  - Source: https://www.semanticscholar.org/paper/bfc4cc9921e8f1fd6fd160fa0ef83f92b566565c

- **Synthetic Data Generation with GANs for Rareevent Detection in Medical and Traffic Vision**
  - Date: 2026-03-12
  - Problem framing: Rare-event detection in safety-critical vision systems such as video capsule endoscopy (VCE) and traffic surveillance for vulnerable road users (VRU) remains challenging due to extreme class imbalance and limited annotated examples. 
  - Core mechanism: Class imbalance and high intra-class variability caused supervised detectors to miss uncommon but critical events and to produce costly false alarms. 
  - Key insight: A conditional, diversity-preserving generative adversarial network (cD-GAN) was developed to synthesize plausible rare-event images and short clips and to augment training of a transformer-based detector (ViT-D) with temperature-scaled calibration. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 3/4
  - Source: https://www.semanticscholar.org/paper/3cb5769c0b1a4edfbcd23ef7803ef8cb88776878

- **Federated learning-enabled intrusion detection framework utilizing dynamic programming based client selection and an improved linknet model in edge computing environment**
  - Date: 2026-06-29
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: tabular fraud/security detection
  - Overlap score: 0/4
  - Source: https://www.semanticscholar.org/paper/a190b1e1c79be22f0167e8f7186c740b84d66eef

- **On the Selection of Loss Severity Distributions to Model Operational Risk**
  - Date: 2021-07-08
  - Problem framing: Accurate modeling of operational risk is important for a bank and the finance industry as a whole to prepare for potentially catastrophic losses. 
  - Core mechanism: One approach to modeling operational is the loss distribution approach, which requires a bank to group operational losses into risk categories and select a loss frequency and severity distribution for each category. 
  - Key insight: This approach estimates the annual operational loss distribution, and a bank must set aside capital, called regulatory capital, equal to the 0.999 quantile of this estimated distribution. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: http://arxiv.org/abs/2107.03979v1

- **Distributed Kaplan-Meier Analysis via the Influence Function with Application to COVID-19 and COVID-19 Vaccine Adverse Events**
  - Date: 2025-07-18
  - Problem framing: During the COVID-19 pandemic, regulatory decision-making was hampered by a lack of timely and high-quality data on rare outcomes. 
  - Core mechanism: Studying rare outcomes following infection and vaccination requires conducting multi-center observational studies, where sharing individual-level data is a privacy concern. 
  - Key insight: In this paper, we conduct a multi-center observational study of thromboembolic events following COVID-19 and COVID-19 vaccination without sharing individual-level data. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 1/4
  - Source: http://arxiv.org/abs/2507.14351v1

- **Deep Generative Models for Synthetic Financial Data: Applications to Portfolio and Risk Modeling**
  - Date: 2025-12-25
  - Problem framing: Synthetic financial data provides a practical solution to the privacy, accessibility, and reproducibility challenges that often constrain empirical research in quantitative finance. 
  - Core mechanism: This paper investigates the use of deep generative models, specifically Time-series Generative Adversarial Networks (TimeGAN) and Variational Autoencoders (VAEs) to generate realistic synthetic financial return series for portfolio construction and risk modeling applications. 
  - Key insight: Using historical daily returns from the S and P 500 as a benchmark, we generate synthetic datasets under comparable market conditions and evaluate them using statistical similarity metrics, temporal structure tests, and downstream financial tasks. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: http://arxiv.org/abs/2512.21798v2

- **On the Complexity of Bilevel Linear and Quadratic Programs in Fixed Dimensions**
  - Date: 2025-11-19
  - Problem framing: It is well-known that general bilevel linear programs (BLPs) are strongly $NP$-hard, even when the leader's and the follower's objective functions are exact opposites. 
  - Core mechanism: However, the complexity classification of BLPs remains incomplete when one of the decision-makers has a fixed number of variables or constraints. 
  - Key insight: In this paper, we close the remaining gap in this complexity landscape. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: http://arxiv.org/abs/2511.15592v2

- **Robust blue-green urban flood risk management optimised with a genetic algorithm for multiple rainstorm return periods**
  - Date: 2025-02-13
  - Problem framing: Flood risk managers seek to optimise Blue-Green Infrastructure (BGI) designs to maximise return on investment. 
  - Core mechanism: Current systems often use optimisation algorithms and detailed flood models to maximise benefit-cost ratios for single rainstorm return periods. 
  - Key insight: However, these schemes may lack robustness in mitigating flood risks across different storm magnitudes. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: http://arxiv.org/abs/2502.12174v2

- **Value-at-Risk- and Expectile-based Systemic Risk Measures and Second-order Asymptotics: With Applications to Diversification**
  - Date: 2024-04-27
  - Problem framing: Systemic risk measures play a crucial role in analyzing individual losses conditional on extreme system-wide disasters. 
  - Core mechanism: In this paper, we provide a unified asymptotic treatment for systemic risk measures. 
  - Key insight: First, we classify them into two families of Value-at-Risk- (VaR-) and expectile-based systemic risk measures. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: http://arxiv.org/abs/2404.18029v2

- **Adverse Selection Without Asset Exchange: Evidence from Synthetic Risk Transfers**
  - Date: unknown
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: https://doi.org/10.2139/ssrn.5603183

- **Community evenness and sample size affect estimates of predation intensity and prey selection: A model-based validation**
  - Date: unknown
  - Problem framing: <jats:title>Abstract</jats:title> <jats:p>Predation estimates inferred from the preserved records of predation traces are essential in evaluating the evolutionary effect of ecological interactions. 
  - Core mechanism: It is, however, crucial to establish how sampling intensity and community composition of an assemblage influence the reliability of these measures.</jats:p> <jats:p>Using a resampling technique, we evaluated the effect of sampling intensity and a community’s evenness on the inferred predation estimates. 
  - Key insight: We theoretically simulated model communities representing different levels of evenness, predation intensity, and predatory behavior (selective, non-selective). 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 1/4
  - Source: https://doi.org/10.1101/2022.07.18.500550

- **How should left ventricular function and other high-risk features influence selection of revascularization?**
  - Date: 2024-04
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: https://doi.org/10.1016/j.carrev.2024.02.005

- **Synthetic Sample Selection for Generalized Zero-Shot Learning**
  - Date: 2023-06
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 1/4
  - Source: https://doi.org/10.1109/cvprw59228.2023.00011

- **Performance validation of representative sample-balancing methods in loan credit-scoring scenarios**
  - Date: 2022
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 1/4
  - Source: https://doi.org/10.21314/jrmv.2022.026

- **Graph Neural Networks Bootstrapped for Synthetic Selection and Validation of Small Molecule Immunomodulators**
  - Date: unknown
  - Problem framing: <jats:p>The Programmed Cell Death Protein 1/Programmed Death-Ligand 1 (PD-1/PD-L1) interaction is an immune checkpoint utilized by cancer cells to enhance immune suppression. 
  - Core mechanism: There is a huge need to develop small molecule drugs that are fast acting, cost effective, and readily bioavailable compared to antibodies. 
  - Key insight: Unfortunately, synthesizing and validating large libraries of small- molecules to inhibit PD-1/PD-L1 interaction in a blind manner is both time-consuming and expensive. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 1/4
  - Source: https://doi.org/10.26434/chemrxiv-2021-r4xnx-v2

- **Automatic Landmarks Correspondence Detection in Medical Images with an Application to Deformable Image Registration**
  - Date: 2021-09-06
  - Problem framing: Purpose: Deformable Image Registration (DIR) can benefit from additional guidance using corresponding landmarks in the images. 
  - Core mechanism: However, the benefits thereof are largely understudied, especially due to the lack of automatic landmark detection methods for three-dimensional (3D) medical images. 
  - Key insight: Approach: We present a Deep Convolutional Neural Network (DCNN), called DCNN-Match, that learns to predict landmark correspondences in 3D images in a self-supervised manner. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: http://arxiv.org/abs/2109.02722v2

- **SADM: Sequence-Aware Diffusion Model for Longitudinal Medical Image Generation**
  - Date: 2022-12-16
  - Problem framing: Human organs constantly undergo anatomical changes due to a complex mix of short-term (e.g., heartbeat) and long-term (e.g., aging) factors. 
  - Core mechanism: Evidently, prior knowledge of these factors will be beneficial when modeling their future state, i.e., via image generation. 
  - Key insight: However, most of the medical image generation tasks only rely on the input from a single image, thus ignoring the sequential dependency even when longitudinal data is available. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: http://arxiv.org/abs/2212.08228v2

- **HiDiff: Hybrid Diffusion Framework for Medical Image Segmentation**
  - Date: 2024-07-03
  - Problem framing: Medical image segmentation has been significantly advanced with the rapid development of deep learning (DL) techniques. 
  - Core mechanism: Existing DL-based segmentation models are typically discriminative; i.e., they aim to learn a mapping from the input image to segmentation masks. 
  - Key insight: However, these discriminative methods neglect the underlying data distribution and intrinsic class characteristics, suffering from unstable feature space. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: http://arxiv.org/abs/2407.03548v1

- **Diminishing Uncertainty within the Training Pool: Active Learning for Medical Image Segmentation**
  - Date: 2021-01-07
  - Problem framing: Active learning is a unique abstraction of machine learning techniques where the model/algorithm could guide users for annotation of a set of data points that would be beneficial to the model, unlike passive machine learning. 
  - Core mechanism: The primary advantage being that active learning frameworks select data points that can accelerate the learning process of a model and can reduce the amount of data needed to achieve full accuracy as compared to a model trained on a randomly acquired data set. 
  - Key insight: Multiple frameworks for active learning combined with deep learning have been proposed, and the majority of them are dedicated to classification tasks. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: http://arxiv.org/abs/2101.02323v1

- **Analyzing Data Augmentation for Medical Images: A Case Study in Ultrasound Images**
  - Date: 2024-03-14
  - Problem framing: Data augmentation is one of the most effective techniques to improve the generalization performance of deep neural networks. 
  - Core mechanism: Yet, despite often facing limited data availability in medical image analysis, it is frequently underutilized. 
  - Key insight: This appears to be due to a gap in our collective understanding of the efficacy of different augmentation techniques across medical imaging tasks and modalities. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: http://arxiv.org/abs/2403.09828v1

- **Introduction of Medical Imaging Modalities**
  - Date: 2023-06-01
  - Problem framing: The diagnosis and treatment of various diseases had been expedited with the help of medical imaging. 
  - Core mechanism: Different medical imaging modalities, including X-ray, Computed Tomography (CT), Magnetic Resonance Imaging (MRI), Nuclear Imaging, Ultrasound, Electrical Impedance Tomography (EIT), and Emerging Technologies for in vivo imaging modalities is presented in this chapter, in addition to these modalities, some advanced techniques such as contrast-enhanced MRI, MR approaches for osteoarthritis, Cardiovascular Imaging, and Medical Imaging data mining and search. 
  - Key insight: Despite its important role and potential effectiveness as a diagnostic tool, reading and interpreting medical images by radiologists is often tedious and difficult due to the large heterogeneity of diseases and the limitation of image quality or resolution. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: http://arxiv.org/abs/2306.01022v2

- **Classification of Normal versus Leukemic Cells with Data Augmentation and Convolutional Neural Networks**
  - Date: 2021
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: https://doi.org/10.5220/0010257406850692

- **Deep Learning Approaches for Data Augmentation in Medical Imaging: A Review**
  - Date: 2023-04-13
  - Problem framing: <jats:p>Deep learning has become a popular tool for medical image analysis, but the limited availability of training data remains a major challenge, particularly in the medical field where data acquisition can be costly and subject to privacy regulations. 
  - Core mechanism: Data augmentation techniques offer a solution by artificially increasing the number of training samples, but these techniques often produce limited and unconvincing results. 
  - Key insight: To address this issue, a growing number of studies have proposed the use of deep generative models to generate more realistic and diverse data that conform to the true distribution of the data. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: https://doi.org/10.3390/jimaging9040081

- **An efficient approach to synthesize medical images for data augmentation with constrained training data**
  - Date: 2026-02-10
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: https://doi.org/10.1007/s10791-026-09980-4

- **Construction of a small-sample brain imaging data augmentation and explainable diagnostic model for autism based on generative adversarial networks**
  - Date: 2026-06-22
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: https://doi.org/10.1186/s12880-026-02514-w

- **Diffusion Model-based Medical Image Generation as a Potential Data Augmentation Strategy for AI Applications**
  - Date: 2025-10-16
  - Problem framing: <jats:sec> <jats:title>Introduction:</jats:title> <jats:p>This study explored a generative image synthesis method based on diffusion models, potentially providing a low-cost and high-efficiency training data augmentation strategy for medical artificial intelligence (AI) applications.</jats:p> </jats:sec> <jats:sec> <jats:title>Methods:</jats:title> <jats:p>The MedMNIST v2 dataset was utilized as a small-volume training dataset under low-performance computing conditions. 
  - Core mechanism: Based on the characteristics of existing samples, new medical images were synthesized using the proposed annotated diffusion model. 
  - Key insight: In addition to observational assessment, quantitative evaluation was performed based on the gradient descent of the loss function during the generation process and the Fréchet Inception Distance (FID), using various loss functions and feature vector dimensions.</jats:p> </jats:sec> <jats:sec> <jats:title>Results:</jats:title> <jats:p>Compared to the original data, the proposed diffusion model successfully generated medical images of similar styles but with dramatically varied anatomic details. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: https://doi.org/10.2174/0115734056401610250827114351

- **Evolutional Normal Maps: 3D Face Representations for 2D-3D Face Recognition, Face Modelling and Data Augmentation**
  - Date: 2022
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 0/4
  - Source: https://doi.org/10.5220/0010912000003124

- **Towards TotalSegmentator for MRI data leveraging GIN data augmentation**
  - Date: 2024-04-02
  - Problem framing: Insufficient abstract metadata; triaged from title only. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 0/4
  - Source: https://doi.org/10.1117/12.3006351

- **BT-CAP: a subcomponent-aware and anatomically constrained data augmentation framework for multi-modal brain tumor MRI segmentation**
  - Date: 2026-05-12
  - Problem framing: Background Data scarcity and class imbalance remain critical challenges in medical image analysis, particularly for brain tumor MRI segmentation, where subcomponents such as enhancing tumor, non-enhancing tumor, cystic component, and peritumoral edema are underrepresented. 
  - Core mechanism: Existing augmentation strategies, from classical geometric transforms to GAN-based and diffusion model-based synthesis, either lack subcomponent-level control or require extensive generative model training, limiting their practicality in low-data settings. 
  - Key insight: Materials and methods We propose the Brain Tumor Compositional Augmentation Pipeline (BT-CAP), a subcomponent-aware and anatomically constrained augmentation framework for multi-modal MRI. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 2/4
  - Source: https://www.semanticscholar.org/paper/33b3a886393adb3ca5af4f74486541d6855a7ece

- **Transferable CNN-based data mining approaches for medical imaging: application to spine DXA scans for osteoporosis detection**
  - Date: 2025-12-30
  - Problem framing: Introduction Osteoporosis is the leading cause of sudden bone fractures. 
  - Core mechanism: This is a silent and deadly disease that can affect any part of the body, such as the spine, hips, and knee bones. 
  - Key insight: Aim To measure bone mineral density, dual-energy X-ray absorptiometry (DXA) scans help radiologists and other medical professionals identify early signs of osteoporosis in the spine. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 2/4
  - Source: https://www.semanticscholar.org/paper/7c3c8f2aca947d93559f3a3c27e67c5bcfb046b5

- **Improving Liver Cancer Detection with GAN-Enhanced Medical Imaging and CNN-Based Classification**
  - Date: 2025-07-25
  - Problem framing: Liver cancer continues to be the primary cause of cancer-related mortality globally, primarily due to delayed diagnosis and the difficulties of precise tumour detection in medical imaging. 
  - Core mechanism: Current methodologies frequently encounter challenges with constrained datasets, subpar image resolution, and insufficient generalisation reliability in clinical environments. 
  - Key insight: This study presents a hybrid deep learning framework that combines a Generative Adversarial Network (GAN) for synthetic image enhancement and augmentation with a Convolutional Neural Network (CNN) for effective liver cancer classification. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 2/4
  - Source: https://www.semanticscholar.org/paper/3421dc9e7a8346dd2af9b017a069aa2a273b6d21

- **Enhanced Medical Imaging-Based Classification Systems for Bone Health**
  - Date: 2025-04-24
  - Problem framing: In-depth analysis of bone health classifications-Normal, Osteopenia, and Osteoporosis through medical imaging has been carried out using deep learning. 
  - Core mechanism: The variances in the definitions of bone mineral density as a health challenge arise out of causing fractures further compounded by reduced mobility. 
  - Key insight: Therefore, the early detection and accurate diagnosis become very paramount as it concerns these complications. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 2/4
  - Source: https://www.semanticscholar.org/paper/6320f17baeadc6e6474df3ee126777a51829ca1c

- **EfficientNetB7-Based Deep Learning Model for Automated Kidney Disease Detection Using Medical Imaging**
  - Date: 2025-06-11
  - Problem framing: Detection of kidney diseases is important for early diagnosis and treatment. 
  - Core mechanism: Among the various diagnostic methods, medical imaging plays a significant role in the diagnosis of kidney diseases. 
  - Key insight: This paper presents a study on the classification of kidney conditions using EfficientNetB7, a state-of-the-art deep learning model based on medical images. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 3/4
  - Source: https://www.semanticscholar.org/paper/202bc62e4939cf3045159faf706a4eac73988b9f

- **Data Augmentation of Sperm Images Using Generative Adversarial Networks (WGAN-GP)**
  - Date: 2026-02-14
  - Problem framing: This study analyzes the use of WGAN-GP for data augmentation in the analysis of sperm morphology. 
  - Core mechanism: WGAN-GP has been the focus in this study for generating sperm microscopy images, which in turn aims to mitigate the problem of data scarcity in medical imaging. 
  - Key insight: A heterogeneous dataset with mixed object categories was initially employed, leading to an FID score of 134, which in turn reflected a high incidence of mode collapse. 
  - Application domain: medical imaging or clinical detection
  - Overlap score: 1/4
  - Source: https://www.semanticscholar.org/paper/fc3fe398575c118028c5081544d9abf8eaff096c

- **Learning to Reweight Examples for Robust Deep Learning**
  - Date: 2018
  - Problem framing: Uses a small clean validation set and meta-gradients to assign online example weights according to validation loss. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 2/4
  - Source: https://arxiv.org/abs/1803.09050

- **Understanding Black-box Predictions via Influence Functions**
  - Date: 2017
  - Problem framing: Uses influence functions to estimate the effect of individual training examples on model parameters and test predictions. 
  - Core mechanism: Mechanism not exposed in retrieved metadata. 
  - Key insight: Key insight not exposed in retrieved metadata. 
  - Application domain: general machine learning or an adjacent application
  - Overlap score: 1/4
  - Source: https://arxiv.org/abs/1703.04730

# Comparison result

- **Proposed work — Normal-Tail Influence Selection**
  - Problem framing: synthetic positives improve recalibrated CPM but can harm locked-threshold normal-tail risk.
  - Core mechanism: cross-fitted two-coordinate sample influence followed by Pareto-safe selection.
  - Key insight: positive utility and normal-tail harm must be estimated separately at the target operating point.
  - Application domain: microcalcification lesion detection.

- **Targeted False Positive Synthesis**
  - Matches: problem framing, application domain (2 axes).
  - Differs: generates adversarial negatives; no sample influence/Pareto selection.
  - Level 3 — Medium Overlap.

- **False Positive Sampling**
  - Matches: problem framing (1 axis).
  - Differs: model-output replay in point clouds; no validation influence or medical domain.
  - Level 4 — Low Overlap.

- **Learning to Reweight Examples**
  - Matches: core mechanism, key insight (2 axes).
  - Differs: one aggregate clean-validation loss; no fixed-FP positive/normal-tail decomposition or medical detection.
  - Level 3 — Medium Overlap.

- **Downstream Task-Oriented Generative Model Selections**
  - Matches: problem framing, key insight (2 axes).
  - Differs: generator-family choice in fraud detection, not sample-level influence.
  - Level 3 — Medium Overlap.

- **Lung phantom synthetic CADe**
  - Matches: problem framing, application domain (2 axes).
  - Differs: physical phantom augmentation rather than influence-constrained selection.
  - Level 3 — Medium Overlap.

- **Generative AI-Enhanced Microcalcification Detection**
  - Matches confirmed from title: problem framing, application domain (2 axes); mechanism unknown.
  - Level 3 provisionally; could fall to Level 2 or 1 after full-text retrieval.
