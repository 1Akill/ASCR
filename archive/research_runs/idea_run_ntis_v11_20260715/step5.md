# Step 5 — Full-paper deep dive

Timestamp: 2026-07-15T05:58:18.874184+00:00

All seven PDFs were downloaded and text-extracted under `papers/`.

## ALinFiK (arXiv:2503.01052)
- **Verified mechanism:** LinFiK is an average gradient inner product between a candidate and task-specific test examples; the paper linearizes future gradients with `g_T = g_t + H Δw` and learns a small model to approximate the score.
- **Scope:** third-party LLM data valuation, single downstream loss, early-stage selection.
- **Evidence:** Sections 2.2 and 3.2; Limitations notes checkpoint validation and repeated retraining remain expensive.
- **Delta:** TSS must demonstrate a dual low-FP/tail response and an ordering certificate under representation motion; a generic future-influence claim is already occupied.

## TracIn (NeurIPS 2020)
- **Verified mechanism:** sums learning-rate-weighted candidate/test gradient inner products over checkpoints; practical TracInCP cherry-picks layers and treats checkpoints as trajectory samples.
- **Scope:** influence of training points on test-point loss, evaluated mainly for mislabeled-data discovery and explanations.
- **Evidence:** Sections 3.1–3.3; Eq. (1); Section 6.
- **Delta:** checkpoint trajectory influence itself is not novel; novelty requires the paired tail objective, curvature propagation/error certificate, and train-only medical selection regime.

## Learning to Reweight Examples (ICML 2018)
- **Verified mechanism:** differentiates validation loss through one temporary weighted minibatch update and clips/normalizes meta-gradients into sample weights.
- **Scope:** class imbalance and label noise with a small clean validation set.
- **Evidence:** Algorithm 1, especially the temporary update and gradient with respect to ε.
- **Delta:** TSS avoids held-out policy selection and targets post-representation-update two-objective ordering rather than one-step aggregate validation loss.

## ScaleBiO (ACL 2025)
- **Verified mechanism:** first-order penalty bilevel optimization with stochastic block-coordinate parameter updates and data-source weights.
- **Scope:** LLM data-source mixture reweighting, not individual medical synthetic samples.
- **Evidence:** Eq. (1–2), Algorithm 1, Limitations. The paper explicitly warns that one loss can neglect safety and recommends multi-objective losses.
- **Delta:** domain and granularity differ, but TSS cannot claim that first-order bilevel optimization is generally unavailable.

## LiBaGS (arXiv:2605.11231)
- **Verified mechanism:** fixed scoring model supplies boundary proximity, uncertainty, real-density coverage and support validity; a derived allocation rule, marginal stopping, soft labels and diversity choose candidates.
- **Scope:** two moons, 8×8 digits, binary CIFAR-10; accuracy objective.
- **Evidence:** Algorithm 1; Theorems 1–2; Limitations states dependence on the representation and scoring model.
- **Delta:** TSS specifically tests and replaces fixed-representation selection with post-retraining response prediction and normal-tail control.

## CCDM (arXiv:2606.19817)
- **Verified mechanism:** stratifies candidate and target image sets by metadata, then combines within-stratum feature distance with global distance times composition JSD.
- **Scope:** ranks five dataset-level VisDrone candidate sets against YOLOv8 mAP; reports |ρ|=1.
- **Evidence:** Sections 3–4 and Eq. (1).
- **Delta:** CCDM is a required direct baseline, but it neither values individual candidates nor models post-retraining low-FP/tail response.

## Downstream Task-Oriented Generative Model Selections (arXiv:2401.00974)
- **Verified mechanism:** trains nine fraud classifiers on datasets from several generator families and compares accuracy, AUROC, recall, precision, F1 and interpretability regimes.
- **Scope:** generator-family selection for tabular fraud data.
- **Evidence:** Sections 1.1, 3.2–3.3, 5.
- **Delta:** establishes that synthetic utility is model/metric dependent but offers no pretraining candidate influence estimator.
