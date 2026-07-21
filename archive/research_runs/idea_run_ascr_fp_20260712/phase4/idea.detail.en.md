# Counterfactual Pairing Separates Synthetic Lesion Sensitivity from Mammography False Positives

**Method.** Paired Attraction-Constrained ASCR (Paired-ASCR)

## Motivation
**Problem framing.** Synthetic lesions can increase the supply of positive mammograms, but the detector may learn more than the intended lesion signal. In particular, ordinary ASCR can couple a generated lesion to its immediately surrounding parenchyma, so sensitivity gains and residual false positives remain entangled. The unresolved bottleneck is not simply how to build another detector module; it is whether an augmentation-induced, detector-visible relation can be changed while pathology labels and remote anatomy stay fixed.

The closest work illustrates both sides of the gap. arxiv:2606.29977v1 measures false-positive mechanisms across architectures and adds a frozen-backbone refinement head, while arxiv:2607.05317v2 encodes directional topology for a curated patch classifier. CU-Net (semanticscholar:021f95049a0cf365ff49a2c2347c54217055726a) targets scale, density, and uncertain boundaries. None constructs same-source full-mammogram counterfactuals that isolate lesion–parenchyma attraction, propagates that intervention through end-to-end training, and tests FP/image under dataset-wise CPM non-inferiority.

**Why now.** The gap is timely because recent studies now supply complementary ingredients without combining them: cross-architecture false-positive auditing and specificity refinement (arxiv:2606.29977v1), directional topology for suppressing mimics (arxiv:2607.05317v2), and increasingly explicit mammography reasoning benchmarks (arxiv:2606.21119v1). Public lesion masks in CBIS-DDSM and INbreast, controllable image generators, and accessible feature hooks make it possible to form matched counterfactual pairs, measure a detector-internal relational variable, and test its downstream effect across architectures rather than infer mechanism from aggregate accuracy.

**Why prior work stopped.**
- `arxiv:2606.29977v1` (arXiv 2026-06): The study audited residual false positives across multiple prostate MRI architectures and added an 89,216-parameter frozen-backbone refinement head.
  - _Did not do_: It did not create same-source augmentation pairs that manipulate lesion–context attraction or train that intervention end to end in mammography detectors.
  - _Structural reason_: Its intervention was a downstream refinement module, so it lacked a generative tool for isolating augmentation-induced correspondence.
- `arxiv:2607.05317v2` (arXiv 2026-07): The study encoded directional topology to distinguish aneurysms from vascular bifurcations in a curated patch-classification setting.
  - _Did not do_: It did not manipulate lesion–context correspondence in paired full images or connect that manipulation to end-to-end FP/image and CPM.
  - _Structural reason_: Its fixed structural representation supplied a discriminative prior but not a matched intervention or causal measurement of detector behavior.
- `semanticscholar:021f95049a0cf365ff49a2c2347c54217055726a` (Bioengineering 2025): CU-Net combined cross-scale attention, density weighting, and uncertain-boundary regression for mass detection in digital breast tomosynthesis.
  - _Did not do_: It did not measure augmentation-induced lesion–parenchyma attraction or test whether changing it lowers false positives across datasets and detector families.
  - _Structural reason_: Its architecture addressed feature fusion and boundary uncertainty, leaving the synthetic-data mechanism unmeasured.
- `semanticscholar:ea999f62ea71c955b46626967ef8fcda537bdf46` (Frontiers in Oncology 2025): The study used precision–recall analysis to characterize object-detection errors caused by lesion-like artifacts in esophageal endoscopy.
  - _Did not do_: It did not intervene on a named representation variable during training to determine whether an artifact–lesion relation causes downstream false positives.
  - _Structural reason_: Its analysis localized error patterns but lacked a confound-isolating training intervention and matched negative control.

**What changes when the gap closes.** Closing the gap yields an actionable statement: reducing lesion–parenchyma attraction in matched synthetic pairs lowers full-image false positives while preserving dataset-wise lesion sensitivity. This would let augmentation systems be selected by a detector-relevant relational property rather than visual realism alone, and it would complement architecture-focused approaches such as CU-Net and topology-focused approaches such as arxiv:2607.05317v2 without adding an inference-time refinement head.

## Method
**Pipeline.** Start from patient-level splits of CBIS-DDSM and INbreast with radiologist lesion masks. For each training image, ASCR produces a baseline image and a boundary-conditioned counterpart from the same source, mask, latent seed, and checkpoint, while remote pixels are copied exactly. Detector feature hooks convert each pair into lesion and annulus vectors, whose attraction margin A enters a pair loss during joint generator–detector training. Fixed hyperparameters are then carried across five backbones, two datasets, and matched permutation controls, and untouched test images provide CPM, FP/image, and the final mechanism audit.

### Background

1. **Fix patient-level data splits** (`S1`)
   - Normalize CBIS-DDSM and INbreast into a common record schema containing dataset, $patient_{id}, image_{id},$ view, laterality, image tensor, $lesion_{id},$ pathology label, and a binary radiologist lesion mask in image coordinates. Resolve all images from one patient to one partition, stratify at patient level by dataset and malignant versus benign status, and use a fixed 70/10/20 train/validation/test split with a stored random seed and manifest. Validate that no $patient_{id}$ crosses partitions, every retained lesion mask is nonempty and inside its image, and all later steps consume the immutable manifests rather than resampling records.
   - _Why:_ Common splits prevent data allocation from masquerading as a pairing effect.

### M1 Counterfactual Pair Constructor
*Create provenance-tracked pairs that isolate local lesion–context attraction.*

2. **Generate matched counterfactual pairs** (`S2`)
   - For each training record, call the same ASCR checkpoint twice with identical source image, binary lesion mask, latent seed, pathology condition, and all stochastic sampler states. The first call emits $x_{base}$ through the ordinary ASCR conditioning path; the second emits $x_{low}$ through the boundary-conditioned path. 【author decision: specify the boundary-conditioning operator, its conditioning tensor, and the intervention-strength parameter that define $x_{low}.$】 Dilate the lesion mask by 8 pixels in image coordinates, form the editable region from the dilation, and overwrite every pixel outside it in both outputs with the corresponding source pixel. Store each pair as float images plus a provenance row containing source $image_{id}, lesion_{id},$ seed, checkpoint hash, mask hash, branch label, and editable-region mask; reject a pair if the two provenance keys differ or any outside-region pixel differs from the source.
   - _Why:_ The matched construction isolates local lesion–context attraction while preserving labels and remote anatomy.

### M2 Attraction-Constrained Training
*Measure A and propagate its pair loss through the generator and detector.*

3. **Measure and penalize attraction** (`S3`)
   - Register a forward hook on the final spatial feature tensor immediately before each detector's prediction head and bilinearly resize the lesion mask and its 8-pixel dilation to that tensor's $H\times W$ grid. Define the lesion support as the resized binary lesion mask and the annulus as the dilated support minus the lesion support; masked global-average pooling over channels yields lesion vector l and annulus vector p, with an $\epsilon =10^{-8}$ denominator guard for empty or near-zero supports. Compute l and p separately for $x_{base}$ and $x_{low},$ L2-normalize each vector, then compute attraction margin A as the paired change in lesion-to-annulus cosine similarity and $L_{pair}$ as its hinge penalty with margin $\delta ,$ exactly as defined by the linked equations. Aggregate multiple lesions independently and average their losses within an image; log per-lesion A, support sizes, and $L_{pair}$ for auditability.

*The attraction margin compares lesion-to-annulus feature similarity within each matched pair.*
$$ A=\cos(\ell,p)_{\mathrm{low}}-\cos(\ell,p)_{\mathrm{base}} \tag{1} $$


*The hinge penalty pushes A below the fixed negative margin $- \delta .$*
$$ L_{\mathrm{pair}}=\max(0,A+\delta) \tag{2} $$

   - _Why:_ A named detector-visible variable turns the proposed mechanism into a trainable and falsifiable quantity.
4. **Train the paired objective end to end** (`S4`)
   - Construct each minibatch from provenance-linked $x_{base}/x_{low}$ pairs and apply one sampled geometric transform identically to both images and both masks; apply photometric transforms only when their sampled parameters are also shared. Evaluate the ordinary ASCR detection/generation objective and add $\lambda L_{pair}$ as defined by the linked objective. Backpropagate the combined scalar through the detector feature extractor and head and through the generator's conditioning path, while leaving the source pixels copied in S2 outside the differentiable editable region. Use identical minibatch manifests, augmentation draws, epoch count, optimizer family, learning-rate schedule, and initialization seed for ordinary ASCR, paired-ASCR, and controls; log the separate ordinary and pair-loss terms and the generator and detector gradient norms at every update.

*The paired objective jointly updates generator conditioning and detector parameters.*
$$ L=L_{\mathrm{ASCR}}+\lambda L_{\mathrm{pair}} \tag{3} $$

   - _Why:_ End-to-end updates test whether changing A alters full-image detections rather than only a post-hoc score.
5. **Freeze the margin configuration** (`S5`)
   - On the fixed CBIS-DDSM validation partition, evaluate a preregistered grid $\delta \in {0.01,0.05,0.10,0.20}$ and $\lambda \in {0.01,0.05,0.10,0.50,1.00}.$ For each pair, select the largest FP/image reduction among configurations whose lower 95% paired-bootstrap confidence bound for the CPM difference relative to ordinary ASCR is above $- 0.02$; break ties first by the more negative mean A and then by the smaller $\lambda .$ Bootstrap patients, not images, with 10,000 resamples. Write the selected $\delta $ and $\lambda ,$ the full grid results, tie-break trace, and validation manifest hash to a locked configuration file, then reuse that exact file for all datasets, backbones, seeds, and controls.
   - _Why:_ A single frozen configuration prevents dataset- or backbone-specific retuning from explaining the claimed direction.

### M3 Counterfactual Attraction Audit
*Test cross-backbone outcomes, the broken-correspondence control, and the A-to-FP/image relation.*

6. **Run cross-backbone test inference** (`S6`)
   - Instantiate five detector backbones with their pretrained checkpoints and expose the S3 pre-head feature hook through one common adapter interface. 【author decision: name the five architectures and checkpoints, spanning distinct detector families rather than size variants of one family.】 For each dataset, backbone, condition, and seed in {0,1,2,3,4}, train from the fixed S5 configuration and save the best validation checkpoint under the same preregistered CPM-based checkpoint rule. At test time, freeze all parameters, apply the dataset's deterministic intensity normalization without test-time augmentation, and emit one row per candidate containing dataset, $patient_{id}, image_{id},$ backbone, seed, condition, box coordinates, class score, and checkpoint hash before any operating threshold is applied.
   - _Why:_ Repeated architectures and seeds determine whether the intervention direction survives feature-coordinate and initialization changes.
7. **Break lesion–context correspondence** (`S7`)
   - Assign each source mammogram to its recorded BI-RADS density category, and within each dataset, density category, view, and laterality form a deranged patient permutation so no lesion receives its own patient's annulus. Extract the 8-pixel annulus around each donor lesion, histogram-match its pixels to the recipient annulus with a monotone 256-bin quantile map, paste only the matched annulus into the recipient editable region, and retain the recipient lesion mask and all non-annulus pixels. Store donor and recipient $patient_{ids}$ and verify unequal patients, equal mask geometry, equal per-channel 256-bin histogram up to quantization, and unchanged remote pixels. Regenerate and retrain this annulus-permuted condition through S2–S6 with the same locked configuration and evaluation records.
   - _Why:_ This negative control preserves marginal appearance but removes the same-image relation carried by A.
8. **Compute the dataset-wise audit** (`S8`)
   - Match each test candidate to a reference lesion when its box center lies inside the radiologist mask; count all unmatched candidates after non-maximum suppression as false positives. For each dataset, backbone, seed, and intervention, sweep a single score threshold to measure sensitivity at 1/8, 1/4, 1/2, 1, 2, 4, and 8 FP/image and define CPM as the mean sensitivity across those seven operating points. Report FP/image at the score threshold chosen once on the corresponding ordinary-ASCR validation run to achieve 80% sensitivity, then reuse that threshold for its paired and permutation conditions. Estimate paired differences by resampling patients 10,000 times, preserving all images and lesions from a sampled patient, and report percentile 95% confidence intervals. Emit one Counterfactual Attraction Audit row per $dataset\times backbone\times seed\times intervention$ with CPM, CPM difference, FP/image, FP/image difference, interval bounds, threshold provenance, and test-manifest hash; never pool datasets for the non-inferiority decision.
   - _Why:_ Dataset-wise non-inferiority and downstream false positives jointly define success without hiding a failure in pooled averages.
9. **Estimate the A-to-FP relation** (`S9`)
   - Reduce the S8 audit to one observation per $dataset\times backbone\times seed\times intervention$ by using the mean per-lesion A from that trained run and its FP/image at the frozen validation threshold. Fit a linear mixed-effects model with FP/image as the response, mean A as the continuous predictor, dataset and backbone categorical fixed effects, intervention fixed effects, and a random intercept for seed; include ordinary ASCR, paired-ASCR, and annulus-permuted runs and use ordinary ASCR as the reference level. Standardize A using the training-run mean and standard deviation recorded before fitting, use restricted maximum likelihood, and report the A coefficient, 95% confidence interval, p-value, marginal and conditional $R^{2},$ residual diagnostics, and a cluster bootstrap over seed with 10,000 resamples. The coefficient sign and interval are interpreted under the preregistered specification without adding interactions or changing thresholds after inspection.
   - _Why:_ The model quantifies direction and uncertainty without allowing the observed association to redefine thresholds.

