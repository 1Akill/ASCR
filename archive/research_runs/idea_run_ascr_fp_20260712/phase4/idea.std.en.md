# Counterfactual Pairing Separates Synthetic Lesion Sensitivity from Mammography False Positives

**Method.** Paired Attraction-Constrained ASCR (Paired-ASCR)

## Motivation
Synthetic images can help a mammography detector see more examples of lesions, but they can also teach it an unwanted shortcut: a generated lesion may become too similar to the normal tissue immediately around it. That shortcut could preserve sensitivity while creating extra false alarms. The key missing evidence is whether changing this lesion–parenchyma relation itself changes false positives.

Recent studies have examined false-positive mechanisms across model architectures, added refinement heads, or encoded lesion shape and topology. They do not hold the source image, lesion mask, random seed, and remote anatomy fixed while changing only the local lesion–context relation. Public CBIS-DDSM and INbreast masks, controllable generators, and standard detector feature hooks now make that controlled comparison possible.

Paired-ASCR creates two matched synthetic mammograms and measures their lesion–parenchyma attraction margin A inside the detector. It trains A downward and asks whether FP/image also falls while Competition Performance Metric (CPM) remains non-inferior on each dataset. If this holds across backbones and disappears when annuli are permuted across patients, augmentation can be designed around a detector-relevant mechanism instead of visual realism alone.

## Method
### Background

1. Convert both datasets into one table with the dataset name, patient identifier, image identifier, view, breast side, image, lesion identifier, diagnosis, and binary lesion mask. Put every image from the same patient in only one partition, split patients 70%/10%/20% into training, validation, and test sets while preserving each dataset's benign-to-malignant balance, and save the seed and file lists. Check that patients never appear in two partitions and that every mask is nonempty and lies inside its image.
   - _Why:_ Every method must see exactly the same patients for a fair comparison.

### M1 Counterfactual Pair Constructor
*Create provenance-tracked pairs that isolate local lesion–context attraction.*

2. Run the same ASCR generator twice for each training example, keeping the source image, lesion mask, random seed, diagnosis condition, checkpoint, and every sampler state identical. Use the ordinary ASCR path for $x_{base}$ and the boundary-conditioned path for $x_{low}.$ 【author decision: define the boundary-conditioning operation, the tensor supplied to it, and the strength setting that produces $x_{low}.$】 Expand the lesion mask outward by 8 image pixels, allow changes only inside that expanded region, and copy the source pixels exactly everywhere else. Save both images with the source and lesion identifiers, seed, checkpoint and mask hashes, branch name, and editable-region mask; discard any pair whose fixed fields differ or whose remote pixels changed.
   - _Why:_ Only the local lesion–context relation should differ between the pair.

### M2 Attraction-Constrained Training
*Measure A and propagate its pair loss through the generator and detector.*

3. Attach a forward hook to the detector's last spatial feature map before its prediction head. Resize the lesion mask and its 8-pixel expansion to the feature-map height and width; the lesion region is the resized mask, and the annulus is the expanded mask with the lesion removed. Average every feature channel inside each region to obtain lesion vector l and annulus vector p, protect division with $\epsilon =10^{-8},$ and normalize both vectors to unit length. Do this for $x_{base}$ and $x_{low},$ calculate attraction margin A from the change in their cosine similarities, and apply the linked hinge loss $L_{pair}$ with margin $\delta .$ Handle multiple lesions separately, average their losses per image, and save each lesion's A, region sizes, and loss.

*The attraction margin compares lesion-to-annulus feature similarity within each matched pair.*
$$ A=\cos(\ell,p)_{\mathrm{low}}-\cos(\ell,p)_{\mathrm{base}} \tag{1} $$


*The hinge penalty pushes A below the fixed negative margin $- \delta .$*
$$ L_{\mathrm{pair}}=\max(0,A+\delta) \tag{2} $$

   - _Why:_ A gives the proposed shortcut one measurable, trainable variable.
4. Build each minibatch from $x_{base}/x_{low}$ records that share one provenance key. Apply exactly the same sampled crop, flip, rotation, and mask transform to both images; if brightness or contrast is changed, reuse the same sampled setting for both. Add $\lambda $ times $L_{pair}$ to the ordinary ASCR objective, then send gradients through the detector and the generator's conditioning path. Keep the minibatch list, augmentations, training epochs, optimizer type, learning-rate schedule, and initialization seed identical across ordinary ASCR, paired-ASCR, and controls. Record the ordinary loss, pair loss, and gradient norms separately so failed gradient flow is visible.

*The paired objective jointly updates generator conditioning and detector parameters.*
$$ L=L_{\mathrm{ASCR}}+\lambda L_{\mathrm{pair}} \tag{3} $$

   - _Why:_ The intervention must change full-image detector outputs, not merely a diagnostic score.
5. On the fixed CBIS-DDSM validation set, test $\delta $ values 0.01, 0.05, 0.10, and 0.20 with $\lambda $ values 0.01, 0.05, 0.10, 0.50, and 1.00. Resample whole patients 10,000 times to form a 95% confidence interval for the Competition Performance Metric (CPM) difference from ordinary ASCR. Keep only settings whose lower confidence bound is above $- 0.02,$ choose the one with the largest reduction in false positives per image (FP/image), and resolve ties by a more negative mean A and then a smaller $\lambda .$ Save the complete table and chosen values in a locked file and reuse it without retuning.
   - _Why:_ One configuration avoids tuning separately until every dataset appears favorable.

### M3 Counterfactual Attraction Audit
*Test cross-backbone outcomes, the broken-correspondence control, and the A-to-FP/image relation.*

6. Load five pretrained detection backbones through one adapter that exposes the final feature map used in step 3 (Attach a forward hook to $the\dots ).$ 【author decision: name the five architectures and checkpoints and ensure they represent different detector families, not merely five sizes of one model.】 For every dataset, backbone, training condition, and seed 0 through 4, train with the locked settings from step 5 (On the fixed CBIS-DDSM $validation\dots )$ and choose the checkpoint by one fixed validation CPM rule. Freeze the resulting model, normalize untouched test mammograms deterministically, do not use test-time augmentation, and save every predicted box and score with the dataset, patient, image, backbone, seed, condition, and checkpoint identifiers before applying a threshold.
   - _Why:_ A consistent direction should not depend on one feature space or initialization.
7. Use each mammogram's recorded Breast Imaging Reporting and Data System (BI-RADS) density category. Within the same dataset, density category, view, and breast side, create a patient permutation in which nobody receives an annulus from their own patient. Take the donor's 8-pixel lesion annulus, match its intensity distribution to the recipient annulus with a monotone 256-bin quantile mapping, paste only that annulus, and keep the recipient lesion mask and every other pixel unchanged. Save donor and recipient identifiers and automatically check different patients, unchanged mask geometry and remote pixels, and matching 256-bin intensity histograms. Then regenerate and retrain this control through the identical pipeline and locked settings.
   - _Why:_ This breaks lesion–context correspondence while retaining marginal appearance.
8. After non-maximum suppression, mark a predicted box as a true lesion detection when its center falls inside a radiologist mask; count every remaining prediction as a false positive. For each dataset, backbone, seed, and intervention, vary the score threshold and measure sensitivity at 1/8, 1/4, 1/2, 1, 2, 4, and 8 FP/image; CPM is the average of those seven sensitivities. Also choose one score threshold on the matching ordinary-ASCR validation run at 80% sensitivity and reuse it for paired-ASCR and the permutation control when reporting FP/image. Resample whole patients 10,000 times for paired 95% confidence intervals. Write a separate audit row for every dataset, backbone, seed, and intervention, including metric differences, interval bounds, threshold source, and test-list hash; assess non-inferiority separately for each dataset.
   - _Why:_ Success requires fewer false alarms without hiding a sensitivity loss in pooled results.
9. Create one record for every dataset, backbone, seed, and intervention. Each record uses that trained run's average lesion-level A and its FP/image measured at the fixed validation threshold. Fit a linear mixed-effects regression with FP/image as the outcome, average A as a continuous predictor, dataset, backbone, and intervention as fixed effects, and seed as a random intercept; ordinary ASCR is the reference intervention. Standardize A with the recorded training-run mean and standard deviation, fit by restricted maximum likelihood, and report the A coefficient, its 95% confidence interval and p-value, marginal and conditional $R^{2},$ residual checks, and a 10,000-resample seed-cluster bootstrap. Do not add interactions or alter thresholds after seeing the result.
   - _Why:_ This reports the mechanism's direction and uncertainty without moving the decision threshold after seeing results.

