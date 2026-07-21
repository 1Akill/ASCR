# Step 7 — Delta

Timestamp: 2026-07-13 UTC

Unlike segmentation-guided diffusion or copy-paste/Poisson insertion, which control content through conditioning or pixel compositing, ASCR intervenes during global/local DDPM sampling with a lesion-support-specific combination of contrast, frequency, intensity, and boundary-trajectory constraints, then tests the generated samples by cross-dataset lesion-detection CPM.
