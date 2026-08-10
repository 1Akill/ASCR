# Third-party adaptation patches

The checkouts at `/root/code/gcdm` and `/root/code/lefusion` remain independent,
ignored Git repositories. The parent workspace tracks the exact upstream
commit, local patch, and configuration overlay required to reconstruct each
CBIS adaptation.

## GCDM

- Upstream: `https://github.com/lixinHUST/Gated-Conditional-Diffusion-Model.git`
- Base commit: `5e998c582ff582c211bb68a4687820030efe9478`
- Patch: `gcdm_cbis_compat.patch`
- Patch SHA256: `dd65c171c83c66d61b9a85a0a9ef886bbc36e5f7ea46a3d69488ea6430f63126`
- Scope: current PyTorch Lightning compatibility, single-GPU data loading, lazy optional dependencies, AMP checkpointing and 8-bit Adam support.

Reconstruct from a clean checkout:

```bash
git clone https://github.com/lixinHUST/Gated-Conditional-Diffusion-Model.git /root/code/gcdm
git -C /root/code/gcdm checkout 5e998c582ff582c211bb68a4687820030efe9478
git -C /root/code/gcdm apply /root/code/ascr/vendor_patches/gcdm_cbis_compat.patch
```

## LeFusion

- Upstream: `https://github.com/HINTLab/LeFusion.git`
- Base commit: `03dc67bd8169ced5f8bb6a8707d73377f110ebff`
- Patch: `lefusion_cbis_compat.patch`
- Patch SHA256: `470f8c99b4478e90f4930bbc762ecfb53aeb60f205e2c897ad815aef4250624e`
- Overlay: `overlays/lefusion/LeFusion/train/config/sota_cbis.yaml`
- Overlay SHA256: `ee2a137fc72e1367837bc1f61c74a43e3c25ae6bf0d81e852f44ac0c23d7cceb`
- Scope: CBIS repeated-depth adaptation, deterministic locked inference, finite-mask guards, checkpoint reset behavior and AMP compatibility.

Reconstruct from a clean checkout:

```bash
git clone https://github.com/HINTLab/LeFusion.git /root/code/lefusion
git -C /root/code/lefusion checkout 03dc67bd8169ced5f8bb6a8707d73377f110ebff
git -C /root/code/lefusion apply /root/code/ascr/vendor_patches/lefusion_cbis_compat.patch
cp /root/code/ascr/vendor_patches/overlays/lefusion/LeFusion/train/config/sota_cbis.yaml \
  /root/code/lefusion/LeFusion/train/config/sota_cbis.yaml
```

Regenerate a patch only after the corresponding experiment is idle. Exclude cache and Hydra output directories from exported diffs.
