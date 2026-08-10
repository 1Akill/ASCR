# Table 2 external generation commands

The commands below regenerate the five synthetic methods on the same 54
patient-locked pairs for INbreast and VinDr. The fixed pair seed is `20260722`;
the fixed generation seed retained by the method configs is `9101`.

Run the blocks in order. They intentionally fail when an output directory
already exists instead of silently mixing runs.

If execution is resumed in a new shell, paste this bootstrap again before the
section being resumed. An empty variable would otherwise turn the project path
into `/root` and the run path into `/inbreast` or `/vindr`.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export REPO=/root/code/ascr
export RUN_ROOT=/root/autodl-tmp/experiments/comparisons/table2-external-regeneration-v1
export SOTA_PY=/root/autodl-tmp/envs/dmgr-sota/bin/python
export COUNT=54
export PAIR_SEED=20260722
test -d "$REPO"
test -d "$RUN_ROOT"
test -x "$SOTA_PY"
cd "$REPO"
```

## 1. Environment and lock preparation

```bash
set -euo pipefail
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0

REPO=/root/code/ascr
RUN_ROOT=/root/autodl-tmp/experiments/comparisons/table2-external-regeneration-v1
SOTA_PY=/root/autodl-tmp/envs/dmgr-sota/bin/python
COUNT=54
PAIR_SEED=20260722

mkdir -p "$RUN_ROOT"
cd "$REPO"
nvidia-smi
python -c 'import torch; print(torch.cuda.get_device_name(0), torch.cuda.is_available())'

for DS in inbreast vindr; do
  python scripts/prepare_external_locked_pairs.py \
    --dataset "$DS" \
    --output-dir "$RUN_ROOT/$DS/locked_pairs" \
    --count "$COUNT" \
    --seed "$PAIR_SEED"
done
```

## 2. Frozen ASCR variants

```bash
cd "$REPO"
for DS in inbreast vindr; do
  for VARIANT in no_gradient original_ascr repaired_ascr; do
    python scripts/run_external_ascr_generation.py \
      --variant "$VARIANT" \
      --pair-manifest "$RUN_ROOT/$DS/locked_pairs/pair_manifest.csv" \
      --output-dir "$RUN_ROOT/$DS/generated/$VARIANT" \
      --count "$COUNT" \
      --batch-size 8 \
      2>&1 | tee "$RUN_ROOT/$DS/${VARIANT}_generation.log"
  done
done
```

## 3. Prepare GCDM and LeFusion inputs

```bash
cd "$REPO"
for DS in inbreast vindr; do
  python scripts/prepare_sota_locked_pairs.py \
    --pair-manifest "$RUN_ROOT/$DS/locked_pairs/pair_manifest.csv" \
    --gcdm-root "$RUN_ROOT/$DS/sota/gcdm" \
    --lefusion-root "$RUN_ROOT/$DS/sota/lefusion" \
    --lefusion-clusters /root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/cbis_hist_clusters.json \
    --gcdm-train-stats /root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/files/cbis_train_minmax.json \
    --count "$COUNT"
done
```

## 4. GCDM 5k inference

```bash
GCDM_REPO=/root/code/gcdm
GCDM_CKPT=/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/training_v1/runs/2026-07-18T22-22-52_gcdm_cbis_v1/checkpoints/trainstep_checkpoints/epoch=000008-step=000005000.ckpt
GCDM_CONFIG=/root/autodl-tmp/dmgr-data/sota-cbis-v1/gcdm/training_v1/runs/2026-07-18T22-22-52_gcdm_cbis_v1/configs/2026-07-18T22-22-52-project.yaml

cd "$GCDM_REPO"
for DS in inbreast vindr; do
  export GCDM_INPUT="$RUN_ROOT/$DS/sota/gcdm/images/test"
  export GCDM_OUTPUT="$RUN_ROOT/$DS/sota/gcdm_raw"
  export GCDM_INFERENCE_FEATURES="$RUN_ROOT/$DS/sota/gcdm/files/testset_normalized.csv"
  export GCDM_CKPT GCDM_CONFIG
  "$SOTA_PY" - <<'PY' 2>&1 | tee "$RUN_ROOT/$DS/gcdm_inference.log"
import os
from inference import run_demo

run_demo(
    device_idx=0,
    ckpt=os.environ["GCDM_CKPT"],
    config=os.environ["GCDM_CONFIG"],
    imgdir=os.environ["GCDM_INPUT"],
    save_dir=os.environ["GCDM_OUTPUT"],
    scale=3.0,
    seed=9101,
)
PY
done
```

## 5. LeFusion 15k inference with locked RePaint 2 x 2

```bash
LEFUSION_REPO=/root/code/lefusion/LeFusion
LEFUSION_CKPT=/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/checkpoints/model-3.pt
export LEFUSION_HIST_CLUSTERS=/root/autodl-tmp/dmgr-data/sota-cbis-v1/lefusion/cbis_hist_clusters.json

cd "$LEFUSION_REPO"
for DS in inbreast vindr; do
  LEF_ROOT="$RUN_ROOT/$DS/sota/lefusion"
  export LEFUSION_TYPE_MAPPING="$LEF_ROOT/Normal/type_mapping.csv"
  "$SOTA_PY" inference/inference.py \
    data_type=lidc \
    seed=9101 \
    cond_dim=16 \
    types=3 \
    diffusion_img_size=64 \
    diffusion_depth_size=32 \
    diffusion_num_channels=1 \
    batch_size=1 \
    test_txt_dir="$LEF_ROOT/Normal/test.txt" \
    dataset_root_dir="$LEF_ROOT/Normal/Image" \
    target_img_path="$RUN_ROOT/$DS/sota/lefusion_raw" \
    target_label_path="$RUN_ROOT/$DS/sota/lefusion_raw_masks" \
    model_path="$LEFUSION_CKPT" \
    schedule_jump_params.jump_length=2 \
    schedule_jump_params.jump_n_sample=2 \
    show_progress=false \
    +device=cuda:0 \
    2>&1 | tee "$RUN_ROOT/$DS/lefusion_inference.log"
done
```

## 6. Package GCDM and LeFusion outputs

```bash
cd "$REPO"
for DS in inbreast vindr; do
  MAPPING="$RUN_ROOT/$DS/sota/locked_pair_mapping.csv"
  python scripts/package_sota_locked_outputs.py \
    --method gcdm \
    --mapping "$MAPPING" \
    --raw-output "$RUN_ROOT/$DS/sota/gcdm_raw" \
    --output-dir "$RUN_ROOT/$DS/generated/gcdm" \
    --count "$COUNT"

  python scripts/package_sota_locked_outputs.py \
    --method lefusion \
    --mapping "$MAPPING" \
    --raw-output "$RUN_ROOT/$DS/sota/lefusion_raw" \
    --output-dir "$RUN_ROOT/$DS/generated/lefusion" \
    --count "$COUNT"
done
```

## 7. Compute FRD, FID, IoU, Recall, and Spill

```bash
cd "$REPO"
for DS in inbreast vindr; do
  python scripts/evaluate_ascr_final_generation_metrics.py \
    --real-local-manifest "$RUN_ROOT/$DS/locked_pairs/real_local_manifest.csv" \
    --generated-manifest "no_gradient=$RUN_ROOT/$DS/generated/no_gradient/manifest.csv" \
    --generated-manifest "original_ascr=$RUN_ROOT/$DS/generated/original_ascr/manifest.csv" \
    --generated-manifest "repaired_ascr=$RUN_ROOT/$DS/generated/repaired_ascr/manifest.csv" \
    --generated-manifest "gcdm_5k=$RUN_ROOT/$DS/generated/gcdm/manifest.csv" \
    --generated-manifest "lefusion_15k=$RUN_ROOT/$DS/generated/lefusion/manifest.csv" \
    --output-dir "$RUN_ROOT/$DS/generation_metrics" \
    --count "$COUNT" \
    --reference-seed "$PAIR_SEED" \
    --num-workers 4 \
    --device cuda \
    2>&1 | tee "$RUN_ROOT/$DS/generation_metrics.log"
done
```

The numerical outputs used to rebuild Table 2 are:

- `INbreast`: `$RUN_ROOT/inbreast/generation_metrics/distribution_quality.csv`
  and `$RUN_ROOT/inbreast/generation_metrics/lesion_location_summary.csv`
- `VinDr`: `$RUN_ROOT/vindr/generation_metrics/distribution_quality.csv`
  and `$RUN_ROOT/vindr/generation_metrics/lesion_location_summary.csv`

VinDr position metrics describe control relative to the official box-derived,
locked local prior. They are not pixel-level ground-truth segmentation scores.
