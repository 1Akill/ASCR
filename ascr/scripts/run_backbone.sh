#!/usr/bin/env bash
# Detector backbone upgrade: resnet18 / densenet121 (v3 protocol unchanged)
# usage: bash run_backbone.sh <resnet18|densenet121>
set -e
cd /root/code/ascr

ARCH="$1"
LABEL="backbone_${ARCH}"
OUT="/root/autodl-tmp/experiments/ascr/ascr-backbone-v1/downstream/seed9201_${LABEL}"

echo "=== ${LABEL}: arch=${ARCH} ==="
/root/miniconda3/bin/python scripts/train_downstream_patch_classifier.py \
  --global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
  --local-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-local-80-filtered-v1/patch_manifest_clinical.csv \
  --copy-paste-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/copy_n128_clean_manifest.csv \
  --simple-insert-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/simple_n128_clean_manifest.csv \
  --ascr-manifest /root/autodl-tmp/experiments/shared/synthetic/ascr_signal_calibrated_v1/calibrated_manifest.csv \
  --extra-synthetic-manifest "real_reference_distribution=/root/autodl-tmp/experiments/ascr/ascr-real-reference-distribution-v3/manifest/manifest.csv" \
  --include-group real_reference_distribution \
  --output-dir "$OUT" \
  --image-size 80 --model-arch "$ARCH" \
  --synthetic-limit 66 --synthetic-positive-per-batch 4 \
  --steps 800 --batch-size 64 --eval-batch-size 256 \
  --seed 9101 --model-seed 9201 --sampler-seed 9101 --augmentation-seed 9101 \
  --source-balanced-batches \
  --swa-start-step 640 \
  --device cuda --num-workers 4 \
  --log-every 100

echo "=== TRAIN DONE: $OUT ==="
