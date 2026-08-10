#!/usr/bin/env bash
# A1: position-diversity ablation (centered synthetic positives)
# A2: break centering prior (real positives translated ±24px)
# usage: bash run_a1a2.sh <a1|a2>
set -e
cd /root/code/ascr

ARM="$1"
if [ "$ARM" = "a1" ]; then
  EXTRA="--extra-synthetic-manifest real_reference_distribution=/root/autodl-tmp/dmgr-data/v3-bank-centered.csv"
  LABEL="a1_centered"
  REALT="0"
elif [ "$ARM" = "a2" ]; then
  EXTRA="--extra-synthetic-manifest real_reference_distribution=/root/autodl-tmp/experiments/ascr/ascr-real-reference-distribution-v3/manifest/manifest.csv"
  LABEL="a2_realpos_shift"
  REALT="24"
else
  echo "usage: $0 <a1|a2>"; exit 1
fi

OUT="/root/autodl-tmp/experiments/ascr/ascr-position-prior-v1/downstream/seed9201_${LABEL}"
echo "=== ${LABEL}: real-positive-translate=${REALT} ==="
/root/miniconda3/bin/python scripts/train_downstream_patch_classifier.py \
  --global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
  --local-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-local-80-filtered-v1/patch_manifest_clinical.csv \
  --copy-paste-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/copy_n128_clean_manifest.csv \
  --simple-insert-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/simple_n128_clean_manifest.csv \
  --ascr-manifest /root/autodl-tmp/experiments/shared/synthetic/ascr_signal_calibrated_v1/calibrated_manifest.csv \
  $EXTRA \
  --include-group real_reference_distribution \
  --output-dir "$OUT" \
  --image-size 80 --model-arch small_cnn \
  --synthetic-limit 66 --synthetic-positive-per-batch 4 \
  --steps 800 --batch-size 64 --eval-batch-size 256 \
  --seed 9101 --model-seed 9201 --sampler-seed 9101 --augmentation-seed 9101 \
  --source-balanced-batches \
  --real-positive-translate-px "$REALT" \
  --swa-start-step 640 \
  --device cuda --num-workers 4 \
  --log-every 100

echo "=== TRAIN DONE: $OUT ==="
