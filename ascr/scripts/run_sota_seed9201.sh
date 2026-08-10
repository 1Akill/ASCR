#!/usr/bin/env bash
# Compare ensemble detector on LeFusion/GCDM synthetic data (seed-9201 only)
# usage: bash run_sota_seed9201.sh <lefusion|gcdm>
set -e
cd /root/code/ascr

METHOD="$1"
if [ "$METHOD" = "lefusion" ]; then
  MANIFEST="/root/autodl-tmp/experiments/baselines/lefusion/cbis-v1/locked_outputs/step15000/packaged/manifest.csv"
elif [ "$METHOD" = "gcdm" ]; then
  MANIFEST="/root/autodl-tmp/experiments/baselines/gcdm/cbis-v1/locked_outputs/step5000/packaged/manifest.csv"
else
  echo "usage: $0 <lefusion|gcdm>"; exit 1
fi

EXP="/root/autodl-tmp/experiments/ascr/ascr-backbone-v1"
OUT="$EXP/downstream/sota_${METHOD}_seed9201"

echo "=== ${METHOD} seed9201 train (resnet18 + densenet121) ==="
for ARCH in resnet18 densenet121; do
  /root/miniconda3/bin/python scripts/train_downstream_patch_classifier.py \
    --global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
    --local-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-local-80-filtered-v1/patch_manifest_clinical.csv \
    --copy-paste-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/copy_n128_clean_manifest.csv \
    --simple-insert-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/simple_n128_clean_manifest.csv \
    --ascr-manifest /root/autodl-tmp/experiments/shared/synthetic/ascr_signal_calibrated_v1/calibrated_manifest.csv \
    --extra-synthetic-manifest "${METHOD}=${MANIFEST}" \
    --include-group "$METHOD" \
    --output-dir "$OUT/${ARCH}" \
    --image-size 80 --model-arch "$ARCH" \
    --synthetic-limit 66 --synthetic-positive-per-batch 4 \
    --steps 800 --batch-size 64 --eval-batch-size 256 \
    --seed 9101 --model-seed 9201 --sampler-seed 9101 --augmentation-seed 9101 \
    --source-balanced-batches --swa-start-step 640 \
    --device cuda --num-workers 4 --log-every 100
done

echo "=== ${METHOD} seed9201 ensemble eval ==="
/root/miniconda3/bin/python scripts/screen_candidate_ensemble.py \
  --resnet-model "$OUT/resnet18/${METHOD}/model.pt" \
  --densenet-model "$OUT/densenet121/${METHOD}/model.pt" \
  --cbis-global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
  --cbis-positive-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/lesion-level/real-256-val-v1/manifest.csv \
  --inbreast-positive-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/positive_manifest.csv \
  --inbreast-normal-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/normal_manifest.csv \
  --vindr-positive-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/positive_manifest.csv \
  --vindr-normal-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/normal_manifest.csv \
  --output-dir "$EXP/candidate_screen/sota_${METHOD}_seed9201_ensemble_rn_dn" \
  --device cuda

echo "=== ${METHOD} seed9201 ENSEMBLE DONE ==="
