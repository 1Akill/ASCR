#!/usr/bin/env bash
# Hard-negative (vascular) training experiment — seed-9201, ASCR v3 synthetic protocol
# usage: bash run_hn_experiment.sh <hn25|hn0|hn25sb>
#   hn25  : FixedRatioBatchSampler + vascular hard-negatives @ 0.25
#   hn0   : FixedRatioBatchSampler, no hard-negatives (protocol control)
#   hn25sb: source-balanced + vascular hard-negatives @ 0.25 (keeps baseline protocol)
set -e
cd /root/code/ascr

TAG="$1"
case "$TAG" in
  hn25)
    HN_ARGS="--hard-negative-manifest /root/autodl-tmp/experiments/ascr/ascr-backbone-v1/vascular_hn80_manifest.csv --hard-negative-fraction 0.25"
    SB_ARGS=""
    ;;
  hn0)
    HN_ARGS=""
    SB_ARGS=""
    ;;
  hn25sb)
    HN_ARGS="--hard-negative-manifest /root/autodl-tmp/experiments/ascr/ascr-backbone-v1/vascular_hn80_manifest.csv --hard-negative-fraction 0.25"
    SB_ARGS="--source-balanced-batches"
    ;;
  hn125sb)
    HN_ARGS="--hard-negative-manifest /root/autodl-tmp/experiments/ascr/ascr-backbone-v1/vascular_hn80_manifest.csv --hard-negative-fraction 0.125"
    SB_ARGS="--source-balanced-batches"
    ;;
  *)
    echo "usage: $0 <hn25|hn0|hn25sb|hn125sb>"; exit 1;;
esac

EXP="/root/autodl-tmp/experiments/ascr/ascr-backbone-v1"
OUT="$EXP/downstream/hn_${TAG}_seed9201"
GROUP="real_reference_distribution"

echo "=== ${TAG} seed9201 train (resnet18 + densenet121) ==="
for ARCH in resnet18 densenet121; do
  /root/miniconda3/bin/python scripts/train_downstream_patch_classifier.py \
    --global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
    --local-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-local-80-filtered-v1/patch_manifest_clinical.csv \
    --copy-paste-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/copy_n128_clean_manifest.csv \
    --simple-insert-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/simple_n128_clean_manifest.csv \
    --ascr-manifest /root/autodl-tmp/experiments/shared/synthetic/ascr_signal_calibrated_v1/calibrated_manifest.csv \
    --extra-synthetic-manifest "real_reference_distribution=/root/autodl-tmp/experiments/ascr/ascr-real-reference-distribution-v3/manifest/manifest.csv" \
    --include-group real_reference_distribution \
    --output-dir "$OUT/$ARCH" --image-size 80 --model-arch "$ARCH" \
    --synthetic-limit 66 --synthetic-positive-per-batch 4 \
    --steps 800 --batch-size 128 --eval-batch-size 512 \
    --seed 9101 --model-seed 9201 --sampler-seed 9101 --augmentation-seed 9101 \
    $SB_ARGS \
    $HN_ARGS \
    --swa-start-step 640 \
    --device cuda --num-workers 8 --log-every 100
done

echo "=== ${TAG} seed9201 ensemble eval ==="
/root/miniconda3/bin/python scripts/screen_candidate_ensemble.py \
  --resnet-model "$OUT/resnet18/$GROUP/model.pt" \
  --densenet-model "$OUT/densenet121/$GROUP/model.pt" \
  --cbis-global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
  --cbis-positive-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/lesion-level/real-256-val-v1/manifest.csv \
  --inbreast-positive-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/positive_manifest.csv \
  --inbreast-normal-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/normal_manifest.csv \
  --vindr-positive-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/positive_manifest.csv \
  --vindr-normal-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/normal_manifest.csv \
  --output-dir "$EXP/candidate_screen/hn_${TAG}_seed9201_ensemble_rn_dn" \
  --device cuda

echo "=== ${TAG} seed9201 ENSEMBLE DONE ==="
