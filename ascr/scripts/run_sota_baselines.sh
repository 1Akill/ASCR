#!/usr/bin/env bash
# Train + eval ensemble detector on classic synthetic baselines (seed-9201)
# usage: bash run_sota_baselines.sh <real_only|simple_insert|copy_paste|poisson|spade>
set -e
cd /root/code/ascr

METHOD="$1"
case "$METHOD" in
  real_only)       GROUP="real_only";       EXTRA="";;
  simple_insert)   GROUP="simple_insert";   EXTRA="";;
  copy_paste)      GROUP="copy_paste";      EXTRA="";;
  poisson)         GROUP="poisson";         EXTRA="poisson=/root/autodl-tmp/experiments/shared/synthetic/poisson_blending_n128_v1/manifest.csv";;
  spade)           GROUP="spade";           EXTRA="spade=/root/autodl-tmp/experiments/shared/synthetic/spade_n128_v1/manifest.csv";;
  *)
    echo "usage: $0 <real_only|simple_insert|copy_paste|poisson|spade>"; exit 1;;
esac

EXP="/root/autodl-tmp/experiments/ascr/ascr-backbone-v1"
OUT="$EXP/downstream/sota_${METHOD}_seed9201"

echo "=== ${METHOD} seed9201 train (resnet18 + densenet121) ==="
for ARCH in resnet18 densenet121; do
  CMD="/root/miniconda3/bin/python scripts/train_downstream_patch_classifier.py \
    --global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
    --local-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-local-80-filtered-v1/patch_manifest_clinical.csv \
    --copy-paste-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/copy_n128_clean_manifest.csv \
    --simple-insert-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/simple_n128_clean_manifest.csv \
    --ascr-manifest /root/autodl-tmp/experiments/shared/synthetic/ascr_signal_calibrated_v1/calibrated_manifest.csv"
  if [ -n "$EXTRA" ]; then
    CMD="$CMD --extra-synthetic-manifest \"$EXTRA\""
  fi
  CMD="$CMD --include-group $GROUP \
    --output-dir $OUT/$ARCH --image-size 80 --model-arch $ARCH \
    --synthetic-limit 66 --synthetic-positive-per-batch 4 \
    --steps 800 --batch-size 128 --eval-batch-size 512 \
    --seed 9101 --model-seed 9201 --sampler-seed 9101 --augmentation-seed 9101 \
    --source-balanced-batches --swa-start-step 640 \
    --device cuda --num-workers 8 --log-every 100"
  eval "$CMD"
done

echo "=== ${METHOD} seed9201 ensemble eval ==="
/root/miniconda3/bin/python scripts/screen_candidate_ensemble.py \
  --resnet-model "$OUT/resnet18/$GROUP/model.pt" \
  --densenet-model "$OUT/densenet121/$GROUP/model.pt" \
  --cbis-global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
  --cbis-positive-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/lesion-level/real-256-val-v1/manifest.csv \
  --inbreast-positive-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/positive_manifest.csv \
  --inbreast-normal-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/normal_manifest.csv \
  --vindr-positive-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/positive_manifest.csv \
  --vindr-normal-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/normal_manifest.csv \
  --output-dir "$EXP/candidate_screen/sota_${METHOD}_seed9201_ensemble_rn_dn" \
  --device cuda

echo "=== ${METHOD} seed9201 ENSEMBLE DONE ==="
