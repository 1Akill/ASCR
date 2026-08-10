#!/usr/bin/env bash
# 3a: CBIS 真实背景合成样本训练检测器（baseline 同协议：source-balanced, 9201）
set -e
cd /root/code/ascr

EXP="/root/autodl-tmp/experiments/ascr/ascr-backbone-v1"
OUT="$EXP/downstream/3a_realbg_seed9201"
GROUP="real_reference_distribution"
SYN_MANIFEST="/root/autodl-tmp/experiments/ascr/ascr-real-bg-v1/manifest.csv"

echo "=== 3a train (resnet18 + densenet121) ==="
for ARCH in resnet18 densenet121; do
  /root/miniconda3/bin/python scripts/train_downstream_patch_classifier.py \
    --global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
    --local-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-local-80-filtered-v1/patch_manifest_clinical.csv \
    --copy-paste-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/copy_n128_clean_manifest.csv \
    --simple-insert-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/simple_n128_clean_manifest.csv \
    --ascr-manifest /root/autodl-tmp/experiments/shared/synthetic/ascr_signal_calibrated_v1/calibrated_manifest.csv \
    --extra-synthetic-manifest "real_reference_distribution=$SYN_MANIFEST" \
    --include-group real_reference_distribution \
    --output-dir "$OUT/$ARCH" --image-size 80 --model-arch "$ARCH" \
    --synthetic-limit 66 --synthetic-positive-per-batch 4 \
    --steps 800 --batch-size 128 --eval-batch-size 512 \
    --seed 9101 --model-seed 9201 --sampler-seed 9101 --augmentation-seed 9101 \
    --source-balanced-batches --swa-start-step 640 \
    --device cuda --num-workers 8 --log-every 100
done

echo "=== 3a ensemble eval ==="
/root/miniconda3/bin/python scripts/screen_candidate_ensemble.py \
  --resnet-model "$OUT/resnet18/$GROUP/model.pt" \
  --densenet-model "$OUT/densenet121/$GROUP/model.pt" \
  --cbis-global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
  --cbis-positive-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/lesion-level/real-256-val-v1/manifest.csv \
  --inbreast-positive-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/positive_manifest.csv \
  --inbreast-normal-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/normal_manifest.csv \
  --vindr-positive-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/positive_manifest.csv \
  --vindr-normal-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/normal_manifest.csv \
  --output-dir "$EXP/candidate_screen/3a_realbg_seed9201_ensemble_rn_dn" \
  --device cuda

echo "=== 3a seed9201 ENSEMBLE DONE ==="
