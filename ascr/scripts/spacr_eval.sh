#!/usr/bin/env bash
# SPACR seed-9201 候选筛选评估（HistGB alpha=4 二阶段 reducer）
# 用法: bash eval_spacr.sh <run_dir> <group_name> <output_dir>
set -e
cd /root/code/ascr

RUN_DIR="$1"
GROUP="${2:-real_reference_distribution}"
OUT_DIR="$3"

/root/miniconda3/bin/python scripts/screen_candidate_fp_reducer.py \
  --run-dir "$RUN_DIR" \
  --group "$GROUP" \
  --cbis-global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
  --cbis-positive-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/lesion-level/real-256-val-v1/manifest.csv \
  --inbreast-positive-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/positive_manifest.csv \
  --inbreast-normal-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/normal_manifest.csv \
  --vindr-positive-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/positive_manifest.csv \
  --vindr-normal-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/normal_manifest.csv \
  --output-dir "$OUT_DIR" \
  --device cuda

echo "=== SCREEN DONE: $OUT_DIR ==="
