#!/usr/bin/env bash
# 5-seed ensemble confirmation: train resnet18+densenet121 for seeds 9201-9205,
# then run ensemble evaluation per seed, then summarize.
set -e
cd /root/code/ascr

EXP="/root/autodl-tmp/experiments/ascr/ascr-backbone-v1"
LOG="$EXP/5seed_ensemble.log"
SEEDS="9201 9202 9203 9204 9205"

echo "=== [$(date '+%H:%M:%S')] 5-seed ensemble: train all backbones ===" | tee -a "$LOG"

# ---- Phase 1: train all 10 models (5 seeds x 2 backbones) ----
PIDS=()
for MS in $SEEDS; do
  for ARCH in resnet18 densenet121; do
    LABEL="backbone_${ARCH}"
    OUT="$EXP/downstream/seed${MS}_${LABEL}"
    if [ -f "$OUT/real_reference_distribution/model.pt" ]; then
      echo "=== seed${MS} ${ARCH} exists, skip ===" | tee -a "$LOG"
      continue
    fi
    echo "=== seed${MS} ${ARCH} ===" | tee -a "$LOG"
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
      --seed 9101 --model-seed "$MS" --sampler-seed 9101 --augmentation-seed 9101 \
      --source-balanced-batches \
      --swa-start-step 640 \
      --device cuda --num-workers 4 \
      --log-every 100 >> "$LOG" 2>&1 &
    PIDS+=($!)
    # stagger: max 3 concurrent (GPU memory)
    while [ ${#PIDS[@]} -ge 3 ]; do
      sleep 5
      NEW=()
      for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && NEW+=("$p"); done
      PIDS=("${NEW[@]}")
    done
  done
done
for p in "${PIDS[@]}"; do wait "$p"; done
echo "=== [$(date '+%H:%M:%S')] ALL TRAINING DONE ===" | tee -a "$LOG"

# ---- Phase 2: ensemble evaluation per seed (2 concurrent) ----
EVAL_PIDS=()
for MS in $SEEDS; do
  RN="$EXP/downstream/seed${MS}_backbone_resnet18/real_reference_distribution/model.pt"
  DN="$EXP/downstream/seed${MS}_backbone_densenet121/real_reference_distribution/model.pt"
  OUTD="$EXP/candidate_screen/seed${MS}_ensemble_rn_dn"
  if [ -f "$OUTD/froc_metrics.csv" ]; then
    echo "=== seed${MS} ensemble eval exists, skip ===" | tee -a "$LOG"
    continue
  fi
  echo "=== seed${MS} ensemble eval ===" | tee -a "$LOG"
  /root/miniconda3/bin/python scripts/screen_candidate_ensemble.py \
    --resnet-model "$RN" --densenet-model "$DN" \
    --cbis-global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
    --cbis-positive-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/lesion-level/real-256-val-v1/manifest.csv \
    --inbreast-positive-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/positive_manifest.csv \
    --inbreast-normal-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/normal_manifest.csv \
    --vindr-positive-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/positive_manifest.csv \
    --vindr-normal-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/normal_manifest.csv \
    --output-dir "$OUTD" --device cuda >> "$LOG" 2>&1 &
  EVAL_PIDS+=($!)
  # max 2 concurrent evaluations (CPU-bound)
  while [ ${#EVAL_PIDS[@]} -ge 2 ]; do
    sleep 10
    NEW=()
    for p in "${EVAL_PIDS[@]}"; do kill -0 "$p" 2>/dev/null && NEW+=("$p"); done
    EVAL_PIDS=("${NEW[@]}")
  done
done
for p in "${EVAL_PIDS[@]}"; do wait "$p"; done
echo "=== [$(date '+%H:%M:%S')] ALL EVALS DONE ===" | tee -a "$LOG"

# ---- Phase 3: summarize ----
echo "=== [$(date '+%H:%M:%S')] 5-seed ensemble summary ===" | tee -a "$LOG"
/root/miniconda3/bin/python - <<'PYEOF' >> "$LOG" 2>&1
import csv

def cpm(path, score, ds):
    sens = []
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["score"] == score and row["dataset"] == ds and row["sensitivity"]:
                sens.append(float(row["sensitivity"]))
    return sum(sens)/len(sens) if sens else None

base = "/root/autodl-tmp/experiments/ascr/ascr-backbone-v1/candidate_screen"
print("seed   CBIS     INbreast  VinDr")
for ms in [9201, 9202, 9203, 9204, 9205]:
    p = f"{base}/seed{ms}_ensemble_rn_dn/froc_metrics.csv"
    try:
        print("%d  %.4f  %.4f  %.4f" % (ms,
            cpm(p, "first_x_histgb", "cbis_positive") or 0,
            cpm(p, "first_x_histgb", "inbreast_positive") or 0,
            cpm(p, "first_x_histgb", "vindr_positive") or 0))
    except FileNotFoundError:
        print(f"{ms}  MISSING {p}")
PYEOF
echo "=== [$(date '+%H:%M:%S')] 5-SEED ENSEMBLE ALL DONE ===" | tee -a "$LOG"
