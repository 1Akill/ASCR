#!/usr/bin/env bash
# 5-seed sota comparison: train resnet18+densenet121 on LeFusion/GCDM data
# for seeds 9201-9205, run ensemble eval, summarize vs ASCR.
set -e
cd /root/code/ascr
EXP="/root/autodl-tmp/experiments/ascr/ascr-backbone-v1"
LOG="$EXP/5seed_sota.log"
SEEDS="9201 9202 9203 9204 9205"

echo "=== [$(date '+%H:%M:%S')] 5-seed sota: train LeFusion/GCDM backbones ===" | tee -a "$LOG"

for METHOD in lefusion gcdm; do
  if [ "$METHOD" = "lefusion" ]; then
    MANIFEST="/root/autodl-tmp/experiments/baselines/lefusion/cbis-v1/locked_outputs/step15000/packaged/manifest.csv"
  else
    MANIFEST="/root/autodl-tmp/experiments/baselines/gcdm/cbis-v1/locked_outputs/step5000/packaged/manifest.csv"
  fi
  for MS in $SEEDS; do
    for ARCH in resnet18 densenet121; do
      OUT="$EXP/downstream/sota_${METHOD}_seed${MS}_${ARCH}"
      if [ -f "$OUT/${METHOD}/model.pt" ]; then
        echo "=== ${METHOD} seed${MS} ${ARCH} exists, skip ===" | tee -a "$LOG"
        continue
      fi
      echo "=== ${METHOD} seed${MS} ${ARCH} train ===" | tee -a "$LOG"
      /root/miniconda3/bin/python scripts/train_downstream_patch_classifier.py \
        --global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
        --local-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-local-80-filtered-v1/patch_manifest_clinical.csv \
        --copy-paste-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/copy_n128_clean_manifest.csv \
        --simple-insert-manifest /root/autodl-tmp/experiments/shared/synthetic/clean_manifests/simple_n128_clean_manifest.csv \
        --ascr-manifest /root/autodl-tmp/experiments/shared/synthetic/ascr_signal_calibrated_v1/calibrated_manifest.csv \
        --extra-synthetic-manifest "${METHOD}=${MANIFEST}" \
        --include-group "$METHOD" \
        --output-dir "$OUT" \
        --image-size 80 --model-arch "$ARCH" \
        --synthetic-limit 66 --synthetic-positive-per-batch 4 \
        --steps 800 --batch-size 64 --eval-batch-size 256 \
        --seed 9101 --model-seed "$MS" --sampler-seed 9101 --augmentation-seed 9101 \
        --source-balanced-batches --swa-start-step 640 \
        --device cuda --num-workers 4 --log-every 100 >> "$LOG" 2>&1 &
      # max 3 concurrent training
      JOBS=$(jobs -r | wc -l)
      while [ "$JOBS" -ge 3 ]; do sleep 5; JOBS=$(jobs -r | wc -l); done
    done
  done
  wait
done
echo "=== [$(date '+%H:%M:%S')] ALL SOTA TRAINING DONE ===" | tee -a "$LOG"

# ---- evaluations: serial per method to avoid dir race ----
for METHOD in lefusion gcdm; do
  for MS in $SEEDS; do
    OUTD="$EXP/candidate_screen/sota_${METHOD}_seed${MS}_ensemble_rn_dn"
    if [ -f "$OUTD/froc_metrics.csv" ]; then
      echo "=== ${METHOD} seed${MS} eval exists, skip ===" | tee -a "$LOG"
      continue
    fi
    echo "=== ${METHOD} seed${MS} ensemble eval ===" | tee -a "$LOG"
    /root/miniconda3/bin/python scripts/screen_candidate_ensemble.py \
      --resnet-model "$EXP/downstream/sota_${METHOD}_seed${MS}_resnet18/${METHOD}/model.pt" \
      --densenet-model "$EXP/downstream/sota_${METHOD}_seed${MS}_densenet121/${METHOD}/model.pt" \
      --cbis-global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
      --cbis-positive-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/lesion-level/real-256-val-v1/manifest.csv \
      --inbreast-positive-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/positive_manifest.csv \
      --inbreast-normal-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/normal_manifest.csv \
      --vindr-positive-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/positive_manifest.csv \
      --vindr-normal-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/normal_manifest.csv \
      --output-dir "$OUTD" --device cuda >> "$LOG" 2>&1
  done
done
echo "=== [$(date '+%H:%M:%S')] ALL SOTA EVALS DONE ===" | tee -a "$LOG"

# ---- summarize ----
echo "=== [$(date '+%H:%M:%S')] 5-seed sota summary ===" | tee -a "$LOG"
/root/miniconda3/bin/python - <<'PYEOF' >> "$LOG" 2>&1
import csv, os
import numpy as np
base = "/root/autodl-tmp/experiments/ascr/ascr-backbone-v1/candidate_screen"

def cpm(path, score, ds):
    sens = []
    if not os.path.exists(path): return None
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["score"] == score and row["dataset"] == ds and row["sensitivity"]:
                sens.append(float(row["sensitivity"]))
    return sum(sens)/len(sens) if sens else None

print("method   CBIS(mean±std)        INbreast(mean±std)     VinDr(mean±std)")
for method in ["lefusion", "gcdm"]:
    c, i, v = [], [], []
    for ms in [9201, 9202, 9203, 9204, 9205]:
        p = f"{base}/sota_{method}_seed{ms}_ensemble_rn_dn/froc_metrics.csv"
        if not os.path.exists(p):
            continue
        c.append(cpm(p, "first_x_histgb", "cbis_positive") or 0)
        i.append(cpm(p, "first_x_histgb", "inbreast_positive") or 0)
        v.append(cpm(p, "first_x_histgb", "vindr_positive") or 0)
    if c:
        print("%-10s %.4f±%.4f   %.4f±%.4f   %.4f±%.4f" % (method, np.mean(c), np.std(c), np.mean(i), np.std(i), np.mean(v), np.std(v)))
# ASCR reference (already computed)
c, i, v = [], [], []
for ms in [9201, 9202, 9203, 9204, 9205]:
    p = f"{base}/seed{ms}_ensemble_rn_dn/froc_metrics.csv"
    c.append(cpm(p, "first_x_histgb", "cbis_positive") or 0)
    i.append(cpm(p, "first_x_histgb", "inbreast_positive") or 0)
    v.append(cpm(p, "first_x_histgb", "vindr_positive") or 0)
print("%-10s %.4f±%.4f   %.4f±%.4f   %.4f±%.4f" % ("ASCR", np.mean(c), np.std(c), np.mean(i), np.std(i), np.mean(v), np.std(v)))
PYEOF
echo "=== [$(date '+%H:%M:%S')] 5-SEED SOTA ALL DONE ===" | tee -a "$LOG"
