#!/usr/bin/env bash
# Parallel sota ensemble evaluations (4 at a time), then summarize.
set -e
cd /root/code/ascr
EXP="/root/autodl-tmp/experiments/ascr/ascr-backbone-v1"
LOG="$EXP/5seed_sota_parallel.log"
echo "=== [$(date '+%H:%M:%S')] parallel sota evals ===" > "$LOG"

# Build list of pending evaluations
PENDING=()
for METHOD in lefusion gcdm; do
  for MS in 9201 9202 9203 9204 9205; do
    OUTD="$EXP/candidate_screen/sota_${METHOD}_seed${MS}_ensemble_rn_dn"
    if [ -f "$OUTD/froc_metrics.csv" ]; then
      echo "skip done: ${METHOD} seed${MS}" >> "$LOG"
      continue
    fi
    PENDING+=("$METHOD $MS")
  done
done
echo "pending count: ${#PENDING[@]}" >> "$LOG"

run_eval() {
  METHOD="$1"; MS="$2"
  OUTD="$EXP/candidate_screen/sota_${METHOD}_seed${MS}_ensemble_rn_dn"
  rm -rf "$OUTD"
  echo "=== [$(date '+%H:%M:%S')] start ${METHOD} seed${MS} ===" >> "$LOG"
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
  echo "=== [$(date '+%H:%M:%S')] done ${METHOD} seed${MS} ===" >> "$LOG"
}

# Run up to 4 in parallel
RUNNING=()
IDX=0
for entry in "${PENDING[@]}"; do
  read -r METHOD MS <<< "$entry"
  run_eval "$METHOD" "$MS" &
  RUNNING+=("$!")
  IDX=$((IDX+1))
  # keep at most 4 concurrent
  while [ "${#RUNNING[@]}" -ge 4 ]; do
    sleep 10
    ALIVE=()
    for p in "${RUNNING[@]}"; do kill -0 "$p" 2>/dev/null && ALIVE+=("$p"); done
    RUNNING=("${ALIVE[@]}")
  done
done
for p in "${RUNNING[@]}"; do wait "$p"; done

echo "=== [$(date '+%H:%M:%S')] ALL PARALLEL EVALS DONE ===" >> "$LOG"

# summarize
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

print("\n=== 5-seed sota (first_x_histgb) mean±std ===")
print("method   CBIS(mean±std)          INbreast(mean±std)       VinDr(mean±std)")
for method in ["ASCR", "lefusion", "gcdm"]:
    c, i, v = [], [], []
    for ms in [9201, 9202, 9203, 9204, 9205]:
        if method == "ASCR":
            p = f"{base}/seed{ms}_ensemble_rn_dn/froc_metrics.csv"
        else:
            p = f"{base}/sota_{method}_seed{ms}_ensemble_rn_dn/froc_metrics.csv"
        if not os.path.exists(p):
            continue
        c.append(cpm(p, "first_x_histgb", "cbis_positive") or 0)
        i.append(cpm(p, "first_x_histgb", "inbreast_positive") or 0)
        v.append(cpm(p, "first_x_histgb", "vindr_positive") or 0)
    if len(c) == 5:
        print("%-10s %.4f±%.4f    %.4f±%.4f    %.4f±%.4f" % (method, np.mean(c), np.std(c), np.mean(i), np.std(i), np.mean(v), np.std(v)))
    else:
        print("%-10s (incomplete %d/5)" % (method, len(c)))
PYEOF
echo "=== [$(date '+%H:%M:%S')] 5-SEED SOTA PARALLEL ALL DONE ===" >> "$LOG"
