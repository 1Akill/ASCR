#!/usr/bin/env bash
# Restore 9201 correct-protocol ensemble + wait for sota seeds, then summarize all
set -e
cd /root/code/ascr
EXP="/root/autodl-tmp/experiments/ascr/ascr-backbone-v1"

# 1. wait for 9201 retrain (both backbones)
echo "=== wait 9201 retrain ==="
while ! grep -q "RETRAIN_9201_DONE" "$EXP/retrain_9201.log" 2>/dev/null; do sleep 15; done
echo "=== 9201 retrained, running ensemble eval ==="
/root/miniconda3/bin/python scripts/screen_candidate_ensemble.py \
  --resnet-model "$EXP/downstream/seed9201_backbone_resnet18/real_reference_distribution/model.pt" \
  --densenet-model "$EXP/downstream/seed9201_backbone_densenet121/real_reference_distribution/model.pt" \
  --cbis-global-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/patches-v1/patch_manifest_clinical.csv \
  --cbis-positive-manifest /root/autodl-tmp/datasets/cbis-ddsm/processed/lesion-level/real-256-val-v1/manifest.csv \
  --inbreast-positive-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/positive_manifest.csv \
  --inbreast-normal-manifest /root/autodl-tmp/datasets/inbreast/processed/lesion_patch_v2_cluster3/normal_manifest.csv \
  --vindr-positive-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/positive_manifest.csv \
  --vindr-normal-manifest /root/autodl-tmp/datasets/vindr-mammo/processed/patch256_frozen_v1/normal_manifest.csv \
  --output-dir "$EXP/candidate_screen/seed9201_ensemble_rn_dn" --device cuda
echo "=== 9201 ENSEMBLE RESTORED ==="

# 2. wait for sota lefusion/gcdm
echo "=== wait sota lefusion ==="
while ! grep -q "lefusion seed9201 ENSEMBLE DONE" "$EXP/sota_lefusion_seed9201.log" 2>/dev/null; do sleep 30; done
echo "=== wait sota gcdm ==="
while ! grep -q "gcdm seed9201 ENSEMBLE DONE" "$EXP/sota_gcdm_seed9201.log" 2>/dev/null; do sleep 30; done
echo "=== ALL SEED9201 DONE, summarize ==="
/root/miniconda3/bin/python - <<'PYEOF'
import csv

def cpm(path, score, ds):
    sens = []
    try:
        with open(path) as f:
            for row in csv.DictReader(f):
                if row["score"] == score and row["dataset"] == ds and row["sensitivity"]:
                    sens.append(float(row["sensitivity"]))
    except FileNotFoundError:
        return None
    return sum(sens)/len(sens) if sens else None

base = "/root/autodl-tmp/experiments/ascr/ascr-backbone-v1/candidate_screen"
pairs = [
    ("ASCR (real-ref)", f"{base}/seed9201_ensemble_rn_dn/froc_metrics.csv"),
    ("LeFusion", f"{base}/sota_lefusion_seed9201_ensemble_rn_dn/froc_metrics.csv"),
    ("GCDM", f"{base}/sota_gcdm_seed9201_ensemble_rn_dn/froc_metrics.csv"),
]
print("method    CBIS     INbreast  VinDr")
for name, p in pairs:
    print("%-18s %.4f   %.4f   %.4f" % (
        name,
        cpm(p, "first_x_histgb", "cbis_positive") or 0,
        cpm(p, "first_x_histgb", "inbreast_positive") or 0,
        cpm(p, "first_x_histgb", "vindr_positive") or 0))
PYEOF
echo "=== SEED9201 COMPARISON ALL DONE ==="
