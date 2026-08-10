#!/usr/bin/env bash
# Clean retired experiment configs (keep canonical v3 + data + sota).
set -e
cd /root/code/ascr

KEEP=(
  ascr_real_reference_distribution_v3.yml
  ascr_v3e_n128.yml
  cbis_ascr.yml
  cbis_global.yml
  cbis_local.yml
  cbis_local_64_filtered.yml
  cbis_local_80_filtered.yml
  cbis_local_80_filtered_dense_resume.yml
  cbis_local_80_filtered_v2.yml
  local_80_morph_cond_v1.yml
  sota_comparison_v1.yml
  sota_gcdm_cbis_override_v1.yml
  vindr_external_patch256_frozen_v1.yml
)

REMOVED=0
for f in confs/*.yml; do
  base=$(basename "$f")
  keep=false
  for k in "${KEEP[@]}"; do
    if [ "$base" = "$k" ]; then keep=true; break; fi
  done
  if [ "$keep" = false ]; then
    git rm -q "$f" && REMOVED=$((REMOVED+1))
  fi
done
echo "removed $REMOVED configs, kept ${#KEEP[@]}"
