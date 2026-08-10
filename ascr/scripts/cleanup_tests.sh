#!/usr/bin/env bash
# Remove confirmed orphan tests (reference deleted scripts or closed lines).
set -e
cd /root/code/ascr

REMOVE=(
  # --- reference deleted scripts (confirmed by detect_orphans.py) ---
  tests/test_analyze_vindr_external.py
  tests/test_ascr_constraint_leave_one_out.py
  tests/test_ascr_external_fp_repair.py
  tests/test_ascr_rectification_diagnosis.py
  tests/test_candidate_context.py
  tests/test_conservative_candidate_gate.py
  tests/test_counterfactual_utility_script.py
  tests/test_event_refresh_audit.py
  tests/test_final_provenance.py
  tests/test_fixed_threshold_transfer.py
  tests/test_gray_ablation_experiment.py
  tests/test_gray_shrink_experiment.py
  tests/test_hard_negative_experiment.py
  tests/test_merge_strc_seed_response_banks.py
  tests/test_mixed_hard_negative_experiment.py
  tests/test_prepare_strc_response_jobs.py
  tests/test_seed_instability.py
  tests/test_signal_gray_experiment.py
  tests/test_strc_pipeline.py
  tests/test_vindr_study_bootstrap.py
  # --- reference closed-line modules (dead experiment lines) ---
  tests/test_continuation_diagnostic.py
  tests/test_continuation_full_tangent.py
  tests/test_continuation_persistent.py
  tests/test_continuation_premise.py
  tests/test_continuation_reverse_audit.py
  tests/test_rccp.py
  tests/test_strc.py
  tests/test_strc_response.py
  tests/test_tail_gradient_control.py
  tests/test_residual_transport.py
  tests/test_fp_critic.py
  tests/test_contrastive_critic.py
  tests/test_boundary_shortcut.py
  tests/test_ascr_mechanism_ablation.py
  tests/test_full_mammogram_evaluation.py
  tests/test_ascr_carrier_residual_screen.py
  tests/test_build_ascr_transition_state_manifest.py
  tests/test_anatomy_gate.py
  # --- smoke/verify for deleted pipelines ---
  tests/morph_rebalance_smoke.py
  tests/spacr_records_verify.py
  tests/spacr_smoke_test.py
)

for f in "${REMOVE[@]}"; do
  if [ -f "$f" ]; then
    git rm -q "$f" && echo "removed: $f"
  fi
done
echo "=== done ==="
