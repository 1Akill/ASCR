#!/usr/bin/env bash
# Clean up one-off experiment scripts (retired lines, 8/1-8/6 failed experiments).
# KEEP: canonical pipeline scripts (train/eval/data-prep).
# All removed files are git-tracked -> recoverable via git.
set -e
cd /root/code/ascr

# ---- scripts to REMOVE (retired experiment lines) ----
REMOVE=(
  # analyze_* (15): experiment analysis
  scripts/aggregate_strc_paired_responses.py
  scripts/analyze_ascr_real_reference_adaptive.py
  scripts/analyze_candidate_fp_reducer.py
  scripts/analyze_casewise_candidate_tradeoff.py
  scripts/analyze_conservative_candidate_gate.py
  scripts/analyze_dual_scale_candidate_gate.py
  scripts/analyze_fp_aware_candidate.py
  scripts/analyze_fp_aware_external_screen.py
  scripts/analyze_hard_negative_experiment.py
  scripts/analyze_mixed_hard_negative_experiment.py
  scripts/analyze_repaired_ascr_inbreast.py
  scripts/analyze_seed_instability.py
  scripts/analyze_signal_gray_experiment.py
  scripts/analyze_strc_intervention_pilots.py
  scripts/analyze_vindr_external.py
  # audit_* (4)
  scripts/audit_ascr_mechanism_ablation.py
  scripts/audit_candidate_hit_rules.py
  scripts/audit_final_compute_and_provenance.py
  scripts/audit_split_leakage.py
  # bootstrap_* (3)
  scripts/bootstrap_frozen_cbis_by_patient.py
  scripts/bootstrap_inbreast_by_patient.py
  scripts/bootstrap_vindr_by_study.py
  # apply_* candidate gates (closed lines)
  scripts/apply_conservative_candidate_gate.py
  scripts/apply_dual_scale_candidate_gate.py
  scripts/rescore_image_relative_candidate_gate.py
  # diagnose_* (4)
  scripts/diagnose_ascr_lefusion_external_gap.py
  scripts/diagnose_ascr_residual_transport.py
  scripts/diagnose_generation_readiness.py
  scripts/diagnose_strc_response_bank.py
  # evaluate_* retired (keep evaluate_froc.py)
  scripts/evaluate_ascr_final_generation_metrics.py
  scripts/evaluate_boundary_shortcut.py
  scripts/evaluate_composites.py
  scripts/evaluate_fixed_threshold_transfer.py
  scripts/evaluate_generation.py
  scripts/evaluate_scanner_stress_fp.py
  scripts/evaluate_strc_predictor.py
  scripts/evaluate_weak_detection.py
  scripts/export_fixed_threshold_false_positives.py
  # run_ascr_* retired lines (rccp/transition/continuation/rectification/etc)
  scripts/run_ascr_constraint_leave_one_out.py
  scripts/run_ascr_continuation_persistent.py
  scripts/run_ascr_continuation_premise.py
  scripts/run_ascr_continuation_reverse_audit.py
  scripts/run_ascr_event_refresh_audit.py
  scripts/run_ascr_external_fp_repair.py
  scripts/run_ascr_full_tangent_premise.py
  scripts/run_ascr_mechanism_ablation.py
  scripts/run_ascr_rccp_gate.py
  scripts/run_ascr_rectification_diagnosis.py
  scripts/run_ascr_transition_state_gate.py
  scripts/run_ascr_transition_state_v2_gate.py
  scripts/run_ascr_transition_state_v3_gate.py
  scripts/run_ascr_transition_state_v5_gate.py
  scripts/run_external_ascr_generation.py
  scripts/run_gray_ablation_experiment.py
  scripts/run_gray_shrink_experiment.py
  scripts/run_hard_negative_experiment.py
  scripts/run_locked_candidate_full_mammogram.py
  scripts/run_mixed_hard_negative_experiment.py
  scripts/run_rectification_config.py
  scripts/run_seed_instability_matrix.py
  scripts/run_signal_gray_experiment.py
  scripts/run_strc_paired_responses.py
  # STRc / morphoref / pathA / space (closed lines)
  scripts/compare_local_morphology.py
  scripts/morph_rebalance_train.sh
  scripts/morphoref_calibrate.py
  scripts/morphoref_calibrate_v2b.py
  scripts/morphoref_select.py
  scripts/morphoref_train.sh
  scripts/pathA_pipeline.sh
  scripts/pathA_verify.py
  scripts/prepare_strc_response_jobs.py
  scripts/merge_strc_seed_response_banks.py
  scripts/merge_strc_strength_variants.py
  scripts/run_sota_fixed_two_stage.py
  scripts/spacr_train_a1.sh
  scripts/spacr_train_a2.sh
  scripts/spacr_train_a3.sh
  # retired training scripts (closed lines)
  scripts/train_conservative_candidate_gate.py
  scripts/train_contrastive_fp_encoder.py
  scripts/train_dual_scale_candidate_gate.py
  scripts/train_fp_critic.py
  scripts/train_hard_negative_fp_critic.py
  scripts/train_strc_predictor.py
  scripts/score_counterfactual_utility.py
  scripts/stratify_synthetic_by_drift.py
  scripts/reject_generated_samples.py
  scripts/verify_ascr_final_lock.py
)

for f in "${REMOVE[@]}"; do
  if [ -f "$f" ]; then
    git rm -q "$f" && echo "removed: $f"
  fi
done

echo "=== done, removed ${#REMOVE[@]} candidates ==="
