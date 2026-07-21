# Final provenance verification

- Audit time (UTC): `2026-07-20T09:30:44.929758+00:00`
- Canonical method: `repaired_ascr_step_020`
- Indexed file-role records: `808`
- Locked pair consistency: `PASS`
- Declared SHA256 checks: `PASS`
- Detector checkpoints: ASCR 5 / GCDM 5 / LeFusion 5
- Git HEAD: `7a05cb2df8b4d3aadb879c0e1a0007aff6f438c2`
- Dirty worktree: `True` (103 entries)

## Indexed roles

| Method | Role | Count |
| --- | --- | ---: |
| ascr | alpha_mask | 66 |
| ascr | anatomy_rho_map | 66 |
| ascr | detector_checkpoint_seed_9201 | 1 |
| ascr | detector_checkpoint_seed_9202 | 1 |
| ascr | detector_checkpoint_seed_9203 | 1 |
| ascr | detector_checkpoint_seed_9204 | 1 |
| ascr | detector_checkpoint_seed_9205 | 1 |
| ascr | evaluation_config.json | 2 |
| ascr | evaluation_diagnostic_summary.md | 1 |
| ascr | evaluation_froc_metrics.csv | 2 |
| ascr | evaluation_froc_summary_mean_std.csv | 2 |
| ascr | final_lock | 1 |
| ascr | generated_image | 66 |
| ascr | generation_manifest | 1 |
| ascr | generation_protocol | 1 |
| ascr | global_generator_checkpoint | 1 |
| ascr | implementation_source | 8 |
| ascr | injection_ring_mask | 66 |
| ascr | lesion_mask | 66 |
| ascr | local_generator_checkpoint | 1 |
| ascr | locked_result_metrics_path | 1 |
| ascr | locked_result_paired_path | 1 |
| ascr | locked_result_per_seed_path | 1 |
| ascr | locked_result_report_path | 1 |
| ascr | ring_mask | 66 |
| ascr | support_mask | 66 |
| gcdm | detector_checkpoint_seed_9201 | 1 |
| gcdm | detector_checkpoint_seed_9202 | 1 |
| gcdm | detector_checkpoint_seed_9203 | 1 |
| gcdm | detector_checkpoint_seed_9204 | 1 |
| gcdm | detector_checkpoint_seed_9205 | 1 |
| gcdm | evaluation_config.json | 2 |
| gcdm | evaluation_froc_metrics.csv | 2 |
| gcdm | evaluation_froc_summary_mean_std.csv | 2 |
| gcdm | generated_image | 66 |
| gcdm | generation_manifest | 1 |
| gcdm | generator_checkpoint | 1 |
| gcdm | implementation_source | 8 |
| gcdm | lesion_mask | 66 |
| lefusion | detector_checkpoint_seed_9201 | 1 |
| lefusion | detector_checkpoint_seed_9202 | 1 |
| lefusion | detector_checkpoint_seed_9203 | 1 |
| lefusion | detector_checkpoint_seed_9204 | 1 |
| lefusion | detector_checkpoint_seed_9205 | 1 |
| lefusion | evaluation_config.json | 2 |
| lefusion | evaluation_froc_metrics.csv | 2 |
| lefusion | evaluation_froc_summary_mean_std.csv | 2 |
| lefusion | generated_image | 66 |
| lefusion | generation_manifest | 1 |
| lefusion | generator_checkpoint | 1 |
| lefusion | implementation_source | 7 |
| lefusion | lesion_mask | 66 |
| shared | frozen_evaluation_manifest | 5 |
| shared | implementation_source | 5 |
| shared | locked_pair_mapping | 1 |
| shared | sota_lock | 1 |

## Evidence boundary

This audit verifies file identity, locked pairing, checkpoint count, configuration identity, and retained environment metadata. It does not upgrade exploratory or negative experiments. Scientific lifecycle labels remain controlled by `experiments/registry.csv`.
