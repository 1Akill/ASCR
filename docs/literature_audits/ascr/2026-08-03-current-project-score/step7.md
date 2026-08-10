# Step 7 — Delta, verdict and project score

Timestamp: 2026-08-03 UTC

## Delta

> Unlike Dual-Manifold Gradient Rectification, which rectifies topology and texture trajectories for industrial anomalies, ASCR specializes the two priors as mammographic anatomy and microcalcification texture, enforces exact lesion-support exterior preservation and real-reference strength calibration, and evaluates patient-disjoint five-seed lesion FROC, yielding +0.08810 CPM over Real-only on frozen CBIS but no confirmed advantage over LeFusion.

## Verdict

**Level 2 — High Overlap.** DMGR overlaps on problem, mechanism and insight but not the medical domain. GCDM and the two Van Camp studies overlap on problem/insight/domain but use materially different mechanisms. No candidate matches all four axes, so the contribution is not fully scooped; however, “dual-manifold gradient rectification” alone is not a safe novelty claim.

## Scorecard (0–10)

| Dimension | Score | Evidence-based reason |
|---|---:|---|
| Core algorithm novelty | 5.0 | DMGR already claims dual-manifold trajectory-gradient rectification; ASCR's defensible difference is domain specialization, exact support projection and real-reference calibration. |
| Domain/task novelty | 7.0 | Mammographic microcalcification-specific diffusion with locked downstream FROC is relatively uncommon, but simulated microcalcification augmentation and lesion-focused medical diffusion already exist. |
| Evaluation-contribution novelty | 7.5 | Five paired training seeds, unified frozen normals, fixed thresholds and realized FP reporting are stronger than image-quality-only studies. |
| **Overall innovation** | **6.0** | A meaningful domain-and-evaluation delta, but the central mechanism has high-overlap prior art. |
| Frozen single-stage performance | 7.2 | ASCR beats Real-only by +0.08810 CPM with CI excluding zero and 5/5 wins, but is numerically 0.00233 below LeFusion and no synthesis-baseline contrast survives Holm correction. |
| Experimental rigor | 8.5 | Patient-disjoint frozen evaluation, paired seeds, explicit uncertainty, multiple baselines and protocol audits are unusually careful. |
| Mechanism evidence | 6.7 | The repaired mechanism beats Real-only and several internal variants, but not every constraint has clean causal support; cross-backbone gates failed. |
| External/generalization evidence | 5.8 | Patch-level external evidence exists, but FP burden persists, INbreast uncertainty is large, VinDr uses weak boxes, and current alpha=4 development has no untouched cohort. |
| Reproducibility/provenance | 7.5 | v1/v2 records are strong, while the current real-reference v3 still needs final provenance binding. |
| **Overall experimental result** | **7.3** | Solid positive evidence over Real-only and strong protocol discipline, but no confirmed win over LeFusion and no positive full-mammogram result. |

These numbers grade the current evidence package, not journal acceptance probability. The frozen single-stage line (`0.62429`) and current fixed two-stage development line (`0.87636`) are different models/protocols and are not pooled.
