# Step 7 — Delta, Verdict, Scores, and Remaining Experiments

Timestamp: 2026-07-20 UTC

## Delta

> Unlike Luo et al.'s DMGR, which rectifies topology and texture trajectories for industrial defects, ASCR instantiates the two manifolds as mammography-specific anatomy and microcalcification priors, adds exact support-exterior projection and patient-disjoint frozen FROC validation, yielding a `+0.0881` CPM improvement over Real-only on frozen CBIS while explicitly exposing an unresolved INbreast sensitivity–false-positive trade-off.

## Verdict

**Level 2 — High Overlap.** The topology–texture decomposition and dual-manifold gradient-rectification mechanism are already claimed by the 2026 IEEE Access DMGR paper. GCDM independently covers holistic/local lesion control in mammography, and simulated microcalcification work covers the same lesion/domain problem. ASCR remains defensible as a medically specialized, experimentally rigorous extension, but not as the invention of dual-manifold rectification itself.

## Scores

These are reviewer-risk scores, not bibliometric measures.

| Dimension | Score | Basis |
| --- | ---: | --- |
| Core algorithm novelty | 5.5/10 | DMGR already owns the central dual-manifold rectification idea. |
| Domain/task novelty | 7.5/10 | Microcalcification-specific priors, support projection and lesion-level FROC are a meaningful specialization. |
| Experimental rigor | 8.5/10 | Patient-disjoint splits, five seeds, frozen CBIS transfer, paired statistics and negative-result gates are strong. |
| Main performance evidence | 8.0/10 | Frozen CBIS `0.6243 ± 0.0154`; significant gains over Real-only and original ASCR. |
| Mechanism evidence | 7.0/10 | Clean matched ablations and repaired step support the mechanism on validation; frozen no-gradient superiority remains unconfirmed. |
| External/generalization evidence | 5.0/10 | INbreast CPM direction is positive but unconfirmed and FP increases significantly; full-mammogram transfer fails. |
| SOTA comparison completeness | 7.5/10 | GCDM and LeFusion are locked and evaluated, but adaptations have explicit limitations. |
| Overall innovation | **6.5/10** | Defensible extension, not a new foundational mechanism. |
| Overall experimental result | **7.8/10** | Strong patch-level frozen result with honest but important scope limitations. |
| Paper readiness | **8.0/10** | Results are sufficient to start writing now; remaining work should validate presentation claims, not reopen tuning. |

## Remaining experiments

### Required before submission

1. **Blinded expert realism/artifact study.** Use a fixed random set of real, repaired ASCR, original ASCR, LeFusion and GCDM crops. Ask at least two breast-imaging readers to rate lesion realism and background/support artifacts while blinded to method. Report inter-reader agreement and paired confidence intervals. This is the clearest missing evidence for a synthesis paper.
2. **Compute and resource table.** Report generator parameters, training GPU-hours, peak memory, sampling time per patch and detector-training overhead for ASCR, LeFusion and GCDM. This is cheap and closes a predictable reviewer question.
3. **Final reproducibility/provenance audit.** Hash the 66 generated pairs, five detector checkpoints, frozen evaluation manifests, software versions and table inputs. This is not a new model experiment, but it is required before releasing a credible paper artifact.

### Strongly recommended for a stronger journal/top-tier submission

4. **One untouched external calcification cohort.** Run the already locked `rect_step_020`, original ASCR, no-gradient and Real-only once on either BCDR or a calcification subset of VinDr-Mammo. Preserve the current 256×256 patch protocol and report both CPM and realized FP/patch. Do not use it for threshold, sampler or rectification selection. This would distinguish a CBIS-specific gain from a reusable microcalcification synthesis effect.

### Not required and should remain stopped

- More rectification step-size, trust-region, top-k, coverage or consistency tuning.
- More hard-negative ratios or AI-prelabel negative experiments.
- More backbone confirmation or frozen backbone transfer.
- Re-running GCDM beyond the valid 5k checkpoint or changing LeFusion RePaint settings.
- More full-mammogram testing with the current patch-trained detector.
- Adding KID, MMD, RadFID or additional redundant generation metrics.

## Writing recommendation

Begin the paper now. Frame the contribution as **a microcalcification-specific realization and rigorous validation of dual-manifold rectification**, not as the first dual-manifold rectification method. The main paper can be completed after the expert study, compute table and provenance audit; the extra external cohort is a strengthener rather than a condition for starting the manuscript.
